//! The black margin that a console leaves around its picture, and the black bars of a film. Apple's frame rate conversion
//! pulls them into the picture as dark wavy lines, so it gets the edge of the picture there instead, see `margin.metal`.

use objc2_core_video::{CVPixelBufferGetHeight, CVPixelBufferGetWidth, CVPixelBufferLockFlags};

use crate::frame::Lock;
use crate::{Frame, MediaError};

/// The part of a frame inside its margin, in pixels, all even. `Inside` in `margin.metal`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct Inside {
    pub(crate) from: [u32; 2],
    pub(crate) size: [u32; 2],
}

impl Inside {
    /// Without so many lines on top and at the bottom.
    pub(crate) fn between_bars(self, lines: u32) -> Inside {
        let ([left, top], [w, h]) = (self.from, self.size);
        Inside {
            from: [left, top + lines],
            size: [w, h - 2 * lines],
        }
    }

    /// Whether there is picture in the margin around this, by the black lines of a frame on each side.
    fn shows_picture(self, (w, h): (u32, u32), black: [Option<u32>; 4]) -> bool {
        let ([left, top], [wide, high]) = (self.from, self.size);
        let known = [left, top, w - left - wide, h - top - high];
        known.into_iter().zip(black).any(|(known, black)| {
            black.is_some_and(|black| known > 0 && (black == 0 || black + RINGS < known))
        })
    }

    /// A frame without margin.
    #[cfg(test)]
    pub(crate) fn whole((w, h): (u32, u32)) -> Inside {
        Inside {
            from: [0, 0],
            size: [w, h],
        }
    }
}

/// A margin is never wider than this share of the picture. Black bars of a film are, and stay in the picture.
const MOST: f32 = 0.03;
/// Black is no brighter than this. From a compressed signal it comes as 30 to 33.
const BLACK: u8 = 40;
/// The margin differs by no more than this from the corner of the frame.
const SAME: u8 = 8;
/// Only every so many pixels of a line are looked at.
const STEP: usize = 8;
/// So many frames are looked at before their margin counts, because a dark picture looks like a wider one.
const FRAMES: u32 = 15;
/// Once the margin is known, only every so many frames are looked at.
const SELDOM: u32 = 16;
/// A compressed picture rings at most this far into the margin, in lines.
const RINGS: u32 = 8;
/// So many looks in a row have to find picture in the margin that is known before it counts no more. One can be a flash.
const DOUBTS: u32 = 2;

/// The bars of a film are never higher than this share of the picture.
const BARS: f32 = 0.2;
/// They end so sharply that a few lines further at least this share of a line is not black. A dark sky does not.
const ENDS: f32 = 0.125;
const FURTHER: usize = 4;
/// Text in a bar covers no more than this share of it.
const TEXT: f32 = 0.1;

/// Watches the margin over many frames.
#[derive(Default)]
pub(crate) struct Margin {
    known: Option<Inside>,
    /// The narrowest margin on each side since the last answer: left, top, right, bottom. A side that is black as far
    /// as it was looked at says nothing.
    narrowest: [Option<u32>; 4],
    before: Option<Inside>,
    looked: u32,
    passed: u32,
    doubts: u32,
}

impl Margin {
    /// Looks at one more frame. What is inside the margin: a guess from the frames so far, until enough of them have
    /// agreed. The guess is too small when they are dark, and then the picture only goes on over dark places.
    pub(crate) fn watch(&mut self, frame: &Frame) -> Result<Inside, MediaError> {
        self.passed += 1;
        if let Some(known) = self.known
            && !self.passed.is_multiple_of(SELDOM)
        {
            return Ok(known);
        }
        let sides = measure(frame)?;
        // Without a margin on the screen a dark scene looks like one, and then the outermost lines would only show real frames.
        if self
            .known
            .is_some_and(|known| known.shows_picture(frame.size(), sides))
        {
            self.doubts += 1;
        } else {
            self.doubts = 0;
        }
        if self.doubts == DOUBTS {
            *self = Margin {
                passed: self.passed,
                ..Margin::default()
            };
        }
        for (narrowest, side) in self.narrowest.iter_mut().zip(sides) {
            *narrowest = [*narrowest, side].into_iter().flatten().min();
        }
        self.looked += 1;
        if self.looked == FRAMES {
            self.looked = 0;
            let found = inside(frame.size(), std::mem::take(&mut self.narrowest));
            // Twice the same, so that something that passes does not count.
            if self.before == Some(found) {
                self.known = Some(found);
            }
            self.before = Some(found);
        }
        let guess = self.before.filter(|_| self.looked == 0);
        let guess = guess.unwrap_or_else(|| inside(frame.size(), self.narrowest));
        Ok(self.known.unwrap_or(guess))
    }
}

fn inside((w, h): (u32, u32), margin: [Option<u32>; 4]) -> Inside {
    // The first line of the picture is half black. It stays outside as well.
    let [left, top, right, bottom] = margin.map(|side| match side {
        Some(0) | None => 0,
        Some(lines) => (lines + 1).next_multiple_of(2),
    });
    Inside {
        from: [left, top],
        size: [w - left - right, h - top - bottom],
    }
}

/// The brightness of a frame, mapped for reading.
struct Luma<'a> {
    rows: Vec<*const u8>,
    size: [usize; 2],
    _lock: Lock<'a>,
}

impl Luma<'_> {
    fn of(frame: &Frame) -> Result<Luma<'_>, MediaError> {
        let buffer = frame.pixel_buffer();
        let lock = Lock::new(buffer, CVPixelBufferLockFlags::ReadOnly)?;
        let size = [
            CVPixelBufferGetWidth(buffer),
            CVPixelBufferGetHeight(buffer),
        ];
        let rows = (0..size[1])
            .map(|y| lock.row(0, y).map(<*mut u8>::cast_const))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Luma {
            rows,
            size,
            _lock: lock,
        })
    }

    fn at(&self, x: usize, y: usize) -> u8 {
        assert!(x < self.size[0], "{x} is not in the frame");
        // SAFETY: the place lies in the plane, which stays mapped for reading as long as the lock.
        unsafe { self.rows[y].add(x).read() }
    }

    /// The brightest that counts as black, by the corner of the frame. `None` without a margin.
    fn black(&self) -> Option<u8> {
        let corner = self.at(0, 0);
        (corner <= BLACK).then(|| corner.saturating_add(SAME))
    }
}

/// Black lines on the left, the top, the right and the bottom. `None` where all lines that could be margin are black.
fn measure(frame: &Frame) -> Result<[Option<u32>; 4], MediaError> {
    let luma = Luma::of(frame)?;
    let [w, h] = luma.size;
    let Some(limit) = luma.black() else {
        return Ok([Some(0); 4]);
    };
    let column = |x: usize| (0..h).step_by(STEP).all(|y| luma.at(x, y) <= limit);
    let row = |y: usize| (0..w).step_by(STEP).all(|x| luma.at(x, y) <= limit);
    let count = |length: usize, black: &dyn Fn(usize) -> bool| {
        let most = (length as f32 * MOST) as usize;
        let lines = (0..most).take_while(|line| black(*line)).count();
        (lines < most).then_some(lines as u32)
    };
    Ok([
        count(w, &column),
        count(h, &row),
        count(w, &|x| column(w - 1 - x)),
        count(h, &|y| row(h - 1 - y)),
    ])
}

/// How high the black bars of a film are, on top and at the bottom of what is inside the margin. They come and go, so every
/// frame is asked. 0 without bars, and then only one line on each side is looked at.
pub(crate) fn bars(frame: &Frame, inside: Inside) -> Result<u32, MediaError> {
    let luma = Luma::of(frame)?;
    let Some(limit) = luma.black() else {
        return Ok(0);
    };
    let [left, top] = inside.from.map(|side| side as usize);
    let [w, h] = inside.size.map(|side| side as usize);
    let samples = w.div_ceil(STEP) as f32;
    let most = (h as f32 * BARS) as usize;
    // The share of a line that is not black, counted from one side.
    let bright = |line: usize, side: usize| {
        let y = top + if side == 0 { line } else { h - 1 - line };
        let bright = |x: &usize| luma.at(*x, y) > limit;
        (left..left + w).step_by(STEP).filter(bright).count() as f32 / samples
    };
    let black = |side: usize| (0..most).find(|line| bright(*line, side) > 0.0);
    let (Some(above), Some(below)) = (black(0), black(1)) else {
        return Ok(0);
    };
    // Where text stands in one of them, the other one tells.
    let lines = above.max(below);
    let is_bar = |side: usize| {
        let text: f32 = (0..lines).map(|line| bright(line, side)).sum();
        text <= TEXT * lines as f32 && bright(lines + FURTHER, side) >= ENDS
    };
    if lines == 0 || !is_bar(0) || !is_bar(1) {
        return Ok(0);
    }
    Ok(lines.next_multiple_of(2) as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A grey picture with a black margin: left, top, right, bottom.
    fn frame([left, top, right, bottom]: [usize; 4], black: u8, grey: u8) -> Frame {
        let (w, h) = (640, 360);
        let mut bytes = vec![128; w * h * 3 / 2];
        for y in 0..h {
            for x in 0..w {
                let picture = x >= left && x < w - right && y >= top && y < h - bottom;
                bytes[y * w + x] = if picture { grey } else { black + (x % 3) as u8 };
            }
        }
        Frame::from_nv12(w as u32, h as u32, &bytes, 0, 0).unwrap()
    }

    const LONG: u32 = 2 * FRAMES * SELDOM;

    /// What it says after so many frames like this one.
    fn settle(margin: &mut Margin, frame: &Frame, frames: u32) -> Inside {
        for _ in 1..frames {
            margin.watch(frame).unwrap();
        }
        margin.watch(frame).unwrap()
    }

    #[test]
    fn the_margin_is_found_at_once_and_the_first_line_of_the_picture_left_out() {
        for black in [16, 30] {
            let mut margin = Margin::default();
            let frame = frame([8, 5, 7, 4], black, 120);
            let expected = Inside {
                from: [10, 6],
                size: [640 - 10 - 8, 360 - 6 - 6],
            };
            for i in 1..LONG {
                assert_eq!(margin.watch(&frame).unwrap(), expected, "at frame {i}");
            }
        }
    }

    #[test]
    fn a_picture_without_margin_stays_whole() {
        let whole = Inside::whole((640, 360));
        // Dark all over, bright all over, and with the wide bars of a film.
        for frame in [
            frame([0; 4], 16, 18),
            frame([0; 4], 16, 200),
            frame([0, 45, 0, 45], 16, 200),
        ] {
            for frames in [1, LONG] {
                assert_eq!(settle(&mut Margin::default(), &frame, frames), whole);
            }
        }
    }

    /// The console can be told to use the whole screen. From then on every long dark scene looks like a margin that is not there.
    #[test]
    fn a_margin_is_gone_soon_after_there_is_picture_in_it() {
        let whole = Inside::whole((640, 360));
        let full = frame([0; 4], 16, 120);
        let mut margin = Margin::default();
        let usual = settle(&mut margin, &frame([8, 5, 8, 5], 16, 120), LONG);
        assert_ne!(usual, whole);
        // One bright flash that rings into the margin is no picture.
        for i in 0..4 * SELDOM {
            let flash = if (SELDOM..2 * SELDOM).contains(&i) {
                &full
            } else {
                &frame([8, 5, 8, 5], 16, 120)
            };
            assert_eq!(margin.watch(flash).unwrap(), usual, "at frame {i}");
        }
        let after = (1..LONG).find(|_| margin.watch(&full).unwrap() == whole);
        assert!(
            after.is_some_and(|frames| frames <= 2 * SELDOM),
            "{after:?}"
        );
        assert_eq!(settle(&mut margin, &full, LONG), whole);
    }

    /// What `luma` says for each place of 640 by 360, with a margin of 8, 4, 8 and 4 lines.
    fn painted(luma: impl Fn(usize, usize) -> u8) -> Frame {
        let (w, h) = (640, 360);
        let mut bytes = vec![128; w * h * 3 / 2];
        for y in 0..h {
            for x in 0..w {
                let picture = (8..w - 8).contains(&x) && (4..h - 4).contains(&y);
                bytes[y * w + x] = if picture { luma(x, y) } else { 18 };
            }
        }
        Frame::from_nv12(w as u32, h as u32, &bytes, 0, 0).unwrap()
    }

    #[test]
    fn the_bars_of_a_film_are_found_in_every_frame_also_with_text() {
        let inside = Inside {
            from: [10, 6],
            size: [620, 348],
        };
        let film = |lines: usize| {
            move |x: usize, y: usize| {
                let picture = y >= lines && y < 360 - lines;
                if picture { 60 + (x % 90) as u8 } else { 18 }
            }
        };
        let of = |frame: Frame| bars(&frame, inside).unwrap();
        // As GTA has them: 128 of 2160 lines.
        assert_eq!(of(painted(film(22))), 16);
        assert_eq!(inside.between_bars(16).from, [10, 22]);
        assert_eq!(inside.between_bars(16).size, [620, 316]);
        // While they slide in.
        assert_eq!(of(painted(film(9))), 4);
        // Text in the lower one.
        let text = |x: usize, y: usize| {
            let stroke = (200..440).contains(&x) && x % 12 < 4 && (343..352).contains(&y);
            if stroke { 220 } else { film(22)(x, y) }
        };
        assert_eq!(of(painted(text)), 16);
        // Without a margin around it.
        let whole = Inside::whole((640, 360));
        let bare = |lines| bars(&frame([0, lines, 0, lines], 16, 120), whole).unwrap();
        assert_eq!([0, 45, 21].map(bare), [0, 46, 22]);
        // Without bars, and bars that only look like ones: a dark sky that ends nowhere, and one side alone.
        assert_eq!(of(painted(film(0))), 0);
        let sky = |x: usize, y: usize| {
            if y < 60 && x != 304 {
                20
            } else {
                film(22)(x, y)
            }
        };
        assert_eq!(of(painted(sky)), 0);
        let one = |x: usize, y: usize| if y > 100 { 90 } else { film(22)(x, y) };
        assert_eq!(of(painted(one)), 0);
        assert_eq!(of(painted(|_, _| 20)), 0);
    }

    #[test]
    fn dark_pictures_do_not_widen_it_and_a_new_margin_counts_after_a_while() {
        let mut margin = Margin::default();
        let usual = settle(&mut margin, &frame([8, 4, 8, 4], 16, 120), LONG);
        // One bright picture among dark ones tells.
        for i in 0..4 * FRAMES * SELDOM {
            let grey = if i % 64 == 63 { 90 } else { 17 };
            let now = margin.watch(&frame([8, 4, 8, 4], 16, grey)).unwrap();
            assert_eq!(now, usual, "at frame {i}");
        }
        // It changed in the middle of a window. That one is lost, and two equal ones have to follow: 12 seconds at 60
        // frames per second, with the edges as before until then.
        let expected = Inside {
            from: [14, 10],
            size: [640 - 28, 360 - 20],
        };
        let wider = frame([12, 8, 12, 8], 16, 120);
        assert_eq!(settle(&mut margin, &wider, 3 * FRAMES * SELDOM), expected);
    }
}
