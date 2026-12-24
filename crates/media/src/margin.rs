//! The black margin that a console leaves around its picture. Apple's frame rate conversion pulls it into the picture as
//! dark wavy lines, so it gets the edge of the picture there instead, see `margin.metal`.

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
        for (narrowest, side) in self.narrowest.iter_mut().zip(measure(frame)?) {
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

/// Black lines on the left, the top, the right and the bottom. `None` where all lines that could be margin are black.
fn measure(frame: &Frame) -> Result<[Option<u32>; 4], MediaError> {
    let buffer = frame.pixel_buffer();
    let lock = Lock::new(buffer, CVPixelBufferLockFlags::ReadOnly)?;
    let (w, h) = (
        CVPixelBufferGetWidth(buffer),
        CVPixelBufferGetHeight(buffer),
    );
    let rows = (0..h)
        .map(|y| lock.row(0, y).map(<*mut u8>::cast_const))
        .collect::<Result<Vec<_>, _>>()?;
    // SAFETY: every place asked for below lies in the plane, which stays mapped for reading while `lock` lives.
    let at = |x: usize, y: usize| unsafe { rows[y].add(x).read() };
    let limit = at(0, 0).saturating_add(SAME);
    if at(0, 0) > BLACK {
        return Ok([Some(0); 4]);
    }
    let column = |x: usize| (0..h).step_by(STEP).all(|y| at(x, y) <= limit);
    let row = |y: usize| (0..w).step_by(STEP).all(|x| at(x, y) <= limit);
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
