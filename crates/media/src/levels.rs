//! Which luma is black and which is white in the frames of a card.
//!
//! A console sends black as 16 and white as 235, and uncompressed modes keep that. MJPEG is defined with all 256 levels, so
//! macOS squeezes what it decodes into 16 to 235. A card that puts the levels of the console into its MJPEG as they are is
//! squeezed a second time: black arrives as 30, white as 218, and everything lies under a veil. The Hagibis UHC08 does this
//! in all its MJPEG modes. A card that does it right arrives with 16 and 235 from MJPEG as well.

use objc2_core_video::{CVPixelBufferGetHeight, CVPixelBufferGetWidth, CVPixelBufferLockFlags};

use crate::change::FrameSample;
use crate::frame::Lock;
use crate::response::is_cut;
use crate::{ChangeMeter, Frame, MediaError};

/// The levels that a frame arrived with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Levels {
    /// Black is 16, white is 235, and colours reach from 16 to 240.
    #[default]
    Video,
    /// The same squeezed once more, as if it had been 0 to 255: black is 29.7, white 217.8, and colours reach from 29.6 to
    /// 226.4.
    Squeezed,
}

/// Places with a mean this dark or bright do not exist in a squeezed picture, where black is 30 and white 218. Room for what
/// the compression is off by: single pixels around letters and other hard edges swing far below black, but the mean of one
/// of its squares is right to within a level.
const TOO_DARK: u32 = 24;
const TOO_BRIGHT: u32 = 226;
/// The black margin of a console in a squeezed picture. It arrives with 29 to 31. The ground of a page in #141414, as streaming
/// apps have it up to the edges, arrives with 33 where the levels are right.
const MARGIN: std::ops::RangeInclusive<u32> = 28..=32;
/// The pixels of the margin differ by no more than this.
const FLAT: u8 = 8;
/// A picture has at least this much between its darkest and its brightest point. Anything less may be a screen that the
/// card or the console shows while it has no picture yet.
const CONTRAST: u8 = 48;
/// Places looked at in one frame: squares of 8 pixels, as the compression has them, elsewhere every time.
const PLACES: u32 = 48;
const SQUARE: usize = 8;
/// What is looked at of the margin: squares of so many pixels at the very edge, three on each side. The narrowest margin of
/// a PS5 is 4 pixels, at the bottom of 1080p.
const EDGE: usize = 4;

/// A picture counts if at least this share of it is new. What stands still says the same again and again, and so does what a card
/// shows of its own while it has no picture of a console, with a word that blinks.
const NEW: f32 = 0.1;
/// Frames that stayed away for so long: the console was switched off or changed its signal. What came before may have been a
/// picture of the card, so everything starts afresh.
const GAP_NS: u64 = 500_000_000;

/// What a picture adds that no squeezed one can be, and every other one takes one away again. So one in forty counts, in a
/// game that is hardly ever black, and the odd picture that the card has broken unseen does not: a mode with more than one
/// in fifty of those is given up anyway.
const DOUBT: u32 = 40;
/// Among the first pictures the third of them is enough, and the levels change at once. Later it takes thirty, half a second if
/// all are, and the levels change where nobody sees it. What says nothing makes that forgotten again, in 20 seconds at most.
const FIRST: u32 = 60;
const SOON: u32 = 2 * DOUBT + 1;
const LATER: u32 = 30 * DOUBT;
const MOST: u32 = 2 * LATER;
/// Pictures in a row with the margin of a squeezed one, and nothing against it, that take a change back: 10 seconds of a game with
/// 60. Twice as many after each time, so that it does not go back and forth.
const PATIENCE: u32 = 600;

/// Tells the levels of a card's frames. One for each time the card is opened.
///
/// An uncompressed mode arrives as the console sent it, so it is never looked at. It could not be told from a squeezed one
/// anyway: the dark grey behind the menus of many apps is 29.
///
/// A compressed mode is taken for squeezed at first. A place darker or brighter than a squeezed picture can have says
/// that it is not. Neither a dark nor a grey scene says anything, however long it lasts.
///
/// Nobody shall see the levels change while playing. So after the first pictures they do that only where another picture begins,
/// or in one that is black or nearly so.
pub(crate) struct LevelMeter {
    now: Levels,
    compressed: bool,
    last_ns: Option<u64>,
    pictures: u32,
    doubt: u32,
    margins: u32,
    patience: u32,
    place: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Says {
    Video,
    Squeezed,
    Nothing,
}

impl LevelMeter {
    pub(crate) fn new(compressed: bool) -> LevelMeter {
        LevelMeter {
            now: if compressed {
                Levels::Squeezed
            } else {
                Levels::Video
            },
            compressed,
            last_ns: None,
            pictures: 0,
            doubt: 0,
            margins: 0,
            patience: PATIENCE,
            place: 0,
        }
    }

    /// The levels of a frame that arrives at this time, by those before it.
    pub(crate) fn expect(&mut self, arrival_ns: u64) -> Levels {
        let last_ns = self.last_ns.replace(arrival_ns);
        if last_ns.is_some_and(|last| arrival_ns.saturating_sub(last) > GAP_NS) {
            *self = LevelMeter {
                last_ns: self.last_ns,
                ..LevelMeter::new(self.compressed)
            };
        }
        self.now
    }

    /// The levels of this frame, by it and all before it. `sample` is what the change meter says about it.
    pub(crate) fn watch(
        &mut self,
        frame: &Frame,
        sample: &FrameSample,
    ) -> Result<Levels, MediaError> {
        if !self.compressed || sample.damaged {
            return Ok(self.now);
        }
        let has_contrast = sample.highest.saturating_sub(sample.lowest) >= CONTRAST;
        if has_contrast {
            let says = if sample.change.changed.is_none_or(|share| share >= NEW) {
                self.pictures = self.pictures.saturating_add(1);
                self.look(frame)?
            } else {
                Says::Nothing
            };
            self.count(says);
        }
        let (w, h) = frame.size();
        let unseen = !has_contrast || is_cut(&sample.change, ChangeMeter::grid_points(w, h));
        let is_first = self.pictures <= FIRST && self.doubt >= SOON;
        if is_first || unseen && self.is_due() {
            self.change();
        }
        Ok(self.now)
    }

    fn count(&mut self, says: Says) {
        match (self.now, says) {
            (Levels::Squeezed, Says::Video) => self.doubt = (self.doubt + DOUBT).min(MOST),
            (Levels::Squeezed, Says::Squeezed) => self.doubt = 0,
            (Levels::Squeezed, Says::Nothing) => self.doubt = self.doubt.saturating_sub(1),
            (Levels::Video, Says::Video) => self.margins = 0,
            (Levels::Video, Says::Squeezed) => self.margins = self.margins.saturating_add(1),
            (Levels::Video, Says::Nothing) => {}
        }
    }

    /// Whether it is known by now that the levels are the others.
    fn is_due(&self) -> bool {
        match self.now {
            Levels::Squeezed => self.doubt >= LATER,
            Levels::Video => self.margins >= self.patience,
        }
    }

    fn change(&mut self) {
        self.now = match self.now {
            Levels::Squeezed => Levels::Video,
            Levels::Video => {
                self.patience = self.patience.saturating_mul(2);
                Levels::Squeezed
            }
        };
        (self.doubt, self.margins) = (0, 0);
    }

    fn look(&mut self, frame: &Frame) -> Result<Says, MediaError> {
        let buffer = frame.pixel_buffer();
        let (w, h) = (
            CVPixelBufferGetWidth(buffer),
            CVPixelBufferGetHeight(buffer),
        );
        if w < SQUARE || h < SQUARE {
            return Ok(Says::Nothing);
        }
        let lock = Lock::new(buffer, CVPixelBufferLockFlags::ReadOnly)?;
        let luma = Luma {
            first: lock.row(0, 0)?,
            stride: lock.row(0, 1)? as usize - lock.row(0, 0)? as usize,
        };
        // SAFETY, for all calls of `mean` below: every square lies inside the plane, which stays mapped for reading while
        // `lock` lives.
        let mut margin = true;
        let mut impossible = false;
        let mut see = |place: Option<u32>| {
            impossible |= place.is_some_and(|mean| !(TOO_DARK..TOO_BRIGHT).contains(&mean));
        };
        for i in 0..12 {
            let along = |length: usize| (length - EDGE) * [1, 4, 7][i % 3] / 8;
            let (x, y) = match i / 3 {
                0 => (0, along(h)),
                1 => (along(w), 0),
                2 => (w - EDGE, along(h)),
                _ => (along(w), h - EDGE),
            };
            let mean = unsafe { luma.mean::<EDGE>(x, y, FLAT) };
            margin &= mean.is_some_and(|mean| MARGIN.contains(&mean));
            see(mean);
        }
        for _ in 0..PLACES {
            // A sequence that fills the picture evenly, however long it goes on.
            self.place = self.place.wrapping_add(1);
            let share = |step: u32, squares: usize| {
                ((u64::from(self.place.wrapping_mul(step)) * squares as u64) >> 32) as usize
            };
            let (x, y) = (
                share(3_242_174_889, w / SQUARE),
                share(2_447_445_414, h / SQUARE),
            );
            see(unsafe { luma.mean::<SQUARE>(x * SQUARE, y * SQUARE, u8::MAX) });
        }
        Ok(if impossible {
            Says::Video
        } else if margin {
            Says::Squeezed
        } else {
            Says::Nothing
        })
    }
}

/// The luma plane of a locked frame.
struct Luma {
    first: *const u8,
    stride: usize,
}

impl Luma {
    /// The mean of a square of `N` pixels, if they differ by no more than `most`.
    ///
    /// # Safety
    ///
    /// The square must lie inside the plane, and the frame be locked.
    unsafe fn mean<const N: usize>(&self, x: usize, y: usize, most: u8) -> Option<u32> {
        let (mut sum, mut lowest, mut highest) = (0, u8::MAX, 0);
        for line in y..y + N {
            // SAFETY: the caller sees to it.
            let row = unsafe {
                self.first
                    .add(line * self.stride + x)
                    .cast::<[u8; N]>()
                    .read()
            };
            for luma in row {
                sum += u32::from(luma);
                lowest = lowest.min(luma);
                highest = highest.max(luma);
            }
        }
        let count = (N * N) as u32;
        (highest - lowest <= most).then_some((sum + count / 2) / count)
    }
}

#[cfg(test)]
mod tests;
