//! The test picture "Tes gerak": the same lettering and lines pass in lanes that move equally fast, one with 30 new pictures
//! per second, one with 60 and one with 120, so that everybody can see what their display makes of them. The upper half of
//! each lane is shown as it is, the lower half with a push for slow pixels (response.rs).
//!
//! It goes through the same pass as a game, at the refreshes of the display, and needs no card. Everything is drawn pixel
//! for pixel and moves by whole pixels: what is not sharp is made so by the display, or by the eye that follows.

use std::ffi::{c_char, c_void};

use objc2_core_foundation::{CFBoolean, CFDictionary, CFRetained, CFString, CFType};

use crate::renderer::{Lane, Tile};
use crate::response::{HOLD_NS, Strength};
use crate::{Frame, MediaError};

/// How fast the lanes move.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MotionSpeed {
    Pelan,
    #[default]
    Sedang,
    Cepat,
}

impl MotionSpeed {
    pub const ALL: [MotionSpeed; 3] = [Self::Pelan, Self::Sedang, Self::Cepat];

    /// Pixels of the display per second. The middle one crosses the display of a MacBook Pro in two and a half seconds, like
    /// the view of a game that turns calmly.
    pub fn pixels_per_second(self) -> u32 {
        match self {
            Self::Pelan => 720,
            Self::Sedang => 1440,
            Self::Cepat => 2880,
        }
    }

    /// Whole pixels, so that nothing is resampled.
    fn per_refresh(self, hz: u32) -> u64 {
        u64::from((self.pixels_per_second() + hz / 2) / hz).max(1)
    }
}

/// The rate of a display that was measured at `hz` and says that it can do `most`. Measured it wavers a little, and for
/// another rate the picture is made anew.
pub(crate) fn usual_rate(hz: u32, most: u32) -> u32 {
    let near = |usual: &u32| usual.abs_diff(hz) * 25 <= *usual;
    let usual = [most, 120, 60, 144, 100, 75, 50, 48, 30, 24];
    usual.into_iter().find(near).unwrap_or(hz)
}

/// How many new pictures per second its lanes have on a display with so many refreshes. One with 60 Hz has no lane of 120.
pub fn test_lanes(hz: u32) -> impl Iterator<Item = u32> {
    [30, 60, 120]
        .into_iter()
        .filter(move |fps| hz * 5 >= fps * 4)
}

/// For how many refreshes each lane shows the same picture, the slowest lane first: as near as it gets to [`test_lanes`].
fn holds(hz: u32) -> Vec<u32> {
    let mut holds: Vec<u32> = test_lanes(hz)
        .map(|fps| ((hz + fps / 2) / fps).max(1))
        .collect();
    holds.dedup();
    holds
}

/// What a lane shows at a refresh.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Position {
    /// How far the strip has moved.
    at: u64,
    /// How much of that was the last step.
    step: u64,
    /// Whether the picture has not been there for longer than one is pushed.
    pushed: bool,
}

fn position(refresh: u64, hold: u32, speed: MotionSpeed, hz: u32) -> Position {
    let (hold, by) = (u64::from(hold), speed.per_refresh(hz));
    let period_ns = 1_000_000_000 / u64::from(hz);
    let most = ((HOLD_NS + period_ns / 2) / period_ns).max(1);
    Position {
        at: refresh / hold * hold * by,
        step: hold * by,
        pushed: refresh % hold < most,
    }
}

/// What the picture is made for. When it changes, it is made anew.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Setup {
    pub(crate) size: (u32, u32),
    pub(crate) hz: u32,
    pub(crate) speed: MotionSpeed,
    pub(crate) strength: Strength,
}

/// Its frames. They hold about 18 MB for a MacBook Pro.
pub(crate) struct TestPicture {
    setup: Setup,
    /// Everything that stands still.
    still: Frame,
    /// What moves. It repeats itself after `period` pixels.
    strip: Frame,
    period: u32,
    lanes: Vec<Area>,
}

/// Where a lane is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Area {
    hold: u32,
    left: u32,
    /// Of the upper and of the lower half.
    tops: [u32; 2],
    width: u32,
    height: u32,
}

/// The luma of the grounds and of what is on them, in levels of the screen.
const GREY: u8 = 128;
const DARK: u8 = 26;
const BLACK: u8 = 0;
const WHITE: u8 = 235;
const DIM: u8 = 150;
/// Widths of the lines, in pixels.
const LINES: [usize; 4] = [1, 2, 4, 8];

impl TestPicture {
    pub(crate) fn new(setup: Setup) -> Result<TestPicture, MediaError> {
        let (w, h) = (setup.size.0.max(64) & !1, setup.size.1.max(64) & !1);
        let layout = Layout::new((w, h), setup);
        let (strip, period) = layout.strip()?;
        Ok(TestPicture {
            setup,
            still: layout.still()?.frame()?,
            strip: strip.frame()?,
            period,
            lanes: layout.lanes,
        })
    }

    pub(crate) fn is_for(&self, setup: Setup) -> bool {
        self.setup == setup
    }

    pub(crate) fn frames(&self) -> [Frame; 2] {
        [self.still.clone(), self.strip.clone()]
    }

    /// What to draw at this refresh, the first below the others.
    pub(crate) fn tiles(&self, refresh: u64) -> Vec<Tile<'_>> {
        let Setup {
            hz,
            speed,
            strength,
            ..
        } = self.setup;
        let (w, h) = self.still.size();
        let mut tiles = vec![Tile {
            frame: &self.still,
            at: (0, 0),
            clip: [0, 0, w, h],
            push: None,
        }];
        for lane in &self.lanes {
            let now = position(refresh, lane.hold, speed, hz);
            // It starts so far to the left that the picture before this one is on the strip as well.
            let left = i64::from(lane.left) - (now.at % u64::from(self.period) + now.step) as i64;
            let push = Lane {
                back: now.step as u32,
                strength,
                held_ns: u64::from(lane.hold) * 1_000_000_000 / u64::from(hz),
            };
            for (top, pushed) in lane.tops.into_iter().zip([false, now.pushed]) {
                tiles.push(Tile {
                    frame: &self.strip,
                    at: (left as i32, top as i32),
                    clip: [lane.left, top, lane.width, lane.height],
                    push: pushed.then_some(push),
                });
            }
        }
        tiles
    }
}

/// Where everything is.
struct Layout {
    setup: Setup,
    size: (u32, u32),
    /// Height of the letters, small and large, in pixels.
    small: f64,
    large: f64,
    lanes: Vec<Area>,
}

impl Layout {
    fn new((w, h): (u32, u32), setup: Setup) -> Layout {
        let holds = holds(setup.hz);
        let small = (f64::from(h) / 60.0).clamp(11.0, 36.0);
        let gap = (small * 1.2) as u32;
        let top = (small * 5.5) as u32;
        let left = ((small * 13.0) as u32).min(w / 3) & !1;
        let count = holds.len() as u32;
        let room = h.saturating_sub(top + gap * count) / count;
        // Two halves with a thin gap.
        let height = (room / 2).max(16) & !1;
        let lane = |(i, hold): (usize, u32)| {
            let top = top + i as u32 * (2 * height + gap);
            Area {
                hold,
                left,
                tops: [top, top + height + 2],
                width: w - left,
                height,
            }
        };
        Layout {
            setup,
            size: (w, h),
            small,
            large: (f64::from(height) * 0.36).clamp(12.0, 80.0),
            lanes: holds.into_iter().enumerate().map(lane).collect(),
        }
    }

    fn strength(&self) -> &'static str {
        if self.setup.strength == Strength::KUAT {
            "Kuat"
        } else {
            "Ringan"
        }
    }

    fn still(&self) -> Result<Canvas, MediaError> {
        let (small, margin) = (self.small, self.small);
        let mut canvas = Canvas::new(self.size, BLACK)?;
        let title = "Tes gerak: ikuti tulisan yang lewat dengan mata.";
        canvas.text(title, margin, small * 1.8, small * 1.3, WHITE)?;
        let mut hint = "Semua jalur sama cepat, hanya jumlah gambar per detiknya beda.".to_owned();
        if !self
            .lanes
            .iter()
            .any(|lane| self.setup.hz / lane.hold > 100)
        {
            hint += &format!(
                " Layar ini {} Hz, jadi jalur 120 fps tidak ada.",
                self.setup.hz
            );
        }
        canvas.text(&hint, margin, small * 3.8, small, DIM)?;
        for lane in &self.lanes {
            let fps = (self.setup.hz + lane.hold / 2) / lane.hold;
            let [upper, lower] = lane.tops.map(f64::from);
            let middle = f64::from(lane.height) / 2.0;
            canvas.text(
                &format!("{fps} fps"),
                margin,
                upper + small * 1.8,
                small * 2.0,
                WHITE,
            )?;
            canvas.text(
                "Tanpa",
                margin,
                (upper + middle).max(upper + small * 3.5),
                small,
                DIM,
            )?;
            let with = format!("Respon layar {}", self.strength());
            canvas.text(&with, margin, lower + middle, small, DIM)?;
        }
        Ok(canvas)
    }

    /// What passes in every lane, and after how many pixels it repeats itself.
    fn strip(&self) -> Result<(Canvas, u32), MediaError> {
        let height = self.lanes[0].height;
        let text = "Ikuti tulisan ini";
        let (large, small) = (self.large, self.large * 0.55);
        let baseline = f64::from(height) * 0.46;
        let gap = large;
        let words = text_width(text, large)?.ceil();
        let lines = LINES.len() as f64 * large * 0.7;
        let ground = ((gap + words + gap + lines + gap) / 2.0).ceil() as u32 * 2;
        let period = 2 * ground;

        let mut one = Canvas::new((period, height), GREY)?;
        one.fill([ground, 0, ground, height], DARK);
        // Bright and dark letters on grey, bright and dim ones on dark: strong and weak contrasts, up and down.
        for (left, first, second) in [(0, WHITE, DARK), (ground, WHITE, 90)] {
            let left = f64::from(left) + gap;
            one.text(text, left, baseline, large, first)?;
            one.text(text, left, baseline + large * 0.95, small, second)?;
            let mut at = left + words + gap;
            for (i, width) in LINES.into_iter().enumerate() {
                let level = if i % 2 == 0 { first } else { second };
                let (top, high) = (height / 6, height * 2 / 3);
                one.fill([at as u32, top, width as u32, high], level);
                at += large * 0.7;
            }
        }
        // One picture and the largest step longer than a lane, at every place that it can start from.
        let step = self.lanes[0].hold * self.setup.speed.per_refresh(self.setup.hz) as u32;
        let width = (self.lanes[0].width + period + 2 * step + 1) & !1;
        Ok((one.repeated(width), period))
    }
}

/// A picture without colours, in levels of the screen.
pub(crate) struct Canvas {
    w: usize,
    h: usize,
    pub(crate) pixels: Vec<u8>,
}

impl Canvas {
    pub(crate) fn new((w, h): (u32, u32), level: u8) -> Result<Canvas, MediaError> {
        let (w, h) = (w as usize, h as usize);
        if w == 0 || h == 0 || w % 2 != 0 || h % 2 != 0 {
            return Err(MediaError::Size { w, h });
        }
        let pixels = vec![level; w * h];
        Ok(Canvas { w, h, pixels })
    }

    /// Fills the pixels of an area for which `is_lit` says so, by their place in it.
    #[cfg(feature = "measure")]
    pub(crate) fn lit(
        &mut self,
        [left, top, w, h]: [u32; 4],
        level: u8,
        is_lit: fn(u32, u32) -> bool,
    ) {
        for (x, y) in (0..h).flat_map(|y| (0..w).map(move |x| (x, y))) {
            if is_lit(x, y) {
                self.pixels[(top + y) as usize * self.w + (left + x) as usize] = level;
            }
        }
    }

    pub(crate) fn fill(&mut self, [left, top, w, h]: [u32; 4], level: u8) {
        let end = (left as usize + w as usize).min(self.w);
        let left = (left as usize).min(end);
        let rows = self.pixels.chunks_exact_mut(self.w);
        for row in rows.skip(top as usize).take(h as usize) {
            row[left..end].fill(level);
        }
    }

    /// Writes a line that begins at `left` and stands on `baseline`, from the top. What does not fit is cut off.
    pub(crate) fn text(
        &mut self,
        text: &str,
        left: f64,
        baseline: f64,
        size: f64,
        level: u8,
    ) -> Result<(), MediaError> {
        let line = Line::new(text, size)?;
        // SAFETY: the context draws into `pixels`, which has a byte for each pixel and outlives it, and is let go of below.
        // Everything passed is valid for the calls.
        unsafe {
            let grey = CGColorSpaceCreateDeviceGray();
            let data = self.pixels.as_mut_ptr().cast();
            let context = CGBitmapContextCreate(data, self.w, self.h, 8, self.w, grey, 0);
            CGColorSpaceRelease(grey);
            if context.is_null() {
                return Err(MediaError::Create("bitmap context"));
            }
            CGContextSetGrayFillColor(context, f64::from(level) / 255.0, 1.0);
            // It counts from the bottom.
            CGContextSetTextPosition(context, left.round(), self.h as f64 - baseline.round());
            CTLineDraw(line.as_ptr(), context);
            CGContextRelease(context);
        }
        Ok(())
    }

    /// The same picture side by side.
    fn repeated(&self, width: u32) -> Canvas {
        let width = width as usize;
        let rows = self.pixels.chunks_exact(self.w);
        Canvas {
            w: width,
            h: self.h,
            pixels: rows
                .flat_map(|row| row.iter().copied().cycle().take(width))
                .collect(),
        }
    }

    pub(crate) fn frame(&self) -> Result<Frame, MediaError> {
        let luma = |level: &u8| 16 + ((u32::from(*level) * 219 + 127) / 255) as u8;
        let mut bytes: Vec<u8> = self.pixels.iter().map(luma).collect();
        bytes.resize(self.w * self.h * 3 / 2, 128);
        Frame::from_nv12(self.w as u32, self.h as u32, &bytes, 0, 0)
    }
}

/// A line of text that is laid out.
struct Line(CFRetained<CFType>);

fn text_width(text: &str, size: f64) -> Result<f64, MediaError> {
    let line = Line::new(text, size)?;
    let none = std::ptr::null_mut();
    // SAFETY: the line is valid, and the other values are not asked for.
    Ok(unsafe { CTLineGetTypographicBounds(line.as_ptr(), none, none, none) })
}

impl Line {
    fn new(text: &str, size: f64) -> Result<Line, MediaError> {
        const FAILED: MediaError = MediaError::Create("line of text");
        let name = CFString::from_static_str("Helvetica-Bold");
        let text = CFString::from_str(text);
        // SAFETY: the functions return objects that belong to the caller, or null. The keys are constants of CoreText, the font
        // is what the first one wants, and a boolean is what the second one wants.
        unsafe {
            let font = owned(CTFontCreateWithName(&name, size, std::ptr::null())).ok_or(FAILED)?;
            let yes: &CFType = CFBoolean::new(true).as_ref();
            let keys: [&CFString; 2] = [
                kCTFontAttributeName,
                kCTForegroundColorFromContextAttributeName,
            ];
            let attributes = CFDictionary::from_slices(&keys, &[&*font, yes]);
            let attributes: *const CFDictionary<CFString, CFType> = &*attributes;
            let string = CFAttributedStringCreate(std::ptr::null(), &text, attributes.cast());
            let string = owned(string).ok_or(FAILED)?;
            let string: *const CFType = &*string;
            let line = owned(CTLineCreateWithAttributedString(string.cast()));
            line.map(Line).ok_or(FAILED)
        }
    }

    fn as_ptr(&self) -> *const c_void {
        let line: *const CFType = &*self.0;
        line.cast()
    }
}

/// Takes over an object that a function of CoreFoundation's kind has made.
///
/// # Safety
/// It must be null or such an object, and belong to the caller.
unsafe fn owned(object: *const c_void) -> Option<CFRetained<CFType>> {
    let object = std::ptr::NonNull::new(object.cast_mut().cast::<CFType>())?;
    // SAFETY: as promised.
    Some(unsafe { CFRetained::from_raw(object) })
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGColorSpaceCreateDeviceGray() -> *const c_void;
    fn CGColorSpaceRelease(space: *const c_void);
    fn CGBitmapContextCreate(
        data: *mut c_char,
        width: usize,
        height: usize,
        bits_per_component: usize,
        bytes_per_row: usize,
        space: *const c_void,
        info: u32,
    ) -> *mut c_void;
    fn CGContextRelease(context: *mut c_void);
    fn CGContextSetGrayFillColor(context: *mut c_void, grey: f64, alpha: f64);
    fn CGContextSetTextPosition(context: *mut c_void, x: f64, y: f64);
}

#[link(name = "CoreText", kind = "framework")]
unsafe extern "C" {
    static kCTFontAttributeName: &'static CFString;
    static kCTForegroundColorFromContextAttributeName: &'static CFString;
    fn CTFontCreateWithName(name: &CFString, size: f64, matrix: *const c_void) -> *const c_void;
    fn CTLineCreateWithAttributedString(string: *const c_void) -> *const c_void;
    fn CTLineGetTypographicBounds(
        line: *const c_void,
        ascent: *mut f64,
        descent: *mut f64,
        leading: *mut f64,
    ) -> f64;
    fn CTLineDraw(line: *const c_void, context: *mut c_void);
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFAttributedStringCreate(
        allocator: *const c_void,
        string: &CFString,
        attributes: *const c_void,
    ) -> *const c_void;
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn setup(size: (u32, u32), hz: u32, speed: MotionSpeed) -> Setup {
        Setup {
            size,
            hz,
            speed,
            strength: Strength::RINGAN,
        }
    }

    #[test]
    fn a_display_has_the_lanes_that_it_can_show() {
        assert_eq!(holds(120), [4, 2, 1]);
        assert_eq!(holds(60), [2, 1]);
        assert_eq!(holds(59), [2, 1]);
        assert_eq!(holds(119), [4, 2, 1]);
        assert_eq!(holds(144), [5, 2, 1]);
        assert_eq!(holds(240), [8, 4, 2]);
        // Nearer to 60 than to 30 or 120.
        assert_eq!(holds(48), [2, 1]);
        assert_eq!(holds(30), [1]);
    }

    #[test]
    fn a_rate_that_wavers_stays_the_same() {
        for (hz, most, usual) in [
            (119, 120, 120),
            (122, 120, 120),
            (61, 120, 60),
            (59, 60, 60),
        ] {
            assert_eq!(usual_rate(hz, most), usual);
        }
        assert_eq!((usual_rate(165, 165), usual_rate(90, 165)), (165, 90));
    }

    #[test]
    fn all_lanes_move_equally_fast_and_by_whole_pixels() {
        for hz in [60, 100, 120, 144] {
            for speed in MotionSpeed::ALL {
                let by = speed.per_refresh(hz);
                let holds = holds(hz);
                for refresh in 0..1_000 {
                    for &hold in &holds {
                        let now = position(refresh, hold, speed, hz);
                        // Never further off than its own step.
                        assert!((refresh * by - now.at) < now.step);
                        if refresh > 0 {
                            let before = position(refresh - 1, hold, speed, hz);
                            let changed = refresh.is_multiple_of(hold.into());
                            assert_eq!(now.at - before.at, if changed { now.step } else { 0 });
                        }
                    }
                }
                let real = by * u64::from(hz);
                let off = real.abs_diff(speed.pixels_per_second().into());
                assert!(off * 10 <= u64::from(speed.pixels_per_second()), "{real}");
            }
        }
    }

    #[test]
    fn a_picture_is_pushed_as_long_as_one_of_a_game() {
        let pushed = |hold, hz| -> Vec<bool> {
            let at = |refresh| position(refresh, hold, MotionSpeed::Sedang, hz).pushed;
            (0..4).map(at).collect()
        };
        assert_eq!(pushed(4, 120), [true, true, false, false]);
        assert_eq!(pushed(2, 120), [true; 4]);
        assert_eq!(pushed(1, 120), [true; 4]);
        assert_eq!(pushed(2, 60), [true, false, true, false]);
        assert_eq!(pushed(1, 60), [true; 4]);
    }

    /// What the tiles without a push show, put together on the CPU.
    pub(super) fn compose(picture: &TestPicture, refresh: u64) -> (usize, Vec<u8>) {
        let (w, h) = picture.still.size();
        let mut screen = vec![0; w as usize * h as usize];
        for tile in picture.tiles(refresh) {
            let (from, (fw, fh)) = (tile.frame.read_nv12().unwrap(), tile.frame.size());
            let [left, top, cw, ch] = tile.clip;
            assert!(left + cw <= w && top + ch <= h, "{:?}", tile.clip);
            for y in top..top + ch {
                for x in left..left + cw {
                    let (fx, fy) = (x as i32 - tile.at.0, y as i32 - tile.at.1);
                    // Nor is the picture before this one beyond the frame.
                    let back = tile.push.map_or(0, |push| push.back as i32);
                    assert!(fx - back >= 0 && fx < fw as i32 && fy >= 0 && fy < fh as i32);
                    let at = fy as usize * fw as usize + fx as usize;
                    screen[(y * w + x) as usize] = from[at];
                }
            }
        }
        (w as usize, screen)
    }

    #[test]
    fn it_fits_every_window() {
        for size in [
            (3600, 2338),
            (3456, 2160),
            (1920, 1080),
            (1301, 701),
            (640, 360),
        ] {
            for hz in [60, 120] {
                let picture = TestPicture::new(setup(size, hz, MotionSpeed::Cepat)).unwrap();
                assert_eq!(picture.lanes.len(), if hz == 60 { 2 } else { 3 });
                for lane in &picture.lanes {
                    let bottom = lane.tops[1] + lane.height;
                    assert!(
                        bottom <= size.1 && lane.left + lane.width <= size.0,
                        "{lane:?}"
                    );
                    assert!(lane.height >= 40, "{size:?}: {lane:?}");
                }
                let (w, h) = picture.strip.size();
                println!(
                    "{size:?} at {hz} Hz: strip {w}x{h}, repeats after {}",
                    picture.period
                );
                compose(&picture, 12_345);
            }
        }
    }

    #[test]
    fn the_strip_repeats_itself_without_a_seam() {
        let picture = TestPicture::new(setup((1920, 1080), 120, MotionSpeed::Sedang)).unwrap();
        let (pixels, (w, h)) = (picture.strip.read_nv12().unwrap(), picture.strip.size());
        let (w, period) = (w as usize, picture.period as usize);
        for row in pixels.chunks_exact(w).take(h as usize) {
            assert_eq!(row[..w - period], row[period..]);
        }
        // Both grounds, and letters on them.
        let grounds = |level: u8| {
            pixels[..w * h as usize]
                .iter()
                .filter(|p| **p == level)
                .count()
        };
        let luma = |level: u8| 16 + ((u32::from(level) * 219 + 127) / 255) as u8;
        for level in [GREY, DARK] {
            assert!(grounds(luma(level)) > w * h as usize / 4);
        }
        assert!(grounds(luma(WHITE)) > w * h as usize / 200, "no letters");
    }

    #[test]
    fn a_step_later_everything_is_a_step_further() {
        let picture = TestPicture::new(setup((1280, 720), 120, MotionSpeed::Sedang)).unwrap();
        // Also where it starts again.
        for refresh in [0, 100, u64::from(picture.period) / 12 - 2] {
            let refresh = refresh / 4 * 4;
            let ((w, before), (_, after)) =
                (compose(&picture, refresh), compose(&picture, refresh + 4));
            let step = 4 * MotionSpeed::Sedang.per_refresh(120) as usize;
            for lane in &picture.lanes {
                let y = lane.tops[1] as usize + lane.height as usize / 3;
                let row = |screen: &[u8]| screen[y * w + lane.left as usize..(y + 1) * w].to_vec();
                let (before, after) = (row(&before), row(&after));
                assert_eq!(before[step..], after[..after.len() - step], "{lane:?}");
            }
        }
    }

    /// With the path of a folder in `B30_TEST_PICTURE` it leaves the picture there, to look at.
    #[test]
    fn it_can_be_looked_at() {
        let Ok(folder) = std::env::var("B30_TEST_PICTURE") else {
            return;
        };
        for (hz, size) in [(120, (3600, 2338)), (60, (1920, 1080))] {
            let picture = TestPicture::new(setup(size, hz, MotionSpeed::Sedang)).unwrap();
            let (w, screen) = compose(&picture, 1_000);
            let mut file = format!("P5 {w} {} 255\n", screen.len() / w).into_bytes();
            file.extend(screen);
            std::fs::write(format!("{folder}/tes-gerak-{hz}.pgm"), file).unwrap();
        }
    }
}

/// These draw with the GPU.
#[cfg(test)]
mod gpu_tests {
    use std::ptr::NonNull;

    use objc2_metal::*;

    use super::tests::{compose, setup};
    use super::*;
    use crate::response::pushed;
    use crate::{Gpu, Renderer};

    #[test]
    fn only_the_lower_half_of_a_lane_is_pushed() {
        let gpu = Gpu::new().unwrap();
        let (w, h) = (1280, 720);
        // SAFETY: a valid size.
        let descriptor = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                Renderer::TARGET,
                w,
                h,
                false,
            )
        };
        descriptor.setStorageMode(MTLStorageMode::Shared);
        descriptor.setUsage(MTLTextureUsage::RenderTarget);
        let target = gpu.device().newTextureWithDescriptor(&descriptor).unwrap();
        let renderer = Renderer::new(&gpu).unwrap();
        for hz in [60, 120] {
            let setup = setup((w as u32, h as u32), hz, MotionSpeed::Sedang);
            let picture = TestPicture::new(setup).unwrap();
            let (strip, across) = (picture.strip.read_nv12().unwrap(), picture.strip.size().0);
            // A step of all lanes at once, the refresh after it, and one at which the slowest is not pushed any more.
            for refresh in [1_000, 1_001, 1_002] {
                let commands = gpu.command_buffer().unwrap();
                let tiles = picture.tiles(refresh);
                renderer.draw_tiles(&commands, &target, &tiles).unwrap();
                gpu.commit(&commands, picture.frames());
                commands.waitUntilCompleted();
                assert_eq!(gpu.failure_count(), 0, "{:?}", gpu.last_failure());
                let mut got = vec![0_u8; w * h * 4];
                let region = MTLRegion {
                    origin: MTLOrigin { x: 0, y: 0, z: 0 },
                    size: MTLSize {
                        width: w,
                        height: h,
                        depth: 1,
                    },
                };
                // SAFETY: there is room for the whole texture.
                unsafe {
                    target.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                        NonNull::new(got.as_mut_ptr().cast()).unwrap(),
                        w * 4,
                        region,
                        0,
                    );
                }
                let level = |luma: u8| (f32::from(luma) - 16.0) / 219.0;
                let (_, plain) = compose(&picture, refresh);
                let mut want: Vec<f32> = plain.iter().map(|luma| level(*luma)).collect();
                let mut changed = 0;
                for tile in &tiles {
                    let Some(push) = tile.push else { continue };
                    let [left, top, cw, ch] = tile.clip.map(|v| v as usize);
                    let (gain, cap) = (push.strength.gain(push.held_ns), push.strength.cap);
                    for y in top..top + ch {
                        for x in left..left + cw {
                            // It was further to the right.
                            let before = x as i32 - tile.at.0 - push.back as i32;
                            let row = (y as i32 - tile.at.1) as usize * across as usize;
                            let old = level(strip[row + before as usize]);
                            let at = y * w + x;
                            let to = pushed(old, want[at], gain, cap);
                            changed += usize::from((to - want[at]).abs() > 0.02);
                            want[at] = to;
                        }
                    }
                }
                assert!(changed > w * h / 100, "{changed}");
                for (at, (got, want)) in got.as_chunks::<4>().0.iter().zip(&want).enumerate() {
                    let green = (u32::from_le_bytes(*got) >> 10 & 1023) as f32 / 1023.0;
                    let off = (green - want).abs() * 255.0;
                    let place = (at % w, at / w);
                    assert!(off < 2.1, "{place:?}: {green} for {want}");
                }
            }
        }
    }
}
