//! The statistics in the top left corner: one line with what goes on now, counted anew every second, and a fainter one
//! below it only while there is something that the user can do or has to know. Nothing lies behind the text, and the
//! mouse goes through it.

use std::cell::RefCell;
use std::time::{Duration, Instant};

use b30_core::cadence::ContentRate;
use b30_core::settings::Settings;
use b30_media::{Totals, Trouble, guard};
use objc2::rc::{Allocated, Retained};
use objc2::runtime::AnyObject;
use objc2::{AnyThread, DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send};
use objc2_app_kit::*;
use objc2_foundation::{NSAttributedString, NSDictionary, NSPoint, NSRect, NSSize, NSString};

use crate::controls::activate;
use crate::load::{Mac, MacLoad};
use crate::text::{Facts, delay_ms, display_limit, smooth_idle, upscale_note};

/// How often the numbers are new. The timer that asks for them comes twice in that time, and a little early or late.
const EVERY: Duration = Duration::from_millis(900);
/// Longer than that between two looks nobody looked.
const PAUSE: Duration = Duration::from_secs(3);
/// The card stalls while it sends less than this part of what its mode promises, for so many looks in a row, and until
/// it sends more than the second one.
const STALLS: (f32, f32) = (0.95, 0.98);
const LOOKS: u32 = 2;
/// Percent of the images that never came to the screen, from which on that is told, and until when.
const LOST: (f32, f32) = (2.0, 1.0);

/// From the corner to the text, across and down.
const EDGE: (f64, f64) = (16.0, 12.0);
/// Between the lines.
const GAP: f64 = 1.0;
/// Around the text, for its shadow.
const BLEED: f64 = 8.0;

/// Empty where there is nothing to say.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Lines {
    line: String,
    note: String,
}

/// Makes the lines.
#[derive(Debug, Default)]
struct Reader {
    /// What was shown until the last look, and when that was.
    before: Option<(Totals, Instant)>,
    /// Looks in a row at which the card sent too little.
    stalls: u32,
    /// Whether it was told at the last look that images are lost.
    losing: bool,
    /// Why nothing is generated, as far as that was known at the last look, and with which settings.
    idle: Option<(Settings, String)>,
}

impl Reader {
    /// `totals` counts all images on the screen so far.
    fn read(
        &mut self,
        facts: &Facts,
        settings: &Settings,
        load: MacLoad,
        totals: Totals,
        now: Instant,
    ) -> Lines {
        // After a pause, as when the window was covered, there is nothing to compare with.
        let before = self
            .before
            .replace((totals, now))
            .filter(|(_, then)| now.saturating_duration_since(*then) < PAUSE);
        // Counted from one look to the next, so that no moment is left out.
        let (out, made) = before.map_or(
            (facts.stats.out_fps, facts.stats.made_fps),
            |(before, then)| {
                let time = now.saturating_duration_since(then).as_secs_f32();
                let rate = |now: u64, before| now.saturating_sub(before) as f32 / time.max(0.001);
                (
                    rate(totals.shown, before.shown),
                    rate(totals.generated, before.generated),
                )
            },
        );
        Lines {
            line: line(facts, out, made, load),
            note: self.note(facts, settings).unwrap_or_default(),
        }
    }

    /// Why what was chosen does nothing. In a still picture nobody knows how fast the game runs, so what was so before still
    /// is, or the line would come and go.
    fn idle(&mut self, facts: &Facts, settings: &Settings) -> Option<String> {
        let before = self.idle.take().filter(|(with, _)| with == settings);
        let unknown = facts.stats.content == ContentRate::Unknown;
        // As long as images are planned they are still to be seen.
        let now = smooth_idle(settings, facts).filter(|_| facts.stats.factor <= 1);
        let now = now.map(|why| (settings.clone(), why));
        self.idle = now.or(before.filter(|_| unknown));
        let smooth = self.idle.as_ref().map(|(_, why)| why.clone());
        smooth.or_else(|| upscale_note(settings, facts))
    }

    fn note(&mut self, facts: &Facts, settings: &Settings) -> Option<String> {
        if let Some(mode) = facts.status.mode {
            let part = facts.stats.in_fps / mode.fps as f32;
            let still = self.stalls >= LOOKS && part < STALLS.1;
            self.stalls = if still || part < STALLS.0 {
                self.stalls + 1
            } else {
                0
            };
        } else {
            self.stalls = 0;
        }
        let idle = self.idle(facts, settings);
        let lost = facts.stats.lost_pct;
        self.losing = lost > if self.losing { LOST.1 } else { LOST.0 };
        if facts.stats.trouble == Some(Trouble::Drawing) {
            Some("Gambar macet".to_owned())
        } else if self.stalls >= LOOKS {
            Some("Sinyal dari card tersendat".to_owned())
        } else if let Some(why) = display_limit(settings, facts).map(str::to_owned).or(idle) {
            Some(why)
        } else {
            // Rounded up, as what is more than 1 % is not 1 %.
            self.losing
                .then(|| format!("{}% gambar hilang", lost.ceil()))
        }
    }
}

/// What the game makes and, while images are generated, what the screen shows of it, both in the last second, the delay from
/// the card to the screen, and how busy the Mac is. What is not known is left out. `made` of the `out` images were generated.
fn line(facts: &Facts, out: f32, made: f32, load: MacLoad) -> String {
    let stats = &facts.stats;
    let delay = delay_ms(facts).unwrap_or(0.0).round() as u32;
    // The time between two looks is not exact, and a display shows no more than it can.
    let out = out.min(facts.display_hz as f32).round() as u32;
    if out == 0 && delay == 0 {
        return String::new();
    }
    let digits = facts.display_hz.to_string().len();
    let mut line = match stats.game_fps {
        // A card sends 60 frames per second of a game with 30, each twice. Without generated ones that is still 30.
        // Of some pictures nothing is made, as when they move too fast, however much is planned.
        Some(game) if made < 1.0 => {
            format!("{} fps", padded((game.round() as u32).min(out), 2))
        }
        Some(game) => format!(
            "{} \u{2192} {} fps",
            padded(game.round() as u32, 2),
            padded(out, digits)
        ),
        None => format!("{out} fps"),
    };
    if delay > 0 && stats.unsynced {
        let about = format!("~{delay}");
        line += &format!("   {about:\u{2007}>3} ms");
    } else if delay > 0 {
        line += &format!("   {} ms", padded(delay, 2));
    }
    for (name, share) in [("CPU", load.cpu), ("GPU", load.gpu)] {
        if let Some(share) = share {
            line += &format!("   {name} {}%", padded(share, 2));
        }
    }
    line
}

/// At least as wide as so many digits, with blanks of their width.
fn padded(number: u32, digits: usize) -> String {
    format!("{number:\u{2007}>digits$}")
}

/// With a tight shadow that keeps the edges readable on white, and a soft one under it. A shadow is as faint as its
/// text, so a fainter text is grey and not transparent.
fn shaded(text: &str, font: &NSFont, white: f64) -> [Retained<NSAttributedString>; 2] {
    let color = NSColor::colorWithWhite_alpha(white, 1.0);
    [(4.0, 1.0), (2.0, 1.0)].map(|(blur, dark)| {
        let shadow = NSShadow::new();
        shadow.setShadowColor(Some(&NSColor::colorWithWhite_alpha(0.0, dark)));
        shadow.setShadowBlurRadius(blur);
        // SAFETY: constants that AppKit defines.
        let keys = unsafe {
            [
                NSFontAttributeName,
                NSForegroundColorAttributeName,
                NSShadowAttributeName,
            ]
        };
        let values: [&AnyObject; 3] = [font, &color, &shadow];
        let look = NSDictionary::from_slices::<NSString>(&keys, &values);
        // SAFETY: each key has a value of its type.
        unsafe {
            NSAttributedString::initWithString_attributes(
                NSAttributedString::alloc(),
                &NSString::from_str(text),
                Some(&look),
            )
        }
    })
}

/// The lines, ready to be drawn.
struct Drawing(Vec<([Retained<NSAttributedString>; 2], NSSize)>);

impl Drawing {
    fn new(lines: &Lines) -> Drawing {
        // SAFETY: a constant that AppKit defines.
        let medium = unsafe { NSFontWeightMedium };
        let font = |size| NSFont::monospacedDigitSystemFontOfSize_weight(size, medium);
        let texts = [
            (&lines.line, font(13.0), 1.0),
            (&lines.note, font(11.0), 0.88),
        ];
        let texts = texts.into_iter().filter(|(text, ..)| !text.is_empty());
        let drawings = texts.map(|(text, font, brightness)| {
            let text = shaded(text, &font, brightness);
            let NSSize { width, height } = text[0].size();
            (text, NSSize::new(width.ceil(), height.ceil()))
        });
        Drawing(drawings.collect())
    }

    /// With room for the shadow.
    fn size(&self) -> NSSize {
        let width = self
            .0
            .iter()
            .map(|(_, size)| size.width)
            .fold(0.0, f64::max);
        let height: f64 = self.0.iter().map(|(_, size)| size.height + GAP).sum();
        NSSize::new(width + 2.0 * BLEED, height - GAP + 2.0 * BLEED)
    }

    /// Into the current context, downwards from the top of `size`.
    fn draw(&self, size: NSSize) {
        let mut y = size.height - BLEED;
        for (text, size) in &self.0 {
            y -= size.height;
            for layer in text {
                layer.drawAtPoint(NSPoint::new(BLEED, y));
            }
            y -= GAP;
        }
    }
}

define_class!(
    // SAFETY: NSView may be subclassed, and this class has no Drop.
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
    #[name = "Bye30FPSStatistics"]
    #[ivars = RefCell<Drawing>]
    struct Corner;

    impl Corner {
        #[unsafe(method(drawRect:))]
        fn draw(&self, _: NSRect) {
            guard(|| self.ivars().borrow().draw(self.bounds().size));
        }

        #[unsafe(method(intrinsicContentSize))]
        fn size(&self) -> NSSize {
            self.ivars().borrow().size()
        }

        /// The mouse goes through.
        #[unsafe(method_id(hitTest:))]
        fn hit(&self, _: NSPoint) -> Option<Retained<NSView>> {
            None
        }
    }
);

impl Corner {
    fn new(mtm: MainThreadMarker, drawing: Drawing) -> Retained<Corner> {
        let this: Allocated<Self> = Self::alloc(mtm);
        let this = this.set_ivars(RefCell::new(drawing));
        // SAFETY: NSView's init has this signature.
        let this: Retained<Self> = unsafe { msg_send![super(this), init] };
        this.setTranslatesAutoresizingMaskIntoConstraints(false);
        this.setAccessibilityElement(true);
        // SAFETY: a constant that AppKit defines.
        this.setAccessibilityRole(Some(unsafe { NSAccessibilityStaticTextRole }));
        this.setAccessibilityLabel(Some(&NSString::from_str("Statistik")));
        this
    }

    fn show(&self, drawing: Drawing) {
        let before = self.ivars().replace(drawing);
        if before.size() != self.ivars().borrow().size() {
            self.invalidateIntrinsicContentSize();
        }
        self.setNeedsDisplay(true);
    }
}

/// The text in the corner of a view. It is there only while it is shown, and only then anything is measured for it.
#[derive(Default)]
pub struct Statistics {
    reader: RefCell<Reader>,
    mac: RefCell<Option<Mac>>,
    shown: RefCell<Option<(Retained<Corner>, Lines)>>,
}

impl Statistics {
    pub fn is_shown(&self) -> bool {
        self.shown.borrow().is_some()
    }

    /// Shows the numbers of this moment in the corner of `view`, for which it may be called more often than they
    /// change. `totals` counts all images on the screen so far.
    pub fn show(&self, facts: &Facts, settings: &Settings, totals: Totals, view: &NSView) {
        let now = Instant::now();
        let mut reader = self.reader.borrow_mut();
        if let Some((_, then)) = reader.before
            && now.saturating_duration_since(then) < EVERY
        {
            return;
        }
        let load = self.mac.borrow_mut().get_or_insert_with(Mac::new).load();
        let lines = reader.read(facts, settings, load, totals, now);
        drop(reader);
        if lines.line.is_empty() {
            return self.hide();
        }
        let mut shown = self.shown.borrow_mut();
        if shown.as_ref().is_some_and(|(_, before)| *before == lines) {
            return;
        }
        let drawing = Drawing::new(&lines);
        let corner = match shown.take() {
            Some((corner, _)) => {
                corner.show(drawing);
                corner
            }
            None => {
                let corner = Corner::new(view.mtm(), drawing);
                view.addSubview(&corner);
                // Clear of the camera in fullscreen. The title bar is not a part of the view.
                let safe = view.safeAreaLayoutGuide();
                activate(&[
                    corner
                        .leadingAnchor()
                        .constraintEqualToAnchor_constant(&safe.leadingAnchor(), EDGE.0 - BLEED),
                    corner
                        .topAnchor()
                        .constraintEqualToAnchor_constant(&safe.topAnchor(), EDGE.1 - BLEED),
                ]);
                corner
            }
        };
        let Lines { line, note } = &lines;
        let said = NSString::from_str(format!("{line}\n{note}").trim_end());
        // SAFETY: the value of a static text is a string.
        unsafe { corner.setAccessibilityValue(Some(&said)) };
        *shown = Some((corner, lines));
    }

    pub fn hide(&self) {
        if let Some((corner, _)) = self.shown.take() {
            corner.removeFromSuperview();
        }
        self.mac.take();
        self.reader.take();
    }
}

/// Names the two halves of the window while they are compared.
#[derive(Default)]
pub struct Halves(RefCell<Option<[(Retained<Corner>, String); 2]>>);

impl Halves {
    /// What the left half is and what the right one, for which it may be called more often than they change.
    pub fn show(&self, texts: [String; 2], view: &NSView) {
        let drawing = |text: &str| {
            Drawing::new(&Lines {
                line: text.to_owned(),
                note: String::new(),
            })
        };
        let mut shown = self.0.borrow_mut();
        if let Some(shown) = &mut *shown {
            for ((corner, before), text) in shown.iter_mut().zip(texts) {
                if *before != text {
                    corner.show(drawing(&text));
                    *before = text;
                }
            }
            return;
        }
        let mut quarter = 0.5;
        *shown = Some(texts.map(|text| {
            let corner = Corner::new(view.mtm(), drawing(&text));
            view.addSubview(&corner);
            let safe = view.safeAreaLayoutGuide();
            // SAFETY: both have a middle.
            let middle = unsafe {
                NSLayoutConstraint::constraintWithItem_attribute_relatedBy_toItem_attribute_multiplier_constant(
                    &corner,
                    NSLayoutAttribute::CenterX,
                    NSLayoutRelation::Equal,
                    Some(view),
                    NSLayoutAttribute::CenterX,
                    quarter,
                    0.0,
                )
            };
            quarter += 1.0;
            activate(&[
                middle,
                corner
                    .topAnchor()
                    .constraintEqualToAnchor_constant(&safe.topAnchor(), EDGE.1 - BLEED),
            ]);
            (corner, text)
        }));
    }

    pub fn hide(&self) {
        for (corner, _) in self.0.take().into_iter().flatten() {
            corner.removeFromSuperview();
        }
    }
}

#[cfg(test)]
mod tests {
    use b30_core::settings::OutputFps;
    use b30_media::{CaptureMode, Slow, SourceStatus, Stats};

    use super::*;

    /// As wide as a digit.
    const BLANK: char = '\u{2007}';

    fn stats(game_fps: Option<f32>, out_fps: f32, delay_ms_p50: f32) -> Stats {
        Stats {
            game_fps,
            out_fps,
            made_fps: out_fps / 2.0,
            delay_ms_p50,
            factor: 2,
            ..Default::default()
        }
    }

    fn facts(stats: Stats) -> Facts {
        Facts {
            stats,
            display_hz: 120,
            ..Default::default()
        }
    }

    const LOAD: MacLoad = MacLoad {
        cpu: Some(14),
        gpu: Some(41),
    };

    /// Draws the lines at two pixels per point, as on this Mac's display, without a window. Returns the brightness
    /// of every pixel, 0 to 255, and how many are in a row.
    fn picture(lines: &Lines, ground: f64) -> (Vec<u8>, usize) {
        let drawing = Drawing::new(lines);
        let size = drawing.size();
        let (w, h) = (2 * size.width as usize, 2 * size.height as usize);
        // SAFETY: without planes it makes room for itself, and the numbers fit each other.
        let picture = unsafe {
            NSBitmapImageRep::initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel(
                NSBitmapImageRep::alloc(),
                std::ptr::null_mut(),
                w as isize,
                h as isize,
                8,
                4,
                true,
                false,
                NSDeviceRGBColorSpace,
                4 * w as isize,
                32,
            )
        }
        .unwrap();
        picture.setSize(size);
        let context = NSGraphicsContext::graphicsContextWithBitmapImageRep(&picture).unwrap();
        NSGraphicsContext::saveGraphicsState_class();
        NSGraphicsContext::setCurrentContext(Some(&context));
        NSColor::colorWithDeviceWhite_alpha(ground, 1.0).setFill();
        NSRectFill(NSRect::new(NSPoint::ZERO, size));
        drawing.draw(size);
        NSGraphicsContext::restoreGraphicsState_class();
        // SAFETY: the picture has this many bytes and is not changed any more.
        let bytes = unsafe { std::slice::from_raw_parts(picture.bitmapData(), 4 * w * h) };
        (bytes.as_chunks::<4>().0.iter().map(|p| p[1]).collect(), w)
    }

    fn lines(line: &str, note: &str) -> Lines {
        Lines {
            line: line.to_owned(),
            note: note.to_owned(),
        }
    }

    #[test]
    fn readable_on_light_and_dark() {
        let text = lines("27 \u{2192} 118 fps   18 ms   CPU 14%   GPU 41%", "");
        // On black there is nothing to see but the text.
        let (black, w) = picture(&text, 0.0);
        let strokes: Vec<_> = (0..black.len()).filter(|i| black[*i] > 240).collect();
        assert!(strokes.len() > 200, "{}", strokes.len());
        // As WCAG has it.
        let linear = |p: u8| (f64::from(p) / 255.0).powf(2.2);
        for ground in [0.0, 0.5, 0.8, 1.0] {
            let (picture, _) = picture(&text, ground);
            // Up to a point away from the strokes.
            let near = strokes
                .iter()
                .flat_map(|i| [i - 2, i + 2, i - 2 * w, i + 2 * w]);
            let mut near: Vec<u8> = near.filter(|i| black[*i] < 8).map(|i| picture[i]).collect();
            near.sort_unstable();
            let contrast = 1.05 / (linear(near[near.len() / 2]) + 0.05);
            assert!(contrast > 4.0, "{contrast:.1} on {ground}");
        }
    }

    #[test]
    fn nothing_jumps_when_digits_change() {
        let width = |text: &str| Drawing::new(&lines(text, "")).size().width;
        let blank = |text: &str| text.replace('_', "\u{2007}");
        assert_eq!(
            width("30 \u{2192} 120 fps   18 ms   CPU 14%"),
            width("27 \u{2192} 111 fps   47 ms   CPU 71%")
        );
        assert_eq!(
            width("30 \u{2192} 120 fps   18 ms   CPU 14%"),
            width(&blank("_9 \u{2192} _98 fps   _9 ms   CPU _7%"))
        );
    }

    /// With a blank in the place of every digit that is missing, as a normal character.
    fn line(facts: &Facts, load: MacLoad) -> String {
        let Stats {
            out_fps, made_fps, ..
        } = facts.stats;
        super::line(facts, out_fps, made_fps, load).replace(BLANK, "_")
    }

    #[test]
    fn one_line_says_what_goes_on() {
        for (stats, want) in [
            (
                stats(Some(27.0), 118.4, 18.3),
                "27 \u{2192} 118 fps   18 ms",
            ),
            // Nothing is rounded to a usual rate.
            (stats(Some(29.0), 59.4, 12.0), "29 \u{2192} _59 fps   12 ms"),
            (stats(Some(60.0), 60.0, 9.4), "60 \u{2192} _60 fps   _9 ms"),
            (
                stats(Some(9.0), 48.8, 104.0),
                "_9 \u{2192} _49 fps   104 ms",
            ),
            // Not more than the display can, however it was measured.
            (
                stats(Some(119.0), 121.3, 11.0),
                "119 \u{2192} 120 fps   11 ms",
            ),
            // What the game does is not known, as in a still picture.
            (stats(None, 118.0, 17.0), "118 fps   17 ms"),
            // The first image has no delay yet.
            (stats(None, 60.0, 0.0), "60 fps"),
        ] {
            let facts = facts(stats);
            assert_eq!(line(&facts, MacLoad::default()), want, "{stats:?}");
            assert_eq!(line(&facts, LOAD), format!("{want}   CPU 14%   GPU 41%"));
        }
        // Only what macOS says.
        let unsynced = |delay| Stats {
            unsynced: true,
            ..stats(None, 60.0, delay)
        };
        let told = |delay| line(&facts(unsynced(delay)), MacLoad::default());
        assert_eq!(told(5.1), "60 fps   _~5 ms");
        assert_eq!(told(11.0), "60 fps   ~11 ms");
        // Nothing was measured yet.
        assert_eq!(line(&facts(stats(Some(30.0), 0.0, 0.0)), LOAD), "");
        let busy = |cpu, gpu| {
            let load = MacLoad { cpu, gpu };
            line(&facts(stats(None, 60.0, 0.0)), load)
        };
        assert_eq!(busy(Some(5), None), "60 fps   CPU _5%");
        assert_eq!(busy(None, Some(100)), "60 fps   GPU 100%");
    }

    #[test]
    fn repeated_frames_are_not_told_as_more_images() {
        // Also when more were planned and nothing came of it.
        let real = |game, out| {
            let lines = [1, 2].map(|factor| {
                let stats = Stats {
                    factor,
                    made_fps: 0.0,
                    ..stats(Some(game), out, 24.0)
                };
                line(&facts(stats), MacLoad::default())
            });
            assert_eq!(lines[0], lines[1]);
            lines[0].clone()
        };
        assert_eq!(real(30.0, 60.0), "30 fps   24 ms");
        assert_eq!(real(60.0, 60.0), "60 fps   24 ms");
        // The screen gets fewer than the game makes.
        assert_eq!(real(60.0, 41.0), "41 fps   24 ms");
        assert_eq!(real(9.0, 60.0), "_9 fps   24 ms");
        // A few are more than the game makes, and that is what the screen shows.
        let some = Stats {
            made_fps: 4.0,
            ..stats(Some(30.0), 34.0, 24.0)
        };
        let told = line(&facts(some), MacLoad::default());
        assert_eq!(told, "30 \u{2192} _34 fps   24 ms");
    }

    #[test]
    fn smooth_tells_when_the_picture_is_too_large_to_generate() {
        let note = |mode, (width, height), factor, wanted| {
            let settings = Settings {
                mode,
                ..Settings::default()
            };
            let stats = Stats {
                factor,
                in_fps: 60.0,
                ..stats(Some(30.0), 60.0, 24.0)
            };
            let mut facts = facts(stats);
            facts.status.wanted = wanted;
            facts.status.mode = Some(CaptureMode {
                width,
                height,
                fps: 60.0,
                fourcc: u32::from_be_bytes(*b"420v"),
                compressed: true,
            });
            let now = Instant::now();
            let mut reader = Reader::default();
            let lines = reader.read(&facts, &settings, LOAD, Totals::default(), now);
            lines.note.contains("baru bisa sampai 1080p")
        };
        use b30_core::settings::FrameGenMode::{Direct, Smooth};
        let (asked, before) = (Some((1920, 1080, 60)), Some((3840, 2160, 60)));
        assert!(note(Smooth, (3840, 2160), 1, asked) && note(Smooth, (2560, 1440), 1, asked));
        assert!(!note(Smooth, (1920, 1080), 1, asked) && !note(Smooth, (3840, 2160), 2, asked));
        assert!(!note(Direct, (3840, 2160), 1, asked));
        // The card is still on its way from the one that Direct had.
        assert!(!note(Smooth, (3840, 2160), 1, before));
    }

    #[test]
    fn what_does_nothing_is_told_and_stays_in_a_still_picture() {
        let mut settings = Settings::default();
        let mut reader = Reader::default();
        let mut note = |settings: &Settings, content| {
            let mut facts = facts(Stats {
                content,
                factor: 1,
                ..stats(Some(60.0), 60.0, 24.0)
            });
            facts.smooth.engine = b30_media::FrameGenEngine::Apple;
            reader.note(&facts, settings).unwrap_or_default()
        };
        assert_eq!(note(&settings, ContentRate::F30), "");
        assert_eq!(note(&settings, ContentRate::Unknown), "");
        let plain = "Game sudah 60 fps, jadi tampil apa adanya tanpa tambahan delay.";
        for content in [ContentRate::F60, ContentRate::Unknown, ContentRate::Unknown] {
            assert_eq!(note(&settings, content), plain);
        }
        assert_eq!(note(&settings, ContentRate::F30), "");
        // Nothing of that is left after a change.
        assert_eq!(note(&settings, ContentRate::F60), plain);
        settings.mode = b30_core::settings::FrameGenMode::Direct;
        assert_eq!(note(&settings, ContentRate::Unknown), "");
        // The first reason is enough.
        settings = Settings {
            upscale: b30_core::settings::Upscale::Neural,
            ..Settings::default()
        };
        assert_eq!(note(&settings, ContentRate::F60), plain);
        let upscale = "Upscale belum jalan di Smooth, hanya di Direct.";
        assert_eq!(note(&settings, ContentRate::F30), upscale);
    }

    #[test]
    fn images_are_counted_from_one_look_to_the_next() {
        let start = Instant::now();
        let mut reader = Reader::default();
        let mut line = |shown, ms| {
            let now = start + Duration::from_millis(ms);
            let facts = facts(stats(None, 77.0, 0.0));
            let settings = Settings::default();
            let totals = Totals {
                shown,
                ..Totals::default()
            };
            let lines = reader.read(&facts, &settings, MacLoad::default(), totals, now);
            lines.line
        };
        // There is nothing to compare with yet.
        assert_eq!(line(5_000, 0), "77 fps");
        assert_eq!(line(5_118, 1_000), "118 fps");
        assert_eq!(line(5_190, 2_200), "60 fps");
        assert_eq!(line(5_190, 3_200), "");
        // Covered by another window for a minute.
        assert_eq!(line(5_200, 63_200), "77 fps");
        assert_eq!(line(5_320, 64_200), "120 fps");

        // As are those that were generated, whatever was planned or counted before.
        let mut reader = Reader::default();
        let mut line = |shown, generated, s| {
            let stats = Stats {
                made_fps: 60.0,
                ..stats(Some(30.0), 77.0, 0.0)
            };
            let totals = Totals {
                shown,
                generated,
                ..Totals::default()
            };
            let now = start + Duration::from_secs(s);
            let settings = Settings::default();
            let lines = reader.read(&facts(stats), &settings, MacLoad::default(), totals, now);
            lines.line.replace(BLANK, "_")
        };
        assert_eq!(line(500, 200, 0), "30 \u{2192} _77 fps");
        assert_eq!(line(560, 230, 1), "30 \u{2192} _60 fps");
        assert_eq!(line(590, 230, 2), "30 fps");
        assert_eq!(line(645, 255, 3), "30 \u{2192} _55 fps");
    }

    #[test]
    fn a_second_line_only_for_what_the_user_has_to_know() {
        let note = |stats: Stats, promotion_off, output| {
            let settings = Settings {
                output,
                ..Settings::default()
            };
            let facts = Facts {
                promotion_off,
                display_hz: if promotion_off { 60 } else { 120 },
                ..facts(stats)
            };
            Reader::default()
                .read(&facts, &settings, LOAD, Totals::default(), Instant::now())
                .note
        };
        use OutputFps::{F60, F120};
        let good = stats(Some(30.0), 120.0, 18.0);
        assert_eq!(note(good, false, F120), "");
        // Nothing has to be done about these, and the numbers show them.
        let busy = Stats {
            missed_pct: 44.0,
            degraded: Some(Slow::Gpu),
            trouble: Some(Trouble::Generating),
            ..good
        };
        assert_eq!(note(busy, false, F120), "");
        let stuck = Stats {
            trouble: Some(Trouble::Drawing),
            ..good
        };
        assert_eq!(note(stuck, true, F120), "Gambar macet");
        let limit = "Layar Mac di 60 Hz. Pilih ProMotion di Pengaturan Layar.";
        assert_eq!(note(good, true, F120), limit);
        assert_eq!(note(good, true, F60), "");
    }

    #[test]
    fn images_that_are_lost_are_told_without_flicker() {
        let mut reader = Reader::default();
        let mut note = |lost_pct| {
            let facts = facts(Stats {
                lost_pct,
                ..stats(Some(30.0), 118.0, 18.0)
            });
            let note = reader.note(&facts, &Settings::default());
            note.unwrap_or_default()
        };
        for (lost, want) in [
            (0.4, ""),
            (2.0, ""),
            (3.6, "4% gambar hilang"),
            (1.4, "2% gambar hilang"),
            (0.9, ""),
            (1.4, ""),
        ] {
            assert_eq!(note(lost), want, "{lost}");
        }
    }

    #[test]
    fn a_card_that_stalls_is_told_without_flicker() {
        let mode = CaptureMode {
            width: 2560,
            height: 1440,
            fps: 60_000.0 / 1001.0,
            fourcc: 1,
            compressed: false,
        };
        let mut reader = Reader::default();
        let mut note = |in_fps| {
            let mut facts = facts(Stats {
                in_fps,
                ..stats(Some(30.0), 120.0, 18.0)
            });
            facts.status = SourceStatus {
                mode: Some(mode),
                ..Default::default()
            };
            let note = reader.note(&facts, &Settings::default());
            note.unwrap_or_default()
        };
        let stalls = "Sinyal dari card tersendat";
        for (in_fps, want) in [
            (59.9, ""),
            // Once is nothing.
            (50.0, ""),
            (59.9, ""),
            (50.0, ""),
            (52.0, stalls),
            // It has to be good again, not only better.
            (58.0, stalls),
            (59.9, ""),
            (58.0, ""),
        ] {
            assert_eq!(note(in_fps), want, "{in_fps}");
        }
    }
}
