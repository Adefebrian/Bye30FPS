//! What floats over the video: the controls, and what is said for a moment. All of it is taken out of the
//! window, not made transparent, when it is not in use, because macOS composites the window for as long as anything
//! covers the video.

use std::cell::{Cell, RefCell};
use std::ptr::NonNull;
use std::rc::Rc;

use b30_core::settings::{FrameGenMode, OutputFps, Settings, Upscale};
use b30_media::{MotionSpeed, guard};
use block2::RcBlock;
use objc2::rc::Retained;
use objc2::{MainThreadOnly, Message};
use objc2_app_kit::*;
use objc2_foundation::{NSPoint, NSRect, NSString};

use crate::controls::{
    self, COLUMN, Choice, Maker, ROW, Text, activate, floating, label, set_hidden, set_text,
    set_value, stack,
};
use crate::look::{Chip, Kind, width};
use crate::store::Model;
use crate::text::{self, Facts};

/// Between one and the next, and from the edge of the window.
const GAP: f64 = 8.0;
const EDGE: f64 = 24.0;
/// From the top to a note, below the statistics, as both fit next to each other only in a large window.
const NOTE: f64 = 54.0;
/// How wide its text may be, and what has to be left beside it in a small window.
const NOTE_WIDTH: f64 = 560.0;
const NOTE_ASIDE: f64 = 32.0;
/// To the button beside it.
const NOTE_GAP: f64 = 14.0;
const FADE: f64 = 0.18;

/// What the bar asks the window for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ask {
    Settings,
    Fullscreen,
    /// The test picture at this speed, or the game again.
    Test(Option<MotionSpeed>),
}

/// Fades a view in and out, and takes it out of the window in between.
struct Fading {
    view: Retained<NSView>,
    shown: Rc<Cell<bool>>,
}

impl Fading {
    /// `place` puts it into the window, if it is not there.
    fn show(&self, show: bool, place: impl FnOnce()) {
        if self.shown.replace(show) == show {
            return;
        }
        // SAFETY: only whether there is one matters.
        let away = unsafe { self.view.superview() }.is_none();
        let still = NSWorkspace::sharedWorkspace().accessibilityDisplayShouldReduceMotion();
        if show && away {
            self.view.setAlphaValue(if still { 1.0 } else { 0.0 });
            place();
        }
        if still {
            self.view.setAlphaValue(1.0);
            if !show {
                self.view.removeFromSuperview();
            }
            return;
        }
        let to = if show { 1.0 } else { 0.0 };
        let view = self.view.clone();
        let changes = RcBlock::new(move |context: NonNull<NSAnimationContext>| {
            guard(|| {
                // SAFETY: AppKit passes the context, which is valid during the call.
                unsafe { context.as_ref() }.setDuration(FADE);
                view.animator().setAlphaValue(to);
            });
        });
        let (view, shown) = (self.view.clone(), self.shown.clone());
        let done = RcBlock::new(move || {
            #[cfg(feature = "measure")]
            controls::count_work();
            // It may have been called back meanwhile.
            if !shown.get() {
                guard(|| view.removeFromSuperview());
            }
        });
        NSAnimationContext::runAnimationGroup_completionHandler(&changes, Some(&done));
    }
}

pub struct Bar {
    root: Retained<NSView>,
    fading: Fading,
    _maker: Maker,
    mode: Choice,
    output: Choice,
    upscale: Retained<Chip>,
    volume: Retained<NSSlider>,
    fullscreen: Retained<NSButton>,
    status: [Retained<NSTextField>; 3],
    /// Of the test picture.
    speed: Choice,
    /// The boxes that the status, the controls and those of the test picture are on.
    line: Retained<NSView>,
    row: Retained<NSView>,
    test: Retained<NSView>,
    column: Retained<NSStackView>,
    /// What the last icon shows, as making it anew draws.
    full: Cell<Option<bool>>,
}

impl Bar {
    pub fn new(maker: Maker, model: &Rc<Model>, ask: impl Fn(Ask) + 'static) -> Bar {
        let mtm = maker.mtm;
        let ask = Rc::new(ask);
        let changes = model.clone();
        let mode = maker.segments(&["Direct", "Smooth"], "Frame Gen", move |i| {
            changes.change(|s| s.mode = FrameGenMode::ALL[i]);
        });
        let changes = model.clone();
        let output = maker.segments(&["60", "120"], "Output fps", move |i| {
            changes.change(|s| s.output = OutputFps::ALL[i]);
        });
        let changes = model.clone();
        // Lit while one is on, and each click goes on to the next.
        let upscale = maker.toggle("", move || {
            changes.change(|s| s.upscale = s.upscale.next());
        });
        upscale.setButtonType(NSButtonType::MomentaryPushIn);
        // As wide as the longest, or the others would move at each click.
        let font = Kind::Segment.font();
        let widths = Upscale::ALL
            .iter()
            .map(|choice| width(&text::upscale_title(*choice), &font));
        controls::size(&upscale, Some(widths.fold(0.0, f64::max) + 24.0), None);
        let changes = model.clone();
        let volume = maker.slider((0, 100), "Volume", move |value| {
            changes.change(|s| s.volume = value.clamp(0, 100) as u8);
        });
        controls::size(&volume, Some(84.0), Some(28.0));
        let speaker = controls::sign(mtm, "speaker.wave.2.fill");
        let asks = ask.clone();
        let settings = maker.icon("gearshape", "Setelan", move || asks(Ask::Settings));
        let asks = ask.clone();
        let fullscreen = maker.icon(FULL.0, FULL.1, move || asks(Ask::Fullscreen));
        let asks = ask.clone();
        let speed = maker.segments(&text::SPEEDS, "Kecepatan tes gerak", move |i| {
            asks(Ask::Test(MotionSpeed::ALL.get(i).copied()));
        });
        let back = maker.button(text::BACK, text::BACK, move || ask(Ask::Test(None)));

        let status = [(); 3].map(|()| label(mtm, "", Text::Numbers));
        let texts = stack(mtm, ROW, 16.0, &[&status[0], &status[1], &status[2]]);
        let sound = stack(mtm, ROW, 4.0, &[&speaker, &volume]);
        let icons = stack(mtm, ROW, 4.0, &[&settings, &fullscreen]);
        let row = stack(
            mtm,
            ROW,
            12.0,
            &[&mode.view, &output.view, &upscale, &sound, &icons],
        );
        let test = stack(mtm, ROW, 12.0, &[&speed.view, &back]);
        let line = floating(mtm, &texts, 12.0, 6.0);
        let [row, test] = [row, test].map(|row| floating(mtm, &row, 10.0, 8.0));
        let column = stack(mtm, COLUMN, GAP, &[&line, &row]);
        column.setAlignment(NSLayoutAttribute::CenterX);
        column.setAccessibilityElement(true);
        // SAFETY: a constant that AppKit defines.
        column.setAccessibilityRole(Some(unsafe { NSAccessibilityGroupRole }));
        column.setAccessibilityLabel(Some(&NSString::from_str("Kontrol video")));
        let root = Retained::into_super(column.clone());
        Bar {
            fading: Fading {
                view: root.clone(),
                shown: Rc::default(),
            },
            root,
            _maker: maker,
            mode,
            output,
            upscale,
            volume,
            fullscreen,
            status,
            speed,
            line,
            row,
            test,
            column,
            full: Cell::default(),
        }
    }

    /// At the bottom of `view`.
    pub fn show(&self, show: bool, view: &NSView) {
        self.fading.show(show, || self.place(view));
    }

    fn place(&self, view: &NSView) {
        view.addSubview(&self.root);
        activate(&[
            self.root
                .centerXAnchor()
                .constraintEqualToAnchor(&view.centerXAnchor()),
            self.root
                .bottomAnchor()
                .constraintEqualToAnchor_constant(&view.bottomAnchor(), -EDGE),
        ]);
    }

    pub fn is_shown(&self) -> bool {
        self.fading.shown.get()
    }

    /// Whether this place in the view that it is in is on it.
    pub fn is_at(&self, place: NSPoint) -> bool {
        let NSRect { origin, size } = self.root.frame();
        let (x, y) = (place.x - origin.x, place.y - origin.y);
        self.is_shown() && (0.0..size.width).contains(&x) && (0.0..size.height).contains(&y)
    }

    /// Puts those that are wanted below each other, and takes the others out.
    fn arrange(&self, parts: [(&Retained<NSView>, bool); 3]) {
        let mut at = 0;
        for (part, wanted) in parts {
            // SAFETY: only whether there is one matters.
            let there = unsafe { part.superview() }.is_some();
            if there && !wanted {
                part.removeFromSuperview();
            } else if wanted && !there {
                self.column.insertArrangedSubview_atIndex(part, at);
            }
            at += isize::from(wanted);
        }
    }

    /// Shows these values, and what goes on. What is as it was is left alone.
    pub fn refresh(&self, settings: &Settings, facts: &Facts) {
        let mode = FrameGenMode::ALL.iter().position(|m| *m == settings.mode);
        self.mode.select(mode);
        let output = OutputFps::ALL.iter().position(|o| *o == settings.output);
        self.output.select(output);
        set_hidden(&self.output.view, !text::output_counts(settings, facts));
        self.upscale
            .set_title(&text::upscale_title(settings.upscale));
        self.upscale.set_on(text::is_enlarging(settings, facts));
        // Why it is not lit although one is chosen.
        let tip = text::upscale_idle(settings, facts).unwrap_or_else(|| UPSCALE.to_owned());
        controls::set_tip(&self.upscale, &tip);
        set_value(&self.volume, settings.volume.into());

        let texts = text::status_line(facts);
        let testing = facts.testing;
        // The test picture has controls of its own, as nothing else would be seen there.
        self.arrange([
            // Without a picture there is a message instead.
            (&self.line, testing.is_none() && !texts[1].is_empty()),
            (&self.row, testing.is_none()),
            (&self.test, testing.is_some()),
        ]);
        let speed = MotionSpeed::ALL.iter().position(|s| Some(*s) == testing);
        self.speed.select(speed);
        for (label, text) in self.status.iter().zip(texts) {
            set_hidden(label, text.is_empty());
            set_text(label, &text);
        }
        if self.full.replace(Some(facts.fullscreen)) != Some(facts.fullscreen) {
            let (symbol, label) = if facts.fullscreen { SMALL } else { FULL };
            controls::set_icon(&self.fullscreen, symbol, label);
        }
    }
}

const UPSCALE: &str = "Cara memperbesar gambar sampai sebesar layar (U)";
const FULL: (&str, &str) = ("arrow.up.left.and.arrow.down.right", "Layar penuh");
const SMALL: (&str, &str) = (
    "arrow.down.right.and.arrow.up.left",
    "Keluar dari layar penuh",
);

/// A line of text at the top, for a moment. It is there only while it is shown.
#[derive(Default)]
pub struct Note(RefCell<Option<Shown>>);

struct Shown {
    root: Retained<NSView>,
    label: Retained<NSTextField>,
    /// What makes the button beside it, if there is one.
    maker: Option<Maker>,
}

/// What can be done about what a note says, with one click: the title of the button, and what it does.
pub type Remedy = (&'static str, Box<dyn Fn()>);

impl Note {
    pub fn is_shown(&self) -> bool {
        self.0.borrow().is_some()
    }

    pub fn show(&self, text: &str, remedy: Option<Remedy>, view: &NSView) {
        let mtm = view.mtm();
        let button = remedy.map(|(title, act)| {
            let maker = Maker::new(mtm);
            let button = maker.button(title, title, act);
            (button, maker)
        });
        let beside = button.as_ref().map_or(0.0, |(button, _)| {
            button.intrinsicContentSize().width + NOTE_GAP
        });
        let room = view.frame().size.width - 2.0 * NOTE_ASIDE;
        let width = room.min(NOTE_WIDTH) - beside;
        if button.is_none()
            && let Some(Shown {
                label, maker: None, ..
            }) = &*self.0.borrow()
        {
            label.setPreferredMaxLayoutWidth(width);
            set_text(label, text);
            return;
        }
        self.hide();
        let label = label(mtm, text, Text::Note);
        label.setPreferredMaxLayoutWidth(width);
        // A label that wraps gives way to anything by itself, down to no width at all.
        label.setContentCompressionResistancePriority_forOrientation(
            NSLayoutPriorityDefaultHigh,
            NSLayoutConstraintOrientation::Horizontal,
        );
        let (inner, maker) = match button {
            Some((button, maker)) => {
                let line = stack(mtm, ROW, NOTE_GAP, &[&label, &button]);
                (Retained::into_super(line), Some(maker))
            }
            None => {
                label.setAlignment(NSTextAlignment::Center);
                let label: &NSView = &label;
                (label.retain(), None)
            }
        };
        let root = floating(mtm, &inner, 12.0, 8.0);
        view.addSubview(&root);
        let top = view.safeAreaLayoutGuide().topAnchor();
        activate(&[
            root.centerXAnchor()
                .constraintEqualToAnchor(&view.centerXAnchor()),
            root.topAnchor()
                .constraintEqualToAnchor_constant(&top, NOTE),
        ]);
        self.0.replace(Some(Shown { root, label, maker }));
    }

    pub fn hide(&self) {
        if let Some(shown) = self.0.take() {
            shown.root.removeFromSuperview();
            // Not from within what it does.
            controls::later(move || drop(shown));
        }
    }
}
