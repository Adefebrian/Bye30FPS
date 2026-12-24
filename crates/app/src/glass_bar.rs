//! What floats over the video on glass: the controls, and what is said for a moment. All of it is taken out of the
//! window, not made transparent, when it is not in use, because macOS composites the window for as long as anything
//! covers the video.

use std::cell::{Cell, RefCell};
use std::ptr::NonNull;
use std::rc::Rc;

use b30_core::settings::{FrameGenMode, OutputFps, Settings, Upscale};
use b30_media::guard;
use block2::RcBlock;
use objc2::MainThreadOnly;
use objc2::rc::Retained;
use objc2_app_kit::*;
use objc2_foundation::{NSPoint, NSRect, NSString};

use crate::controls::{
    self, COLUMN, Maker, ROW, Text, activate, glass, label, pad, select, set_hidden, set_text,
    set_value, stack,
};
use crate::store::Model;
use crate::text::{self, Facts};

/// Between glass and glass, and from the edge of the window.
const GAP: f64 = 8.0;
const EDGE: f64 = 24.0;
/// From the top to a note, below the statistics, as both fit next to each other only in a large window.
const NOTE: f64 = 54.0;
/// How wide its text may be, and what has to be left beside it in a small window.
const NOTE_WIDTH: f64 = 560.0;
const NOTE_ASIDE: f64 = 32.0;
const FADE: f64 = 0.18;

/// What the bar asks the window for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ask {
    Settings,
    Fullscreen,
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

pub struct GlassBar {
    root: Retained<NSView>,
    fading: Fading,
    _maker: Maker,
    mode: Retained<NSSegmentedControl>,
    output: Retained<NSSegmentedControl>,
    upscale: Retained<NSSegmentedControl>,
    volume: Retained<NSSlider>,
    fullscreen: Retained<NSButton>,
    status: [Retained<NSTextField>; 3],
    /// The glass that they are on.
    line: Retained<NSView>,
    column: Retained<NSStackView>,
    /// What the last icon shows, as making it anew draws.
    full: Cell<Option<bool>>,
}

impl GlassBar {
    pub fn new(maker: Maker, model: &Rc<Model>, ask: impl Fn(Ask) + 'static) -> GlassBar {
        let mtm = maker.mtm;
        let ask = Rc::new(ask);
        let large = NSControlSize::Large;
        let changes = model.clone();
        let mode = maker.segments(&["Direct", "Smooth"], "Frame Gen", large, move |i| {
            changes.change(|s| s.mode = FrameGenMode::ALL[i]);
        });
        let changes = model.clone();
        let output = maker.segments(&["60", "120"], "Output fps", large, move |i| {
            changes.change(|s| s.output = OutputFps::ALL[i]);
        });
        let changes = model.clone();
        let tip = "Cara memperbesar gambar sampai sebesar layar (U)";
        // Lit while one is on, and each click goes on to the next.
        let upscale = maker.toggle("Upscale", tip, large, move |_| {
            changes.change(|s| s.upscale = s.upscale.next());
        });
        // As wide as the longest, or the others would move at each click.
        let widths = Upscale::ALL.iter().map(|choice| {
            let title = NSString::from_str(&text::upscale_title(*choice));
            upscale.setLabel_forSegment(&title, 0);
            upscale.intrinsicContentSize().width
        });
        let widest = widths.fold(0.0, f64::max);
        upscale.setWidth_forSegment(widest, 0);
        let changes = model.clone();
        let volume = maker.slider((0, 100), "Volume", move |value| {
            changes.change(|s| s.volume = value.clamp(0, 100) as u8);
        });
        controls::size(&volume, Some(84.0), Some(28.0));
        let speaker = controls::sign(mtm, "speaker.wave.2.fill");
        let asks = ask.clone();
        let settings = maker.icon("gearshape", "Setelan", move || asks(Ask::Settings));
        let fullscreen = maker.icon(FULL.0, FULL.1, move || ask(Ask::Fullscreen));

        let status = [(); 3].map(|()| label(mtm, "", Text::Numbers));
        let texts = stack(mtm, ROW, 16.0, &[&status[0], &status[1], &status[2]]);
        let sound = stack(mtm, ROW, 4.0, &[&speaker, &volume]);
        let icons = stack(mtm, ROW, 4.0, &[&settings, &fullscreen]);
        let row = stack(mtm, ROW, 12.0, &[&mode, &output, &upscale, &sound, &icons]);
        // Both on one container, so that their glass is one where they come close.
        let texts = glass(mtm, &pad(mtm, &texts, 12.0, 6.0), 10.0);
        let row = glass(mtm, &pad(mtm, &row, 10.0, 8.0), 14.0);
        let column = stack(mtm, COLUMN, GAP, &[&texts, &row]);
        column.setAlignment(NSLayoutAttribute::CenterX);
        let container = NSGlassEffectContainerView::new(mtm);
        container.setSpacing(GAP);
        container.setContentView(Some(&column));
        container.setTranslatesAutoresizingMaskIntoConstraints(false);
        container.setAccessibilityLabel(Some(&NSString::from_str("Kontrol video")));
        let root = Retained::into_super(container);
        GlassBar {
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
            line: Retained::into_super(texts),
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

    /// Shows these values, and what goes on. What is as it was is left alone.
    pub fn refresh(&self, settings: &Settings, facts: &Facts) {
        let mode = FrameGenMode::ALL.iter().position(|m| *m == settings.mode);
        select(&self.mode, mode);
        let output = OutputFps::ALL.iter().position(|o| *o == settings.output);
        select(&self.output, output);
        let title = NSString::from_str(&text::upscale_title(settings.upscale));
        if self.upscale.labelForSegment(0).as_deref() != Some(&*title) {
            self.upscale.setLabel_forSegment(&title, 0);
        }
        let enlarging = text::is_enlarging(settings, facts);
        if self.upscale.isSelectedForSegment(0) != enlarging {
            self.upscale.setSelected_forSegment(enlarging, 0);
        }
        set_value(&self.volume, settings.volume.into());

        let texts = text::status_line(facts);
        // Without a picture there is a message instead.
        let wanted = !texts[1].is_empty();
        // SAFETY: only whether there is one matters.
        let there = unsafe { self.line.superview() }.is_some();
        // The container goes on drawing the text of glass that is only hidden.
        if there && !wanted {
            self.line.removeFromSuperview();
        } else if wanted && !there {
            self.column.insertArrangedSubview_atIndex(&self.line, 0);
        }
        for (label, text) in self.status.iter().zip(texts) {
            set_hidden(label, text.is_empty());
            set_text(label, &text);
        }
        let can_120 = facts.display_hz >= 120;
        if self.output.isEnabledForSegment(1) != can_120 {
            self.output.setEnabled_forSegment(can_120, 1);
        }
        if self.full.replace(Some(facts.fullscreen)) != Some(facts.fullscreen) {
            let (symbol, label) = if facts.fullscreen { SMALL } else { FULL };
            controls::set_icon(&self.fullscreen, symbol, label);
        }
    }
}

const FULL: (&str, &str) = ("arrow.up.left.and.arrow.down.right", "Layar penuh");
const SMALL: (&str, &str) = (
    "arrow.down.right.and.arrow.up.left",
    "Keluar dari layar penuh",
);

/// A line of text on glass at the top, for a moment. It is there only while it is shown.
#[derive(Default)]
pub struct Note(RefCell<Option<(Retained<NSView>, Retained<NSTextField>)>>);

impl Note {
    pub fn show(&self, text: &str, view: &NSView) {
        let room = view.frame().size.width - 2.0 * NOTE_ASIDE;
        let width = room.min(NOTE_WIDTH);
        if let Some((_, label)) = &*self.0.borrow() {
            label.setPreferredMaxLayoutWidth(width);
            set_text(label, text);
            return;
        }
        let mtm = view.mtm();
        let label = label(mtm, text, Text::Note);
        label.setAlignment(NSTextAlignment::Center);
        label.setPreferredMaxLayoutWidth(width);
        let root = Retained::into_super(glass(mtm, &pad(mtm, &label, 12.0, 8.0), 10.0));
        view.addSubview(&root);
        let top = view.safeAreaLayoutGuide().topAnchor();
        activate(&[
            root.centerXAnchor()
                .constraintEqualToAnchor(&view.centerXAnchor()),
            root.topAnchor()
                .constraintEqualToAnchor_constant(&top, NOTE),
        ]);
        self.0.replace(Some((root, label)));
    }

    pub fn hide(&self) {
        if let Some((root, _)) = self.0.take() {
            root.removeFromSuperview();
        }
    }
}
