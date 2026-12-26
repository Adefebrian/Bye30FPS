//! Controls with a closure as their action, and what they float on.

use std::cell::RefCell;
use std::ptr::NonNull;
use std::rc::Rc;
#[cfg(feature = "measure")]
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use b30_media::guard;
use block2::RcBlock;
use objc2::rc::{Allocated, Retained};
use objc2::runtime::{AnyObject, NSObjectProtocol};
use objc2::{DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, sel};
use objc2_app_kit::*;
use objc2_foundation::{
    NSArray, NSDictionary, NSObject, NSPoint, NSRect, NSSize, NSString, NSTimer,
};

use crate::look::{Chip, Kind, Rail, colour, plate};

/// How often the main thread did something by itself for what is on the screen. The statistics for developers show
/// it, because it has to stand still while the controls are away.
#[cfg(feature = "measure")]
static WORK: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "measure")]
pub fn work() -> u64 {
    WORK.load(Relaxed)
}

#[cfg(feature = "measure")]
pub fn count_work() {
    WORK.fetch_add(1, Relaxed);
}

/// Calls `f` after some seconds, or every so many.
pub fn timer(seconds: f64, repeats: bool, f: impl Fn() + 'static) -> Retained<NSTimer> {
    let block = RcBlock::new(move |_: NonNull<NSTimer>| {
        #[cfg(feature = "measure")]
        count_work();
        guard(&f);
    });
    // SAFETY: the block runs on this thread, whose run loop the timer is added to.
    let timer =
        unsafe { NSTimer::scheduledTimerWithTimeInterval_repeats_block(seconds, repeats, &block) };
    // It may be late, so that macOS can do it together with something else.
    timer.setTolerance(seconds / 10.0);
    timer
}

/// Runs `f` on the main thread once what runs now is over.
pub fn later(f: impl FnOnce() + 'static) {
    let f = RefCell::new(Some(f));
    timer(0.0, false, move || {
        if let Some(f) = f.take() {
            f();
        }
    });
}

/// Has VoiceOver read this out, as it comes and goes by itself.
pub fn announce(window: &NSWindow, text: &str) {
    let text = NSString::from_str(text);
    // SAFETY: constants that AppKit defines.
    let (what, key) = unsafe {
        (
            NSAccessibilityAnnouncementRequestedNotification,
            NSAccessibilityAnnouncementKey,
        )
    };
    let said: &AnyObject = &text;
    let info = NSDictionary::from_slices::<NSString>(&[key], &[said]);
    // SAFETY: a window is an accessibility element, and the text is what belongs to this key.
    unsafe { NSAccessibilityPostNotificationWithUserInfo(window, what, Some(&info)) };
}

type Action = Box<dyn Fn(&AnyObject)>;

define_class!(
    // SAFETY: NSObject has no rules for subclasses, and this class has no Drop.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "Bye30FPSHandler"]
    #[ivars = Action]
    pub struct Handler;

    unsafe impl NSObjectProtocol for Handler {}

    /// For a menu that is made when it opens.
    unsafe impl NSMenuDelegate for Handler {
        #[unsafe(method(menuNeedsUpdate:))]
        fn menu_opens(&self, menu: &NSMenu) {
            guard(|| (self.ivars())(menu));
        }
    }

    impl Handler {
        #[unsafe(method(fire:))]
        fn fire(&self, sender: &AnyObject) {
            guard(|| (self.ivars())(sender));
        }
    }
);

impl Handler {
    pub fn new(mtm: MainThreadMarker, action: impl Fn(&AnyObject) + 'static) -> Retained<Handler> {
        let this: Allocated<Self> = Self::alloc(mtm);
        let this = this.set_ivars(Box::new(action));
        // SAFETY: NSObject's init has this signature.
        unsafe { msg_send![super(this), init] }
    }
}

/// Makes controls, and keeps their actions alive: a control does not do that itself. It has to live as long as they.
pub struct Maker {
    pub mtm: MainThreadMarker,
    handlers: RefCell<Vec<Retained<Handler>>>,
}

impl Maker {
    pub fn new(mtm: MainThreadMarker) -> Maker {
        Maker {
            mtm,
            handlers: RefCell::default(),
        }
    }

    fn attach(&self, control: &NSControl, label: &str, action: impl Fn(&AnyObject) + 'static) {
        let handler = Handler::new(self.mtm, action);
        // SAFETY: the handler has this method, and is kept as long as the control.
        unsafe {
            control.setTarget(Some(&handler));
            control.setAction(Some(sel!(fire:)));
        }
        control.setAccessibilityLabel(Some(&NSString::from_str(label)));
        control.setTranslatesAutoresizingMaskIntoConstraints(false);
        self.handlers.borrow_mut().push(handler);
    }

    fn chip(
        &self,
        kind: Kind,
        title: &str,
        label: &str,
        act: impl Fn(&Chip) + 'static,
    ) -> Retained<Chip> {
        let chip = Chip::new(self.mtm, kind, title);
        self.attach(&chip, label, move |sender| {
            if let Some(chip) = sender.downcast_ref::<Chip>() {
                act(chip);
            }
        });
        // As large as it says.
        for way in [
            NSLayoutConstraintOrientation::Horizontal,
            NSLayoutConstraintOrientation::Vertical,
        ] {
            chip.setContentHuggingPriority_forOrientation(NSLayoutPriorityRequired - 1.0, way);
        }
        chip
    }

    /// One of a few values, side by side. The one in use is lime.
    pub fn segments(
        &self,
        titles: &[&str],
        label: &str,
        chosen: impl Fn(usize) + 'static,
    ) -> Choice {
        let chips = self.choices(Kind::Segment, titles, chosen);
        let views: Vec<&NSView> = chips.iter().map(|chip| &***chip as &NSView).collect();
        let row = stack(self.mtm, ROW, 0.0, &views);
        let view = plate(self.mtm, &row, (0.0, 0.0), None, Some(colour::line()));
        Choice::new(view, chips, label)
    }

    /// The same, but large ones with a line about each, as many in a row as `across`, which fill `width`.
    pub fn cards(
        &self,
        titles: &[&str],
        label: &str,
        (across, width): (usize, f64),
        chosen: impl Fn(usize) + 'static,
    ) -> Choice {
        const GAP: f64 = 8.0;
        let chips = self.choices(Kind::Card, titles, chosen);
        let each = (width + GAP) / across as f64 - GAP;
        for chip in &chips {
            size(chip, Some(each), None);
        }
        let rows = chips.chunks(across).map(|chips| {
            let views: Vec<&NSView> = chips.iter().map(|chip| &***chip as &NSView).collect();
            stack(self.mtm, ROW, GAP, &views)
        });
        let rows: Vec<_> = rows.collect();
        let views: Vec<&NSView> = rows.iter().map(|row| &**row as &NSView).collect();
        let view = Retained::into_super(stack(self.mtm, COLUMN, GAP, &views));
        Choice::new(view, chips, label)
    }

    fn choices(
        &self,
        kind: Kind,
        titles: &[&str],
        chosen: impl Fn(usize) + 'static,
    ) -> Vec<Retained<Chip>> {
        let chosen = Rc::new(chosen);
        let chips = titles.iter().enumerate().map(|(i, title)| {
            let chosen = chosen.clone();
            self.chip(kind, title, title, move |_| chosen(i))
        });
        chips.collect()
    }

    /// A single one that is lit or not, and looks like the others. What it is after a click is for others to say.
    pub fn toggle(&self, title: &str, act: impl Fn() + 'static) -> Retained<Chip> {
        self.chip(Kind::Segment, title, title, move |_| act())
    }

    pub fn slider(
        &self,
        range: (i32, i32),
        label: &str,
        moved: impl Fn(i32) + 'static,
    ) -> Retained<NSSlider> {
        let slider = NSSlider::new(self.mtm);
        // First, because it brings values of its own.
        slider.setCell(Some(&Rail::new(self.mtm)));
        slider.setMinValue(range.0.into());
        slider.setMaxValue(range.1.into());
        slider.setContinuous(true);
        size(&slider, None, Some(24.0));
        self.attach(&slider, label, move |sender| {
            if let Some(slider) = sender.downcast_ref::<NSSlider>() {
                moved(slider.doubleValue().round() as i32);
            }
        });
        slider
    }

    pub fn switch(&self, label: &str, switched: impl Fn(bool) + 'static) -> Retained<Chip> {
        self.chip(Kind::Switch, "", label, move |chip| switched(chip.is_on()))
    }

    pub fn list(&self, label: &str, chosen: impl Fn(usize) + 'static) -> Retained<NSPopUpButton> {
        let list = NSPopUpButton::initWithFrame_pullsDown(
            NSPopUpButton::alloc(self.mtm),
            NSRect::ZERO,
            false,
        );
        self.attach(&list, label, move |sender| {
            if let Some(list) = sender.downcast_ref::<NSPopUpButton>()
                && let Ok(index) = usize::try_from(list.indexOfSelectedItem())
            {
                chosen(index);
            }
        });
        list
    }

    /// `label` is what VoiceOver says, which may be more than the title.
    pub fn button(&self, title: &str, label: &str, act: impl Fn() + 'static) -> Retained<Chip> {
        self.chip(Kind::Action, title, label, move |_| act())
    }

    /// An icon without a frame. 28 points are easy to hit.
    pub fn icon(&self, symbol: &str, label: &str, act: impl Fn() + 'static) -> Retained<NSButton> {
        let button = NSButton::new(self.mtm);
        self.attach(&button, label, move |_| act());
        button.setBordered(false);
        button.setImagePosition(NSCellImagePosition::ImageOnly);
        button.setContentTintColor(Some(&colour::paper()));
        set_icon(&button, symbol, label);
        size(&button, Some(32.0), Some(28.0));
        button
    }
}

/// A few of which one is in use.
pub struct Choice {
    pub view: Retained<NSView>,
    pub chips: Vec<Retained<Chip>>,
}

impl Choice {
    fn new(view: Retained<NSView>, chips: Vec<Retained<Chip>>, label: &str) -> Choice {
        view.setAccessibilityElement(true);
        // SAFETY: a constant that AppKit defines.
        view.setAccessibilityRole(Some(unsafe { NSAccessibilityRadioGroupRole }));
        view.setAccessibilityLabel(Some(&NSString::from_str(label)));
        Choice { view, chips }
    }

    /// `None` for none of them.
    pub fn select(&self, at: Option<usize>) {
        for (i, chip) in self.chips.iter().enumerate() {
            chip.set_on(at == Some(i));
        }
    }

    pub fn set_help(&self, help: &str) {
        self.view
            .setAccessibilityHelp(Some(&NSString::from_str(help)));
    }
}

fn symbol(name: &str, label: Option<&NSString>) -> Option<Retained<NSImage>> {
    let image = NSImage::imageWithSystemSymbolName_accessibilityDescription(
        &NSString::from_str(name),
        label,
    );
    // SAFETY: a constant that AppKit defines.
    let weight = unsafe { NSFontWeightMedium };
    let look = NSImageSymbolConfiguration::configurationWithPointSize_weight(15.0, weight);
    image?.imageWithSymbolConfiguration(&look)
}

/// A symbol that only shows what the control beside it is for. It cannot be pressed.
pub fn sign(mtm: MainThreadMarker, name: &str) -> Retained<NSImageView> {
    let sign = NSImageView::new(mtm);
    sign.setImage(symbol(name, None).as_deref());
    sign.setContentTintColor(Some(&colour::paper()));
    // The control says it.
    sign.setAccessibilityElement(false);
    size(&sign, Some(24.0), Some(28.0));
    sign
}

/// Also what is said when the mouse rests on it.
pub fn set_icon(button: &NSButton, name: &str, label: &str) {
    let label = NSString::from_str(label);
    button.setImage(symbol(name, Some(&label)).as_deref());
    button.setToolTip(Some(&label));
    button.setAccessibilityLabel(Some(&label));
}

pub fn size(view: &NSView, width: Option<f64>, height: Option<f64>) {
    if let Some(width) = width {
        let constraint = view.widthAnchor().constraintEqualToConstant(width);
        constraint.setActive(true);
    }
    if let Some(height) = height {
        let constraint = view.heightAnchor().constraintEqualToConstant(height);
        constraint.setActive(true);
    }
}

/// How a text looks.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Text {
    Title,
    Body,
    /// Digits of one width, so that nothing moves when they change.
    Numbers,
    /// The same, in more than one line if need be.
    Note,
    /// Below something, in more than one line if need be.
    Hint,
}

pub fn label(mtm: MainThreadMarker, text: &str, look: Text) -> Retained<NSTextField> {
    let text = NSString::from_str(text);
    let label = if matches!(look, Text::Hint | Text::Title | Text::Note) {
        NSTextField::wrappingLabelWithString(&text, mtm)
    } else {
        NSTextField::labelWithString(&text, mtm)
    };
    label.setSelectable(false);
    // SAFETY: constants that AppKit defines.
    let (medium, semibold) = unsafe { (NSFontWeightMedium, NSFontWeightSemibold) };
    let font = match look {
        Text::Title => NSFont::systemFontOfSize_weight(13.0, semibold),
        Text::Body => NSFont::systemFontOfSize(13.0),
        Text::Numbers | Text::Note => NSFont::monospacedDigitSystemFontOfSize_weight(12.0, medium),
        Text::Hint => NSFont::systemFontOfSize(11.0),
    };
    label.setFont(Some(&font));
    let color = if look == Text::Hint {
        colour::grey()
    } else {
        colour::paper()
    };
    label.setTextColor(Some(&color));
    label.setTranslatesAutoresizingMaskIntoConstraints(false);
    label
}

// Numbers are read twice a second and settings change with every step of a slider, but few of the controls change with
// them. Setting what a control shows already may draw it again, so these look first.

/// Whether it changed.
pub fn set_text(label: &NSTextField, text: &str) -> bool {
    let new = label.stringValue().to_string() != text;
    if new {
        label.setStringValue(&NSString::from_str(text));
    }
    new
}

/// What is said when the mouse rests on it.
pub fn set_tip(view: &NSView, tip: &str) {
    let tip = NSString::from_str(tip);
    if view.toolTip().as_deref() != Some(&*tip) {
        view.setToolTip(Some(&tip));
    }
}

pub fn set_hidden(view: &NSView, hidden: bool) {
    if view.isHidden() != hidden {
        view.setHidden(hidden);
    }
}

pub fn set_enabled(control: &NSControl, on: bool) {
    if control.isEnabled() != on {
        control.setEnabled(on);
    }
}

pub fn set_value(slider: &NSSlider, value: f64) {
    if slider.doubleValue() != value {
        slider.setDoubleValue(value);
    }
}

pub fn stack(
    mtm: MainThreadMarker,
    orientation: NSUserInterfaceLayoutOrientation,
    spacing: f64,
    views: &[&NSView],
) -> Retained<NSStackView> {
    let stack = NSStackView::stackViewWithViews(&NSArray::from_slice(views), mtm);
    stack.setOrientation(orientation);
    stack.setSpacing(spacing);
    if orientation == COLUMN {
        stack.setAlignment(NSLayoutAttribute::Leading);
        // As high as what is in it, so that its middle is the middle of that.
        stack.setHuggingPriority_forOrientation(
            NSLayoutPriorityDefaultHigh,
            NSLayoutConstraintOrientation::Vertical,
        );
    }
    stack.setTranslatesAutoresizingMaskIntoConstraints(false);
    stack
}

/// Room around a view, at the sides and above and below.
pub fn pad(mtm: MainThreadMarker, inner: &NSView, x: f64, y: f64) -> Retained<NSView> {
    let outer = NSView::new(mtm);
    outer.setTranslatesAutoresizingMaskIntoConstraints(false);
    outer.addSubview(inner);
    let edge = |a: &NSLayoutXAxisAnchor, b: &NSLayoutXAxisAnchor, by| {
        a.constraintEqualToAnchor_constant(b, by)
    };
    let level = |a: &NSLayoutYAxisAnchor, b: &NSLayoutYAxisAnchor, by| {
        a.constraintEqualToAnchor_constant(b, by)
    };
    activate(&[
        edge(&inner.leadingAnchor(), &outer.leadingAnchor(), x),
        edge(&inner.trailingAnchor(), &outer.trailingAnchor(), -x),
        level(&inner.topAnchor(), &outer.topAnchor(), y),
        level(&inner.bottomAnchor(), &outer.bottomAnchor(), -y),
    ]);
    outer
}

pub const ROW: NSUserInterfaceLayoutOrientation = NSUserInterfaceLayoutOrientation::Horizontal;
pub const COLUMN: NSUserInterfaceLayoutOrientation = NSUserInterfaceLayoutOrientation::Vertical;

/// What stands over the game: nearly solid, as the text on it is white and the game behind it may be too.
pub fn floating(mtm: MainThreadMarker, inner: &NSView, x: f64, y: f64) -> Retained<NSView> {
    let ink = colour::ink().colorWithAlphaComponent(0.88);
    plate(mtm, inner, (x, y), Some(ink), Some(colour::line()))
}

/// `inner` fills `outer`.
pub fn fill(inner: &NSView, outer: &NSView) {
    activate(&[
        inner
            .leadingAnchor()
            .constraintEqualToAnchor(&outer.leadingAnchor()),
        inner
            .trailingAnchor()
            .constraintEqualToAnchor(&outer.trailingAnchor()),
        inner
            .topAnchor()
            .constraintEqualToAnchor(&outer.topAnchor()),
        inner
            .bottomAnchor()
            .constraintEqualToAnchor(&outer.bottomAnchor()),
    ]);
}

pub fn activate(constraints: &[Retained<NSLayoutConstraint>]) {
    NSLayoutConstraint::activateConstraints(&NSArray::from_retained_slice(constraints));
}

/// Where to put the panel: right of the window if there is room, else left of it, else at the right edge of the
/// screen. The tops are level, as far as the screen allows. In AppKit's coordinates, so up is more.
pub fn beside(window: NSRect, panel: NSSize, screen: NSRect) -> NSPoint {
    const GAP: f64 = 12.0;
    let right = window.origin.x + window.size.width + GAP;
    let left = window.origin.x - GAP - panel.width;
    let end = screen.origin.x + screen.size.width;
    let x = if right + panel.width <= end {
        right
    } else if left >= screen.origin.x {
        left
    } else {
        (end - GAP - panel.width).max(screen.origin.x)
    };
    let top = screen.origin.y + screen.size.height - panel.height;
    let y = window.origin.y + window.size.height - panel.height;
    NSPoint::new(x, y.min(top).max(screen.origin.y))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(x: f64, y: f64, w: f64, h: f64) -> NSRect {
        NSRect::new(NSPoint::new(x, y), NSSize::new(w, h))
    }

    #[test]
    fn the_panel_stands_beside_the_video() {
        let screen = rect(0.0, 0.0, 1800.0, 1130.0);
        let panel = NSSize::new(560.0, 700.0);
        let at = |window| {
            let p = beside(window, panel, screen);
            (p.x, p.y)
        };
        // Tops are level.
        assert_eq!(at(rect(100.0, 300.0, 960.0, 540.0)), (1072.0, 140.0));
        assert_eq!(at(rect(800.0, 300.0, 960.0, 540.0)), (228.0, 140.0));
        // No room on either side: over the video, but on the screen.
        assert_eq!(at(rect(0.0, 0.0, 1800.0, 1130.0)), (1228.0, 430.0));
        assert_eq!(at(rect(100.0, 10.0, 960.0, 540.0)), (1072.0, 0.0));
        assert_eq!(at(rect(100.0, 900.0, 960.0, 540.0)), (1072.0, 430.0));
    }
}
