//! How the app looks: ink, paper, one loud colour, and boxes with two of their corners cut off.

use std::cell::{Cell, RefCell};

use objc2::rc::{Allocated, Retained};
use objc2::runtime::AnyObject;
use objc2::{DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send};
use objc2_app_kit::*;
use objc2_foundation::{NSAttributedString, NSDictionary, NSPoint, NSRect, NSSize, NSString};

use crate::controls::pad;

/// Colours by name. They are the same in the light and in the dark, as everything stands on ink.
pub mod colour {
    use objc2::rc::Retained;
    use objc2_app_kit::NSColor;

    fn rgb(r: u8, g: u8, b: u8) -> Retained<NSColor> {
        let [r, g, b] = [r, g, b].map(|c| f64::from(c) / 255.0);
        NSColor::colorWithSRGBRed_green_blue_alpha(r, g, b, 1.0)
    }

    /// The ground.
    pub fn ink() -> Retained<NSColor> {
        rgb(11, 11, 12)
    }

    /// What stands on it.
    pub fn card() -> Retained<NSColor> {
        rgb(22, 22, 24)
    }

    pub fn line() -> Retained<NSColor> {
        rgb(52, 53, 58)
    }

    /// The line around what the mouse is on.
    pub fn bright_line() -> Retained<NSColor> {
        rgb(130, 135, 142)
    }

    pub fn paper() -> Retained<NSColor> {
        rgb(242, 242, 242)
    }

    /// For what is less important. 7.4 to 1 on ink.
    pub fn grey() -> Retained<NSColor> {
        rgb(154, 156, 161)
    }

    /// For what is chosen or switched on, and for nothing else.
    pub fn lime() -> Retained<NSColor> {
        rgb(212, 255, 58)
    }
}

/// How much of the corners is cut off, by the height of the box.
fn corner(height: f64) -> f64 {
    (height * 0.28).clamp(5.0, 12.0)
}

/// A box without its corners at the top left and the bottom right.
fn cut(rect: NSRect, by: f64, flipped: bool) -> Retained<NSBezierPath> {
    let (left, right) = (rect.origin.x, rect.origin.x + rect.size.width);
    let (first, last) = (rect.origin.y, rect.origin.y + rect.size.height);
    // `down` leads from the top to the bottom.
    let (top, bottom, down) = if flipped {
        (first, last, by)
    } else {
        (last, first, -by)
    };
    let path = NSBezierPath::new();
    path.moveToPoint(NSPoint::new(left + by, top));
    for (x, y) in [
        (right, top),
        (right, bottom - down),
        (right - by, bottom),
        (left, bottom),
        (left, top + down),
    ] {
        path.lineToPoint(NSPoint::new(x, y));
    }
    path.closePath();
    path
}

/// Its line lies inside of it.
fn draw(rect: NSRect, flipped: bool, fill: Option<&NSColor>, line: Option<&NSColor>) {
    let by = corner(rect.size.height);
    if let Some(fill) = fill {
        fill.setFill();
        cut(rect, by, flipped).fill();
    }
    if let Some(line) = line {
        line.setStroke();
        let path = cut(inset(rect, 0.5, 0.5), by, flipped);
        path.setLineWidth(1.0);
        path.stroke();
    }
}

fn inset(rect: NSRect, x: f64, y: f64) -> NSRect {
    NSRect::new(
        NSPoint::new(rect.origin.x + x, rect.origin.y + y),
        NSSize::new(
            (rect.size.width - 2.0 * x).max(0.0),
            (rect.size.height - 2.0 * y).max(0.0),
        ),
    )
}

fn styled(text: &str, font: &NSFont, colour: &NSColor) -> Retained<NSAttributedString> {
    // SAFETY: constants that AppKit defines.
    let keys = unsafe { [NSFontAttributeName, NSForegroundColorAttributeName] };
    let look =
        NSDictionary::from_slices::<NSString>(&keys, &[font as &AnyObject, colour as &AnyObject]);
    let new = <NSAttributedString as objc2::AnyThread>::alloc();
    // SAFETY: a font and a colour are what belongs to these keys.
    unsafe {
        NSAttributedString::initWithString_attributes(new, &NSString::from_str(text), Some(&look))
    }
}

/// How wide a text is, in whole points.
pub fn width(text: &str, font: &NSFont) -> f64 {
    styled(text, font, &colour::paper()).size().width.ceil()
}

/// What a [`Chip`] is there for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// One of a few large ones, with a line about it below its name.
    Card,
    /// One of a few in a row.
    Segment,
    /// It does something.
    Action,
    /// On or off.
    Switch,
}

impl Kind {
    pub fn font(self) -> Retained<NSFont> {
        // SAFETY: constants that AppKit defines.
        let (medium, semibold) = unsafe { (NSFontWeightMedium, NSFontWeightSemibold) };
        let weight = if self == Kind::Card { semibold } else { medium };
        NSFont::systemFontOfSize_weight(if self == Kind::Card { 13.0 } else { 12.0 }, weight)
    }
}

/// Of the line below the name.
pub fn detail_font() -> Retained<NSFont> {
    NSFont::systemFontOfSize(11.0)
}

/// Between the edge of a card and its text.
pub const CARD_PAD: f64 = 12.0;
const CARD_HEIGHT: f64 = 54.0;
const CHIP_HEIGHT: f64 = 28.0;
const CHIP_PAD: f64 = 12.0;
const SWITCH: NSSize = NSSize {
    width: 38.0,
    height: 22.0,
};

pub struct Face {
    kind: Kind,
    detail: RefCell<String>,
    /// It was chosen, and something of it was changed since.
    marked: Cell<bool>,
    over: Cell<bool>,
}

define_class!(
    // SAFETY: NSButton may be subclassed, and this class has no Drop.
    #[unsafe(super(NSButton))]
    #[thread_kind = MainThreadOnly]
    #[name = "Bye30FPSChip"]
    #[ivars = Face]
    /// A button of ours. What it can do, with the mouse, keys and VoiceOver, it has from AppKit; only its face is our own.
    pub struct Chip;

    impl Chip {
        #[unsafe(method(drawRect:))]
        fn draw_rect(&self, _: NSRect) {
            self.paint();
        }

        #[unsafe(method(wantsUpdateLayer))]
        fn wants_update_layer(&self) -> bool {
            false
        }

        #[unsafe(method(intrinsicContentSize))]
        fn intrinsic_content_size(&self) -> NSSize {
            self.needs()
        }

        #[unsafe(method(focusRingMaskBounds))]
        fn focus_ring_mask_bounds(&self) -> NSRect {
            self.bounds()
        }

        #[unsafe(method(drawFocusRingMask))]
        fn draw_focus_ring_mask(&self) {
            let bounds = self.bounds();
            cut(bounds, corner(bounds.size.height), self.isFlipped()).fill();
        }

        #[unsafe(method(updateTrackingAreas))]
        fn update_tracking_areas(&self) {
            for area in self.trackingAreas() {
                self.removeTrackingArea(&area);
            }
            let options = NSTrackingAreaOptions::MouseEnteredAndExited
                | NSTrackingAreaOptions::ActiveInActiveApp
                | NSTrackingAreaOptions::InVisibleRect;
            // SAFETY: the owner is this view, which has both methods and outlives its areas.
            let area = unsafe {
                NSTrackingArea::initWithRect_options_owner_userInfo(
                    <NSTrackingArea as objc2::AnyThread>::alloc(),
                    NSRect::ZERO,
                    options,
                    Some(self),
                    None,
                )
            };
            self.addTrackingArea(&area);
            // SAFETY: the class above has this method.
            unsafe { msg_send![super(self), updateTrackingAreas] }
        }

        #[unsafe(method(mouseEntered:))]
        fn mouse_entered(&self, _: &NSEvent) {
            self.ivars().over.set(true);
            self.redraw();
        }

        #[unsafe(method(mouseExited:))]
        fn mouse_exited(&self, _: &NSEvent) {
            self.ivars().over.set(false);
            self.redraw();
        }
    }
);

impl Chip {
    pub fn new(mtm: MainThreadMarker, kind: Kind, title: &str) -> Retained<Chip> {
        let this: Allocated<Self> = Self::alloc(mtm);
        let this = this.set_ivars(Face {
            kind,
            detail: RefCell::default(),
            marked: Cell::default(),
            over: Cell::default(),
        });
        // SAFETY: NSButton's init has this signature.
        let this: Retained<Self> = unsafe { msg_send![super(this), init] };
        // Those of one kind beside each other are one choice for AppKit too.
        this.setButtonType(match kind {
            Kind::Card | Kind::Segment => NSButtonType::Radio,
            Kind::Action => NSButtonType::MomentaryPushIn,
            Kind::Switch => NSButtonType::Switch,
        });
        this.setTitle(&NSString::from_str(title));
        this
    }

    fn redraw(&self) {
        let view: &NSView = self;
        view.setNeedsDisplay(true);
    }

    pub fn detail(&self) -> String {
        self.ivars().detail.borrow().clone()
    }

    pub fn set_detail(&self, detail: &str) {
        if *self.ivars().detail.borrow() != detail {
            self.ivars().detail.replace(detail.to_owned());
            self.setAccessibilityHelp(Some(&NSString::from_str(detail)));
            self.redraw();
        }
    }

    pub fn set_title(&self, title: &str) {
        if self.title().to_string() != title {
            let title = NSString::from_str(title);
            self.setTitle(&title);
            self.setAccessibilityLabel(Some(&title));
            self.invalidateIntrinsicContentSize();
            self.redraw();
        }
    }

    pub fn set_on(&self, on: bool) {
        let state = if on {
            NSControlStateValueOn
        } else {
            NSControlStateValueOff
        };
        if self.state() != state {
            self.setState(state);
            self.redraw();
        }
    }

    pub fn is_on(&self) -> bool {
        self.state() == NSControlStateValueOn
    }

    pub fn set_marked(&self, marked: bool) {
        if self.ivars().marked.replace(marked) != marked {
            self.redraw();
        }
    }

    fn needs(&self) -> NSSize {
        let kind = self.ivars().kind;
        let title = || width(&self.title().to_string(), &kind.font());
        match kind {
            Kind::Switch => SWITCH,
            Kind::Card => {
                let detail = width(&self.detail(), &detail_font());
                NSSize::new(title().max(detail) + 2.0 * CARD_PAD, CARD_HEIGHT)
            }
            Kind::Segment | Kind::Action => NSSize::new(title() + 2.0 * CHIP_PAD, CHIP_HEIGHT),
        }
    }

    fn paint(&self) {
        let Face {
            kind, marked, over, ..
        } = self.ivars();
        let (bounds, flipped) = (self.bounds(), self.isFlipped());
        let (on, usable) = (self.is_on(), self.isEnabled());
        let (over, held) = (over.get() && usable, self.isHighlighted());
        // The preset is what counts most, so only that is filled. Of the small ones there are many.
        let filled = on && *kind != Kind::Segment;
        let line = if marked.get() || held || (on && !filled) {
            colour::lime()
        } else if over {
            colour::bright_line()
        } else {
            colour::line()
        };
        if *kind == Kind::Switch {
            let fill = if on { colour::lime() } else { colour::card() };
            draw(bounds, flipped, Some(&fill), (!on).then_some(&line));
            let knob = bounds.size.height - 8.0;
            let x = if on {
                bounds.size.width - 4.0 - knob
            } else {
                4.0
            };
            let knob = NSRect::new(NSPoint::new(x, 4.0), NSSize::new(knob, knob));
            let fill = if on { colour::ink() } else { colour::grey() };
            draw(knob, flipped, Some(&fill), None);
            return;
        }
        let fill = match kind {
            _ if filled => Some(colour::lime()),
            Kind::Segment if on => Some(colour::lime().colorWithAlphaComponent(0.14)),
            Kind::Segment => None,
            _ => Some(colour::card()),
        };
        // Those of a row have one line around all of them.
        let line = (!filled && (*kind != Kind::Segment || on || over || held)).then_some(line);
        draw(bounds, flipped, fill.as_deref(), line.as_deref());

        let title = match (on, usable) {
            (true, _) if filled => colour::ink(),
            (true, _) => colour::lime(),
            (_, false) => colour::line(),
            _ if *kind == Kind::Segment && !over => colour::grey(),
            _ => colour::paper(),
        };
        let title = styled(&self.title().to_string(), &kind.font(), &title);
        let size = title.size();
        let middle = |height: f64| (bounds.size.height - height) / 2.0;
        if *kind != Kind::Card {
            let x = (bounds.size.width - size.width) / 2.0;
            title.drawAtPoint(NSPoint::new(x, middle(size.height)));
            return;
        }
        let detail = if on { colour::ink() } else { colour::grey() };
        let detail = styled(&self.detail(), &detail_font(), &detail);
        let height = detail.size().height;
        let top = middle(size.height + height + 2.0);
        let (first, second) = if flipped {
            (top, top + size.height + 2.0)
        } else {
            (top + height + 2.0, top)
        };
        title.drawAtPoint(NSPoint::new(CARD_PAD, first));
        detail.drawAtPoint(NSPoint::new(CARD_PAD, second));
    }
}

/// The box on a slider.
const KNOB: NSSize = NSSize {
    width: 10.0,
    height: 16.0,
};

/// What stands behind other things.
pub struct Ground {
    fill: Option<Retained<NSColor>>,
    line: Option<Retained<NSColor>>,
}

define_class!(
    // SAFETY: NSView may be subclassed, and this class has no Drop.
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
    #[name = "Bye30FPSPlate"]
    #[ivars = Ground]
    /// A box with cut corners.
    pub struct Plate;

    impl Plate {
        #[unsafe(method(drawRect:))]
        fn draw_rect(&self, _: NSRect) {
            let Ground { fill, line } = self.ivars();
            draw(
                self.bounds(),
                self.isFlipped(),
                fill.as_deref(),
                line.as_deref(),
            );
        }
    }
);

/// Puts a box around a view, with so much room at the sides and above and below.
pub fn plate(
    mtm: MainThreadMarker,
    inner: &NSView,
    room: (f64, f64),
    fill: Option<Retained<NSColor>>,
    line: Option<Retained<NSColor>>,
) -> Retained<NSView> {
    let this: Allocated<Plate> = Plate::alloc(mtm);
    let this = this.set_ivars(Ground { fill, line });
    // SAFETY: NSView's init has this signature.
    let plate: Retained<Plate> = unsafe { msg_send![super(this), init] };
    plate.setTranslatesAutoresizingMaskIntoConstraints(false);
    let inner = pad(mtm, inner, room.0, room.1);
    plate.addSubview(&inner);
    crate::controls::fill(&inner, &plate);
    Retained::into_super(plate)
}

define_class!(
    // SAFETY: NSSliderCell may be subclassed, and this class has no Drop.
    #[unsafe(super(NSSliderCell))]
    #[thread_kind = MainThreadOnly]
    #[name = "Bye30FPSRail"]
    #[ivars = ()]
    /// Draws a slider as a line with a small box on it. The line is lime up to the box, or from its middle where the middle is
    /// neutral.
    pub struct Rail;

    impl Rail {
        #[unsafe(method(drawBarInside:flipped:))]
        fn draw_bar(&self, rect: NSRect, flipped: bool) {
            let middle = rect.origin.y + rect.size.height / 2.0;
            let bar = |from: f64, to: f64, colour: &NSColor| {
                let (from, to) = (from.min(to), from.max(to));
                colour.setFill();
                NSBezierPath::fillRect(NSRect::new(
                    NSPoint::new(from, middle - 1.0),
                    NSSize::new(to - from, 2.0),
                ));
            };
            let knob = self.knobRectFlipped(flipped);
            // As far as the box goes, which stands in the middle of a wider one.
            let spare = (knob.size.width - KNOB.width) / 2.0;
            let (left, right) = (rect.origin.x, rect.origin.x + rect.size.width);
            let (left, right) = (left + spare, right - spare);
            bar(left, right, &colour::line());
            let at = knob.origin.x + knob.size.width / 2.0;
            let from = if self.minValue() < 0.0 {
                let share = -self.minValue() / (self.maxValue() - self.minValue());
                left + share * (right - left)
            } else {
                left
            };
            bar(from, at, &colour::lime());
        }

        #[unsafe(method(drawKnob:))]
        fn draw_knob(&self, rect: NSRect) {
            let middle = |from: f64, room: f64, size: f64| from + (room - size) / 2.0;
            let size = KNOB;
            let knob = NSRect::new(
                NSPoint::new(
                    middle(rect.origin.x, rect.size.width, size.width),
                    middle(rect.origin.y, rect.size.height, size.height),
                ),
                size,
            );
            draw(knob, true, Some(&colour::paper()), None);
        }
    }
);

impl Rail {
    pub fn new(mtm: MainThreadMarker) -> Retained<Rail> {
        let this: Allocated<Self> = Self::alloc(mtm);
        let this = this.set_ivars(());
        // SAFETY: NSSliderCell's init has this signature.
        unsafe { msg_send![super(this), init] }
    }
}
