//! The window with all settings, beside the video. It draws the list in rows.rs.

use std::cell::RefCell;
use std::rc::Rc;

use b30_core::settings::{Preset, Section, Settings};
use objc2::rc::{Allocated, Retained};
use objc2::{MainThreadMarker, MainThreadOnly, define_class, msg_send};
use objc2_app_kit::*;
use objc2_foundation::{NSPoint, NSRect, NSSize, NSString};

use crate::controls::{
    COLUMN, Maker, ROW, Text, activate, label, pad, select, set_enabled, set_hidden, set_text,
    set_value, size, stack,
};
use crate::rows::{self, Command, Kind, PRESETS, ROWS, Row, preset_text, section_title};
use crate::store::Model;
use crate::text::Facts;

const WIDTH: f64 = 560.0;
const HEIGHT: f64 = 720.0;
/// Around the groups, and inside them.
const MARGIN: f64 = 20.0;
const PADDING: f64 = 14.0;
/// Between a label and its control.
const GAP: f64 = 16.0;
const LIST: f64 = 240.0;
const SLIDER: f64 = 180.0;
/// Room for "+150 ms".
const VALUE: f64 = 52.0;

define_class!(
    // SAFETY: NSView may be subclassed, and this class has no Drop.
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
    #[name = "Bye30FPSPage"]
    #[ivars = ()]
    /// Begins at the top, as pages do.
    struct Page;

    impl Page {
        #[unsafe(method(isFlipped))]
        fn is_flipped(&self) -> bool {
            true
        }
    }
);

impl Page {
    fn new(mtm: MainThreadMarker) -> Retained<Self> {
        let this: Allocated<Self> = Self::alloc(mtm);
        let this = this.set_ivars(());
        // SAFETY: NSView's init has this signature.
        unsafe { msg_send![super(this), init] }
    }
}

/// What the panel shows at the moment, which its actions need as well.
pub type Shared = Rc<RefCell<Facts>>;

enum Control {
    Choice(Retained<NSSegmentedControl>),
    Slider(Retained<NSSlider>, Retained<NSTextField>),
    Switch(Retained<NSSwitch>),
    /// With the values behind the titles.
    List(Retained<NSPopUpButton>, Rc<RefCell<Vec<(String, String)>>>),
    Button(Retained<NSButton>),
}

struct RowView {
    row: &'static Row,
    view: Retained<NSView>,
    hint: Retained<NSTextField>,
    control: Control,
}

pub struct SettingsPanel {
    pub window: Retained<NSWindow>,
    _maker: Maker,
    rows: Vec<RowView>,
    resets: Vec<(Section, Retained<NSButton>)>,
    /// Three at a time, and one of all is selected.
    presets: Vec<([Preset; 3], Retained<NSSegmentedControl>)>,
    preset_hint: Retained<NSTextField>,
}

impl SettingsPanel {
    pub fn new(
        mtm: MainThreadMarker,
        model: &Rc<Model>,
        facts: &Shared,
        command: impl Fn(Command) + 'static,
    ) -> SettingsPanel {
        let maker = Maker::new(mtm);
        let command: Rc<dyn Fn(Command)> = Rc::new(command);
        let style = NSWindowStyleMask::Titled
            | NSWindowStyleMask::Closable
            | NSWindowStyleMask::Miniaturizable
            | NSWindowStyleMask::Resizable;
        // SAFETY: a plain window; it is not released on closing, because we hold it.
        let window = unsafe {
            let window = NSWindow::initWithContentRect_styleMask_backing_defer(
                NSWindow::alloc(mtm),
                NSRect::new(NSPoint::ZERO, NSSize::new(WIDTH, HEIGHT)),
                style,
                NSBackingStoreType::Buffered,
                false,
            );
            window.setReleasedWhenClosed(false);
            window
        };
        window.setTitle(&NSString::from_str("Setelan"));
        window.setContentMinSize(NSSize::new(WIDTH, 320.0));
        window.setContentMaxSize(NSSize::new(WIDTH, 2000.0));
        // Over a game in fullscreen too, instead of leaving it.
        window.setCollectionBehavior(
            NSWindowCollectionBehavior::FullScreenAuxiliary
                | NSWindowCollectionBehavior::MoveToActiveSpace,
        );

        // Presets stay in sight.
        let (mut presets, mut lines) = (Vec::new(), Vec::<Retained<NSView>>::new());
        for (group, choices) in PRESETS {
            let name = format!("Preset {}", group.to_lowercase());
            let title = label(mtm, &name, Text::Title);
            lines.push(Retained::into_super(Retained::into_super(title)));
            for &choices in choices {
                let titles = choices.map(|preset| preset_text(preset).title);
                let changes = model.clone();
                let line = maker.segments(&titles, &name, NSControlSize::Large, move |i| {
                    changes.change(|s| s.apply_preset(choices[i]));
                });
                line.setSegmentDistribution(NSSegmentDistribution::FillEqually);
                size(&line, Some(WIDTH - 2.0 * MARGIN), None);
                lines.push(Retained::into_super(Retained::into_super(line.clone())));
                presets.push((choices, line));
            }
        }
        let preset_hint = label(mtm, "", Text::Hint);
        preset_hint.setPreferredMaxLayoutWidth(WIDTH - 2.0 * MARGIN);
        let mut views: Vec<&NSView> = lines.iter().map(|line| &**line).collect();
        views.push(&preset_hint);
        let top = stack(mtm, COLUMN, 8.0, &views);
        let top = pad(mtm, &top, MARGIN, 14.0);

        let (mut rows, mut resets, mut groups) = (Vec::new(), Vec::new(), Vec::new());
        for section in Section::ALL {
            let mine: Vec<RowView> = ROWS
                .iter()
                .filter(|row| row.section == section)
                .map(|row| RowView::new(row, &maker, model, facts, &command))
                .collect();
            let (group, reset) = group(&maker, section, &mine, model);
            groups.push(group);
            resets.push((section, reset));
            rows.extend(mine);
        }
        let views: Vec<&NSView> = groups.iter().map(|g| &**g).collect();
        let column = pad(mtm, &stack(mtm, COLUMN, 20.0, &views), MARGIN, 8.0);
        let page = Page::new(mtm);
        page.setTranslatesAutoresizingMaskIntoConstraints(false);
        page.addSubview(&column);
        fill(&column, &page);
        size(&page, Some(WIDTH), None);

        let scroll = NSScrollView::new(mtm);
        scroll.setTranslatesAutoresizingMaskIntoConstraints(false);
        scroll.setHasVerticalScroller(true);
        scroll.setDrawsBackground(false);
        scroll.setDocumentView(Some(&page));
        let content = NSView::new(mtm);
        content.addSubview(&top);
        content.addSubview(&scroll);
        activate(&[
            top.topAnchor()
                .constraintEqualToAnchor(&content.topAnchor()),
            top.leadingAnchor()
                .constraintEqualToAnchor(&content.leadingAnchor()),
            top.trailingAnchor()
                .constraintEqualToAnchor(&content.trailingAnchor()),
            scroll
                .topAnchor()
                .constraintEqualToAnchor(&top.bottomAnchor()),
            scroll
                .leadingAnchor()
                .constraintEqualToAnchor(&content.leadingAnchor()),
            scroll
                .trailingAnchor()
                .constraintEqualToAnchor(&content.trailingAnchor()),
            scroll
                .bottomAnchor()
                .constraintEqualToAnchor(&content.bottomAnchor()),
        ]);
        window.setContentView(Some(&content));
        window.recalculateKeyViewLoop();
        SettingsPanel {
            window,
            _maker: maker,
            rows,
            resets,
            presets,
            preset_hint,
        }
    }

    /// Shows these values. What is as it was is left alone.
    pub fn refresh(&self, settings: &Settings, facts: &Facts) {
        for (choices, line) in &self.presets {
            let at = choices.iter().position(|p| settings.preset() == Some(*p));
            select(line, at);
            for (preset, i) in choices.iter().zip(0..) {
                let delay = rows::preset_delay(*preset, settings, facts);
                let tip = NSString::from_str(&format!("Tambahan delay {delay}"));
                if line.toolTipForSegment(i).as_deref() != Some(&*tip) {
                    line.setToolTip_forSegment(Some(&tip), i);
                }
            }
        }
        set_text(&self.preset_hint, &rows::preset_hint(settings, facts));
        for (section, button) in &self.resets {
            let mut base = settings.clone();
            base.reset(*section);
            set_enabled(button, base != *settings);
        }
        for row in &self.rows {
            row.refresh(settings, facts);
        }
    }
}

/// `inner` fills `outer`.
fn fill(inner: &NSView, outer: &NSView) {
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

/// The rows of a section on a plain ground, with its name and a reset above.
fn group(
    maker: &Maker,
    section: Section,
    rows: &[RowView],
    model: &Rc<Model>,
) -> (Retained<NSView>, Retained<NSButton>) {
    let mtm = maker.mtm;
    let title = section_title(section);
    let changes = model.clone();
    let reset = maker.button("Reset", &format!("Reset {title}"), move || {
        changes.change(|s| s.reset(section));
    });
    reset.setControlSize(NSControlSize::Small);
    let name = label(mtm, title, Text::Title);
    let head = NSView::new(mtm);
    head.setTranslatesAutoresizingMaskIntoConstraints(false);
    head.addSubview(&name);
    head.addSubview(&reset);
    let width = WIDTH - 2.0 * MARGIN;
    size(&head, Some(width), Some(24.0));
    activate(&[
        name.leadingAnchor()
            .constraintEqualToAnchor(&head.leadingAnchor()),
        name.centerYAnchor()
            .constraintEqualToAnchor(&head.centerYAnchor()),
        reset
            .trailingAnchor()
            .constraintEqualToAnchor(&head.trailingAnchor()),
        reset
            .centerYAnchor()
            .constraintEqualToAnchor(&head.centerYAnchor()),
    ]);

    let views: Vec<&NSView> = rows.iter().map(|row| &*row.view).collect();
    let column = pad(mtm, &stack(mtm, COLUMN, 0.0, &views), PADDING, 6.0);
    let ground = NSBox::new(mtm);
    ground.setBoxType(NSBoxType::Custom);
    ground.setTitlePosition(NSTitlePosition::NoTitle);
    ground.setBorderWidth(0.0);
    ground.setCornerRadius(10.0);
    ground.setFillColor(&NSColor::quaternarySystemFillColor());
    ground.setTranslatesAutoresizingMaskIntoConstraints(false);
    ground.addSubview(&column);
    fill(&column, &ground);
    size(&ground, Some(width), None);
    let group = stack(mtm, COLUMN, 6.0, &[&head, &ground]);
    (Retained::into_super(group), reset)
}

impl RowView {
    fn new(
        row: &'static Row,
        maker: &Maker,
        model: &Rc<Model>,
        facts: &Shared,
        command: &Rc<dyn Fn(Command)>,
    ) -> RowView {
        let mtm = maker.mtm;
        let model = model.clone();
        let (control, view): (Control, Retained<NSView>) = match &row.kind {
            Kind::Choice { titles, set, .. } => {
                let c = maker.segments(titles, row.label, NSControlSize::Regular, move |i| {
                    model.change(|s| set(s, i));
                });
                (
                    Control::Choice(c.clone()),
                    Retained::into_super(Retained::into_super(c)),
                )
            }
            Kind::Slider { range, set, .. } => {
                let slider = maker.slider(*range, row.label, move |value| {
                    model.change(|s| set(s, value));
                });
                size(&slider, Some(SLIDER), None);
                let value = label(mtm, "", Text::Numbers);
                value.setAlignment(NSTextAlignment::Right);
                size(&value, Some(VALUE), None);
                // The slider says it already.
                value.setAccessibilityElement(false);
                let both = stack(mtm, ROW, 8.0, &[&slider, &value]);
                (Control::Slider(slider, value), Retained::into_super(both))
            }
            Kind::Switch { set, .. } => {
                let facts = facts.clone();
                let c = maker.switch(row.label, move |on| {
                    // Not borrowed during the change, which tells everybody.
                    let now = facts.borrow().clone();
                    model.change(|s| set(s, &now, on));
                });
                (
                    Control::Switch(c.clone()),
                    Retained::into_super(Retained::into_super(c)),
                )
            }
            Kind::List { set, .. } => {
                let values = Rc::<RefCell<Vec<(String, String)>>>::default();
                let known = values.clone();
                let c = maker.list(row.label, move |i| {
                    let value = known.borrow().get(i).map(|(_, value)| value.clone());
                    if let Some(value) = value {
                        model.change(|s| set(s, &value));
                    }
                });
                size(&c, Some(LIST), None);
                let view: Retained<NSView> =
                    Retained::into_super(Retained::into_super(Retained::into_super(c.clone())));
                (Control::List(c, values), view)
            }
            Kind::Button(title, what, _) => {
                let command = command.clone();
                let c = maker.button(title, row.label, move || command(*what));
                (
                    Control::Button(c.clone()),
                    Retained::into_super(Retained::into_super(c)),
                )
            }
        };
        let hint = label(mtm, "", Text::Hint);
        let name = label(mtm, row.label, Text::Body);
        let inner = WIDTH - 2.0 * (MARGIN + PADDING);
        let left = inner - GAP - view.fittingSize().width.ceil();
        for text in [&name, &hint] {
            text.setPreferredMaxLayoutWidth(left);
        }
        let texts = stack(mtm, COLUMN, 2.0, &[&name, &hint]);
        size(&texts, Some(left), None);
        let line = pad(mtm, &stack(mtm, ROW, GAP, &[&texts, &view]), 0.0, 7.0);
        size(&line, Some(inner), None);
        line.heightAnchor()
            .constraintGreaterThanOrEqualToConstant(36.0)
            .setActive(true);
        RowView {
            row,
            view: line,
            hint,
            control,
        }
    }

    fn refresh(&self, settings: &Settings, facts: &Facts) {
        let shown = (self.row.shown)(settings, facts);
        set_hidden(&self.view, !shown);
        if !shown {
            return;
        }
        let hint = self.row.hint(settings, facts);
        set_hidden(&self.hint, hint.is_empty());
        let new_hint = set_text(&self.hint, &hint);
        match (&self.control, &self.row.kind) {
            (Control::Choice(c), Kind::Choice { get, .. }) => {
                select(c, Some(get(settings)));
                if new_hint {
                    c.setAccessibilityHelp(Some(&NSString::from_str(&hint)));
                }
            }
            (
                Control::Slider(c, value),
                Kind::Slider {
                    get, unit, range, ..
                },
            ) => {
                let at = get(settings);
                set_value(c, at.into());
                // Where the middle is neutral, more has a sign.
                let text = if range.0 < 0 {
                    format!("{at:+}{unit}").replace("+0", "0")
                } else {
                    format!("{at}{unit}")
                };
                if set_text(value, &text) {
                    c.setAccessibilityValueDescription(Some(&NSString::from_str(&text)));
                }
            }
            (Control::Switch(c), Kind::Switch { get, .. }) => {
                let state = if get(settings, facts) {
                    NSControlStateValueOn
                } else {
                    NSControlStateValueOff
                };
                if c.state() != state {
                    c.setState(state);
                }
            }
            (Control::List(c, values), Kind::List { get, items, .. }) => {
                let items = items(settings, facts);
                if *values.borrow() != items {
                    fill_list(c, &items);
                    values.replace(items);
                }
                let at = values.borrow().iter().position(|(_, v)| v == get(settings));
                let at = at.map_or(-1, |at| at as isize);
                if c.indexOfSelectedItem() != at {
                    c.selectItemAtIndex(at);
                }
            }
            (Control::Button(c), Kind::Button(.., can)) => set_enabled(c, can(facts)),
            _ => {}
        }
    }
}

/// Directly into the menu: the button itself leaves out what has the same title.
fn fill_list(list: &NSPopUpButton, items: &[(String, String)]) {
    let Some(menu) = list.menu() else {
        return;
    };
    menu.removeAllItems();
    for (title, _) in items {
        let item = NSMenuItem::new(list.mtm());
        item.setTitle(&NSString::from_str(title));
        menu.addItem(&item);
    }
}
