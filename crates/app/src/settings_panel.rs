//! The window with all settings, beside the video: presets, the few that most people want, and all others once they are
//! unfolded. It draws the list in rows.rs.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use b30_core::settings::{Preset, Section, Settings};
use objc2::rc::{Allocated, Retained};
use objc2::{MainThreadMarker, MainThreadOnly, Message, define_class, msg_send};
use objc2_app_kit::*;
use objc2_foundation::{NSPoint, NSRect, NSSize, NSString};

use crate::controls::{
    COLUMN, Choice, Maker, ROW, Text, activate, fill, label, pad, set_enabled, set_hidden,
    set_text, set_tip, set_value, size, stack,
};
use crate::look::{self, Chip, colour, plate};
use crate::rows::{self, Command, Kind, ROWS, Row, preset_text, section_title};
use crate::store::Model;
use crate::text::{self, Facts};

const WIDTH: f64 = 560.0;
/// The simple view fits into this.
const HEIGHT: f64 = 600.0;
/// Around everything.
const MARGIN: f64 = 24.0;
/// Below the buttons of the window.
const TOP: f64 = 36.0;
/// Between a label and its control.
const GAP: f64 = 16.0;
const LIST: f64 = 232.0;
/// Presets beside each other: the upper row is for games with 30 frames per second, the lower one for those with more.
const ACROSS: usize = 3;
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
    Choice(Choice),
    Slider(Retained<NSSlider>, Retained<NSTextField>),
    Switch(Retained<Chip>),
    /// With the values behind the titles.
    List(Retained<NSPopUpButton>, Rc<RefCell<Vec<(String, String)>>>),
    Button(Retained<Chip>),
}

struct RowView {
    row: &'static Row,
    view: Retained<NSView>,
    hint: Retained<NSTextField>,
    control: Control,
}

/// What is folded away until it is wanted.
struct Fold {
    view: Retained<NSView>,
    button: Retained<Chip>,
    open: Cell<bool>,
}

impl Fold {
    fn turn(&self, open: bool) {
        self.open.set(open);
        set_hidden(&self.view, !open);
        self.button.set_title(if open { LESS } else { MORE });
        // Most of it is below the edge of the window, and nothing would seem to happen.
        // SAFETY: a view above another one is one that is held by it.
        let above = unsafe { self.button.superview() };
        let page = above
            .as_ref()
            .and_then(|column| unsafe { column.superview() });
        if let (true, Some(column), Some(page)) = (open, above, page) {
            page.layoutSubtreeIfNeeded();
            let button = column.convertRect_toView(self.button.frame(), Some(&page));
            page.scrollPoint(NSPoint::new(0.0, button.origin.y - TOP));
        }
    }
}

const MORE: &str = "Lanjutan";
const LESS: &str = "Tutup lanjutan";

pub struct SettingsPanel {
    pub window: Retained<NSWindow>,
    _maker: Maker,
    rows: Vec<RowView>,
    /// The groups of those that are folded away, each with its button.
    groups: Vec<(Section, Retained<Chip>)>,
    #[cfg(feature = "measure")]
    fold: Rc<Fold>,
    presets: Choice,
    preset_hint: Retained<NSTextField>,
    now: Retained<NSTextField>,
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
        let window = window(mtm);
        let inner = WIDTH - 2.0 * MARGIN;

        let now = label(mtm, "", Text::Numbers);
        now.setTextColor(Some(&colour::grey()));
        let head = ends(mtm, &wordmark(mtm), &now, inner);

        let titles = Preset::ALL.iter().map(|p| preset_text(*p).title);
        let titles: Vec<_> = titles.collect();
        let changes = model.clone();
        let presets = maker.cards(&titles, "Preset", (ACROSS, inner), move |i| {
            changes.change(|s| s.apply_preset(Preset::ALL[i]));
        });
        let preset_hint = label(mtm, "", Text::Hint);
        preset_hint.setPreferredMaxLayoutWidth(inner);
        size(&preset_hint, Some(inner), None);

        let rows: Vec<RowView> = ROWS
            .iter()
            .map(|row| RowView::new(row, &maker, model, facts, &command))
            .collect();
        let of = |wanted: &dyn Fn(&Row) -> bool| {
            let rows = rows.iter().filter(|view| wanted(view.row));
            let views: Vec<&NSView> = rows.map(|row| &*row.view).collect();
            stack(mtm, COLUMN, 0.0, &views)
        };
        let mut main: Vec<&RowView> = rows.iter().filter(|view| view.row.main.is_some()).collect();
        main.sort_by_key(|view| view.row.main);
        let main: Vec<&NSView> = main.into_iter().map(|row| &*row.view).collect();
        let main = stack(mtm, COLUMN, 0.0, &main);

        let mut groups = Vec::new();
        let sections = stack(mtm, COLUMN, 24.0, &[]);
        for section in Section::ALL {
            let mine = of(&|row| row.main.is_none() && row.section == section);
            if mine.arrangedSubviews().is_empty() {
                continue;
            }
            let title = section_title(section);
            let changes = model.clone();
            let reset = maker.button("Reset", &format!("Reset {title}"), move || {
                changes.change(|s| s.reset(section));
            });
            let head = ends(mtm, &label(mtm, title, Text::Title), &reset, inner);
            let group = stack(mtm, COLUMN, 4.0, &[&head, &mine]);
            sections.addArrangedSubview(&group);
            groups.push((section, reset));
        }
        let fold = Rc::<RefCell<Option<Rc<Fold>>>>::default();
        let turned = fold.clone();
        let button = maker.button(MORE, MORE, move || {
            if let Some(fold) = &*turned.borrow() {
                fold.turn(!fold.open.get());
            }
        });
        let known = Rc::new(Fold {
            view: Retained::into_super(sections),
            button,
            open: Cell::default(),
        });
        known.turn(false);
        fold.replace(Some(known.clone()));

        let column = stack(
            mtm,
            COLUMN,
            12.0,
            &[
                &head,
                &presets.view,
                &preset_hint,
                &main,
                &known.button,
                &known.view,
            ],
        );
        column.setCustomSpacing_afterView(20.0, &head);
        column.setCustomSpacing_afterView(18.0, &preset_hint);
        column.setCustomSpacing_afterView(18.0, &main);
        column.setCustomSpacing_afterView(24.0, &known.button);
        let page = Page::new(mtm);
        page.setTranslatesAutoresizingMaskIntoConstraints(false);
        page.addSubview(&column);
        activate(&[
            column
                .topAnchor()
                .constraintEqualToAnchor_constant(&page.topAnchor(), TOP),
            column
                .leadingAnchor()
                .constraintEqualToAnchor_constant(&page.leadingAnchor(), MARGIN),
            column
                .bottomAnchor()
                .constraintEqualToAnchor_constant(&page.bottomAnchor(), -MARGIN),
        ]);
        size(&page, Some(WIDTH), None);

        let scroll = NSScrollView::new(mtm);
        scroll.setTranslatesAutoresizingMaskIntoConstraints(false);
        scroll.setHasVerticalScroller(true);
        scroll.setDrawsBackground(false);
        scroll.setAutomaticallyAdjustsContentInsets(false);
        scroll.setDocumentView(Some(&page));
        let content = NSView::new(mtm);
        content.addSubview(&scroll);
        fill(&scroll, &content);
        window.setContentView(Some(&content));
        window.recalculateKeyViewLoop();
        SettingsPanel {
            window,
            _maker: maker,
            rows,
            groups,
            #[cfg(feature = "measure")]
            fold: known,
            presets,
            preset_hint,
            now,
        }
    }

    /// Shows what is folded away, or folds it away again.
    #[cfg(feature = "measure")]
    pub fn unfold(&self, open: bool) {
        self.fold.turn(open);
    }

    /// All that can be scrolled to.
    #[cfg(feature = "measure")]
    pub fn page(&self) -> Option<Retained<NSView>> {
        let scroll = self.window.contentView()?.subviews().firstObject()?;
        scroll.downcast_ref::<NSScrollView>()?.documentView()
    }

    /// Shows these values. What is as it was is left alone.
    pub fn refresh(&self, settings: &Settings, facts: &Facts) {
        let [input, rate, delay] = text::status_line(facts);
        let now = [input, rate, delay].into_iter().filter(|t| !t.is_empty());
        set_text(&self.now, &now.collect::<Vec<_>>().join("   "));
        let chosen = settings.chosen_preset();
        let pure = settings.preset().is_some();
        for (chip, &preset) in self.presets.chips.iter().zip(Preset::ALL) {
            chip.set_on(pure && preset == chosen);
            chip.set_marked(!pure && preset == chosen);
            chip.set_detail(&rows::preset_promise(preset, settings, facts));
            let delay = rows::preset_delay(preset, settings, facts);
            set_tip(chip, &format!("Tambahan delay {delay}"));
        }
        set_text(&self.preset_hint, &rows::preset_hint(settings, facts));
        for (section, button) in &self.groups {
            let mut base = settings.clone();
            base.reset(*section);
            // It is only there when it does something.
            set_hidden(button, base == *settings);
        }
        // Those that are folded away too, so that they are right as soon as they are seen.
        for row in &self.rows {
            row.refresh(settings, facts);
        }
    }
}

fn window(mtm: MainThreadMarker) -> Retained<NSWindow> {
    let style = NSWindowStyleMask::Titled
        | NSWindowStyleMask::Closable
        | NSWindowStyleMask::Miniaturizable
        | NSWindowStyleMask::Resizable
        | NSWindowStyleMask::FullSizeContentView;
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
    window.setTitleVisibility(NSWindowTitleVisibility::Hidden);
    window.setTitlebarAppearsTransparent(true);
    window.setBackgroundColor(Some(&colour::ink()));
    // SAFETY: a constant that AppKit defines.
    let dark = NSAppearance::appearanceNamed(unsafe { NSAppearanceNameDarkAqua });
    window.setAppearance(dark.as_deref());
    window.setContentMinSize(NSSize::new(WIDTH, 320.0));
    window.setContentMaxSize(NSSize::new(WIDTH, 2000.0));
    // Over a game in fullscreen too, instead of leaving it.
    window.setCollectionBehavior(
        NSWindowCollectionBehavior::FullScreenAuxiliary
            | NSWindowCollectionBehavior::MoveToActiveSpace,
    );
    window
}

/// The name of the app, with what it is about in the loud colour.
fn wordmark(mtm: MainThreadMarker) -> Retained<NSView> {
    // SAFETY: a constant that AppKit defines.
    let font = NSFont::systemFontOfSize_weight(19.0, unsafe { NSFontWeightSemibold });
    let word = |text: &str, colour: &NSColor| {
        let word = label(mtm, text, Text::Body);
        word.setFont(Some(&font));
        word.setTextColor(Some(colour));
        word
    };
    let fps = word("FPS", &colour::ink());
    let fps = plate(mtm, &fps, (6.0, 1.0), Some(colour::lime()), None);
    let mark = stack(mtm, ROW, 4.0, &[&word("Bye30", &colour::paper()), &fps]);
    Retained::into_super(mark)
}

/// Two things at the ends of a line.
fn ends(mtm: MainThreadMarker, left: &NSView, right: &NSView, width: f64) -> Retained<NSView> {
    let line = NSView::new(mtm);
    line.setTranslatesAutoresizingMaskIntoConstraints(false);
    line.addSubview(left);
    line.addSubview(right);
    size(&line, Some(width), Some(28.0));
    activate(&[
        left.leadingAnchor()
            .constraintEqualToAnchor(&line.leadingAnchor()),
        left.centerYAnchor()
            .constraintEqualToAnchor(&line.centerYAnchor()),
        right
            .trailingAnchor()
            .constraintEqualToAnchor(&line.trailingAnchor()),
        right
            .centerYAnchor()
            .constraintEqualToAnchor(&line.centerYAnchor()),
    ]);
    line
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
                let c = maker.segments(titles, row.label, move |i| {
                    model.change(|s| set(s, i));
                });
                let view = c.view.clone();
                (Control::Choice(c), view)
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
                (Control::Switch(c.clone()), view_of(&c))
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
                c.setBordered(false);
                size(&c, Some(LIST - 16.0), Some(28.0));
                let line = Some(colour::line());
                let view = plate(mtm, &c, (8.0, 0.0), Some(colour::card()), line);
                (Control::List(c, values), view)
            }
            Kind::Button { titles, what, .. } => {
                let command = command.clone();
                let c = maker.button("", row.label, move || command(*what));
                // As wide as the longest, as the text beside it keeps its width.
                let widths = titles
                    .iter()
                    .map(|title| look::width(title, &look::Kind::Action.font()));
                size(&c, Some(widths.fold(0.0, f64::max) + 24.0), None);
                (Control::Button(c.clone()), view_of(&c))
            }
        };
        let hint = label(mtm, "", Text::Hint);
        let name = label(mtm, row.label, Text::Body);
        let inner = WIDTH - 2.0 * MARGIN;
        let left = inner - GAP - view.fittingSize().width.ceil();
        for text in [&name, &hint] {
            text.setPreferredMaxLayoutWidth(left);
        }
        let texts = stack(mtm, COLUMN, 2.0, &[&name, &hint]);
        size(&texts, Some(left), None);
        let line = pad(mtm, &stack(mtm, ROW, GAP, &[&texts, &view]), 0.0, 8.0);
        size(&line, Some(inner), None);
        line.heightAnchor()
            .constraintGreaterThanOrEqualToConstant(44.0)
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
        let hint = self.row.brief(settings, facts);
        set_hidden(&self.hint, hint.is_empty());
        // The rest of it is there for whoever wants to know.
        set_tip(&self.view, &self.row.hint(settings, facts));
        let new_hint = set_text(&self.hint, &hint);
        match (&self.control, &self.row.kind) {
            (Control::Choice(c), Kind::Choice { get, .. }) => {
                c.select(Some(get(settings)));
                if new_hint {
                    c.set_help(&hint);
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
                c.set_on(get(settings, facts));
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
            (
                Control::Button(c),
                Kind::Button {
                    titles, now, can, ..
                },
            ) => {
                c.set_title(titles[now(facts).min(titles.len() - 1)]);
                set_enabled(c, can(facts));
            }
            _ => {}
        }
    }
}

fn view_of(chip: &Chip) -> Retained<NSView> {
    let view: &NSView = chip;
    view.retain()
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
