//! The item in the menu bar, which stays when the window is closed.

use std::rc::Rc;

use b30_core::settings::{FrameGenMode, OutputFps, Preset, Settings, Signal, Upscale};
use b30_core::source_state::SourceState;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::{AnyThread, MainThreadMarker, MainThreadOnly, sel};
use objc2_app_kit::*;
use objc2_foundation::NSString;

use crate::controls::Handler;
use crate::rows::{preset_advice, preset_promise, preset_text};
use crate::settings_panel::Shared;
use crate::store::Model;
use crate::text::{self, Facts};

/// The icon of the app in one colour, frames with the last one whole, as macOS has it for a menu bar.
const SYMBOL: &str = "play.rectangle.on.rectangle.fill";

/// What the menu asks the window for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wish {
    Open,
    Fullscreen,
    HideControls,
    /// Opens the test picture, or leaves it.
    MotionTest,
    /// The picture as the card sends it beside what is made of it, or the whole again.
    Compare,
    Settings,
    Quit,
}

pub struct MenuBar {
    item: Retained<NSStatusItem>,
    /// Makes the menu when it opens, so nothing has to keep it up to date.
    _filler: Retained<Handler>,
}

impl MenuBar {
    /// `look` brings the facts up to date, which nobody does while nothing shows them.
    pub fn new(
        mtm: MainThreadMarker,
        model: &Rc<Model>,
        facts: &Shared,
        look: impl Fn() + 'static,
        wish: impl Fn(Wish) + 'static,
    ) -> MenuBar {
        let (model, facts, wish) = (model.clone(), facts.clone(), Rc::new(wish));
        let filler = Handler::new(mtm, move |menu| {
            if let Some(menu) = menu.downcast_ref::<NSMenu>() {
                look();
                fill(menu, &model, &facts.borrow(), &wish);
            }
        });
        let menu = NSMenu::new(mtm);
        // Else macOS switches off what it finds no use for.
        menu.setAutoenablesItems(false);
        menu.setDelegate(Some(ProtocolObject::from_ref(&*filler)));
        let item = NSStatusBar::systemStatusBar().statusItemWithLength(NSSquareStatusItemLength);
        if let Some(button) = item.button(mtm) {
            let name = NSString::from_str("Bye30FPS");
            let image = NSImage::imageWithSystemSymbolName_accessibilityDescription(
                &NSString::from_str(SYMBOL),
                Some(&name),
            );
            button.setImage(image.as_deref());
            button.setToolTip(Some(&name));
        }
        item.setMenu(Some(&menu));
        MenuBar {
            item,
            _filler: filler,
        }
    }

    /// Takes it out of the menu bar.
    pub fn remove(&self) {
        NSStatusBar::systemStatusBar().removeStatusItem(&self.item);
    }
}

fn fill<W: Fn(Wish) + 'static>(menu: &NSMenu, model: &Rc<Model>, facts: &Facts, wish: &Rc<W>) {
    let mtm = menu.mtm();
    menu.removeAllItems();
    let settings = model.get();
    let add = |title: &str, on: bool, act: Box<dyn Fn()>| {
        let handler = Handler::new(mtm, move |_| act());
        // SAFETY: the handler has this method, and the item itself keeps it.
        let item = unsafe {
            let item = NSMenuItem::initWithTitle_action_keyEquivalent(
                NSMenuItem::alloc(mtm),
                &NSString::from_str(title),
                Some(sel!(fire:)),
                &NSString::new(),
            );
            item.setTarget(Some(&handler));
            item.setRepresentedObject(Some(&handler));
            item
        };
        if on {
            item.setState(NSControlStateValueOn);
        }
        menu.addItem(&item);
        item
    };
    let header = |title: &str| {
        let title = NSString::from_str(title);
        menu.addItem(&NSMenuItem::sectionHeaderWithTitle(&title, mtm));
    };
    let line = || menu.addItem(&NSMenuItem::separatorItem(mtm));
    // Below what is chosen, if it does nothing or not what it says.
    let explain = |item: &NSMenuItem, on: bool, why: Option<String>| {
        if let Some(why) = why.filter(|_| on) {
            item.setSubtitle(Some(&NSString::from_str(&why)));
        }
    };
    let change = |f: fn(&mut Settings, usize), index: usize| -> Box<dyn Fn()> {
        let model = model.clone();
        Box::new(move || model.change(|s| f(s, index)))
    };
    let wishes = |what: Wish| -> Box<dyn Fn()> {
        let wish = wish.clone();
        Box::new(move || wish(what))
    };

    // First, as they are what most people want.
    header("Preset");
    for (i, preset) in Preset::ALL.iter().enumerate() {
        let on = settings.preset() == Some(*preset);
        let choose = |s: &mut Settings, i: usize| s.apply_preset(Preset::ALL[i]);
        let item = add(preset_text(*preset).title, on, change(choose, i));
        // Chosen, and changed since.
        if !on && settings.chosen_preset() == *preset {
            item.setState(NSControlStateValueMixed);
        }
        let promise = NSString::from_str(&preset_promise(*preset, &settings, facts));
        let badge = NSMenuItemBadge::initWithString(NSMenuItemBadge::alloc(), &promise);
        item.setBadge(Some(&badge));
        let advice = preset_advice(*preset, &settings, facts);
        item.setToolTip(Some(&NSString::from_str(&advice)));
        explain(&item, on, text::smooth_idle(&settings, facts));
    }
    header("Frame Gen");
    for (i, title) in ["Direct", "Smooth"].iter().enumerate() {
        let on = FrameGenMode::ALL[i] == settings.mode;
        let item = add(title, on, change(|s, i| s.mode = FrameGenMode::ALL[i], i));
        explain(&item, on, text::smooth_idle(&settings, facts));
    }
    if text::output_counts(&settings, facts) {
        header("Output");
        for (i, title) in ["60 fps", "120 fps"].iter().enumerate() {
            let on = OutputFps::ALL[i] == settings.output;
            let item = add(title, on, change(|s, i| s.output = OutputFps::ALL[i], i));
            explain(&item, on, text::output_idle(&settings, facts));
        }
    }
    header("AI Upscale");
    for (i, title) in text::UPSCALE.iter().enumerate() {
        let choice = Upscale::ALL[i];
        let on = choice == settings.upscale;
        let item = add(title, on, change(|s, i| s.upscale = Upscale::ALL[i], i));
        item.setToolTip(Some(&NSString::from_str(text::upscale_about(choice))));
        explain(&item, on, text::upscale_idle(&settings, facts));
    }
    header("Resolusi");
    for (i, signal) in Signal::ALL.iter().enumerate() {
        let on = *signal == settings.signal_now() && settings.capture_mode.is_empty();
        let choose = |s: &mut Settings, i: usize| s.choose_signal(Signal::ALL[i]);
        let title = text::signal_title(*signal, &settings, facts);
        let item = add(&title, on, change(choose, i));
        explain(&item, on, text::signal_idle(&settings, facts));
    }
    header("Sumber");
    let [input, ..] = text::status_line(facts);
    let source = match &facts.status.device {
        Some(device) => format!("{}, {input}", device.name),
        None => input,
    };
    add(&source, false, Box::new(|| ())).setEnabled(false);
    line();
    add("Buka Bye30FPS", false, wishes(Wish::Open));
    let full = if facts.fullscreen {
        "Keluar dari Layar Penuh"
    } else {
        "Layar Penuh"
    };
    add(full, false, wishes(Wish::Fullscreen));
    add(
        "Sembunyikan Kontrol",
        facts.hidden,
        wishes(Wish::HideControls),
    );
    let test = add(
        "Tes Gerak",
        facts.testing.is_some(),
        wishes(Wish::MotionTest),
    );
    test.setToolTip(Some(&NSString::from_str(&text::test_hint(facts))));
    let compare = add("Bandingkan", facts.comparing, wishes(Wish::Compare));
    compare.setToolTip(Some(&NSString::from_str(text::COMPARING)));
    compare.setEnabled(facts.comparing || facts.status.state == SourceState::Live);
    add("Setelan\u{2026}", false, wishes(Wish::Settings));
    line();
    add("Keluar dari Bye30FPS", false, wishes(Wish::Quit));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Without it there would be nothing to click on.
    #[test]
    fn macos_has_the_symbol_in_the_menu_bar() {
        let name = NSString::from_str(SYMBOL);
        let image = NSImage::imageWithSystemSymbolName_accessibilityDescription(&name, None);
        assert!(image.is_some_and(|image| image.isTemplate()));
    }
}
