//! For developers only: draws the controls into pictures, without a window on the screen, a card or a sound.

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;
use std::time::Instant;

use b30_core::cadence::ContentRate;
use b30_core::settings::{Preset, Settings};
use b30_core::source_state::SourceState;
use b30_media::{
    CaptureMode, DeviceInfo, DeviceKind, FrameGenEngine, Headroom, Levels, SMOOTH_PIXELS,
    SoundState, SourceStatus, Stats,
};
use objc2::rc::Retained;
use objc2::{MainThreadMarker, MainThreadOnly};
use objc2_app_kit::*;
use objc2_foundation::{NSDictionary, NSPoint, NSRect, NSSize};

use crate::bar::{Bar, Note};
use crate::controls::{Maker, fill, size};
use crate::figures::Figures;
use crate::look::{colour, plate};
use crate::settings_panel::SettingsPanel;
use crate::store::Model;
use crate::text::{Facts, Smooth};

/// A card like the one that this app was made with, and a game at 30.
fn facts(settings: &Settings) -> Facts {
    let mode = |width, height, fps, compressed| CaptureMode {
        width,
        height,
        fps,
        fourcc: u32::from_be_bytes(*b"420v"),
        compressed,
    };
    let modes = vec![
        mode(3840, 2160, 60.0, true),
        mode(2560, 1440, 120.0, true),
        mode(2560, 1440, 60.0, true),
        mode(1920, 1080, 120.0, false),
        mode(1920, 1080, 60.0, false),
    ];
    let wanted = crate::feed::asked(settings, SMOOTH_PIXELS).1.wanted();
    let now = modes
        .iter()
        .find(|m| wanted == Some((m.width, m.height, m.nominal_fps())))
        .copied()
        .unwrap_or(modes[0]);
    let device = DeviceInfo {
        id: "0x1".to_owned(),
        name: "USB Video".to_owned(),
        model: "Model".to_owned(),
        kind: DeviceKind::Card,
        modes,
    };
    let smooth = settings.mode == b30_core::settings::FrameGenMode::Smooth;
    Facts {
        devices: vec![device.clone()],
        status: SourceStatus {
            state: SourceState::Live,
            device: Some(device),
            mode: Some(now),
            wanted,
            frame_size: Some((now.width, now.height)),
            ..Default::default()
        },
        sound: SoundState::On,
        stats: Stats {
            content: ContentRate::F30,
            out_fps: if smooth { 60.0 } else { 30.0 },
            ..Default::default()
        },
        figures: Figures {
            at: Some(Instant::now()),
            game_fps: Some(30.0),
            still: false,
            out_fps: if smooth { 60.0 } else { 30.0 },
            made_fps: if smooth { 30.0 } else { 0.0 },
            delay_ms: Some(54.0),
        },
        display_hz: 120,
        room: (3600, 2338),
        headroom: Headroom {
            now: 2.0,
            most: 16.0,
        },
        smooth: Smooth {
            most_pixels: SMOOTH_PIXELS,
            engine: FrameGenEngine::Apple,
        },
        levels: Some(Levels::Squeezed),
        slow_panel: true,
        ..Default::default()
    }
}

fn save(view: &NSView, path: &Path) -> Result<(), String> {
    view.layoutSubtreeIfNeeded();
    let bounds = view.bounds();
    let picture = view
        .bitmapImageRepForCachingDisplayInRect(bounds)
        .ok_or("no picture")?;
    // What the window draws below its content is not in it.
    let on = NSGraphicsContext::graphicsContextWithBitmapImageRep(&picture).ok_or("no context")?;
    NSGraphicsContext::saveGraphicsState_class();
    NSGraphicsContext::setCurrentContext(Some(&on));
    colour::ink().setFill();
    NSBezierPath::fillRect(bounds);
    NSGraphicsContext::restoreGraphicsState_class();
    view.cacheDisplayInRect_toBitmapImageRep(bounds, &picture);
    // SAFETY: a PNG needs no properties.
    let png = unsafe {
        picture.representationUsingType_properties(NSBitmapImageFileType::PNG, &NSDictionary::new())
    };
    let png = png.ok_or("no PNG")?;
    std::fs::write(path, png.to_vec()).map_err(|error| error.to_string())
}

/// All texts that are cut off, and all controls that lie on each other.
fn faults(view: &NSView, found: &mut Vec<String>) {
    let inner = view.subviews();
    for part in &inner {
        if part.isHidden() {
            continue;
        }
        if let Some(text) = part.downcast_ref::<NSTextField>() {
            let (needs, has) = (text.intrinsicContentSize(), text.bounds().size);
            if needs.width > has.width + 1.0 || needs.height > has.height + 1.0 {
                found.push(format!(
                    "cut off: {} {needs:?} in {has:?}",
                    text.stringValue()
                ));
            }
        }
        if let Some(chip) = part.downcast_ref::<crate::look::Chip>() {
            let (needs, has) = (chip.intrinsicContentSize(), chip.bounds().size);
            if needs.width > has.width + 1.0 || needs.height > has.height + 1.0 {
                found.push(format!("cut off: {} {needs:?} in {has:?}", chip.title()));
            }
        }
        faults(&part, found);
    }
    let inner: Vec<_> = inner.iter().filter(|part| !part.isHidden()).collect();
    for (i, one) in inner.iter().enumerate() {
        for other in &inner[i + 1..] {
            let (a, b) = (one.frame(), other.frame());
            let across = a.max().x.min(b.max().x) - a.origin.x.max(b.origin.x);
            let down = a.max().y.min(b.max().y) - a.origin.y.max(b.origin.y);
            let stacked = view.downcast_ref::<NSStackView>().is_some();
            if stacked && across > 1.0 && down > 1.0 {
                found.push(format!("on each other: {a:?} and {b:?}"));
            }
        }
    }
}

/// The panel with each preset, changed by hand and unfolded, and the bar over a bright and a dark game.
pub fn draw(mtm: MainThreadMarker, folder: &Path, saved: &Settings) -> Result<(), String> {
    let mut all = vec![("saved".to_owned(), saved.clone(), false)];
    for preset in Preset::ALL {
        let mut settings = Settings::default();
        settings.apply_preset(*preset);
        all.push((preset.as_str().to_owned(), settings, false));
    }
    let mut by_hand = Settings::default();
    by_hand.apply_preset(Preset::Balapan);
    (by_hand.reserve, by_hand.gamma) = (1, 12);
    by_hand.limit = b30_core::settings::MotionLimit::Rendah;
    all.push(("unfolded".to_owned(), by_hand, true));
    for (name, settings, unfold) in &all {
        let model = Model::new(settings.clone(), None);
        let facts = Rc::new(RefCell::new(facts(settings)));
        let panel = SettingsPanel::new(mtm, &model, &facts, |_| {});
        panel.unfold(*unfold);
        panel.refresh(settings, &facts.borrow());
        let content = panel.window.contentView().ok_or("no content")?;
        content.layoutSubtreeIfNeeded();
        let page = panel.page().ok_or("no page")?;
        let mut found = Vec::new();
        faults(&page, &mut found);
        println!(
            "{name}: {} points high {found:#?}",
            page.frame().size.height
        );
        if *unfold {
            let mut size = panel.window.frame().size;
            size.height = page.frame().size.height;
            panel.window.setContentMaxSize(NSSize::new(size.width, 1e4));
            panel.window.setContentSize(size);
        }
        save(&content, &folder.join(format!("panel-{name}.png")))?;
    }
    for (name, ground) in [
        ("bright", NSColor::whiteColor()),
        ("dark", NSColor::blackColor()),
    ] {
        let settings = &all[3].1;
        let model = Model::new(settings.clone(), None);
        let facts = facts(settings);
        let window = plain_window(mtm);
        let view = window.contentView().ok_or("no content")?;
        let ground = plate(mtm, &NSView::new(mtm), (0.0, 0.0), Some(ground), None);
        view.addSubview(&ground);
        fill(&ground, &view);
        size(&ground, Some(960.0), Some(300.0));
        let bar = Bar::new(Maker::new(mtm), &model, |_| {});
        bar.refresh(settings, &facts);
        bar.show(true, &view);
        // It would come in slowly, and nothing runs here.
        for part in &view.subviews() {
            part.setAlphaValue(1.0);
        }
        let note = Note::default();
        note.show("Game sudah 60 fps, jadi tampil apa adanya.", None, &view);
        let mut found = Vec::new();
        view.layoutSubtreeIfNeeded();
        faults(&view, &mut found);
        println!("bar {name}: {found:#?}");
        save(&view, &folder.join(format!("bar-{name}.png")))?;
    }
    Ok(())
}

/// Without one nothing in a view is laid out. It is never shown.
fn plain_window(mtm: MainThreadMarker) -> Retained<NSWindow> {
    let frame = NSRect::new(NSPoint::ZERO, NSSize::new(960.0, 300.0));
    // SAFETY: a plain window; it is not released on closing, because we hold it.
    let window = unsafe {
        let window = NSWindow::initWithContentRect_styleMask_backing_defer(
            NSWindow::alloc(mtm),
            frame,
            NSWindowStyleMask::Borderless,
            NSBackingStoreType::Buffered,
            false,
        );
        window.setReleasedWhenClosed(false);
        window
    };
    // SAFETY: a constant that AppKit defines.
    let dark = NSAppearance::appearanceNamed(unsafe { NSAppearanceNameDarkAqua });
    window.setAppearance(dark.as_deref());
    window
}
