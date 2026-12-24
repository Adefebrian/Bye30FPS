//! For developers only: does what the user would, for measurements.

use std::io::Write;

use super::*;

/// Does something as the user would, for measurements.
pub fn act(viewer: &Rc<Viewer>, what: &str) {
    match what {
        "hide" | "unhide" => viewer.toggle_hidden(),
        // As if the mouse moved all the time from now on.
        "hover" => {
            let day = Duration::from_secs(86_400);
            viewer.used.set(Instant::now() + day);
            viewer.present();
        }
        // How large the images are, in pixels.
        "size" => {
            let size = viewer.video.ivars().layer.drawableSize();
            _ = writeln!(
                std::io::stdout(),
                "drawable {} x {}",
                size.width,
                size.height
            );
        }
        // As if there were no signal any more, with the input still open.
        "lose" => viewer.show(SourceStatus::default()),
        "statistics" => viewer.switch(Switch::Statistics),
        "compare" => viewer.toggle_compare(),
        // Has Auto measure the card's modes again.
        "search" => viewer.search_modes(),
        "close" => viewer.window.performClose(None),
        "open" => viewer.open(),
        "settings" => viewer.open_settings(),
        "close-settings" => {
            let panel = viewer.panel.borrow().clone();
            if let Some(panel) = panel {
                panel.window.performClose(None);
            }
        }
        // A slider that is dragged for a second.
        "drag" => {
            for i in 0..60 {
                let viewer = viewer.clone();
                let drag = move || viewer.model.change(|s| s.sharpness = 40 + i);
                controls::timer(f64::from(i) / 60.0, false, drag);
            }
        }
        _ => match what.split_once('=') {
            // Any setting, the way it is saved. A preset with all it sets.
            Some(change) => viewer.model.change(|s| {
                let now = s.to_pairs();
                let now = now.iter().map(|(key, value)| (*key, value.as_str()));
                *s = Settings::from_pairs(now.chain([change]));
                if change.0 == "preset" {
                    s.apply_preset(s.chosen);
                }
            }),
            None => _ = writeln!(std::io::stderr(), "cannot do {what}"),
        },
    }
}
