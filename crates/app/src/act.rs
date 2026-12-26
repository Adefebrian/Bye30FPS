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
        // Something small that stays over the picture: macOS then has to put the two together itself.
        "cover" => {
            let mtm = viewer.window.mtm();
            let cover = controls::floating(mtm, &NSView::new(mtm), 0.0, 0.0);
            cover.setTranslatesAutoresizingMaskIntoConstraints(true);
            cover.setFrame(NSRect::new(NSPoint::ZERO, NSSize::new(8.0, 8.0)));
            viewer.content.addSubview(&cover);
        }
        "alone" => viewer.pipeline.compare(what == "compare"),
        // As if there were no signal any more, with the input still open.
        "lose" => viewer.show(SourceStatus::default()),
        "statistics" => viewer.switch(Switch::Statistics),
        // Opens the test picture, or leaves it.
        "motion" => viewer.toggle_test(),
        "compare" => viewer.toggle_compare(),
        "better-signal" => viewer.take_better_signal(),
        // What is said once the signal has been the worse one for a while. In a demo there is none, so an example.
        "offer" => {
            let why = text::better_signal(&viewer.facts.borrow());
            let example = "Sinyal 1080p 120 terkompresi dan tidak lebih mulus untuk game 30 fps. 1080p 60 dikirim tanpa kompresi.";
            viewer.have_to_say(About::Signal, Some(why.as_deref().unwrap_or(example)));
            viewer.say_next();
        }
        "about" => viewer.open_about(),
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
            Some(("chart", width)) => images_of(viewer, width, true),
            Some(("width", width)) => images_of(viewer, width, false),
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

/// Makes the images so many pixels wide from now on, as many for each point down as across, and puts the picture where the panel
/// has whole ones. Shows a chart of single pixels in place of the game, or the game. In fullscreen 3024 is the panel of a MacBook
/// Pro with 14 inches; what the window has by itself is the desktop, which is then scaled to that.
fn images_of(viewer: &Rc<Viewer>, width: &str, chart: bool) {
    let Some(w) = width
        .parse::<u32>()
        .ok()
        .filter(|w| (64..=8192).contains(w) && w % 2 == 0)
    else {
        _ = writeln!(std::io::stderr(), "cannot make images {width} pixels wide");
        return;
    };
    let room = viewer.content.bounds().size;
    let on_screen = viewer.window.convertRectToScreen(
        viewer
            .content
            .convertRect_toView(viewer.content.bounds(), None),
    );
    let Some(screen) = viewer.window.screen().map(|screen| screen.frame()) else {
        return;
    };
    let above = screen.max().y - on_screen.max().y;
    let ([top, height], h) = whole_rows(f64::from(w) / room.width, above, room.height);
    viewer.video.setFrame(NSRect::new(
        NSPoint::new(0.0, room.height - top - height),
        NSSize::new(room.width, height),
    ));
    if chart {
        // Nothing may touch its pixels.
        viewer.model.change(|s| {
            (s.brightness, s.contrast, s.saturation, s.gamma) = (0, 0, 0, 0);
            s.sharpness = 0;
        });
    }
    match viewer.pipeline.show_chart((w, h), chart) {
        Ok(()) => {
            _ = writeln!(
                std::io::stdout(),
                "images {w} x {h}, {top:.3} points below the top of the window"
            )
        }
        Err(error) => _ = writeln!(std::io::stderr(), "no chart: {error}"),
    }
}

/// For something `height` points high that begins `above` points below the top of the screen: where in it, and how high, the
/// largest part is that has whole and evenly many rows, if each point has `rows` of them. And how many those are.
fn whole_rows(rows: f64, above: f64, height: f64) -> ([f64; 2], u32) {
    // An edge that is whole but for the arithmetic is whole.
    let first = (above * rows - 1e-6).ceil();
    let last = ((above + height) * rows + 1e-6).floor();
    let count = (last - first).max(2.0) as u32 & !1;
    ([first / rows - above, f64::from(count) / rows], count)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_picture_is_put_on_whole_rows_of_the_panel() {
        // The desktop of a MacBook Pro with 14 inches in fullscreen, below the camera: all of it.
        assert_eq!(whole_rows(2.0, 39.0, 1130.0), ([0.0, 1130.0], 2260));
        // Its panel has 1.68 pixels for each point.
        let ([top, height], count) = whole_rows(1.68, 39.0, 1130.0);
        assert_eq!(count, 1896);
        let first = (39.0 + top) * 1.68;
        assert!((first - 66.0).abs() < 1e-9 && (height * 1.68 - 1896.0).abs() < 1e-9);
        assert!(top > 0.0 && top + height <= 1130.0);
        // Where it begins with a whole one already.
        assert_eq!(whole_rows(1.68, 50.0, 100.0), ([0.0, 100.0], 168));
    }
}
