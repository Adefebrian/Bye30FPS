use b30_core::cadence::Change;

use super::*;
use crate::CaptureMode;
use crate::capture::Eyes;

const W: usize = 640;
const H: usize = 352;
/// A minute of frames.
const MINUTE: u32 = 3600;

/// What the console sends, how it is packed, and what macOS makes of it.
#[derive(Clone, Copy, PartialEq)]
enum Way {
    /// As it is.
    Plain,
    /// MJPEG with the console's levels in it, as the UHC08 sends it.
    Squeezed,
    /// MJPEG as it is meant to be. The steps of the compression are the same.
    Right,
}

/// The steps that the UHC08 rounds the luma of its MJPEG to, measured on real frames.
const STEPS: [[u8; 8]; 8] = [
    [2, 4, 5, 6, 8, 8, 9, 10],
    [4, 4, 6, 7, 8, 9, 10, 11],
    [5, 6, 8, 8, 9, 10, 10, 11],
    [6, 6, 8, 8, 9, 10, 11, 12],
    [6, 8, 8, 9, 10, 11, 12, 14],
    [8, 8, 9, 10, 11, 12, 14, 17],
    [8, 8, 9, 10, 12, 14, 17, 21],
    [8, 9, 10, 12, 14, 17, 21, 25],
];

/// Rounds a picture as MJPEG does.
fn compressed(luma: &mut [f64]) {
    let wave = |u: usize, x: usize| {
        let scale: f64 = if u == 0 { 0.125_f64.sqrt() } else { 0.5 };
        scale * ((2 * x + 1) as f64 * u as f64 * std::f64::consts::PI / 16.0).cos()
    };
    let waves: [[f64; 8]; 8] = std::array::from_fn(|u| std::array::from_fn(|x| wave(u, x)));
    for top in (0..H).step_by(8) {
        for left in (0..W).step_by(8) {
            let mut block = [[0.0; 8]; 8];
            for (u, row) in block.iter_mut().enumerate() {
                for (v, value) in row.iter_mut().enumerate() {
                    for y in 0..8 {
                        for x in 0..8 {
                            *value += waves[u][y] * waves[v][x] * luma[(top + y) * W + left + x];
                        }
                    }
                    let step = f64::from(STEPS[u][v]);
                    *value = (*value / step).round() * step;
                }
            }
            for y in 0..8 {
                for x in 0..8 {
                    let mut value = 0.0;
                    for (u, row) in block.iter().enumerate() {
                        for (v, part) in row.iter().enumerate() {
                            value += waves[u][y] * waves[v][x] * part;
                        }
                    }
                    luma[(top + y) * W + left + x] = value.round().clamp(0.0, 255.0);
                }
            }
        }
    }
}

/// A frame of a picture given as luma of the console, 16 to 235, and what the change meter says about its levels. It moves.
fn arrives(way: Way, picture: impl Fn(usize, usize) -> u8) -> (Frame, FrameSample) {
    let bytes = sent(way, picture);
    let luma = &bytes[..W * H];
    let (lowest, highest) = (*luma.iter().min().unwrap(), *luma.iter().max().unwrap());
    let frame = Frame::from_nv12(W as u32, H as u32, &bytes, 0, 0).unwrap();
    (frame, sample(lowest, highest))
}

/// The same for a frame in which nothing is new.
fn still((frame, mut sample): (Frame, FrameSample)) -> (Frame, FrameSample) {
    sample.change.changed = Some(0.0);
    (frame, sample)
}

/// The same for the first frame of another picture.
fn cut((frame, sample): &(Frame, FrameSample)) -> (Frame, FrameSample) {
    let change = Change {
        strength: 1e9,
        changed: Some(1.0),
    };
    (frame.clone(), FrameSample { change, ..*sample })
}

fn sent(way: Way, picture: impl Fn(usize, usize) -> u8) -> Vec<u8> {
    let mut luma: Vec<f64> = (0..W * H)
        .map(|i| f64::from(picture(i % W, i / W)))
        .collect();
    match way {
        Way::Plain => {}
        Way::Squeezed => {
            compressed(&mut luma);
            luma.iter_mut()
                .for_each(|y| *y = (16.0 + *y * 219.0 / 255.0).round());
        }
        Way::Right => {
            luma.iter_mut()
                .for_each(|y| *y = ((*y - 16.0) * 255.0 / 219.0).round());
            compressed(&mut luma);
            luma.iter_mut()
                .for_each(|y| *y = (16.0 + *y * 219.0 / 255.0).round());
        }
    }
    let mut bytes: Vec<u8> = luma.iter().map(|y| *y as u8).collect();
    bytes.resize(W * H * 3 / 2, 128);
    bytes
}

fn sample(lowest: u8, highest: u8) -> FrameSample {
    FrameSample {
        change: Change {
            strength: 0.0,
            changed: Some(0.5),
        },
        luma: 0.0,
        lowest,
        highest,
        black: false,
        damaged: false,
        held: false,
        transport_ns: None,
    }
}

fn in_margin(x: usize, y: usize) -> bool {
    x < 8 || y < 6 || x >= W - 8 || y >= H - 6
}

/// A street with shadows from `dark` and a sky up to `light`, inside the margin of the console or without one.
fn street(margin: bool, dark: u8, light: u8) -> impl Fn(usize, usize) -> u8 {
    move |x, y| {
        if margin && in_margin(x, y) {
            return 16;
        }
        let share = if y < H / 3 {
            0.8 + 0.2 * (x as f64 / W as f64)
        } else {
            // Flat walls and shadows of 40 by 30 pixels.
            ((x / 40 * 7 + y / 30 * 13) % 11) as f64 / 14.0
        };
        dark + (f64::from(light - dark) * share) as u8
    }
}

/// White letters, with bars and hard edges, on a black ground.
fn text(ground: u8) -> impl Fn(usize, usize) -> u8 {
    move |x, y| {
        let letter = (x / 3 + y / 5 * 5) % 4 == 0 && y % 20 < 13 && (80..560).contains(&x);
        let bar = (300..303).contains(&y) || (200..240).contains(&y) && (90..300).contains(&x);
        if letter || bar { 235 } else { ground }
    }
}

/// Shows the same frame for a while. How often the levels changed, and what they are then.
fn watch(meter: &mut LevelMeter, frame: &(Frame, FrameSample), count: u32) -> (u32, Levels) {
    let (mut changes, mut last) = (0, meter.now);
    for _ in 0..count {
        let now = meter.watch(&frame.0, &frame.1).unwrap();
        changes += u32::from(now != last);
        last = now;
    }
    (changes, last)
}

#[test]
fn a_squeezed_signal_is_right_from_the_first_frame_on_and_stays_so() {
    for (what, picture) in [
        (
            "street",
            Box::new(street(true, 16, 235)) as Box<dyn Fn(usize, usize) -> u8>,
        ),
        ("no margin", Box::new(street(false, 16, 235))),
        ("dark", Box::new(street(false, 16, 90))),
        ("grey", Box::new(street(false, 90, 150))),
        ("bright", Box::new(street(false, 120, 235))),
        ("text", Box::new(text(16))),
        ("dark menu", Box::new(text(29))),
    ] {
        let frame = arrives(Way::Squeezed, picture);
        let mut meter = LevelMeter::new(true);
        let first = meter.watch(&frame.0, &frame.1).unwrap();
        assert_eq!(first, Levels::Squeezed, "{what}");
        let after = watch(&mut meter, &frame, 5 * MINUTE);
        assert_eq!(after, (0, Levels::Squeezed), "{what}");
    }
}

#[test]
fn an_uncompressed_signal_is_never_touched() {
    // The last one looks like a squeezed signal: a dark grey menu without margin and without black.
    for frame in [
        arrives(Way::Plain, street(true, 16, 235)),
        arrives(Way::Plain, street(false, 30, 218)),
        arrives(Way::Plain, text(29)),
    ] {
        let mut meter = LevelMeter::new(false);
        assert_eq!(watch(&mut meter, &frame, 5 * MINUTE), (0, Levels::Video));
    }
}

#[test]
fn compression_that_keeps_the_levels_is_found_at_once_and_kept() {
    for margin in [true, false] {
        let frame = arrives(Way::Right, street(margin, 16, 235));
        let mut meter = LevelMeter::new(true);
        let (changes, now) = watch(&mut meter, &frame, 6);
        assert_eq!((changes, now), (1, Levels::Video), "margin {margin}");
        for picture in [street(margin, 60, 150), street(margin, 16, 90)] {
            let after = watch(&mut meter, &arrives(Way::Right, picture), 5 * MINUTE);
            assert_eq!(after, (0, Levels::Video));
        }
    }
}

#[test]
fn a_dark_menu_does_not_make_right_levels_go_back_and_forth() {
    let mut meter = LevelMeter::new(true);
    let game = arrives(Way::Right, street(false, 16, 235));
    // Its ground is 29 up to the edge, as black would be in a squeezed signal.
    let menu = arrives(Way::Right, text(29));
    let mut changes = 0;
    for _ in 0..60 {
        for picture in [&game, &menu] {
            changes += watch(&mut meter, &cut(picture), 1).0;
            changes += watch(&mut meter, picture, MINUTE / 2).0;
        }
    }
    assert_eq!(changes, 1, "changes in an hour");
    assert_eq!(watch(&mut meter, &game, MINUTE).1, Levels::Video);
}

/// Streaming apps have pages in #141414 up to the edges, and grey ones follow them.
#[test]
fn a_dark_page_with_right_levels_is_not_taken_for_a_margin() {
    let mut meter = LevelMeter::new(true);
    let game = arrives(Way::Right, street(false, 16, 235));
    assert_eq!(watch(&mut meter, &game, 6), (1, Levels::Video));
    let page = arrives(Way::Right, |x, y| {
        if in_margin(x, y) {
            33
        } else {
            40 + (x / 8) as u8
        }
    });
    assert_eq!(watch(&mut meter, &page, 5 * MINUTE), (0, Levels::Video));
    let grey = arrives(Way::Right, street(false, 60, 150));
    assert_eq!(watch(&mut meter, &cut(&grey), 1), (0, Levels::Video));
}

/// A card may show a picture of its own while it has none of a console, with other levels than the console's.
#[test]
fn what_the_card_shows_without_a_signal_does_not_decide_for_the_game() {
    let mut meter = LevelMeter::new(true);
    let black = arrives(Way::Plain, |_, _| 16);
    assert_eq!(watch(&mut meter, &black, MINUTE), (0, Levels::Squeezed));
    let mut own = still(arrives(Way::Plain, text(16)));
    assert_eq!(watch(&mut meter, &cut(&own), 1), (0, Levels::Squeezed));
    assert_eq!(watch(&mut meter, &own, MINUTE), (0, Levels::Squeezed));
    // A word in it blinks.
    own.1.change.changed = Some(0.05);
    assert_eq!(watch(&mut meter, &own, MINUTE), (0, Levels::Squeezed));
    let game = arrives(Way::Squeezed, street(true, 16, 235));
    assert_eq!(watch(&mut meter, &cut(&game), 1), (0, Levels::Squeezed));
    assert_eq!(watch(&mut meter, &game, MINUTE), (0, Levels::Squeezed));

    // One that moves cannot be told from a game. Of the real one the margin says it, and the levels change with the picture.
    let mut meter = LevelMeter::new(true);
    own.1.change.changed = Some(0.5);
    assert_eq!(watch(&mut meter, &own, MINUTE), (1, Levels::Video));
    assert_eq!(watch(&mut meter, &game, 599), (0, Levels::Video));
    assert_eq!(watch(&mut meter, &cut(&game), 1), (1, Levels::Squeezed));
}

#[test]
fn nobody_sees_the_levels_change_while_playing() {
    let grey = arrives(Way::Right, street(false, 60, 150));
    let dark = arrives(Way::Right, street(false, 16, 90));
    let black = arrives(Way::Right, |_, _| 16);
    // It begins with a scene that says nothing, so the right levels are found later.
    for (what, other) in [("a cut", cut(&grey)), ("black", black)] {
        let mut meter = LevelMeter::new(true);
        assert_eq!(watch(&mut meter, &grey, MINUTE), (0, Levels::Squeezed));
        assert_eq!(watch(&mut meter, &dark, MINUTE), (0, Levels::Squeezed));
        assert_eq!(watch(&mut meter, &grey, 60), (0, Levels::Squeezed));
        let after = watch(&mut meter, &other, 1);
        assert_eq!(after, (1, Levels::Video), "{what}");
        for picture in [&grey, &dark, &cut(&dark)] {
            assert_eq!(watch(&mut meter, picture, MINUTE), (0, Levels::Video));
        }
    }
    // Something dark that was long ago does not count any more.
    let mut meter = LevelMeter::new(true);
    watch(&mut meter, &grey, MINUTE);
    watch(&mut meter, &dark, MINUTE);
    watch(&mut meter, &grey, MINUTE);
    assert_eq!(watch(&mut meter, &cut(&grey), 1), (0, Levels::Squeezed));
}

/// The console is off, the card shows something of its own that moves, and then the console sends its picture, or only black.
#[test]
fn after_a_gap_in_the_frames_the_levels_are_found_afresh() {
    let mode = CaptureMode {
        width: W as u32,
        height: H as u32,
        fps: 60.0,
        fourcc: 0,
        compressed: true,
    };
    let frames = |way, picture: &dyn Fn(usize, usize) -> u8| {
        let bytes = sent(way, picture);
        move |ns| Frame::from_nv12(W as u32, H as u32, &bytes, ns, ns).unwrap()
    };
    let own = [0, 40].map(|shift| frames(Way::Plain, &move |x, y| text(16)(x + shift, y)));
    let game = frames(Way::Squeezed, &street(false, 40, 235));
    let black = frames(Way::Squeezed, &|_, _| 16);
    for (what, next) in [("game", &game), ("black", &black)] {
        for (gap_ms, expected) in [(100, Levels::Video), (600, Levels::Squeezed)] {
            let mut eyes = Eyes::new(&mode);
            let mut ns = 0;
            for i in 0..60 {
                ns += 16_666_667;
                let (frame, _) = eyes.see(own[i / 2 % 2](ns)).unwrap();
                assert!(i < 6 || frame.levels() == Levels::Video, "frame {i}");
            }
            ns += gap_ms * 1_000_000;
            let (frame, sample) = eyes.see(next(ns)).unwrap();
            assert_eq!(frame.levels(), expected, "{what} after {gap_ms} ms");
            let is_black = what == "black" && expected == Levels::Squeezed;
            assert_eq!(sample.black, is_black, "{what} after {gap_ms} ms");
        }
    }
}

#[test]
fn single_broken_pictures_do_not_count() {
    let good = arrives(Way::Squeezed, street(false, 16, 235));
    // A decoder may fill what is missing with nothing.
    let broken = arrives(
        Way::Plain,
        |x, y| {
            if y > H / 2 { 16 } else { 60 + (x / 8) as u8 }
        },
    );
    let mut meter = LevelMeter::new(true);
    assert_eq!(watch(&mut meter, &good, MINUTE).0, 0);
    for _ in 0..5 * MINUTE / 50 {
        assert_eq!(watch(&mut meter, &broken, 1).0, 0);
        assert_eq!(watch(&mut meter, &good, 49).0, 0);
    }
    // Those that the change meter knows to be broken never count.
    let mut known = (broken.0.clone(), broken.1);
    known.1.damaged = true;
    assert_eq!(watch(&mut meter, &known, MINUTE).0, 0);
}

/// The recorded frames of the game, which are private: `B30_RUNS` is the folder that has them.
#[test]
#[ignore = "needs recordings that are not in the repository"]
fn recordings() {
    let runs = std::path::PathBuf::from(std::env::var("B30_RUNS").unwrap());
    let mut wrong = Vec::new();
    for (folder, squeezed) in [
        ("real4k", true),
        ("real2k", true),
        ("real3k", true),
        ("real1080", false),
        ("rec", false),
        ("d1080", false),
        ("hud", false),
        ("hud1080", false),
        ("hud2k", false),
        ("hud3k", false),
    ] {
        let mut files: Vec<_> = std::fs::read_dir(runs.join(folder))
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|e| e == "nv12"))
            .collect();
        files.sort();
        let frames: Vec<_> = files
            .iter()
            .map(|path| {
                let name = path.file_stem().unwrap().to_str().unwrap();
                let (w, h) = name.rsplit('-').next().unwrap().split_once('x').unwrap();
                let bytes = std::fs::read(path).unwrap();
                Frame::from_nv12(w.parse().unwrap(), h.parse().unwrap(), &bytes, 0, 0).unwrap()
            })
            .collect();
        let expected = if squeezed {
            Levels::Squeezed
        } else {
            Levels::Video
        };
        // From every single frame as the first one, as a compressed mode, and then the whole folder for five minutes.
        let mut slowest = 0;
        for start in 0..frames.len() {
            let (mut change, mut meter) = (ChangeMeter::new(60), LevelMeter::new(true));
            let mut after = 0;
            for i in 0..MINUTE / 6 {
                let frame = &frames[(start + i as usize) % frames.len()];
                let sample = change.measure(frame).unwrap();
                let sample = FrameSample {
                    damaged: false,
                    ..sample
                };
                if meter.watch(frame, &sample).unwrap() != expected {
                    after = i + 1;
                }
            }
            slowest = slowest.max(after);
        }
        println!(
            "{folder}: {} frames, {expected:?}, wrong for the first {slowest} frames at most",
            frames.len()
        );
        if slowest > if squeezed { 0 } else { 60 } {
            wrong.push(folder);
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

/// Prints what it costs per frame.
#[test]
#[ignore = "a measurement"]
fn cost() {
    let (w, h) = (3840, 2160);
    let bytes: Vec<u8> = (0..w * h * 3 / 2)
        .map(|i| 60 + (i / 64 % 90) as u8)
        .collect();
    let frames: Vec<_> = (0..12)
        .map(|_| Frame::from_nv12(w as u32, h as u32, &bytes, 0, 0).unwrap())
        .collect();
    let mut meter = LevelMeter::new(true);
    let mut times: Vec<_> = (0..1200)
        .map(|i| {
            let started = std::time::Instant::now();
            meter
                .watch(&frames[i % frames.len()], &sample(16, 235))
                .unwrap();
            started.elapsed()
        })
        .collect();
    times.sort();
    let tag = std::time::Instant::now();
    for frame in &frames {
        std::hint::black_box(frame.clone().with_levels(Levels::Squeezed).levels());
    }
    println!(
        "per 4K frame p50 {:?}, p95 {:?}, p99 {:?}; tag set and read {:?}",
        times[600],
        times[1140],
        times[1188],
        tag.elapsed() / frames.len() as u32
    );
}
