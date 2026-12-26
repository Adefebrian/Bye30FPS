//! Images where Apple's engine alone is too slow. For frames larger than 1080p it makes an image of small copies, which
//! gets the detail of the real frames. For games of 60 frames per second the real frames are all there is.

use std::sync::{Mutex, MutexGuard, PoisonError, mpsc};
use std::time::{Duration, Instant};

use b30_core::settings::MotionQuality;
use b30_media::{
    AppleWay, Frame, FrameGen, FrameGenEngine, FrameGenParams, Gpu, Pair, Started, SyntheticScene,
    UpscaleEngine, Upscaler, Verdict, psnr_luma,
};

const QHD: (u32, u32) = (2560, 1440);
const UHD: (u32, u32) = (3840, 2160);
const FHD: (u32, u32) = (1920, 1080);
/// What the window shows of a picture of 16:9 on the panel of a MacBook Pro, in pixels.
const PANEL: (u32, u32) = (3600, 2024);
const DT: f64 = 1.0 / 30.0;
/// Of the images of a game of 30 frames per second on a panel of 120 Hz.
const PHASES: [f64; 3] = [0.25, 0.5, 0.75];
/// So many frames in a row have the HUD before it counts as such.
const HISTORY: usize = 6;

/// What makes the images.
#[derive(Clone, Copy, Debug, PartialEq)]
enum With {
    /// One of Apple's engines as the base, and the real frames.
    Base(AppleWay),
    /// The real frames alone.
    Carried,
}

const QUICK: With = With::Base(AppleWay::Quick);
const CONVERSION: With = With::Base(AppleWay::Conversion);

/// The GPU, and nobody else until the first of both goes. Many sessions of Apple's engines at the same time take so long that they are
/// given up, and tests run side by side.
fn alone() -> (MutexGuard<'static, ()>, Gpu) {
    static ONE: Mutex<()> = Mutex::new(());
    let one = ONE.lock().unwrap_or_else(PoisonError::into_inner);
    (one, Gpu::new().unwrap())
}

/// A generator that has its engine, or `None` on a Mac that has none.
fn loaded(
    gpu: &Gpu,
    (w, h): (u32, u32),
    pair: [&Frame; 2],
    with: impl Into<Option<With>>,
) -> Option<FrameGen> {
    if FrameGenEngine::best() != FrameGenEngine::Apple {
        println!("this Mac does not have Apple's engine");
        return None;
    }
    let mut generator = FrameGen::new(gpu, w, h, MotionQuality::Seimbang).unwrap();
    match with.into() {
        Some(With::Base(way)) => generator.only_way(way).unwrap(),
        Some(With::Carried) => generator.only_carried().unwrap(),
        None => {}
    }
    ready(&mut generator, pair);
    Some(generator)
}

/// Waits for the engine, which is loaded beside the real frames.
fn ready(generator: &mut FrameGen, pair: [&Frame; 2]) {
    let started = Instant::now();
    loop {
        let asked = Instant::now();
        let made = generator.begin_pair(pair[0], pair[1], &FrameGenParams::default());
        match made.verdict() {
            // The first pair of a scene that moves gets no images.
            Verdict::Ready | Verdict::PartCut => return,
            Verdict::Loading => assert!(
                asked.elapsed() < Duration::from_millis(100),
                "real frames waited {:?} for the engine",
                asked.elapsed()
            ),
            other => panic!("{other:?}"),
        }
        assert!(
            generator.render(&made, 0.5).is_none(),
            "an image without an engine"
        );
        assert!(started.elapsed() < Duration::from_secs(30), "no engine");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// While the engine loads, the app shows it one frame at a time, as a pair of that frame with itself. If one of those says anything else,
/// the app takes the engine for loaded and begins to delay frames for images that never come.
#[test]
fn a_frame_with_itself_waits_for_the_engine_too() {
    let (_alone, gpu) = alone();
    if FrameGenEngine::best() != FrameGenEngine::Apple {
        println!("this Mac does not have Apple's engine");
        return;
    }
    let [a, b] = slow_pair(&SyntheticScene::new(FHD.0, FHD.1, 4), DT);
    let params = FrameGenParams::default();
    let mut generator = FrameGen::new(&gpu, FHD.0, FHD.1, MotionQuality::Seimbang).unwrap();
    // More of them than make the engine for games of 60 frames per second.
    let waited =
        (0..20).all(|_| generator.begin_pair(&a, &a, &params).verdict() == &Verdict::Loading);
    if generator.begin_pair(&a, &b, &params).verdict() != &Verdict::Loading {
        println!("the engine was there too early to tell");
        return;
    }
    assert!(waited);
}

fn finished(generator: &mut FrameGen, pair: &Pair, phase: f32) -> Frame {
    let (send, receive) = mpsc::channel();
    let frame = generator.render_then(pair, phase, move |_, result| send.send(result).unwrap());
    let frame = frame.unwrap_or_else(|| panic!("{:?}", pair.verdict()));
    receive.recv().unwrap().unwrap();
    frame
}

/// The pair of the last two of these frames, after the generator has seen all of them.
fn last_pair(generator: &mut FrameGen, frames: &[Frame]) -> Pair {
    let pairs = frames.windows(2);
    pairs
        .map(|two| generator.begin_pair(&two[0], &two[1], &FrameGenParams::default()))
        .last()
        .unwrap()
}

/// To be looked at, if somebody wants to: written into the folder `OUT`.
fn keep(frame: &Frame, name: &str) {
    if let Ok(folder) = std::env::var("OUT") {
        let (w, h) = frame.size();
        let bytes = frame.read_nv12().unwrap();
        std::fs::write(format!("{folder}/{name}-{w}x{h}.nv12"), bytes).unwrap();
    }
}

fn mix(a: &Frame, b: &Frame) -> Frame {
    let bytes = a.read_nv12().unwrap().into_iter();
    let bytes = bytes
        .zip(b.read_nv12().unwrap())
        .map(|(a, b)| a.midpoint(b));
    let (w, h) = a.size();
    Frame::from_nv12(w, h, &bytes.collect::<Vec<u8>>(), 0, 0).unwrap()
}

/// The best that an image of half the size could be: the truth itself, made small by averaging and large again smoothly.
fn through_half_size(frame: &Frame) -> Frame {
    let (w, h) = frame.size();
    let (across, down) = (w as usize, h as usize);
    let mut bytes = frame.read_nv12().unwrap();
    let small: Vec<f32> = (0..across * down / 4)
        .map(|i| {
            let (x, y) = (i % (across / 2) * 2, i / (across / 2) * 2);
            let at = |dx, dy| f32::from(bytes[(y + dy) * across + x + dx]);
            (at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1)) / 4.0
        })
        .collect();
    let at = |x: isize, y: isize| {
        let x = x.clamp(0, across as isize / 2 - 1) as usize;
        let y = y.clamp(0, down as isize / 2 - 1) as usize;
        small[y * across / 2 + x]
    };
    for y in 0..down as isize {
        for x in 0..across as isize {
            let (cx, cy) = (x / 2, y / 2);
            let (dx, dy) = (x % 2 * 2 - 1, y % 2 * 2 - 1);
            let near = 0.75 * at(cx, cy) + 0.25 * at(cx + dx, cy);
            let far = 0.75 * at(cx, cy + dy) + 0.25 * at(cx + dx, cy + dy);
            bytes[y as usize * across + x as usize] = (0.75 * near + 0.25 * far).round() as u8;
        }
    }
    Frame::from_nv12(w, h, &bytes, 0, 0).unwrap()
}

#[test]
fn images_are_where_the_scene_would_be() {
    // That engine makes only the one in the middle.
    check_phases(QHD, DT, QUICK, &[0.5]);
    for size in [FHD, QHD] {
        check_phases(size, DT, CONVERSION, &PHASES);
    }
}

#[test]
fn quick_images_are_where_the_scene_would_be() {
    for size in [FHD, QHD] {
        check_phases(size, DT / 2.0, With::Carried, &PHASES);
    }
}

/// Images of a pair that lasts `dt` seconds, against what the scene shows at their time.
fn check_phases(size: (u32, u32), dt: f64, with: With, phases_wanted: &[f64]) {
    let (_alone, gpu) = alone();
    let scene = SyntheticScene::new(size.0, size.1, 4);
    let at = |t: f64| scene.frame(t).unwrap();
    let (a, b) = (at(1.0), at(1.0 + dt));
    let Some(mut generator) = loaded(&gpu, size, [&a, &b], with) else {
        return;
    };
    let pair = generator.begin_pair(&a, &b, &FrameGenParams::default());
    let mixed = psnr_luma(&mix(&a, &b), &at(1.0 + dt / 2.0)).unwrap();
    let phases = PHASES;
    let truths = phases.map(|phase| at(1.0 + dt * phase));
    println!("{size:?}, {with:?}");
    let wanted = phases.into_iter().enumerate();
    for (i, phase) in wanted.filter(|(_, phase)| phases_wanted.contains(phase)) {
        let made = finished(&mut generator, &pair, phase as f32);
        let scores = [0, 1, 2].map(|k| psnr_luma(&made, &truths[k]).unwrap());
        println!("{phase}: {scores:.2?} dB against each phase, plain mix {mixed:.2}");
        assert!(scores[i] > mixed + 3.0, "{phase}: no better than a mix");
        for k in 0..3 {
            assert!(
                k == i || scores[i] > scores[k],
                "{phase} looks like {}",
                phases[k]
            );
        }
        assert!(made.pts_ns() >= a.pts_ns() && made.pts_ns() <= b.pts_ns());
        // The engine takes at least twice as long for one of its images.
        let waited = pair.timings().apple.image;
        println!("waited {waited:.2?} for the engine");
        assert!(with != With::Carried || waited < Duration::from_millis(4));
    }
}

/// Two frames that show the scene this far apart, but came as those of a game of 30 frames per second.
fn slow_pair(scene: &SyntheticScene, apart: f64) -> [Frame; 2] {
    [0.0, 1.0].map(|i| {
        let frame = scene.frame(1.0 + apart * i).unwrap();
        let (w, h) = frame.size();
        let pts = ((1.0 + DT * i) * 1e9) as u64;
        Frame::from_nv12(w, h, &frame.read_nv12().unwrap(), pts, pts).unwrap()
    })
}

#[test]
fn a_moving_4k_picture_is_sharper_than_any_1080p_image_could_be() {
    let (_alone, gpu) = alone();
    let scene = SyntheticScene::new(UHD.0, UHD.1, 4);
    let [a, b] = slow_pair(&scene, DT / 4.0);
    let Some(mut generator) = loaded(&gpu, UHD, [&a, &b], CONVERSION) else {
        return;
    };
    let pair = generator.begin_pair(&a, &b, &FrameGenParams::default());
    let made = finished(&mut generator, &pair, 0.5);
    let truth = scene.frame(1.0 + DT / 8.0).unwrap();
    let score = psnr_luma(&made, &truth).unwrap();
    let most = psnr_luma(&through_half_size(&truth), &truth).unwrap();
    println!("{score:.2} dB, the truth through 1080p {most:.2}");
    assert!(score > most);
}

/// A frame of half the size: the mean of four pixels, in each plane.
fn half(frame: &Frame) -> Frame {
    let (w, h) = frame.size();
    let (across, down) = (w as usize, h as usize);
    let bytes = frame.read_nv12().unwrap();
    let mut small = Vec::with_capacity(bytes.len() / 4);
    // Luma, then chroma, whose two channels alternate.
    for (from, rows, step) in [(0, down, 1), (across * down, down / 2, 2)] {
        for y in (0..rows).step_by(2) {
            for x in 0..across / 2 {
                let left = x / step * 2 * step + x % step;
                let at = |dx, dy| u32::from(bytes[from + (y + dy) * across + left + dx]);
                small.push(((at(0, 0) + at(step, 0) + at(0, 1) + at(step, 1) + 2) / 4) as u8);
            }
        }
    }
    Frame::from_nv12(w / 2, h / 2, &small, frame.pts_ns(), frame.arrival_ns()).unwrap()
}

#[test]
fn enlarged_frames_give_the_images_their_detail() {
    let (_alone, gpu) = alone();
    let scene = SyntheticScene::new(UHD.0, UHD.1, 4);
    let large = slow_pair(&scene, DT / 4.0);
    // As if somebody had enlarged them without a fault.
    let [a, b] = [half(&large[0]), half(&large[1])];
    let Some(mut generator) = loaded(&gpu, FHD, [&a, &b], None) else {
        return;
    };
    generator.enlarge_to(UHD).unwrap();
    generator.only_way(AppleWay::Quick).unwrap();
    ready(&mut generator, [&a, &b]);
    let mut pair = generator.begin_pair(&a, &b, &FrameGenParams::default());
    assert!(
        generator.render(&pair, 0.5).is_none(),
        "an image without the enlarged frames"
    );
    pair.enlarge(large);
    let made = finished(&mut generator, &pair, 0.5);
    let truth = scene.frame(1.0 + DT / 8.0).unwrap();
    let score = psnr_luma(&made, &truth).unwrap();
    let most = psnr_luma(&through_half_size(&truth), &truth).unwrap();
    println!("{score:.2} dB, the truth through 1080p {most:.2}");
    assert!(score > most);
}

/// A frame of this size, whose pixels are the mean of the area that they cover, in each plane.
fn shrunk(frame: &Frame, (w, h): (u32, u32)) -> Frame {
    let (across, down) = frame.size();
    let [across, down, w, h] = [across, down, w, h].map(|n| n as usize);
    let bytes = frame.read_nv12().unwrap();
    // Which pixels lie in the place of one, and with what share.
    let shares = |from: usize, to: usize| -> Vec<Vec<(usize, f64)>> {
        let step = from as f64 / to as f64;
        let of = |i: usize| {
            let (start, end) = (i as f64 * step, (i + 1) as f64 * step);
            let pixels = start as usize..(end.ceil() as usize).min(from);
            let share = |k: usize| end.min(k as f64 + 1.0) - start.max(k as f64);
            pixels.map(|k| (k, share(k) / step)).collect()
        };
        (0..to).map(of).collect()
    };
    let mut small = Vec::with_capacity(w * h * 3 / 2);
    // Luma, then chroma, whose two channels alternate.
    for (from, rows, columns, to_rows, to_columns, step) in [
        (0, down, across, h, w, 1),
        (across * down, down / 2, across / 2, h / 2, w / 2, 2),
    ] {
        let (rows, columns) = (shares(rows, to_rows), shares(columns, to_columns));
        for row in &rows {
            for i in 0..to_columns * step {
                let column = &columns[i / step];
                let line = |y: usize| -> f64 {
                    let at = |x: usize| f64::from(bytes[from + y * across + x * step + i % step]);
                    column.iter().map(|&(x, share)| share * at(x)).sum()
                };
                let sum: f64 = row.iter().map(|&(y, share)| share * line(y)).sum();
                small.push(sum.round() as u8);
            }
        }
    }
    let (w, h) = (w as u32, h as u32);
    Frame::from_nv12(w, h, &small, frame.pts_ns(), frame.arrival_ns()).unwrap()
}

/// How much luma goes up and down within three pixels, away from the edge of the picture.
fn finest(frame: &Frame) -> f64 {
    let (w, h) = frame.size();
    let (w, h) = (w as usize, h as usize);
    let bytes = frame.read_nv12().unwrap();
    let (mut sum, mut count) = (0.0, 0.0);
    for y in 40..h - 40 {
        for x in 40..w - 40 {
            let row = |y: usize| {
                let from = y * w + x - 1;
                bytes[from..from + 3]
                    .iter()
                    .map(|v| i32::from(*v))
                    .sum::<i32>()
            };
            let mean = row(y - 1) + row(y) + row(y + 1);
            let off = i32::from(bytes[y * w + x]) * 9 - mean;
            sum += f64::from(off * off) / 81.0;
            count += 1.0;
        }
    }
    (sum / count).sqrt()
}

/// The frames as the app shows them, one after the other.
fn enlarged(gpu: &Gpu, engine: UpscaleEngine, frames: &[Frame]) -> Vec<Frame> {
    let mut upscaler = Upscaler::new(gpu, engine, FHD, PANEL).unwrap();
    let made = frames.iter().map(|frame| {
        let (send, receive) = mpsc::channel();
        let started = upscaler.upscale(frame, 50, move |result| send.send(result).unwrap());
        assert!(!matches!(started, Started::Busy));
        let result = receive.recv_timeout(Duration::from_secs(5));
        result.expect("no answer").unwrap().frame
    });
    made.collect()
}

/// Beside images that are softer than the frames around them the picture shimmers, however sharp those are. The frames come out of the
/// upscaler: the edges of the scene, drawn at this size, are a pixel wide, which no enlarged frame has, and half a pixel further along
/// nothing can be as sharp.
#[test]
fn images_between_enlarged_frames_are_as_sharp_as_those() {
    let (_alone, gpu) = alone();
    let scene = SyntheticScene::new(PANEL.0, PANEL.1, 4);
    let at = |i: f64| shrunk(&scene.frame(1.0 + DT * i).unwrap(), FHD);
    let small: Vec<Frame> = (0..HISTORY).map(|i| at(i as f64)).collect();
    let Some(mut generator) = loaded(&gpu, FHD, [&small[0], &small[1]], None) else {
        return;
    };
    generator.enlarge_to(PANEL).unwrap();
    generator.only_way(AppleWay::Conversion).unwrap();
    ready(&mut generator, [&small[0], &small[1]]);
    let mut bad = Vec::new();
    for engine in [UpscaleEngine::Fast, UpscaleEngine::Detail] {
        let large = enlarged(&gpu, engine, &small);
        let mut pair = last_pair(&mut generator, &small);
        let [a, b] = [HISTORY - 2, HISTORY - 1].map(|i| large[i].clone());
        pair.enlarge([a.clone(), b.clone()]);
        let around = finest(&a).midpoint(finest(&b));
        let real = [&a, &b].map(|frame| frame.read_nv12().unwrap());
        for phase in PHASES {
            let made = finished(&mut generator, &pair, phase as f32);
            // What the app would show if the game had made a frame at this time.
            let mut row = small[..HISTORY - 1].to_vec();
            row.push(at(HISTORY as f64 - 2.0 + phase));
            let truth = enlarged(&gpu, engine, &row).pop().unwrap();
            let (sharp, best) = (finest(&made) / around, finest(&truth) / around);
            let score = psnr_luma(&made, &truth).unwrap();
            let mixed = psnr_luma(&mix(&a, &b), &truth).unwrap();
            for (frame, name) in [(&a, "a"), (&b, "b"), (&truth, "truth"), (&made, "made")] {
                keep(frame, &format!("between-{engine:?}-{phase}-{name}"));
            }
            let made = made.read_nv12().unwrap();
            let (mut off, mut count) = (0.0, 0.0);
            for rect in scene.hud_rects() {
                for y in rect.y..rect.y + rect.h {
                    for x in rect.x..rect.x + rect.w {
                        let i = (y * PANEL.0 + x) as usize;
                        if real[0][i] == real[1][i] {
                            off += f64::from(made[i].abs_diff(real[1][i]));
                            count += 1.0;
                        }
                    }
                }
            }
            println!(
                "{engine:?}, {phase}: {sharp:.3} of the finest detail, the truth {best:.3}, HUD {:.3} steps off, {score:.2} dB, plain mix {mixed:.2}",
                off / count
            );
            if !(0.97..1.03).contains(&sharp) {
                bad.push((engine, phase));
            }
            assert!(count > 5_000.0 && off / count < 1.0);
            assert!(score > mixed + 3.0);
        }
    }
    assert!(bad.is_empty(), "at {bad:?}");
}

/// The size that real frames are enlarged to changes while somebody plays, and Apple's engine takes seconds to load.
#[test]
fn images_of_another_size_come_from_the_same_engine() {
    let (_alone, gpu) = alone();
    let scene = SyntheticScene::new(PANEL.0, PANEL.1, 4);
    let large = slow_pair(&scene, DT);
    let truth = scene.frame(1.0 + DT / 2.0).unwrap();
    let [a, b] = large.each_ref().map(|frame| shrunk(frame, FHD));
    let Some(mut generator) = loaded(&gpu, FHD, [&a, &b], None) else {
        return;
    };
    for size in [PANEL, FHD, (3024, 1700), FHD] {
        let started = Instant::now();
        generator.enlarge_to(size).unwrap();
        let took = started.elapsed();
        let of_size = |frame: &Frame| {
            if size == PANEL {
                frame.clone()
            } else {
                shrunk(frame, size)
            }
        };
        let real = if size == FHD {
            [a.clone(), b.clone()]
        } else {
            large.each_ref().map(of_size)
        };
        let mut pair = generator.begin_pair(&a, &b, &FrameGenParams::default());
        pair.enlarge(real.clone());
        let made = finished(&mut generator, &pair, 0.5);
        let truth = of_size(&truth);
        let score = psnr_luma(&made, &truth).unwrap();
        let mixed = psnr_luma(&mix(&real[0], &real[1]), &truth).unwrap();
        println!("{size:?} after {took:?}: {score:.2} dB, plain mix {mixed:.2}");
        assert_eq!(made.size(), size);
        assert!(took < Duration::from_millis(5), "{took:?}");
        assert!(score > mixed + 3.0);
    }
}

/// Shade that wanders over moving ground makes a place lighter or darker from one frame to the next. An image in between has the light
/// of its time, not that of the frame its detail is from.
#[test]
fn light_that_changes_is_that_of_the_time_of_the_image() {
    let (_alone, gpu) = alone();
    let (w, h) = (QHD.0 as usize, QHD.1 as usize);
    // Without a period, or it could have moved by one more of them.
    let ground = |x: f64, y: f64| {
        let corner = |x: f64, y: f64| {
            let of_place = (x * 12.9898 + y * 78.233).sin() * 43758.5453;
            of_place - of_place.floor()
        };
        let bumps = |side: f64| {
            let (x, y) = (x / side, y / side);
            let (left, top) = (x.floor(), y.floor());
            let [across, down] = [x - left, y - top].map(|t| t * t * (3.0 - 2.0 * t));
            let row = |y| corner(left, y) * (1.0 - across) + corner(left + 1.0, y) * across;
            row(top) * (1.0 - down) + row(top + 1.0) * down
        };
        75.0 + 45.0 * bumps(28.0) + 30.0 * bumps(9.0)
    };
    let scene = |t: f64| {
        let mut bytes = vec![128; w * h * 3 / 2];
        for (at, v) in bytes[..w * h].iter_mut().enumerate() {
            let (x, y) = ((at % w) as f64, (at / w) as f64);
            let shade = 1.0 + 0.06 * ((x + y) / 260.0 + 1.1 * t).sin();
            *v = (ground(x - 14.0 * t, y) * shade).round() as u8;
        }
        let pts = (t * DT * 1e9) as u64;
        Frame::from_nv12(QHD.0, QHD.1, &bytes, pts, pts).unwrap()
    };
    // Means of blocks of 32 pixels, without the outermost ones.
    let blocks = |frame: &Frame| -> Vec<f64> {
        let luma = frame.read_nv12().unwrap();
        let of_block = |i: usize| {
            let (x, y) = ((i % (w / 32 - 4) + 2) * 32, (i / (w / 32 - 4) + 2) * 32);
            let rows = (y..y + 32).map(|y| &luma[y * w + x..y * w + x + 32]);
            rows.flatten().map(|v| f64::from(*v)).sum::<f64>() / 1024.0
        };
        (0..(w / 32 - 4) * (h / 32 - 4)).map(of_block).collect()
    };
    let frames: Vec<Frame> = (0..4).map(|i| scene(f64::from(i))).collect();
    let Some(mut generator) = loaded(&gpu, QHD, [&frames[0], &frames[1]], CONVERSION) else {
        return;
    };
    let pair = last_pair(&mut generator, &frames);
    let mut bad = Vec::new();
    for phase in [0.25, 0.5, 0.75] {
        let made = blocks(&finished(&mut generator, &pair, phase));
        let truth = blocks(&scene(2.0 + f64::from(phase)));
        let mut off: Vec<f64> = made
            .iter()
            .zip(&truth)
            .map(|(a, b)| (a - b).abs())
            .collect();
        off.sort_by(f64::total_cmp);
        let (most, middle) = (off[off.len() * 99 / 100], off[off.len() / 2]);
        println!(
            "{phase}: light is off by {middle:.2} steps, and by {most:.2} in the worst hundredth"
        );
        if most > 3.0 {
            bad.push(phase);
        }
    }
    assert!(bad.is_empty(), "at {bad:?}");
}

/// A ball is in neither frame at the place where it has to be in between. The low latency engine is not asked: it leaves out half of
/// such a ball, and the hybrid can only take what its base shows.
#[test]
fn a_ball_that_crosses_a_resting_scene_is_whole() {
    // The same as at 1080p in applegen.rs.
    ball_over(|x, y| {
        let (x, y) = (0.75 * x, 0.75 * y);
        let waves = (x / 9.0).sin() + (y / 7.0).sin() + ((x + 2.0 * y) / 23.0).sin();
        110.0 + 22.0 * waves + 14.0 * ((x * 0.7 - y) / 41.0).sin()
    });
}

#[test]
#[ignore = "over ground with little to hold on to, Apple's conversion itself shows such a ball twice, half transparent"]
fn a_ball_over_weak_ground() {
    ball_over(|x, y| {
        110.0 + 25.0 * (x / 23.0).sin() * (y / 17.0).cos() + 15.0 * ((x + 2.0 * y) / 7.0).sin()
    });
}

fn ball_over(ground: impl Fn(f64, f64) -> f64) {
    let (_alone, gpu) = alone();
    const STEP: f64 = 80.0;
    let scene = |i: f64| {
        let (w, h) = (QHD.0 as usize, QHD.1 as usize);
        let mut bytes = vec![128; w * h * 3 / 2];
        for (at, v) in bytes[..w * h].iter_mut().enumerate() {
            let (x, y) = ((at % w) as f64, (at / w) as f64);
            let share = (35.0 - (x - 1000.0 - STEP * i).hypot(y - 660.0)).clamp(0.0, 1.0);
            *v = (ground(x, y) * (1.0 - share) + 235.0 * share).round() as u8;
        }
        let pts = (i * DT * 1e9) as u64;
        Frame::from_nv12(QHD.0, QHD.1, &bytes, pts, pts).unwrap()
    };
    const PAIRS: u32 = 8;
    let frames: Vec<Frame> = (0..=PAIRS).map(|i| scene(f64::from(i))).collect();
    let Some(mut generator) = loaded(&gpu, QHD, [&frames[0], &frames[1]], CONVERSION) else {
        return;
    };
    let bright = |frame: &Frame| -> Vec<bool> {
        let luma = &frame.read_nv12().unwrap()[..(QHD.0 * QHD.1) as usize];
        luma.iter().map(|v| *v > 200).collect()
    };
    let mut bad = Vec::new();
    for (i, two) in frames.windows(2).enumerate() {
        let pair = generator.begin_pair(&two[0], &two[1], &FrameGenParams::default());
        let image = finished(&mut generator, &pair, 0.5);
        keep(&image, &format!("ball{i}"));
        let (made, truth) = (bright(&image), bright(&scene(i as f64 + 0.5)));
        let count = truth.iter().filter(|there| **there).count();
        let there = truth.iter().zip(&made).filter(|(t, m)| **t && **m).count();
        let beside = made.iter().filter(|there| **there).count() - there;
        println!("pair {i}: {there} of {count} pixels of the ball are there, {beside} beside it");
        if there * 10 <= count * 8 || beside * 10 >= count * 2 {
            bad.push(i);
        }
    }
    assert!(bad.is_empty(), "pairs {bad:?}");
}

/// A number from 0 to 1 that belongs to a place, and changes smoothly from one to the next.
fn grain(x: f64, y: f64, seed: u64) -> f64 {
    let at = |x: f64, y: f64| {
        let mut n = (x as i64 as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        n ^= (y as i64 as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f) ^ seed;
        n = (n ^ (n >> 32)).wrapping_mul(0xd6e8_feb8_6659_fd93);
        ((n ^ (n >> 32)) & 0xffff) as f64 / 65535.0
    };
    let (left, top) = (x.floor(), y.floor());
    let [across, down] = [x - left, y - top].map(|t| t * t * (3.0 - 2.0 * t));
    let row = |y| at(left, y) * (1.0 - across) + at(left + 1.0, y) * across;
    row(top) * (1.0 - down) + row(top + 1.0) * down
}

/// What is finer than nine pixels and wider than three, luma.
fn fine(frame: &Frame) -> Vec<f32> {
    let (w, h) = (QHD.0 as usize, QHD.1 as usize);
    let bytes = frame.read_nv12().unwrap();
    let luma: Vec<f32> = bytes[..w * h].iter().map(|v| f32::from(*v)).collect();
    let mean = |reach: usize| {
        let line = |from: &[f32], n: usize, step: usize, lines: usize, apart: usize| {
            let mut to = vec![0.0; from.len()];
            for line in 0..lines {
                let at = |i: usize| from[line * apart + i.min(n - 1) * step];
                for i in 0..n {
                    let around = (i..=i + 2 * reach).map(|i| at(i.saturating_sub(reach)));
                    to[line * apart + i * step] = around.sum::<f32>() / (2 * reach + 1) as f32;
                }
            }
            to
        };
        line(&line(&luma, w, 1, h, w), h, w, w, 1)
    };
    let (close, wide) = (mean(1), mean(4));
    close.iter().zip(&wide).map(|(c, w)| c - w).collect()
}

/// Weak ground, such as a road, before a camera that turns and comes closer. Motion that is off here and there bends what it
/// carries: curls that neither frame has, which no mean over the picture shows. So its structure is looked for piece by piece.
#[test]
fn weak_ground_is_carried_without_curls() {
    let (_alone, gpu) = alone();
    let (w, h) = (QHD.0 as usize, QHD.1 as usize);
    let ground = |i: f64| {
        let (sin, cos) = (0.025 * i).sin_cos();
        let near = 1.0 - 0.03 * i;
        let mut bytes = vec![128; w * h * 3 / 2];
        for (at, v) in bytes[..w * h].iter_mut().enumerate() {
            let (x, y) = ((at % w) as f64 - 1100.0, (at / w) as f64 - 500.0);
            let (x, y) = (near * (cos * x - sin * y), near * (sin * x + cos * y));
            let (x, y) = (x + 4000.0 + 31.0 * i, y + 4000.0 + 12.0 * i);
            // Drawn out along the way, as by a slow shutter.
            let light = 14.0 * grain(x / 90.0, y / 40.0, 1)
                + 9.0 * grain(x / 24.0, y / 6.0, 2)
                + 5.0 * grain(x / 7.0, y / 4.0, 3);
            *v = (95.0 + light).round() as u8;
        }
        let pts = (i * DT * 1e9) as u64;
        Frame::from_nv12(QHD.0, QHD.1, &bytes, pts, pts).unwrap()
    };
    // Of the pieces of 24 pixels, how many look like nothing that is there within three pixels.
    let lost = |made: &Frame, truth: &[f32]| {
        let made = fine(made);
        let (mut lost, mut all) = (0, 0);
        for top in (72..h - 96).step_by(24) {
            for left in (72..w - 96).step_by(24) {
                let alike = |dx: usize, dy: usize| {
                    let (mut both, mut here, mut there) = (0.0, 0.0, 0.0);
                    for y in 0..24 {
                        let from = (top + y) * w + left;
                        let to = (top + y + dy - 3) * w + left + dx - 3;
                        for (a, b) in made[from..from + 24].iter().zip(&truth[to..to + 24]) {
                            both += a * b;
                            here += a * a;
                            there += b * b;
                        }
                    }
                    both / (here * there).sqrt().max(1e-6)
                };
                let places = (0..49).map(|i| alike(i % 7, i / 7));
                all += 1;
                lost += usize::from(places.fold(-1.0, f32::max) < 0.6);
            }
        }
        100.0 * lost as f64 / all as f64
    };
    // The low latency engine has no motion to give, so there the hardware's carries the frames. A game that is twice as quick
    // moves half as far.
    for (with, step) in [(QUICK, 1.0), (CONVERSION, 1.0), (With::Carried, 0.5)] {
        let frames: Vec<Frame> = (0..3).map(|i| ground(step * f64::from(i))).collect();
        let Some(mut generator) = loaded(&gpu, QHD, [&frames[0], &frames[1]], with) else {
            return;
        };
        let pair = last_pair(&mut generator, &frames);
        let made = finished(&mut generator, &pair, 0.5);
        let lost = lost(&made, &fine(&ground(1.5 * step)));
        println!("{with:?}: {lost:.2} % of the ground is bent");
        assert!(with == QUICK || lost < 1.0, "{lost:.2} % is bent");
    }
}

/// Two frames of a place where one thing is gone and another one there, such as a flash, in moving ground. Nothing leads from one to
/// the other, and pieces of both in the wrong place would look torn. So there is only one of them.
#[test]
fn where_nothing_fits_the_picture_is_not_torn() {
    let (_alone, gpu) = alone();
    let (w, h) = (QHD.0 as usize, QHD.1 as usize);
    let inside = |i: usize, off: usize| {
        let (x, y) = (i % w, i / w);
        (900 + off..1500 - off).contains(&x) && (500 + off..900 - off).contains(&y)
    };
    let scene = |i: u32| {
        let mut bytes = vec![128; w * h * 3 / 2];
        for (at, v) in bytes[..w * h].iter_mut().enumerate() {
            let (seed, moved) = if inside(at, 0) {
                (u64::from(i), 0.0)
            } else {
                (100, 12.0 * f64::from(i))
            };
            let (x, y) = ((at % w) as f64 + moved, (at / w) as f64);
            *v = (60.0 + 120.0 * grain(x / 17.0, y / 13.0, seed)).round() as u8;
        }
        let pts = (f64::from(i) * DT / 2.0 * 1e9) as u64;
        Frame::from_nv12(QHD.0, QHD.1, &bytes, pts, pts).unwrap()
    };
    let frames: Vec<Frame> = (0..3).map(scene).collect();
    let with = With::Carried;
    let Some(mut generator) = loaded(&gpu, QHD, [&frames[0], &frames[1]], with) else {
        return;
    };
    let pair = last_pair(&mut generator, &frames);
    let made = finished(&mut generator, &pair, 0.5).read_nv12().unwrap();
    let [a, b] = [1, 2].map(|i: usize| frames[i].read_nv12().unwrap());
    let (mut torn, mut all) = (0, 0);
    // The motion of the ground reaches a little way in.
    for i in (0..w * h).filter(|i| inside(*i, 40)) {
        all += 1;
        let (least, most) = (a[i].min(b[i]), a[i].max(b[i]));
        torn += usize::from(made[i] + 6 < least || made[i] > most + 6);
    }
    let torn = 100.0 * torn as f64 / all as f64;
    println!("{torn:.2} % is in neither frame nor between them");
    assert!(torn < 3.0, "{torn:.2} % is torn");
}

#[test]
fn what_stands_still_over_a_moving_picture_is_the_real_one() {
    let (_alone, gpu) = alone();
    for (size, with, dt) in [
        (QHD, CONVERSION, DT),
        (FHD, CONVERSION, DT),
        (QHD, With::Carried, DT / 2.0),
    ] {
        let scene = SyntheticScene::new(size.0, size.1, 4);
        let frames: Vec<Frame> = (0..HISTORY)
            .map(|i| scene.frame(1.0 + dt * i as f64).unwrap())
            .collect();
        let Some(mut generator) = loaded(&gpu, size, [&frames[0], &frames[1]], with) else {
            return;
        };
        let pair = last_pair(&mut generator, &frames);
        let real = frames[HISTORY - 1].read_nv12().unwrap();
        let before = frames[HISTORY - 2].read_nv12().unwrap();
        for phase in PHASES {
            let made = finished(&mut generator, &pair, phase as f32);
            let made = made.read_nv12().unwrap();
            let (mut off, mut count) = (0.0, 0.0);
            for rect in scene.hud_rects() {
                for y in rect.y..rect.y + rect.h {
                    for x in rect.x..rect.x + rect.w {
                        let i = (y * size.0 + x) as usize;
                        // Only the letters and frames themselves, not what moves behind them.
                        if real[i] == before[i] {
                            off += f64::from(made[i].abs_diff(real[i]));
                            count += 1.0;
                        }
                    }
                }
            }
            println!(
                "{size:?}, {with:?}, {phase}: HUD {:.3} steps off on average over {count} pixels",
                off / count
            );
            assert!(count > 5_000.0 && off / count < 1.0);
        }
    }
}

#[test]
fn the_black_margin_of_a_console_stays_where_it_is() {
    check_edges([11, 8, 11, 6]);
}

/// The settings of the console can take its margin away.
#[test]
fn without_a_margin_the_picture_goes_to_the_edge() {
    check_edges([0; 4]);
}

#[test]
fn the_bars_of_a_film_stay_out_of_the_picture() {
    check_edges([0, 160, 0, 160]);
    check_edges([11, 168, 11, 166]);
}

/// Images of a scene with so many black lines on the left, on top, on the right and at the bottom.
fn check_edges([left, top, right, bottom]: [usize; 4]) {
    let (_alone, gpu) = alone();
    let scene = SyntheticScene::new(QHD.0, QHD.1, 4);
    let (w, h) = (QHD.0 as usize, QHD.1 as usize);
    let is_inside = |x, y| x >= left && x < w - right && y >= top && y < h - bottom;
    let framed = |t: f64| {
        let mut bytes = scene.frame(t).unwrap().read_nv12().unwrap();
        for (i, v) in bytes[..w * h].iter_mut().enumerate() {
            // Nothing in the picture is as dark as the margin, so that black inside it can only come from there.
            *v = if is_inside(i % w, i / w) {
                (*v).max(60)
            } else {
                16
            };
        }
        let pts = (t * 1e9) as u64;
        Frame::from_nv12(QHD.0, QHD.1, &bytes, pts, pts).unwrap()
    };
    let mut bad = Vec::new();
    for (with, dt) in [(CONVERSION, DT), (With::Carried, DT / 2.0)] {
        let (a, b) = (framed(1.0), framed(1.0 + dt));
        let Some(mut generator) = loaded(&gpu, QHD, [&a, &b], with) else {
            return;
        };
        let pair = generator.begin_pair(&a, &b, &FrameGenParams::default());
        for phase in PHASES {
            let made = finished(&mut generator, &pair, phase as f32);
            keep(&made, &format!("edges{left}-{top}-{with:?}-{phase}"));
            keep(
                &framed(1.0 + dt * phase),
                &format!("truth{left}-{top}-{with:?}-{phase}"),
            );
            let (made, truth) = [made, framed(1.0 + dt * phase)]
                .map(|frame| frame.read_nv12().unwrap())
                .into();
            let (mut dark, mut off, mut count) = (Vec::new(), 0.0, 0.0);
            for (i, (made, truth)) in made[..w * h].iter().zip(&truth).enumerate() {
                let (x, y) = (i % w, i / w);
                if !is_inside(x, y) {
                    assert_eq!(*made, 16, "margin at {x}, {y}");
                    continue;
                }
                // Further in, letters with a sharp edge can be this dark beside it by themselves.
                let from_edge = [x - left, y - top, w - right - 1 - x, h - bottom - 1 - y];
                let from_edge = from_edge.into_iter().min().unwrap();
                if from_edge < 32 {
                    dark.extend((*made < 45).then_some((x, y, *made)));
                }
                if from_edge < 8 {
                    off += f64::from(made.abs_diff(*truth));
                    count += 1.0;
                }
            }
            let off = off / count;
            println!(
                "{with:?}, {phase}: {} dark pixels along the edge, its outer lines {off:.2} steps off",
                dark.len()
            );
            bad.extend((!dark.is_empty()).then(|| format!("{with:?}, {phase}: {:?}", dark[0])));
        }
    }
    assert!(bad.is_empty(), "margin in the picture: {bad:?}");
}

#[test]
fn a_still_picture_comes_back_as_it_was() {
    let (_alone, gpu) = alone();
    let scene = SyntheticScene::new(QHD.0, QHD.1, 4);
    let still = scene.frame(1.0).unwrap();
    let truth = still.read_nv12().unwrap();
    let again = Frame::from_nv12(QHD.0, QHD.1, &truth, 33_000_000, 33_000_000).unwrap();
    for with in [CONVERSION, With::Carried] {
        let Some(mut generator) = loaded(&gpu, QHD, [&still, &again], with) else {
            return;
        };
        let pair = generator.begin_pair(&still, &again, &FrameGenParams::default());
        let made = finished(&mut generator, &pair, 0.5).read_nv12().unwrap();
        let (luma, chroma) = truth.split_at((QHD.0 * QHD.1) as usize);
        let (made_luma, made_chroma) = made.split_at(luma.len());
        let mean = [(luma, made_luma), (chroma, made_chroma)].map(|(truth, made)| {
            let off = truth
                .iter()
                .zip(made)
                .map(|(a, b)| u64::from(a.abs_diff(*b)));
            off.sum::<u64>() as f64 / truth.len() as f64
        });
        println!("{with:?}: mean difference of luma and colour {mean:.3?} steps");
        assert!(mean[0] < 1.0 && mean[1] < 1.0, "{mean:.3?}");
    }
}

/// The first pair after the cut has none either, because nobody knows yet what stands still in front of the new scene.
#[test]
fn no_image_crosses_a_cut_and_then_they_are_clean() {
    let (_alone, gpu) = alone();
    let scene = SyntheticScene::new(QHD.0, QHD.1, 4);
    let after = SyntheticScene::new(QHD.0, QHD.1, 9);
    let before = scene.frame(1.0).unwrap();
    for (with, dt) in [(CONVERSION, DT), (With::Carried, DT / 2.0)] {
        let [first, a, b] = [2.0 - dt, 2.0, 2.0 + dt].map(|t| after.frame(t).unwrap());
        let Some(mut generator) = loaded(&gpu, QHD, [&a, &b], with) else {
            return;
        };
        let params = FrameGenParams::default();
        let cut = generator.begin_pair(&before, &first, &params);
        println!("{with:?}, across the cut: {:?}", cut.verdict());
        assert!(generator.render(&cut, 0.5).is_none(), "{:?}", cut.verdict());
        let new = generator.begin_pair(&first, &a, &params);
        assert_eq!(new.verdict(), &Verdict::PartCut);
        assert!(generator.render(&new, 0.5).is_none());
        let pair = generator.begin_pair(&a, &b, &params);
        let made = finished(&mut generator, &pair, 0.5);
        let truth = after.frame(2.0 + dt / 2.0).unwrap();
        let score = psnr_luma(&made, &truth).unwrap();
        let mixed = psnr_luma(&mix(&a, &b), &truth).unwrap();
        println!("after the cut: {score:.2} dB, plain mix {mixed:.2}");
        assert!(score > mixed + 3.0);
    }
}

#[test]
fn strength_zero_is_the_nearest_real_frame() {
    let (_alone, gpu) = alone();
    let scene = SyntheticScene::new(QHD.0, QHD.1, 4);
    let (a, b) = (scene.frame(1.0).unwrap(), scene.frame(1.0 + DT).unwrap());
    let params = FrameGenParams {
        strength: 0.0,
        ..FrameGenParams::default()
    };
    for with in [QUICK, CONVERSION, With::Carried] {
        let Some(mut generator) = loaded(&gpu, QHD, [&a, &b], with) else {
            return;
        };
        let pair = generator.begin_pair(&a, &b, &params);
        let all = [(0.5, &a), (0.25, &a), (0.75, &b)];
        // That engine makes only the one in the middle.
        for &(phase, real) in &all[..if with == QUICK { 1 } else { 3 }] {
            let made = finished(&mut generator, &pair, phase);
            let same = made.read_nv12().unwrap() == real.read_nv12().unwrap();
            assert!(same, "{with:?}, at {phase}");
        }
    }
}

#[test]
fn a_game_of_60_frames_takes_the_quick_way_by_itself() {
    let (_alone, gpu) = alone();
    let scene = SyntheticScene::new(QHD.0, QHD.1, 4);
    let frames: Vec<Frame> = (0..9)
        .map(|i| scene.frame(1.0 + DT / 2.0 * f64::from(i)).unwrap())
        .collect();
    let Some(mut generator) = loaded(&gpu, QHD, [&frames[0], &frames[2]], None) else {
        return;
    };
    let started = Instant::now();
    loop {
        let pair = last_pair(&mut generator, &frames);
        // The last pair of the first round is the first one for that way, which knows nothing of the scene yet.
        let known = pair.verdict() != &Verdict::PartCut;
        let made = known.then(|| finished(&mut generator, &pair, 0.5));
        // Only the engine's own images take longer than this.
        if let Some(made) = made
            && pair.timings().apple.image < Duration::from_millis(1)
        {
            let truth = scene.frame(1.0 + DT / 2.0 * 7.5).unwrap();
            let score = psnr_luma(&made, &truth).unwrap();
            let mixed = psnr_luma(&mix(&frames[7], &frames[8]), &truth).unwrap();
            println!(
                "after {:?}: {score:.2} dB, plain mix {mixed:.2}",
                started.elapsed()
            );
            assert!(score > mixed + 3.0);
            return;
        }
        assert!(
            started.elapsed() < Duration::from_secs(30),
            "never went there"
        );
    }
}

/// Memory of this process as macOS counts it against an app, in megabytes.
fn footprint() -> f64 {
    #[repr(C)]
    struct Usage {
        uuid: [u8; 16],
        // User and system time, two kinds of wakeups, page-ins, wired and resident size, then the footprint.
        values: [u64; 8],
        rest: [u64; 40],
    }
    unsafe extern "C" {
        fn getpid() -> i32;
        fn proc_pid_rusage(pid: i32, flavor: i32, out: *mut Usage) -> i32;
    }
    let mut usage = Usage {
        uuid: [0; 16],
        values: [0; 8],
        rest: [0; 40],
    };
    // SAFETY: flavor 0 fills the first 96 bytes, which the struct has. It asks about this process only.
    let code = unsafe { proc_pid_rusage(getpid(), 0, &mut usage) };
    assert_eq!(code, 0);
    usage.values[7] as f64 / 1e6
}

/// The footprint once everything that was dropped is gone. Metal and VideoToolbox hand memory back in steps, some of them seconds
/// later, also that of the tests before this one: so it counts when it has not fallen for two seconds.
fn settled(gpu: &Gpu) -> f64 {
    let (mut least, mut quiet) = (f64::MAX, 0);
    for _ in 0..60 {
        std::thread::sleep(Duration::from_millis(500));
        gpu.flush_textures();
        let now = footprint();
        quiet = if now < least - 1.0 { 0 } else { quiet + 1 };
        least = least.min(now);
        if quiet == 4 {
            break;
        }
    }
    footprint()
}

#[test]
fn the_detail_costs_little_memory_and_all_of_it_comes_back() {
    let (_alone, gpu) = alone();
    let frames = |(w, h): (u32, u32)| -> Vec<Frame> {
        let scene = SyntheticScene::new(w, h, 4);
        let at = |i: i32| scene.frame(1.0 + DT * f64::from(i)).unwrap();
        (0..4).map(at).collect()
    };
    let [small, large] = [FHD, UHD].map(frames);
    let make = |size, frames: &[Frame]| {
        let mut generator = loaded(&gpu, size, [&frames[0], &frames[1]], CONVERSION)?;
        for two in frames.windows(2) {
            let pair = generator.begin_pair(&two[0], &two[1], &FrameGenParams::default());
            finished(&mut generator, &pair, 0.5);
        }
        Some(generator)
    };
    // The first one leaves behind what Metal and VideoToolbox keep for the life of the process.
    if make(UHD, &large).is_none() {
        return;
    }
    let before = settled(&gpu);
    let one = make(FHD, &small);
    let engine = settled(&gpu) - before;
    drop(one);
    let between = settled(&gpu);
    let one = make(UHD, &large);
    let all = settled(&gpu) - between;
    drop(one);
    println!("{engine:.0} MB for 1080p, {all:.0} MB for 4K");
    const ROUNDS: usize = 5;
    for round in 0..ROUNDS {
        drop(make(UHD, &large));
        println!("round {round}: {:.1} MB", settled(&gpu) - between);
    }
    let left = settled(&gpu) - between;
    println!("{left:.1} MB left after {ROUNDS} more");
    // The image in 4K takes 12.4 MB, three copies of real frames 9.3, what is between across and down 6.2, and what the detail is found
    // with 22.5: 50.4, measured 50 to 51. It was 40 before each cell was looked for in both real frames, which gives an image 0.97 of
    // their finest detail instead of 0.82.
    assert!(all - engine < 55.0, "4K costs too much on top of 1080p");
    assert!(left < 20.0, "memory did not come back");
}

/// Discs with a weak pattern, before ground that goes another way. Between the two there is no motion that fits, and texture that comes
/// from the wrong place shows as black and white scribbles, stronger than anything that is there. At 1080p, where the image is
/// Apple's and only gets the texture of the real frames.
#[test]
fn things_that_move_apart_have_no_scribbles_between_them() {
    let (_alone, gpu) = alone();
    let (w, h) = (FHD.0 as usize, FHD.1 as usize);
    let scene = |i: f64| {
        let mut bytes = vec![128; w * h * 3 / 2];
        for (at, v) in bytes[..w * h].iter_mut().enumerate() {
            let (x, y) = ((at % w) as f64, (at / w) as f64);
            let below = y + 5000.0 - 24.0 * i;
            let ground = 58.0
                + 24.0 * grain(x / 5.0, below / 15.0, 1)
                + 40.0 * grain(x / 60.0, below / 90.0, 2);
            let along = x + 5000.0 + 10.0 * i;
            let from_middle = (along % 120.0 - 60.0).hypot(y % 120.0 - 60.0);
            let share = (30.0 - from_middle).clamp(0.0, 1.0);
            let disc = 160.0
                + 10.0 * grain(along / 5.0, y / 5.0, 3)
                + 10.0 * grain(along / 5.0, y / 5.0, 4)
                + 30.0 * grain(along / 70.0, y / 70.0, 5);
            *v = (ground * (1.0 - share) + disc * share).round() as u8;
        }
        let pts = (i * DT * 1e9) as u64;
        Frame::from_nv12(FHD.0, FHD.1, &bytes, pts, pts).unwrap()
    };
    // By how much each pixel is off the mean of the 5x5 around it.
    let sharp = |frame: &Frame| {
        let bytes = frame.read_nv12().unwrap();
        let mut out = vec![0.0; w * h];
        for y in 2..h - 2 {
            for x in 2..w - 2 {
                let row = |y: usize| {
                    let row = &bytes[y * w + x - 2..=y * w + x + 2];
                    row.iter().map(|v| f32::from(*v)).sum::<f32>()
                };
                let sum: f32 = (y - 2..=y + 2).map(row).sum();
                out[y * w + x] = (f32::from(bytes[y * w + x]) - sum / 25.0).abs();
            }
        }
        out
    };
    let frames: Vec<Frame> = (0..3).map(|i| scene(f64::from(i))).collect();
    let Some(mut generator) = loaded(&gpu, FHD, [&frames[0], &frames[1]], CONVERSION) else {
        return;
    };
    let pair = last_pair(&mut generator, &frames);
    let mut scribbled = 0;
    for phase in PHASES {
        let made = finished(&mut generator, &pair, phase as f32);
        keep(&made, &format!("apart{phase}"));
        let (made, truth) = (sharp(&made), sharp(&scene(1.0 + phase)));
        let mut count = 0;
        for y in 40..h - 40 {
            for x in 40..w - 40 {
                // Something as strong within three pixels excuses it.
                let near = |y: usize| truth[y * w + x - 3..=y * w + x + 3].iter();
                let most = (y - 3..=y + 3)
                    .flat_map(near)
                    .fold(0.0, |a: f32, b| a.max(*b));
                count += usize::from(made[y * w + x] > most + 18.0);
            }
        }
        println!("{phase}: {count} pixels stand out that do not in the scene");
        scribbled += count;
    }
    // 1189 while the texture came along vectors between those of two things, and 248 since it does not.
    assert!(scribbled < 500, "{scribbled} pixels of scribbles");
}
