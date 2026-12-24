//! Images where Apple's engine alone is too slow. For frames larger than 1080p it makes an image of small copies, which
//! gets the detail of the real frames. For games of 60 frames per second it only finds the motion.

use std::sync::mpsc;
use std::time::{Duration, Instant};

use b30_core::settings::MotionQuality;
use b30_media::{
    AppleWay, Frame, FrameGen, FrameGenEngine, FrameGenParams, Gpu, Pair, SyntheticScene, Verdict,
    psnr_luma,
};

const QHD: (u32, u32) = (2560, 1440);
const UHD: (u32, u32) = (3840, 2160);
const FHD: (u32, u32) = (1920, 1080);
const DT: f64 = 1.0 / 30.0;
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
    let started = Instant::now();
    loop {
        let asked = Instant::now();
        let made = generator.begin_pair(pair[0], pair[1], &FrameGenParams::default());
        match made.verdict() {
            Verdict::Ready => return Some(generator),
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
    check_phases(QHD, DT, QUICK, &[0.5]);
    check_phases(QHD, DT, CONVERSION, &[0.25, 0.5, 0.75]);
}

#[test]
fn quick_images_are_where_the_scene_would_be() {
    for size in [FHD, QHD] {
        check_phases(size, DT / 2.0, With::Carried, &[0.25, 0.5, 0.75]);
    }
}

/// Images of a pair that lasts `dt` seconds, against what the scene shows at their time.
fn check_phases(size: (u32, u32), dt: f64, with: With, phases_wanted: &[f64]) {
    let gpu = Gpu::new().unwrap();
    let scene = SyntheticScene::new(size.0, size.1, 4);
    let at = |t: f64| scene.frame(t).unwrap();
    let (a, b) = (at(1.0), at(1.0 + dt));
    let Some(mut generator) = loaded(&gpu, size, [&a, &b], with) else {
        return;
    };
    let pair = generator.begin_pair(&a, &b, &FrameGenParams::default());
    let mixed = psnr_luma(&mix(&a, &b), &at(1.0 + dt / 2.0)).unwrap();
    let phases = [0.25, 0.5, 0.75];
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
    let gpu = Gpu::new().unwrap();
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
    let gpu = Gpu::new().unwrap();
    let scene = SyntheticScene::new(UHD.0, UHD.1, 4);
    let large = slow_pair(&scene, DT / 4.0);
    // As if somebody had enlarged them without a fault.
    let [a, b] = [half(&large[0]), half(&large[1])];
    let Some(mut generator) = loaded(&gpu, FHD, [&a, &b], None) else {
        return;
    };
    generator.enlarge_to(UHD).unwrap();
    generator.only_way(AppleWay::Quick).unwrap();
    let started = Instant::now();
    let mut pair = loop {
        let pair = generator.begin_pair(&a, &b, &FrameGenParams::default());
        if pair.verdict() == &Verdict::Ready {
            break pair;
        }
        assert!(started.elapsed() < Duration::from_secs(30), "no engine");
        std::thread::sleep(Duration::from_millis(5));
    };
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

/// Shade that wanders over moving ground makes a place lighter or darker from one frame to the next. An image in between has the light
/// of its time, not that of the frame its detail is from.
#[test]
fn light_that_changes_is_that_of_the_time_of_the_image() {
    let gpu = Gpu::new().unwrap();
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
    let gpu = Gpu::new().unwrap();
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
        if let Ok(folder) = std::env::var("OUT") {
            std::fs::write(
                format!("{folder}/ball{i}-2560x1440.nv12"),
                image.read_nv12().unwrap(),
            )
            .unwrap();
        }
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
    let gpu = Gpu::new().unwrap();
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
    let frames: Vec<Frame> = (0..3).map(|i| ground(f64::from(i))).collect();
    let truth = fine(&ground(1.5));
    // Of the pieces of 24 pixels, how many look like nothing that is there within three pixels.
    let lost = |made: &Frame| {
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
    // The low latency engine has no motion to give, so there the hardware's carries the frames.
    for with in [QUICK, CONVERSION] {
        let Some(mut generator) = loaded(&gpu, QHD, [&frames[0], &frames[1]], with) else {
            return;
        };
        let pair = last_pair(&mut generator, &frames);
        let lost = lost(&finished(&mut generator, &pair, 0.5));
        println!("{with:?}: {lost:.2} % of the ground is bent");
        assert!(with == QUICK || lost < 1.0, "{lost:.2} % is bent");
    }
}

#[test]
fn what_stands_still_over_a_moving_picture_is_the_real_one() {
    let gpu = Gpu::new().unwrap();
    let scene = SyntheticScene::new(QHD.0, QHD.1, 4);
    let frames: Vec<Frame> = (0..HISTORY)
        .map(|i| scene.frame(1.0 + DT * i as f64).unwrap())
        .collect();
    let Some(mut generator) = loaded(&gpu, QHD, [&frames[0], &frames[1]], CONVERSION) else {
        return;
    };
    let pair = last_pair(&mut generator, &frames);
    let made = finished(&mut generator, &pair, 0.5).read_nv12().unwrap();
    let real = frames[HISTORY - 1].read_nv12().unwrap();
    let before = frames[HISTORY - 2].read_nv12().unwrap();
    let (mut off, mut count) = (0.0, 0.0);
    for rect in scene.hud_rects() {
        for y in rect.y..rect.y + rect.h {
            for x in rect.x..rect.x + rect.w {
                let i = (y * QHD.0 + x) as usize;
                // Only the letters and frames themselves, not what moves behind them.
                if real[i] == before[i] {
                    off += f64::from(made[i].abs_diff(real[i]));
                    count += 1.0;
                }
            }
        }
    }
    println!(
        "HUD: {:.3} steps off on average over {count} pixels",
        off / count
    );
    assert!(count > 10_000.0 && off / count < 1.0);
}

#[test]
fn the_black_margin_of_a_console_stays_where_it_is() {
    let gpu = Gpu::new().unwrap();
    let scene = SyntheticScene::new(QHD.0, QHD.1, 4);
    let [left, top, right, bottom] = [11, 8, 11, 6];
    let framed = |t: f64| {
        let frame = scene.frame(t).unwrap();
        let mut bytes = frame.read_nv12().unwrap();
        let (w, h) = (QHD.0 as usize, QHD.1 as usize);
        for (i, v) in bytes[..w * h].iter_mut().enumerate() {
            let (x, y) = (i % w, i / w);
            let inside = x >= left && x < w - right && y >= top && y < h - bottom;
            // Nothing in the picture is as dark as the margin, so that black inside it can only come from there.
            *v = if inside { (*v).max(60) } else { 16 };
        }
        let pts = (t * 1e9) as u64;
        Frame::from_nv12(QHD.0, QHD.1, &bytes, pts, pts).unwrap()
    };
    let (a, b) = (framed(1.0), framed(1.0 + DT));
    for phase in [0.25, 0.5, 0.75] {
        let Some(mut generator) = loaded(&gpu, QHD, [&a, &b], CONVERSION) else {
            return;
        };
        let pair = generator.begin_pair(&a, &b, &FrameGenParams::default());
        let made = finished(&mut generator, &pair, phase).read_nv12().unwrap();
        let (w, h) = (QHD.0 as usize, QHD.1 as usize);
        let mut dark = Vec::new();
        for (i, v) in made[..w * h].iter().enumerate() {
            let (x, y) = (i % w, i / w);
            let inside = x >= left && x < w - right && y >= top && y < h - bottom;
            // Further in, letters with a sharp edge can be this dark beside it by themselves.
            let near = x < left + 32 || x >= w - right - 32 || y < top + 32 || y >= h - bottom - 32;
            if !inside {
                assert_eq!(*v, 16, "margin at {x}, {y}");
            } else if near {
                dark.extend((*v < 45).then_some((x, y, *v)));
            }
        }
        println!("{phase}: {} dark pixels along the margin", dark.len());
        assert!(dark.is_empty(), "margin in the picture: {dark:?}");
    }
}

#[test]
fn a_still_picture_comes_back_as_it_was() {
    let gpu = Gpu::new().unwrap();
    let scene = SyntheticScene::new(QHD.0, QHD.1, 4);
    let still = scene.frame(1.0).unwrap();
    let truth = still.read_nv12().unwrap();
    let again = Frame::from_nv12(QHD.0, QHD.1, &truth, 33_000_000, 33_000_000).unwrap();
    let Some(mut generator) = loaded(&gpu, QHD, [&still, &again], CONVERSION) else {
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
    println!("mean difference of luma and colour: {mean:.3?} steps");
    assert!(mean[0] < 1.0 && mean[1] < 1.0, "{mean:.3?}");
}

#[test]
fn no_image_crosses_a_cut_and_the_next_pair_is_clean() {
    let gpu = Gpu::new().unwrap();
    let scene = SyntheticScene::new(QHD.0, QHD.1, 4);
    let after = SyntheticScene::new(QHD.0, QHD.1, 9);
    let before = scene.frame(1.0).unwrap();
    let [a, b] = [2.0, 2.0 + DT].map(|t| after.frame(t).unwrap());
    let Some(mut generator) = loaded(&gpu, QHD, [&a, &b], CONVERSION) else {
        return;
    };
    let params = FrameGenParams::default();
    let cut = generator.begin_pair(&before, &a, &params);
    println!("across the cut: {:?}", cut.verdict());
    assert!(generator.render(&cut, 0.5).is_none(), "{:?}", cut.verdict());
    let pair = generator.begin_pair(&a, &b, &params);
    let made = finished(&mut generator, &pair, 0.5);
    let truth = after.frame(2.0 + DT / 2.0).unwrap();
    let score = psnr_luma(&made, &truth).unwrap();
    let mixed = psnr_luma(&mix(&a, &b), &truth).unwrap();
    println!("after the cut: {score:.2} dB, plain mix {mixed:.2}");
    assert!(score > mixed + 3.0);
}

#[test]
fn strength_zero_is_the_nearest_real_frame() {
    let gpu = Gpu::new().unwrap();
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
        for (phase, real) in [(0.25, &a), (0.5, &a), (0.75, &b)] {
            if with == QUICK && phase != 0.5 {
                continue;
            }
            let made = finished(&mut generator, &pair, phase);
            let same = made.read_nv12().unwrap() == real.read_nv12().unwrap();
            assert!(same, "{with:?}, at {phase}");
        }
    }
}

#[test]
fn a_game_of_60_frames_takes_the_quick_way_by_itself() {
    let gpu = Gpu::new().unwrap();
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
        let made = finished(&mut generator, &pair, 0.5);
        // Only the engine's own images take longer than this.
        if pair.timings().apple.image < Duration::from_millis(1) {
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
    let gpu = Gpu::new().unwrap();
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
    assert!(all - engine < 50.0, "4K costs too much on top of 1080p");
    assert!(left < 20.0, "memory did not come back");
}
