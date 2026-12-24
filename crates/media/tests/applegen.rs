//! Apple's engine behind [`FrameGen`]. The first run on a Mac takes long, because the models are prepared then.

use std::sync::mpsc;
use std::time::{Duration, Instant};

use b30_core::settings::MotionQuality;
use b30_media::{
    AppleWay, Frame, FrameGen, FrameGenEngine, FrameGenParams, Gpu, Levels, Pair, SyntheticScene,
    Verdict, psnr_luma,
};

const W: u32 = 1920;
const H: u32 = 1080;
const DT: f64 = 1.0 / 30.0;

/// A generator that has its engine, or `None` on a Mac that has none.
fn loaded(gpu: &Gpu, scene: &SyntheticScene) -> Option<FrameGen> {
    if FrameGenEngine::best() != FrameGenEngine::Apple {
        println!("this Mac does not have Apple's engine");
        return None;
    }
    let mut generator = FrameGen::new(gpu, W, H, MotionQuality::Seimbang).unwrap();
    let (a, b) = (scene.frame(0.6).unwrap(), scene.frame(0.6 + DT).unwrap());
    let started = Instant::now();
    loop {
        let asked = Instant::now();
        let pair = generator.begin_pair(&a, &b, &FrameGenParams::default());
        match pair.verdict() {
            Verdict::Ready => return Some(generator),
            Verdict::Loading => assert!(
                asked.elapsed() < Duration::from_millis(100),
                "real frames waited {:?} for the engine",
                asked.elapsed()
            ),
            other => panic!("{other:?}"),
        }
        assert!(
            generator.render(&pair, 0.5).is_none(),
            "an image without an engine"
        );
        assert!(started.elapsed() < Duration::from_secs(30), "no engine");
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn finished(generator: &mut FrameGen, pair: &Pair, phase: f32) -> Frame {
    let (send, receive) = mpsc::channel();
    let frame = generator.render_then(pair, phase, move |_, result| send.send(result).unwrap());
    let frame = frame.unwrap_or_else(|| panic!("{:?}", pair.verdict()));
    receive.recv().unwrap().unwrap();
    frame
}

fn mix(a: &Frame, b: &Frame) -> Frame {
    let both = a
        .read_nv12()
        .unwrap()
        .into_iter()
        .zip(b.read_nv12().unwrap());
    let bytes: Vec<u8> = both.map(|(a, b)| a.midpoint(b)).collect();
    Frame::from_nv12(W, H, &bytes, 0, 0).unwrap()
}

#[test]
fn images_are_where_the_scene_would_be() {
    let gpu = Gpu::new().unwrap();
    let scene = SyntheticScene::new(W, H, 4);
    let Some(mut generator) = loaded(&gpu, &scene) else {
        return;
    };
    let at = |t: f64| scene.frame(t).unwrap();
    let (a, b) = (at(1.0), at(1.0 + DT));
    let pair = generator.begin_pair(&a, &b, &FrameGenParams::default());
    assert_eq!(pair.verdict(), &Verdict::Ready);
    // The engine that the user gets, which can make all of them.
    assert_eq!(pair.timings().apple.way, AppleWay::Conversion);
    let mixed = psnr_luma(&mix(&a, &b), &at(1.0 + DT / 2.0)).unwrap();
    let phases = [0.25, 0.5, 0.75];
    let truths = phases.map(|phase| at(1.0 + DT * phase));
    for (i, phase) in phases.into_iter().enumerate() {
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
    }
}

/// Otherwise generated and real pictures would take turns in two brightnesses.
#[test]
fn images_have_the_levels_of_their_frames() {
    let gpu = Gpu::new().unwrap();
    let scene = SyntheticScene::new(W, H, 4);
    let Some(mut generator) = loaded(&gpu, &scene) else {
        return;
    };
    // In this order, because the buffers of images are used again.
    for (i, levels) in [Levels::Squeezed, Levels::Video, Levels::Squeezed]
        .into_iter()
        .enumerate()
    {
        let at = |t: f64| scene.frame(t).unwrap().with_levels(levels);
        let start = 1.0 + i as f64;
        let (a, b) = (at(start), at(start + DT));
        let pair = generator.begin_pair(&a, &b, &FrameGenParams::default());
        for phase in [0.25, 0.5] {
            let made = finished(&mut generator, &pair, phase);
            assert_eq!(made.levels(), levels, "at {phase} of pair {i}");
        }
    }
}

fn a_still_picture(way: AppleWay) {
    let scene = SyntheticScene::new(W, H, 4);
    with(
        way,
        |i| scene.frame(0.6 + i * DT).unwrap(),
        |generator| still_after(generator, way, &scene),
    );
}

fn still_after(generator: &mut FrameGen, way: AppleWay, scene: &SyntheticScene) {
    let still = scene.frame(1.0).unwrap();
    let again =
        Frame::from_nv12(W, H, &still.read_nv12().unwrap(), 33_000_000, 33_000_000).unwrap();
    let pair = generator.begin_pair(&still, &again, &FrameGenParams::default());
    let made = finished(generator, &pair, 0.5).read_nv12().unwrap();
    let truth = still.read_nv12().unwrap();
    let (luma, chroma) = truth.split_at((W * H) as usize);
    let off = |truth: &[u8], made: &[u8]| {
        let sum: u64 = truth
            .iter()
            .zip(made)
            .map(|(a, b)| u64::from(a.abs_diff(*b)))
            .sum();
        sum as f64 / truth.len() as f64
    };
    let (made_luma, made_chroma) = made.split_at(luma.len());
    let mean = [off(luma, made_luma), off(chroma, made_chroma)];
    println!("{way:?}: mean difference of luma and colour: {mean:.3?} steps");
    assert!(mean[0] < 1.0 && mean[1] < 1.0, "{mean:.3?}");
}

#[test]
fn no_image_crosses_a_cut_and_the_next_pair_is_clean() {
    let gpu = Gpu::new().unwrap();
    let scene = SyntheticScene::new(W, H, 4);
    let Some(mut generator) = loaded(&gpu, &scene) else {
        return;
    };
    let params = FrameGenParams::default();
    let after = SyntheticScene::new(W, H, 9);
    let before = scene.frame(1.0).unwrap();
    let [a, b] = [2.0, 2.0 + DT].map(|t| after.frame(t).unwrap());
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

/// Brightness of a scene that never repeats itself, at a place that may lie between pixels.
fn ground(x: f64, y: f64) -> f64 {
    let waves = (x / 9.0).sin() + (y / 7.0).sin() + ((x + 2.0 * y) / 23.0).sin();
    110.0 + 22.0 * waves + 14.0 * ((x * 0.7 - y) / 41.0).sin()
}

/// A grey frame of what `luma` says.
fn painted(t: f64, luma: impl Fn(f64, f64) -> f64) -> Frame {
    let (w, h) = (W as usize, H as usize);
    let mut bytes = vec![128; w * h * 3 / 2];
    for (i, byte) in bytes[..w * h].iter_mut().enumerate() {
        *byte = luma((i % w) as f64, (i / w) as f64).round() as u8;
    }
    let ns = (t * 1e9) as u64;
    Frame::from_nv12(W, H, &bytes, ns, ns).unwrap()
}

/// Runs the frames through the generator and returns the image between the last two, with the truth.
fn middle_after(
    generator: &mut FrameGen,
    pairs: usize,
    scene: impl Fn(f64) -> Frame,
) -> [Vec<u8>; 2] {
    let frames: Vec<Frame> = (0..=pairs).map(|i| scene(i as f64)).collect();
    let mut made = None;
    for two in frames.windows(2) {
        let pair = generator.begin_pair(&two[0], &two[1], &FrameGenParams::default());
        made = Some(finished(generator, &pair, 0.5));
    }
    let truth = scene(pairs as f64 - 0.5);
    [made.unwrap(), truth].map(|frame| frame.read_nv12().unwrap())
}

/// Every test with the engine that the user gets, and with the one that is only measured.
macro_rules! with_each {
    ($($test:ident: $conversion:ident, $quick:ident;)*) => {$(
        #[test]
        fn $conversion() {
            $test(AppleWay::Conversion);
        }

        #[test]
        #[ignore = "this engine is only for measurements, it shows a fast ball twice"]
        fn $quick() {
            $test(AppleWay::Quick);
        }
    )*};
}

with_each! {
    a_still_picture: a_still_picture_comes_back_as_it_was, quick_a_still_picture;
    the_margin: the_margin_stays_black_and_does_not_leak, quick_the_margin;
    text: text_that_stands_still_stays_as_it_is, quick_text;
    a_ball: a_ball_that_crosses_a_resting_scene_is_not_erased, quick_a_ball;
}

/// Runs `test` with an engine that has seen nothing but frames of this scene.
fn with(way: AppleWay, scene: impl Fn(f64) -> Frame, test: impl Fn(&mut FrameGen)) {
    if FrameGenEngine::best() != FrameGenEngine::Apple {
        println!("this Mac does not have Apple's engine");
        return;
    }
    let gpu = Gpu::new().unwrap();
    let mut generator = FrameGen::new(&gpu, W, H, MotionQuality::Seimbang).unwrap();
    generator.only_way(way).unwrap();
    let (a, b) = (scene(0.0), scene(1.0));
    let started = Instant::now();
    let params = FrameGenParams::default();
    while generator.begin_pair(&a, &b, &params).verdict() == &Verdict::Loading {
        assert!(started.elapsed() < Duration::from_secs(30), "no engine");
        std::thread::sleep(Duration::from_millis(10));
    }
    test(&mut generator);
}

fn the_margin(way: AppleWay) {
    // As the console sends it: left, top, right, bottom.
    const MARGIN: [f64; 4] = [8.0, 5.0, 7.0, 4.0];
    let scene = |i: f64| {
        painted(i / 30.0, move |x, y| {
            let picture = x >= MARGIN[0]
                && y >= MARGIN[1]
                && x < f64::from(W) - MARGIN[2]
                && y < f64::from(H) - MARGIN[3];
            if picture {
                ground(x + 24.0 * i, y + 10.0 * i)
            } else {
                16.0
            }
        })
    };
    with(way, scene, |generator| {
        // It takes 30 frames until the margin is known.
        let [made, truth] = middle_after(generator, 40, scene);
        let (w, h) = (W as usize, H as usize);
        let mut dark = 0;
        for y in 0..h {
            for x in 0..w {
                let (made, truth) = (made[y * w + x], truth[y * w + x]);
                if truth == 16 {
                    assert_eq!(made, 16, "{way:?}: the margin at {x}, {y}");
                } else if x < 80 || y < 80 || x >= w - 80 || y >= h - 80 {
                    // The scene has dark places of its own.
                    dark += u32::from(made < 35 && truth >= 45);
                }
            }
        }
        println!("{way:?}: {dark} dark pixels near the edge");
        assert!(dark < 50, "{way:?}: {dark} dark pixels near the edge");
    });
}

/// Strokes like those of letters.
fn is_text(x: f64, y: f64) -> bool {
    let (x, y) = (x - 300.0, y - 800.0);
    (0.0..240.0).contains(&x)
        && (0.0..24.0).contains(&y)
        && (x % 20.0 < 4.0 || (y < 4.0 && x % 20.0 < 14.0))
}

fn text(way: AppleWay) {
    let scene = |i: f64| {
        painted(i / 30.0, move |x, y| {
            if is_text(x, y) {
                230.0
            } else {
                ground(x + 30.0 * i, y + 12.0 * i)
            }
        })
    };
    with(way, scene, |generator| {
        let [made, _] = middle_after(generator, 8, scene);
        let (mut worst, mut off, mut count, mut twice) = (0, 0, 0, 0);
        for y in 760..864 {
            for x in 240..600 {
                let made = made[y * W as usize + x];
                if is_text(x as f64, y as f64) {
                    worst = worst.max(made.abs_diff(230));
                    off += u32::from(made.abs_diff(230) > 12);
                    count += 1;
                } else {
                    // The scene is never brighter than 190.
                    twice += u32::from(made > 205);
                }
            }
        }
        println!(
            "{way:?}: {off} of {count} pixels of the text are off, at most {worst} steps, and {twice} show it beside its place"
        );
        assert!(
            off * 100 < count,
            "{way:?}: {off} of {count}, at most {worst} steps"
        );
        assert!(twice * 100 < count, "{way:?}: {twice} of {count} twice");
    });
}

/// It is in neither frame at the place where it has to be in between.
fn a_ball(way: AppleWay) {
    // Only the ball moves, 60 pixels per frame.
    let scene = |i: f64| {
        painted(i / 30.0, move |x, y| {
            let (x_ball, y_ball) = (900.0 + 60.0 * (i - 8.0), 500.0);
            let far = (x - x_ball).hypot(y - y_ball);
            let share = (26.0 - far).clamp(0.0, 1.0);
            ground(x, y) * (1.0 - share) + 235.0 * share
        })
    };
    with(way, scene, |generator| {
        let [made, truth] = middle_after(generator, 10, scene);
        let at = |x: usize, y: usize| y * W as usize + x;
        // The ball in the middle of the last pair.
        let centre = 900 + 60 * 3 / 2;
        let (mut there, mut count) = (0, 0);
        for y in 480..520 {
            for x in centre - 20..centre + 20 {
                there += u32::from(made[at(x, y)] > 200);
                count += u32::from(truth[at(x, y)] > 200);
            }
        }
        println!("{way:?}: {there} of {count} pixels of the ball are there");
        assert!(
            there * 10 > count * 8,
            "{way:?}: only {there} of {count} are there"
        );
    });
}
