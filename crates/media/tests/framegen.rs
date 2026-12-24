//! The shaders of this app, whatever engine this Mac has. Apple's is in `applegen.rs`.

use std::io::Write;
use std::sync::mpsc;
use std::time::Duration;

use b30_core::settings::{HudProtection, MotionLimit, MotionQuality};
use b30_media::{
    Frame, FrameGen, FrameGenEngine, FrameGenParams, Gpu, MediaError, Pair, Rect, SyntheticScene,
    Verdict, psnr_luma,
};

const W: u32 = 2560;
const H: u32 = 1440;
const DT: f64 = 1.0 / 30.0;

fn framegen(gpu: &Gpu, w: u32, h: u32) -> FrameGen {
    FrameGen::with_engine(gpu, w, h, MotionQuality::Seimbang, FrameGenEngine::Own).unwrap()
}

/// Renders a phase and waits until it is complete.
fn finished(framegen: &mut FrameGen, pair: &Pair, phase: f32) -> Frame {
    let (send, receive) = mpsc::channel();
    let frame = framegen.render_then(pair, phase, move |_, result| send.send(result).unwrap());
    let frame = frame.unwrap_or_else(|| panic!("{:?}", pair.verdict()));
    receive.recv().unwrap().unwrap();
    frame
}

/// The real frames of a scene around `t`, and the generated and the true picture in the middle.
struct Middle {
    a: Frame,
    b: Frame,
    made: Frame,
    truth: Frame,
}

fn middle(gpu: &Gpu, scene: &SyntheticScene, t: f64, dt: f64) -> Middle {
    let (a, b) = (scene.frame(t).unwrap(), scene.frame(t + dt).unwrap());
    let mut framegen = framegen(gpu, scene.w, scene.h);
    let pair = framegen.begin_pair(&a, &b, &FrameGenParams::default());
    let made = finished(&mut framegen, &pair, 0.5);
    let truth = scene.frame(t + dt / 2.0).unwrap();
    Middle { a, b, made, truth }
}

fn average(a: &Frame, b: &Frame) -> Frame {
    let (left, right) = (a.read_nv12().unwrap(), b.read_nv12().unwrap());
    let bytes: Vec<u8> = left
        .iter()
        .zip(&right)
        .map(|(a, b)| (u16::from(*a) + u16::from(*b)).div_ceil(2) as u8)
        .collect();
    Frame::from_nv12(a.size().0, a.size().1, &bytes, 0, 0).unwrap()
}

fn mean_luma(frame: &Frame) -> f64 {
    let (w, h) = frame.size();
    let pixels = w as usize * h as usize;
    let bytes = frame.read_nv12().unwrap();
    bytes[..pixels].iter().map(|p| f64::from(*p)).sum::<f64>() / pixels as f64
}

/// The scenes that generated frames are judged on: name, scene, time, and time between real frames.
fn scenes() -> Vec<(&'static str, SyntheticScene, f64, f64)> {
    let full = SyntheticScene::new(W, H, 1);
    let diagonal = SyntheticScene {
        velocity: (917.0, 311.0),
        ..SyntheticScene::new(W, H, 5)
    };
    let popup = SyntheticScene {
        popup_at: Some(0.62),
        ..full.clone()
    };
    let still = SyntheticScene {
        velocity: (0.0, 0.0),
        ..full.clone()
    };
    vec![
        ("full, 30 fps", full.clone(), 0.6, DT),
        ("full, 60 fps", full.clone(), 0.6, DT / 2.0),
        ("diagonal, 30 fps", diagonal.clone(), 0.6, DT),
        ("diagonal, 60 fps", diagonal, 0.6, DT / 2.0),
        ("new text, 30 fps", popup, 0.6, DT),
        ("still camera, 30 fps", still, 0.6, DT),
        (
            "background only",
            SyntheticScene::pan(W, H, 1, (617.0, 233.0)),
            0.6,
            DT,
        ),
        (
            "fast background",
            SyntheticScene::pan(W, H, 1, (2400.0, 500.0)),
            0.6,
            DT,
        ),
    ]
}

#[test]
fn middle_beats_repeat_and_blend() {
    let gpu = Gpu::new().unwrap();
    // Half a dB below what each scene reached, so that a rule for one problem
    // cannot quietly cost quality in another place.
    let least = [37.5, 39.3, 34.0, 32.3, 35.1, 41.7, 45.6, 41.8];
    for ((name, scene, t, dt), least) in scenes().into_iter().zip(least) {
        let m = middle(&gpu, &scene, t, dt);
        let made = psnr_luma(&m.made, &m.truth).unwrap();
        let repeat = psnr_luma(&m.a, &m.truth).unwrap();
        let blend = psnr_luma(&average(&m.a, &m.b), &m.truth).unwrap();
        println!("{name}: made {made:.2}, repeat {repeat:.2}, blend {blend:.2} dB");
        assert!(
            made >= repeat + 3.0 && made >= blend + 3.0,
            "{name}: {made:.2} dB, repeat {repeat:.2}, blend {blend:.2}"
        );
        assert!(made >= least, "{name}: {made:.2} dB instead of {least}");
    }
}

/// `still`, a picture twice as large, seen from closer by this factor: every pixel is the mean of four linear samples.
fn closer(still: &[u8], factor: f64) -> Frame {
    let (w, h) = (W as usize, H as usize);
    let at = |x: f64, y: f64| {
        let (i, j) = (x as usize, y as usize);
        let (fx, fy) = (x.fract(), y.fract());
        let pixel = |i, j| f64::from(still[j * 2 * w + i]);
        let top = pixel(i, j) * (1.0 - fx) + pixel(i + 1, j) * fx;
        let bottom = pixel(i, j + 1) * (1.0 - fx) + pixel(i + 1, j + 1) * fx;
        top * (1.0 - fy) + bottom * fy
    };
    let mut bytes = vec![128; w * h * 3 / 2];
    for (i, pixel) in bytes[..w * h].iter_mut().enumerate() {
        let place = |i: usize, size: usize| {
            let from_middle = i as f64 + 0.5 - size as f64 / 2.0;
            2.0 * from_middle / factor + size as f64 - 0.5
        };
        let (x, y) = (place(i % w, w), place(i / w, h));
        let around = [(-0.5, -0.5), (0.5, -0.5), (-0.5, 0.5), (0.5, 0.5)];
        let sum: f64 = around.iter().map(|(dx, dy)| at(x + dx, y + dy)).sum();
        *pixel = (sum / 4.0).round() as u8;
    }
    Frame::from_nv12(W, H, &bytes, 0, 0).unwrap()
}

/// How close the luma is to the true one, in dB, and the same only at upright edges.
fn closeness(made: &Frame, truth: &Frame) -> [f64; 2] {
    let (made_bytes, truth_bytes) = (made.read_nv12().unwrap(), truth.read_nv12().unwrap());
    let (mut sum, mut pixels) = (0.0, 0.0);
    for i in 1..(W * H) as usize - 1 {
        if truth_bytes[i - 1].abs_diff(truth_bytes[i + 1]) > 30 {
            sum += f64::from(made_bytes[i].abs_diff(truth_bytes[i])).powi(2);
            pixels += 1.0;
        }
    }
    assert!(pixels > 100_000.0, "{pixels} pixels at upright edges");
    let edges = 10.0 * (255.0 * 255.0 * pixels / sum).log10();
    [psnr_luma(made, truth).unwrap(), edges]
}

/// Motion by fractions of a pixel, which is what `Tinggi` samples more sharply for. It used to take the good match for
/// a wrong one at every upright edge and showed the real frame there.
#[test]
fn the_highest_quality_is_the_best_on_slow_motion() {
    let gpu = Gpu::new().unwrap();
    let (walk, look) = (
        SyntheticScene::pan(W, H, 1, (338.0, 13.0)),
        SyntheticScene::pan(W, H, 1, (110.0, 26.0)),
    );
    let still = SyntheticScene::pan(2 * W, 2 * H, 1, (0.0, 0.0));
    let still = still.frame(0.0).unwrap().read_nv12().unwrap();
    let forward = |t: f64| closer(&still, (1.5 * t).exp());
    type Scene<'a> = &'a dyn Fn(f64) -> Frame;
    let scenes: [(&str, Scene); 3] = [
        ("slow pan", &|t| look.frame(t).unwrap()),
        ("walk", &|t| walk.frame(t).unwrap()),
        ("forward", &forward),
    ];
    let mut worse = Vec::new();
    for (name, at) in scenes {
        for t in [0.05, 0.11] {
            let dt = 1.0 / 60.0;
            let (a, b, truth) = (at(t), at(t + dt), at(t + dt / 2.0));
            let [plain, best] = [MotionQuality::Seimbang, MotionQuality::Tinggi].map(|quality| {
                let mut framegen =
                    FrameGen::with_engine(&gpu, W, H, quality, FrameGenEngine::Own).unwrap();
                let pair = framegen.begin_pair(&a, &b, &FrameGenParams::default());
                closeness(&finished(&mut framegen, &pair, 0.5), &truth)
            });
            println!("{name} at {t}: Seimbang {plain:.2?}, Tinggi {best:.2?} dB");
            if best[0] < plain[0] || best[1] < plain[1] {
                worse.push((name, t));
            }
        }
    }
    assert!(worse.is_empty(), "Tinggi is worse: {worse:?}");
}

/// Resizes with a bilinear filter.
fn resized(frame: &Frame, w: u32, h: u32) -> Frame {
    let (from_w, from_h) = frame.size();
    let bytes = frame.read_nv12().unwrap();
    let mut out = Vec::with_capacity((w * h * 3 / 2) as usize);
    // Luma, then the interleaved halves of the chroma.
    let mut plane = |start: u32, (sw, sh): (u32, u32), (dw, dh): (u32, u32), channels: u32| {
        let at = |x: u32, y: u32, c: u32| {
            let (x, y) = (x.min(sw - 1), y.min(sh - 1));
            f64::from(bytes[(start + (y * sw + x) * channels + c) as usize])
        };
        for y in 0..dh {
            for x in 0..dw {
                let source = |i: u32, from: u32, to: u32| {
                    let p = (f64::from(i) + 0.5) * f64::from(from) / f64::from(to) - 0.5;
                    (p.max(0.0) as u32, p.max(0.0).fract())
                };
                let ((x0, fx), (y0, fy)) = (source(x, sw, dw), source(y, sh, dh));
                for c in 0..channels {
                    let top = at(x0, y0, c) * (1.0 - fx) + at(x0 + 1, y0, c) * fx;
                    let bottom = at(x0, y0 + 1, c) * (1.0 - fx) + at(x0 + 1, y0 + 1, c) * fx;
                    out.push((top * (1.0 - fy) + bottom * fy).round() as u8);
                }
            }
        }
    };
    plane(0, (from_w, from_h), (w, h), 1);
    let half = |w: u32, h: u32| (w / 2, h / 2);
    plane(from_w * from_h, half(from_w, from_h), half(w, h), 2);
    Frame::from_nv12(w, h, &out, 0, 0).unwrap()
}

/// The middle of two frames by Apple's low latency interpolation. `None` if this Mac has none.
fn apple_middle(a: &Frame, b: &Frame) -> Option<Frame> {
    use objc2::AnyThread;
    use objc2_core_media::CMTime;
    use objc2_foundation::{NSArray, NSNumber};
    use objc2_video_toolbox::{
        VTFrameProcessor, VTFrameProcessorFrame, VTLowLatencyFrameInterpolationConfiguration,
        VTLowLatencyFrameInterpolationParameters,
    };

    // SAFETY: only asks whether the class works here.
    if !unsafe { VTLowLatencyFrameInterpolationConfiguration::isSupported() } {
        return None;
    }
    let (w, h) = a.size();
    let made = Frame::from_nv12(w, h, &vec![0; (w * h * 3 / 2) as usize], 0, 0).unwrap();
    let wrap = |frame: &Frame, time: i64| {
        // SAFETY: the buffer is a complete frame backed by an IOSurface, as the header asks.
        unsafe {
            VTFrameProcessorFrame::initWithBuffer_presentationTimeStamp(
                VTFrameProcessorFrame::alloc(),
                frame.pixel_buffer(),
                CMTime::new(time, 60),
            )
        }
        .unwrap()
    };
    // SAFETY: all three frames have the size of the configuration, there is one phase for one output,
    // and the call returns when the output is complete.
    unsafe {
        let configuration = VTLowLatencyFrameInterpolationConfiguration::initWithFrameWidth_frameHeight_numberOfInterpolatedFrames(
            VTLowLatencyFrameInterpolationConfiguration::alloc(), w as isize, h as isize, 1,
        ).unwrap();
        let processor = VTFrameProcessor::new();
        processor
            .startSessionWithConfiguration_error(objc2::runtime::ProtocolObject::from_ref(
                &*configuration,
            ))
            .unwrap();
        let parameters = VTLowLatencyFrameInterpolationParameters::initWithSourceFrame_previousFrame_interpolationPhase_destinationFrames(
            VTLowLatencyFrameInterpolationParameters::alloc(),
            &wrap(b, 2),
            &wrap(a, 0),
            &NSArray::from_retained_slice(&[NSNumber::new_f32(0.5)]),
            &NSArray::from_retained_slice(&[wrap(&made, 1)]),
        ).unwrap();
        processor
            .processWithParameters_error(objc2::runtime::ProtocolObject::from_ref(&*parameters))
            .unwrap();
        processor.endSession();
    }
    Some(made)
}

#[test]
fn beats_apple_1080p_upscaled() {
    let gpu = Gpu::new().unwrap();
    for (name, scene, t, dt) in scenes() {
        let m = middle(&gpu, &scene, t, dt);
        let (a, b) = (resized(&m.a, 1920, 1080), resized(&m.b, 1920, 1080));
        let Some(apple) = apple_middle(&a, &b) else {
            // Straight to the terminal, because the test runner hides what a passing test prints.
            let note =
                "\nNOT RUN: beats_apple_1080p_upscaled, no Apple interpolation on this Mac\n";
            std::io::stderr().write_all(note.as_bytes()).unwrap();
            return;
        };
        let made = psnr_luma(&m.made, &m.truth).unwrap();
        let apple = psnr_luma(&resized(&apple, W, H), &m.truth).unwrap();
        // The best that anything could score at 1080p.
        let small = resized(&resized(&m.truth, 1920, 1080), W, H);
        let limit = psnr_luma(&small, &m.truth).unwrap();
        println!("{name}: made {made:.2}, Apple {apple:.2} of at most {limit:.2} dB");
        assert!(made > apple, "{name}: {made:.2} dB, Apple {apple:.2}");
    }
}

/// A picture that is much darker than both real ones would flash. Holds for every scene and phase.
#[test]
fn generated_frames_are_never_much_darker() {
    let gpu = Gpu::new().unwrap();
    let mut framegen = framegen(&gpu, W, H);
    for (name, scene, t, dt) in scenes() {
        let (a, b) = (scene.frame(t).unwrap(), scene.frame(t + dt).unwrap());
        let floor = 0.6 * mean_luma(&a).min(mean_luma(&b));
        let pair = framegen.begin_pair(&a, &b, &FrameGenParams::default());
        for phase in [0.25, 0.5, 0.75] {
            let got = mean_luma(&finished(&mut framegen, &pair, phase));
            assert!(got >= floor, "{name} at {phase}: {got} below {floor}");
        }
    }
}

fn in_rect(rects: &[Rect], mut check: impl FnMut(usize, usize)) {
    for r in rects {
        for y in r.y..r.y + r.h {
            for x in r.x..r.x + r.w {
                check(x as usize, y as usize);
            }
        }
    }
}

#[test]
fn hud_is_untouched() {
    let gpu = Gpu::new().unwrap();
    for (name, scene, t, dt) in scenes() {
        if !scene.hud {
            continue;
        }
        let m = middle(&gpu, &scene, t, dt);
        let (a, made) = (m.a.read_nv12().unwrap(), m.made.read_nv12().unwrap());
        let w = W as usize;
        in_rect(&scene.hud_rects(), |x, y| {
            let luma = y * w + x;
            assert!(
                a[luma].abs_diff(made[luma]) <= 2,
                "{name}: luma at ({x}, {y}) is {} instead of {}",
                made[luma],
                a[luma]
            );
            let chroma = w * H as usize + y / 2 * w + x;
            assert!(
                a[chroma].abs_diff(made[chroma]) <= 2,
                "{name}: chroma at ({x}, {y})"
            );
        });
    }
}

/// Text straight on the moving picture, without a panel, is the hard case.
#[test]
fn hud_text_without_a_panel_stays_readable() {
    let gpu = Gpu::new().unwrap();
    let scene = SyntheticScene::new(W, H, 1);
    let bare = SyntheticScene {
        hud: false,
        ..scene.clone()
    };
    let m = middle(&gpu, &scene, 0.6, DT);
    let (with, without) = (
        m.truth.read_nv12().unwrap(),
        bare.frame(0.6 + DT / 2.0).unwrap().read_nv12().unwrap(),
    );
    let made = m.made.read_nv12().unwrap();
    let rects = scene.hud_rects();
    let mut text = 0;
    let mut wrong = 0;
    for y in 0..H {
        for x in 0..W {
            if rects.iter().any(|r| r.holds(x, y)) {
                continue;
            }
            let i = (y * W + x) as usize;
            if with[i].abs_diff(without[i]) > 40 {
                text += 1;
                wrong += u32::from(with[i].abs_diff(made[i]) > 8);
            }
        }
    }
    assert!(text > 1000, "{text}");
    assert!(
        wrong * 100 <= text * 2,
        "{wrong} of {text} pixels are wrong"
    );
}

#[test]
fn hud_does_not_bend_motion() {
    let gpu = Gpu::new().unwrap();
    let scene = SyntheticScene {
        objects: false,
        ..SyntheticScene::new(W, H, 1)
    };
    let (a, b) = (scene.frame(0.6).unwrap(), scene.frame(0.6 + DT).unwrap());
    let mut framegen = framegen(&gpu, W, H);
    let pair = framegen.begin_pair(&a, &b, &FrameGenParams::default());
    for rect in scene.hud_rects() {
        for y in (rect.y..rect.y + rect.h).step_by(8) {
            for x in (rect.x..rect.x + rect.w).step_by(8) {
                let v = pair.motion_at(x, y).unwrap();
                assert!(
                    (v[0] + 20.0).abs() <= 1.0 && v[1].abs() <= 1.0,
                    "({x}, {y}): {v:?}"
                );
            }
        }
    }
}

#[test]
fn new_text_does_not_smear() {
    let gpu = Gpu::new().unwrap();
    let scene = SyntheticScene {
        popup_at: Some(0.62),
        ..SyntheticScene::new(W, H, 1)
    };
    let bare = SyntheticScene {
        popup_at: None,
        ..scene.clone()
    };
    let m = middle(&gpu, &scene, 0.6, DT);
    let clean = middle(&gpu, &bare, 0.6, DT);
    let with = m.b.read_nv12().unwrap();
    let without = clean.b.read_nv12().unwrap();
    let made = m.made.read_nv12().unwrap();
    let truth = clean.truth.read_nv12().unwrap();
    let real = m.a.read_nv12().unwrap();
    let empty = SyntheticScene {
        objects: false,
        ..bare.clone()
    };
    let empty = empty.frame(0.6).unwrap().read_nv12().unwrap();
    // Scenery that an object hides in A can only come from B, and there the text lies on top of it. No
    // real frame knows what is right in those places, so they are counted apart.
    let hidden_in_a = |i: usize| (i - 12..i - 8).any(|at| real[at] != empty[at]);

    let rect = scene.popup_rect();
    let (mut text, mut shown, mut smeared, mut uncovered) = (0, 0, 0, 0);
    let reach = 40;
    for y in rect.y - reach..rect.y + rect.h + reach {
        for x in rect.x - reach..rect.x + rect.w + reach {
            let i = (y * W + x) as usize;
            let white = made[i] > 225;
            if with[i].abs_diff(without[i]) > 20 {
                text += 1;
                shown += u32::from(white);
            } else if white && truth[i] < 200 && real[i] < 200 && without[i] < 200 {
                if hidden_in_a(i) {
                    uncovered += 1;
                } else {
                    smeared += 1;
                }
            }
        }
    }
    println!("{text} pixels of text, {smeared} smeared, {uncovered} beside an object");
    assert!(text > 5000, "{text}");
    assert!(uncovered <= 300, "{uncovered} beside an object");
    let share = f64::from(shown) / f64::from(text);
    assert!(
        !(0.02..=0.98).contains(&share),
        "{shown} of {text} text pixels are shown: broken letters"
    );
    assert!(
        f64::from(smeared) <= 0.002 * f64::from(text),
        "{smeared} pixels of text in the wrong place, of {text}"
    );
}

#[test]
fn no_border_tint() {
    let gpu = Gpu::new().unwrap();
    for shift in [60.0, -60.0] {
        let scene = SyntheticScene::pan(W, H, 3, (0.0, shift / DT));
        let m = middle(&gpu, &scene, 0.6, DT);
        let (made, truth) = (m.made.read_nv12().unwrap(), m.truth.read_nv12().unwrap());
        let (w, h) = (W as usize, H as usize);
        for row in (0..48).chain(h / 2 - 48..h / 2) {
            for x in 0..w {
                let i = w * h + row * w + x;
                assert!(
                    made[i].abs_diff(truth[i]) <= 4,
                    "shift {shift}: chroma row {row}, column {x} is {} instead of {}",
                    made[i],
                    truth[i]
                );
            }
        }
    }
}

#[test]
fn scene_cut_generates_nothing() {
    let gpu = Gpu::new().unwrap();
    let mut framegen = framegen(&gpu, W, H);
    for seed in 0..3 {
        let a = SyntheticScene::new(W, H, seed).frame(0.3).unwrap();
        let b = SyntheticScene::new(W, H, seed + 10).frame(0.3).unwrap();
        let pair = framegen.begin_pair(&a, &b, &FrameGenParams::default());
        assert_eq!(pair.verdict(), &Verdict::SceneCut);
        assert!(pair.confidence() < 0.5, "{}", pair.confidence());
        assert!(framegen.render(&pair, 0.5).is_none());
        assert_eq!(framegen.last_error(), None);
    }
    // And it goes on with the next scene.
    let scene = SyntheticScene::new(W, H, 10);
    let (a, b) = (scene.frame(0.3).unwrap(), scene.frame(0.3 + DT).unwrap());
    let pair = framegen.begin_pair(&a, &b, &FrameGenParams::default());
    assert!(pair.confidence() > 0.8, "{}", pair.confidence());
    assert!(framegen.render(&pair, 0.5).is_some());
}

/// A picture of one grey, with a block of white text lines of `text` by 40 pixels if that is not zero.
fn flat(luma: u8, text: usize) -> Frame {
    let (w, h) = (W as usize, H as usize);
    let mut bytes = vec![luma; w * h];
    bytes.resize(w * h * 3 / 2, 128);
    for y in (0..40).filter(|y| y % 8 < 4) {
        for x in (0..text).filter(|x| x % 12 < 6) {
            bytes[(700 + y) * w + 1100 + x] = 235;
        }
    }
    Frame::from_nv12(W, H, &bytes, 0, 0).unwrap()
}

/// `frame` in another light: `light` gives a gain and what is added to luma, for each luma pixel.
fn lit(frame: &Frame, light: impl Fn(usize, usize) -> (f64, f64)) -> Frame {
    let (w, h) = (W as usize, H as usize);
    let mut bytes = frame.read_nv12().unwrap();
    let (luma, chroma) = bytes.split_at_mut(w * h);
    for (i, byte) in luma.iter_mut().enumerate() {
        let (gain, add) = light(i % w, i / w);
        let level = 16.0 + (f64::from(*byte) - 16.0) * gain + add;
        *byte = level.round().clamp(16.0, 235.0) as u8;
    }
    for (i, byte) in chroma.iter_mut().enumerate() {
        let (gain, _) = light(i % w, i / w * 2);
        *byte = (128.0 + (f64::from(*byte) - 128.0) * gain).round() as u8;
    }
    Frame::from_nv12(W, H, &bytes, 0, 0).unwrap()
}

/// `frame` with every pixel this much closer to black.
fn dimmed(frame: &Frame, light: f64) -> Frame {
    lit(frame, |_, _| (light, 0.0))
}

/// How many pixels are more than 24 levels outside what this place shows in `others`.
fn far_off(made: &Frame, others: [&Frame; 3]) -> usize {
    let made = made.read_nv12().unwrap();
    let others = others.map(|frame| frame.read_nv12().unwrap());
    (0..W as usize * H as usize)
        .filter(|&i| {
            let near = others.each_ref().map(|frame| frame[i]);
            let low = near.iter().min().unwrap().saturating_sub(24);
            let high = near.iter().max().unwrap().saturating_add(24);
            !(low..=high).contains(&made[i])
        })
        .count()
}

/// Makes the middle picture of a pair that must be ready. Returns how much better it is than repeating
/// the better one of the real frames, in dB.
fn gain_over_repeat(framegen: &mut FrameGen, name: &str, at: impl Fn(f64) -> Frame) -> f64 {
    let (a, b, truth) = (at(0.0), at(1.0), at(0.5));
    let pair = framegen.begin_pair(&a, &b, &FrameGenParams::default());
    let (confidence, change) = (pair.confidence(), pair.brightness_change());
    assert_eq!(
        pair.verdict(),
        &Verdict::Ready,
        "{name}: confidence {confidence}, brightness change {change}"
    );
    let made = psnr_luma(&finished(framegen, &pair, 0.5), &truth).unwrap();
    let repeat = [a, b].map(|real| psnr_luma(&real, &truth).unwrap());
    let repeat = repeat[0].max(repeat[1]);
    println!(
        "{name}: made {made:.1}, repeat {repeat:.1} dB, confidence {confidence:.2}, change {change:.2}"
    );
    made - repeat
}

#[test]
fn cuts_to_and_from_flat_pictures_generate_nothing() {
    let gpu = Gpu::new().unwrap();
    let mut framegen = framegen(&gpu, W, H);
    let scene = SyntheticScene::new(W, H, 1).frame(0.6).unwrap();
    for (name, other) in [
        ("black", flat(16, 0)),
        ("dark grey", flat(60, 0)),
        ("grey", flat(120, 0)),
        ("black with a little text", flat(16, 240)),
    ] {
        for (a, b, way) in [(&scene, &other, "to"), (&other, &scene, "from")] {
            let pair = framegen.begin_pair(a, b, &FrameGenParams::default());
            assert_eq!(pair.verdict(), &Verdict::SceneCut, "{way} {name}");
            assert!(pair.confidence() < 0.3, "{way} {name}");
            assert!(framegen.render(&pair, 0.5).is_none(), "{way} {name}");
        }
    }
    // A logo that stays is found again, but most of what there was is gone.
    let texture = scene.read_nv12().unwrap();
    let (logo, window) = ([200, 200, 128, 128], [700, 300, 1200, 800]);
    let picture = |places: &[[usize; 4]]| pieces(&texture, 60, places, [0.0; 2], 0.0);
    let (full, empty) = (picture(&[logo, window]), picture(&[logo]));
    for (a, b) in [(&full, &empty), (&empty, &full)] {
        let pair = framegen.begin_pair(a, b, &FrameGenParams::default());
        assert_eq!(pair.verdict(), &Verdict::SceneCut, "{}", pair.confidence());
    }
    // Text that goes away leaves nothing to find again either.
    let (text, black) = (flat(16, 240), flat(16, 0));
    for (a, b) in [(&text, &black), (&black, &text)] {
        let pair = framegen.begin_pair(a, b, &FrameGenParams::default());
        assert_eq!(pair.verdict(), &Verdict::SceneCut);
    }
}

/// Without detail there is nothing to lose, so flat pictures count as found again: the result is one of
/// them, or something between when they are nearly the same.
#[test]
fn flat_pictures_stay_flat() {
    let gpu = Gpu::new().unwrap();
    let mut framegen = framegen(&gpu, W, H);
    for (from, to) in [
        (16, 16),
        (120, 120),
        (16, 17),
        (60, 63),
        (16, 120),
        (120, 16),
    ] {
        let (a, b) = (flat(from, 0), flat(to, 0));
        let pair = framegen.begin_pair(&a, &b, &FrameGenParams::default());
        assert_eq!(pair.verdict(), &Verdict::Ready, "{from} to {to}");
        assert_eq!(pair.confidence(), 1.0);
        for phase in [0.25, 0.5, 0.75] {
            let made = finished(&mut framegen, &pair, phase).read_nv12().unwrap();
            let luma = &made[..W as usize * H as usize];
            let (low, high) = (from.min(to), from.max(to));
            assert!(
                luma.iter()
                    .all(|&p| p == luma[0] && (low..=high).contains(&p)),
                "{from} to {to} at {phase}: starts with {}",
                luma[0]
            );
        }
    }
}

/// Exposure changes all the time in games, in dark and in bright pictures. That is no reason to give up
/// smooth motion.
#[test]
fn brightness_changes_in_motion_are_smoothed() {
    let gpu = Gpu::new().unwrap();
    let mut framegen = framegen(&gpu, W, H);
    // Mean luma, the light on the scene that gives it, and the largest change to try. At 178 a change of
    // 5% is 8 levels, too much to find places again.
    for (mean, gain, add, most) in [
        (90, 0.8, 0.0, 5),
        (120, 0.8, 30.0, 5),
        (142, 0.6, 70.0, 5),
        (178, 0.5, 115.0, 4),
    ] {
        for shift in [10.0, 20.0, 40.0] {
            let scene = SyntheticScene::pan(W, H, 1, (shift / DT, 0.0));
            let real = [0.0, 0.5, 1.0].map(|k| {
                let frame = scene.frame(0.6 + DT * k).unwrap();
                lit(&frame, |_, _| (gain, add))
            });
            let measured = mean_luma(&real[0]);
            assert!((measured - f64::from(mean)).abs() < 3.0, "{measured}");
            for percent in (1..=most).flat_map(|p| [p, -p]) {
                let name = format!("mean {mean}, {shift} pixels, {percent}% lighter");
                let better = gain_over_repeat(&mut framegen, &name, |k| {
                    let light = 1.0 + f64::from(percent) / 100.0 * k;
                    dimmed(&real[(k * 2.0) as usize], light)
                });
                assert!(better >= 10.0, "{name}: {better:.1} dB");
            }
        }
    }
}

/// Something bright moves the average of the picture, but only part of the picture changes.
#[test]
fn bright_things_are_no_fade() {
    let gpu = Gpu::new().unwrap();
    let mut framegen = framegen(&gpu, W, H);
    let scene = SyntheticScene::pan(W, H, 1, (-10.0 / DT, 0.0));
    let real = |k: f64| scene.frame(0.6 + DT * k).unwrap();
    for speed in [20.0, 60.0] {
        let better = gain_over_repeat(&mut framegen, &format!("object at {speed}"), |k| {
            lit(&real(k), |x, y| {
                let inside = (x as f64) < 300.0 + speed * k && (300..1100).contains(&y);
                if inside { (0.15, 180.0) } else { (0.6, 0.0) }
            })
        });
        // The outline moves over a texture that does not, which costs some of the picture inside.
        assert!(better >= 8.0, "object at {speed}: {better:.1} dB");
    }

    // A flash over a tenth of the picture, with a hard and a soft edge.
    let scene = SyntheticScene::pan(W, H, 1, (20.0 / DT, 0.0));
    let real = |k: f64| scene.frame(0.6 + DT * k).unwrap();
    let area = 0.1 * f64::from(W * H) / std::f64::consts::PI;
    for soft in [false, true] {
        let better = gain_over_repeat(&mut framegen, &format!("flash, soft {soft}"), |k| {
            lit(&real(k), |x, y| {
                let (x, y) = (x as f64 - 1280.0, y as f64 - 720.0);
                let far = (x * x + y * y) / area;
                let there = if soft {
                    (-far).exp()
                } else {
                    f64::from(u8::from(far < 1.0))
                };
                (0.6, 15.0 * k * there)
            })
        });
        assert!(better >= 10.0, "flash, soft {soft}: {better:.1} dB");
    }
}

/// Fades of 24 pairs or more, up to 4 levels per pair, are smoothed until they reach black. Those of 16 have
/// blocks from somewhere else in them, and with a still camera look no better than a repeat, so they are
/// left to the real frames.
#[test]
fn slow_fades_are_smoothed_and_fast_ones_left_alone() {
    let gpu = Gpu::new().unwrap();
    let mut framegen = framegen(&gpu, W, H);
    for velocity in [0.0, 600.0] {
        let scene = SyntheticScene {
            velocity: (velocity, 0.0),
            objects: false,
            ..SyntheticScene::new(W, H, 1)
        };
        // How many pairs a fade takes, which of them to try, and how many of the 3.7 million pixels may be
        // far off. Those are small patches of scenery from the wrong place, spread over the picture.
        for (steps, stride, most_wrong) in [
            (8, 1, 0),
            (16, 2, 0),
            (24, 3, 5000),
            (40, 5, 1500),
            (130, 13, 400),
        ] {
            let at = |step: f64| {
                let real = scene.frame(0.6 + DT * step).unwrap();
                dimmed(&real, 1.0 - step / f64::from(steps))
            };
            for step in (0..steps).step_by(stride).chain([steps - 1]) {
                let (light, dark) = (f64::from(step), f64::from(step) + 1.0);
                for (from, to) in [(light, dark), (dark, light)] {
                    let what = format!("{velocity} px/s, {steps} steps, {from} to {to}");
                    let (a, b) = (at(from), at(to));
                    let pair = framegen.begin_pair(&a, &b, &FrameGenParams::default());
                    let (sure, change) = (pair.confidence(), pair.brightness_change());
                    let what = format!("{what}: confidence {sure:.2}, change {change:.2}");
                    let ready = match pair.verdict() {
                        Verdict::Ready => true,
                        Verdict::Fade | Verdict::SceneCut => false,
                        verdict => panic!("{what}: {verdict:?}"),
                    };
                    if steps <= 16 {
                        assert!(!ready, "{what}");
                    } else if step < steps - 1 {
                        // The last step is to a black picture, which may count as a cut.
                        assert!(ready, "{what}: {:?}", pair.verdict());
                    }
                    if !ready {
                        continue;
                    }
                    let made = finished(&mut framegen, &pair, 0.5);
                    let truth = at((from + to) / 2.0);
                    let [quality, first, second] =
                        [&made, &a, &b].map(|frame| psnr_luma(frame, &truth).unwrap());
                    let better = quality - first.max(second);
                    let wrong = far_off(&made, [&a, &b, &truth]);
                    println!("{what}: {quality:.1} dB, {better:.1} better, {wrong} far off");
                    assert!(wrong <= most_wrong, "{what}: {wrong} pixels");
                    if velocity == 0.0 {
                        // A repeat is nearly right by itself here. Do no visible harm.
                        assert!(quality >= 40.0, "{what}: {quality:.1} dB");
                    } else {
                        // Near black there is little left to see, or to gain.
                        let least = if step < steps * 2 / 3 { 10.0 } else { 0.0 };
                        assert!(better >= least, "{what}: {better:.1} dB");
                    }
                }
            }
        }
    }
}

/// Places that move against the camera get lighter and darker in equal parts, as in a zoom.
#[test]
fn opposite_motion_is_no_fade() {
    let gpu = Gpu::new().unwrap();
    let mut framegen = framegen(&gpu, W, H);
    let sides = [30.0, -30.0].map(|shift| SyntheticScene::pan(W, H, 1, (0.0, shift / DT)));
    let better = gain_over_repeat(&mut framegen, "halves apart", |k| {
        let [mut left, right] = sides
            .each_ref()
            .map(|scene| scene.frame(0.6 + DT * k).unwrap().read_nv12().unwrap());
        let w = W as usize;
        for (left, right) in left.chunks_mut(w).zip(right.chunks(w)) {
            left[w / 2..].copy_from_slice(&right[w / 2..]);
        }
        Frame::from_nv12(W, H, &left, 0, 0).unwrap()
    });
    assert!(better >= 10.0, "{better:.1} dB");
}

/// A fade near the limit must not switch between smooth and not from one pair to the next.
#[test]
fn a_fade_near_the_limit_does_not_flicker() {
    let gpu = Gpu::new().unwrap();
    let mut framegen = framegen(&gpu, W, H);
    let scene = SyntheticScene::pan(W, H, 1, (20.0 / DT, 0.0));
    let at = |k: f64, light: f64| dimmed(&scene.frame(0.6 + DT * k).unwrap(), light);
    let params = FrameGenParams::default();
    let frames = [
        at(0.0, 0.75),
        at(1.0, 0.67),
        at(2.0, 0.62),
        at(3.0, 0.62),
        at(4.0, 0.57),
    ];
    let mut next = |i: usize| {
        let pair = framegen.begin_pair(&frames[i], &frames[i + 1], &params);
        println!("{i}: {:?} {:.2}", pair.verdict(), pair.brightness_change());
        (pair.verdict().clone(), pair.brightness_change())
    };
    assert_eq!(next(0).0, Verdict::Fade);
    let (after_fade, change) = next(1);
    assert!((0.32..0.43).contains(&change.abs()), "{change}");
    assert_eq!(after_fade, Verdict::Fade);
    assert_eq!(next(2).0, Verdict::Ready);
    // The same change after a steady picture, and after a jump, which has no pair before it.
    let (after_steady, change) = next(3);
    assert!((0.32..0.43).contains(&change.abs()), "{change}");
    assert_eq!(after_steady, Verdict::Ready);
    assert_eq!(next(0).0, Verdict::Fade);
    assert_eq!(next(3).0, Verdict::Ready);
}

/// A flat picture with pieces of a texture on it, `k` frames after they started moving.
fn pieces(texture: &[u8], ground: u8, places: &[[usize; 4]], speed: [f64; 2], k: f64) -> Frame {
    let (w, h) = (W as usize, H as usize);
    let mut bytes = vec![ground; w * h];
    bytes.resize(w * h * 3 / 2, 128);
    for &[x, y, across, down] in places {
        let to = [(x, speed[0]), (y, speed[1])].map(|(at, v)| (at as f64 + v * k) as usize);
        for row in 0..down {
            let from = (y + row) * w + x;
            // What passes the right edge is not in the picture.
            let across = across.min(w.saturating_sub(to[0]));
            let to = (to[1] + row) * w + to[0];
            bytes[to..to + across].copy_from_slice(&texture[from..from + across]);
        }
    }
    Frame::from_nv12(W, H, &bytes, 0, 0).unwrap()
}

/// An inventory, a map or a video that opens or closes beside a panel that stays. Most of the picture goes on,
/// so this is no cut. The part that changed has no motion to follow: torn pieces of both frames were 44,000
/// to 89,000 pixels at phase 0.5. One repeated real frame is not seen, so such a pair makes no picture.
#[test]
fn a_window_that_opens_or_closes_is_not_torn() {
    let gpu = Gpu::new().unwrap();
    let mut framegen = framegen(&gpu, W, H);
    let texture = SyntheticScene::pan(W, H, 1, (0.0, 0.0));
    let texture = texture.frame(0.6).unwrap().read_nv12().unwrap();
    let panel = [60, 60, 700, 1300];
    for width in [600, 900, 1200, 1500, 1700] {
        let window = [800, 60, width, 1300];
        for ground in [16, 90, 109, 130, 200] {
            for speed in [[0.0, 0.0], [0.0, 20.0], [20.0, 0.0]] {
                let open = |k: f64| pieces(&texture, ground, &[panel, window], speed, k);
                let shut = |k: f64| pieces(&texture, ground, &[panel], speed, k);
                for (way, a, b) in [
                    ("closes", open(0.0), shut(1.0)),
                    ("opens", shut(0.0), open(1.0)),
                ] {
                    let pair = framegen.begin_pair(&a, &b, &FrameGenParams::default());
                    let what = format!(
                        "{width} wide on {ground} {way}, panel at {speed:?}: {:?}, {:.2}, detail {:.2}",
                        pair.verdict(),
                        pair.confidence(),
                        pair.detail_change()
                    );
                    match pair.verdict() {
                        // Black and white ground change the light so much that it may count as a fade, and
                        // a wide window that opens brings so much that it may count as a cut.
                        Verdict::PartCut | Verdict::Fade | Verdict::SceneCut => continue,
                        Verdict::Ready => {}
                        verdict => panic!("{what}: {verdict:?}"),
                    }
                    for phase in [0.25, 0.5, 0.75] {
                        let made = finished(&mut framegen, &pair, phase);
                        let wrong = far_off(&made, [&a, &b, &shut(f64::from(phase))]);
                        println!("{what}, at {phase}: {wrong} far off");
                        assert!(wrong < 1000, "{what}, at {phase}: {wrong} pixels");
                    }
                }
            }
        }
    }
}

/// A window costs the one pair in which it opens or closes. The pairs before and after are smoothed.
#[test]
fn only_the_pair_of_an_event_is_left_out() {
    let gpu = Gpu::new().unwrap();
    let mut framegen = framegen(&gpu, W, H);
    let texture = SyntheticScene::pan(W, H, 1, (0.0, 0.0));
    let texture = texture.frame(0.6).unwrap().read_nv12().unwrap();
    let (panel, window) = ([60, 60, 700, 1300], [800, 60, 600, 1300]);
    for speed in [[0.0, 0.0], [20.0, 0.0]] {
        let open = |k: f64| pieces(&texture, 109, &[panel, window], speed, k);
        let shut = |k: f64| pieces(&texture, 109, &[panel], speed, k);
        // Open, shut for two frames, open, and shut again at once.
        let frames = [0.0, 1.0].map(open).into_iter();
        let frames = frames.chain([2.0, 3.0].map(shut)).chain([open(4.0)]);
        let frames: Vec<_> = frames.chain([5.0, 6.0].map(shut)).collect();
        let verdicts: Vec<_> = frames
            .windows(2)
            .map(|pair| {
                let pair = framegen.begin_pair(&pair[0], &pair[1], &FrameGenParams::default());
                pair.verdict().clone()
            })
            .collect();
        let (go, stop) = (Verdict::Ready, Verdict::PartCut);
        let expected = [&go, &stop, &go, &stop, &stop, &go].map(Clone::clone);
        assert_eq!(verdicts, expected, "panel at {speed:?}");

        // A cut from another picture to the panel and its window, which closes right after. What the cut
        // took away is no motion that the next pair could go on with.
        let mut other = texture.clone();
        other[..(W * H) as usize].reverse();
        let full = Frame::from_nv12(W, H, &other, 0, 0).unwrap();
        let frames = [full, open(1.0), shut(2.0)];
        let verdicts = frames.windows(2).map(|pair| {
            let pair = framegen.begin_pair(&pair[0], &pair[1], &FrameGenParams::default());
            pair.verdict().clone()
        });
        let expected = [Verdict::SceneCut, Verdict::PartCut];
        assert_eq!(verdicts.collect::<Vec<_>>(), expected, "panel at {speed:?}");

        // Another window, in pictures that have nothing to do with the ones before.
        for _ in 0..2 {
            let pair = framegen.begin_pair(&open(0.0), &shut(1.0), &FrameGenParams::default());
            assert_eq!(pair.verdict(), &Verdict::PartCut, "panel at {speed:?}");
        }
    }
}

/// How a flat thing in front of the scenery is drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Slab {
    Plain,
    /// A soft shade, 6 levels up and down.
    Shaded,
    Outlined,
    /// With six bright spots.
    Spotted,
}

/// Scenery that passes at `camera` pixels per frame, and in front of it three upright slabs of 300 by 800
/// pixels, each of one colour, that move sideways at `speed`. The picture `k` frames on.
fn slabs(scenery: &[u8], kind: Slab, camera: f64, speed: f64, k: f64) -> Frame {
    let (w, h) = (W as usize, H as usize);
    let mut bytes = vec![128; w * h * 3 / 2];
    let shift = camera * k;
    let (whole, part) = (shift.floor() as usize, shift.fract());
    for y in 0..h {
        for x in 0..w {
            let at = |x: usize| f64::from(scenery[y * w + (x + whole).min(w - 1)]);
            bytes[y * w + x] = (at(x) * (1.0 - part) + at(x + 1) * part).round() as u8;
        }
    }
    for i in 0..3 {
        let left = 350 + 800 * i + (speed * k) as usize;
        let colour = 60.0 + 70.0 * i as f64;
        for y in 0..800 {
            for x in 0..300 {
                let rim = !(5..295).contains(&x) || !(5..795).contains(&y);
                let spot = (0..6).any(|j| {
                    let middle = [80 + 140 * (j % 2), 80 + 130 * j];
                    f64::hypot(x as f64 - middle[0] as f64, y as f64 - middle[1] as f64) < 22.0
                });
                let shade = 6.0 * (x as f64 / 23.0).sin() * (y as f64 / 31.0).cos();
                let level = match kind {
                    Slab::Outlined if rim => 20.0,
                    Slab::Spotted if spot => 230.0,
                    Slab::Shaded => colour + shade,
                    _ => colour,
                };
                bytes[(300 + y) * w + left + x] = level.round() as u8;
            }
        }
    }
    Frame::from_nv12(W, H, &bytes, 0, 0).unwrap()
}

/// How many pixels are more than 24 levels from the truth.
fn wrong_pixels(made: &Frame, truth: &Frame) -> usize {
    let (made, truth) = (made.read_nv12().unwrap(), truth.read_nv12().unwrap());
    let pixels = W as usize * H as usize;
    let off = |i: &usize| made[*i].abs_diff(truth[*i]) > 24;
    (0..pixels).filter(off).count()
}

/// A pillar, a wall, a panel that slides or a body in one colour has no detail of its own, only edges, and
/// the scenery it covers and uncovers has no counterpart in the other frame. That is motion all the same:
/// the edges must be halfway, not where the nearest real frame has them. Held edges judder for as long as
/// the thing moves, and came to 23 to 29 dB here, hardly better than a repeat.
#[test]
fn flat_things_keep_moving_over_scenery() {
    let gpu = Gpu::new().unwrap();
    let mut framegen = framegen(&gpu, W, H);
    let scenery = SyntheticScene::pan(W, H, 1, (0.0, 0.0));
    let scenery = scenery.frame(0.6).unwrap().read_nv12().unwrap();
    // Camera and slab in pixels per frame, the least quality in dB, and the most pixels far from the truth.
    for (kind, camera, speed, least, most_wrong) in [
        (Slab::Plain, 0.0, 20.0, 34.6, 12_600),
        (Slab::Plain, 0.0, 40.0, 32.3, 21_400),
        (Slab::Plain, 0.0, 60.0, 30.1, 35_700),
        (Slab::Plain, 0.0, 90.0, 27.4, 74_900),
        (Slab::Plain, 15.0, 30.0, 31.8, 27_600),
        (Slab::Plain, 15.0, 60.0, 29.6, 46_900),
        (Slab::Shaded, 0.0, 60.0, 32.3, 22_000),
        (Slab::Outlined, 0.0, 60.0, 27.1, 58_100),
        (Slab::Spotted, 0.0, 60.0, 29.3, 41_200),
    ] {
        let at = |k: f64| slabs(&scenery, kind, camera, speed, k);
        let (a, b, truth) = (at(0.0), at(1.0), at(0.5));
        let pair = framegen.begin_pair(&a, &b, &FrameGenParams::default());
        let what = format!("{kind:?} at {speed}, camera at {camera}");
        assert_eq!(pair.verdict(), &Verdict::Ready, "{what}");
        let made = finished(&mut framegen, &pair, 0.5);
        let quality = psnr_luma(&made, &truth).unwrap();
        let repeat = [&a, &b].map(|real| psnr_luma(real, &truth).unwrap());
        let wrong = wrong_pixels(&made, &truth);
        println!(
            "{what}: {quality:.1} dB, repeat {:.1}, {wrong} far off",
            repeat[0].max(repeat[1])
        );
        assert!(quality >= least, "{what}: {quality:.1} dB");
        assert!(wrong <= most_wrong, "{what}: {wrong} pixels");
    }
}

/// Motion changes the picture by as much in every pair. Something that sets off, or that leaves the picture
/// for good, is no event either, however much of it there is.
#[test]
fn motion_that_goes_on_is_no_event() {
    let gpu = Gpu::new().unwrap();
    let mut framegen = framegen(&gpu, W, H);
    let scenery = SyntheticScene::pan(W, H, 1, (0.0, 0.0));
    let scenery = scenery.frame(0.6).unwrap().read_nv12().unwrap();

    // Slabs that stand, and then set off at 60 pixels per frame.
    let at = |k: f64| slabs(&scenery, Slab::Plain, 0.0, 60.0, k);
    let frames = [at(0.0), at(0.0), at(1.0), at(2.0)];
    for (i, pair) in frames.windows(2).enumerate() {
        let truth = at((i as f64 - 0.5).max(0.0));
        let pair = framegen.begin_pair(&pair[0], &pair[1], &FrameGenParams::default());
        assert_eq!(pair.verdict(), &Verdict::Ready, "slabs, pair {i}");
        let quality = psnr_luma(&finished(&mut framegen, &pair, 0.5), &truth).unwrap();
        println!("slabs, pair {i}: {quality:.1} dB");
        assert!(
            quality >= [60.0, 30.0, 28.4][i],
            "slabs, pair {i}: {quality:.1} dB"
        );
    }

    // Something flat and close, 1600 pixels wide, passes at 200 pixels per frame while the scenery moves at
    // 15: a pillar or a wall beside the camera. First it leaves and only uncovers, then the next one comes
    // in and only covers, 7% of the picture in every pair. At 240 pixels per frame the first pair of each is
    // left out, like the first of the wipe below.
    let passing = |k: usize| {
        let w = W as usize;
        let mut bytes = scenery.clone();
        for row in bytes[..w * H as usize].chunks_mut(w) {
            row.rotate_left(15 * k);
            for (x, pixel) in row.iter_mut().enumerate() {
                if (160..1760).contains(&((x + 200 * k) % 4000)) {
                    *pixel = 60;
                }
            }
        }
        Frame::from_nv12(W, H, &bytes, 0, 0).unwrap()
    };
    let mut a = passing(0);
    for k in 1..=20 {
        let b = passing(k);
        let pair = framegen.begin_pair(&a, &b, &FrameGenParams::default());
        println!(
            "passing, pair {k}: {:?}, detail {:.3}",
            pair.verdict(),
            pair.detail_change()
        );
        assert_eq!(pair.verdict(), &Verdict::Ready, "passing, pair {k}");
        a = b;
    }

    // A fast pan down brings in a strip of new scenery in every pair, larger than many a window. It was
    // nowhere before, so it says nothing, whatever the rows at the edge looked like: here they were flat.
    let (w, h, step) = (W as usize, H as usize, 160);
    let mut banded = scenery.clone();
    banded[step * w..(step + 16) * w].fill(109);
    let mut above = banded.clone();
    above[..w * h].rotate_left(step * w);
    let (a, b) = [above, banded]
        .map(|bytes| Frame::from_nv12(W, H, &bytes, 0, 0).unwrap())
        .into();
    let fast = FrameGenParams {
        limit: MotionLimit::Tinggi,
        ..FrameGenParams::default()
    };
    let pair = framegen.begin_pair(&a, &b, &fast);
    println!(
        "pan: {:?}, detail {:.3}",
        pair.verdict(),
        pair.detail_change()
    );
    assert_eq!(pair.verdict(), &Verdict::Ready, "pan");

    // A wipe: flat bars come in over both sides at 120 pixels per frame, and then stop. Each pair loses
    // more detail than a window of 500 by 500 pixels has. Only the first has nothing before it to go by.
    let wipe = |k: usize| {
        let (w, bar) = (W as usize, 120 * k);
        let mut bytes = scenery.clone();
        for row in bytes[..w * H as usize].chunks_mut(w) {
            row[..bar].fill(109);
            row[w - bar..].fill(109);
        }
        Frame::from_nv12(W, H, &bytes, 0, 0).unwrap()
    };
    let frames = [1, 2, 3, 4, 4].map(wipe);
    let verdicts = frames.windows(2).map(|pair| {
        let pair = framegen.begin_pair(&pair[0], &pair[1], &FrameGenParams::default());
        println!(
            "wipe: {:?}, detail {:.3}",
            pair.verdict(),
            pair.detail_change()
        );
        pair.verdict().clone()
    });
    let (go, stop) = (Verdict::Ready, Verdict::PartCut);
    let expected = [&stop, &go, &go, &go].map(Clone::clone);
    assert_eq!(verdicts.collect::<Vec<_>>(), expected);
}

/// A texture without lines, as grass, gravel or plaster have: its fine part does not survive a blur.
/// `depths` are the levels of its coarse, middle and fine part.
fn fine_texture(depths: [f64; 3]) -> Vec<u8> {
    let (w, h) = (W as usize, H as usize);
    let knot = |x: usize, y: usize, seed: usize| {
        let mixed = (x * 73_856_093) ^ (y * 19_349_663) ^ (seed * 83_492_791);
        (mixed.wrapping_mul(2_654_435_761) >> 8 & 0xff) as f64 / 255.0 - 0.5
    };
    let mut bytes = vec![128; w * h * 3 / 2];
    for y in 0..h {
        for x in 0..w {
            let mut level = 112.0;
            for (seed, (size, depth)) in [60, 17, 6].into_iter().zip(depths).enumerate() {
                let (i, j) = (x / size, y / size);
                let (u, v) = (
                    (x % size) as f64 / size as f64,
                    (y % size) as f64 / size as f64,
                );
                let top = knot(i, j, seed) * (1.0 - u) + knot(i + 1, j, seed) * u;
                let bottom = knot(i, j + 1, seed) * (1.0 - u) + knot(i + 1, j + 1, seed) * u;
                level += depth * (top * (1.0 - v) + bottom * v);
            }
            bytes[y * w + x] = level.round() as u8;
        }
    }
    bytes
}

/// `scenery` as a camera sees it that moved sideways from `from` to `to` pixels while its shutter was open:
/// every pixel is the mean of what passed it.
fn blurred(scenery: &[u8], from: f64, to: f64) -> Frame {
    let (w, h) = (W as usize, H as usize);
    let (first, last) = (from.min(to).round() as i64, from.max(to).round() as i64);
    let (first, length) = (
        first.rem_euclid(w as i64) as usize,
        (last - first) as usize + 1,
    );
    let mut bytes = scenery.to_vec();
    let mut sums = vec![0u32; 2 * w + 1];
    for (row, out) in scenery[..w * h].chunks(w).zip(bytes.chunks_mut(w)) {
        for x in 0..2 * w {
            sums[x + 1] = sums[x] + u32::from(row[x % w]);
        }
        for (x, pixel) in out.iter_mut().enumerate() {
            let start = (x + first) % w;
            let sum = sums[start + length] - sums[start];
            *pixel = ((sum + length as u32 / 2) / length as u32) as u8;
        }
    }
    Frame::from_nv12(W, H, &bytes, 0, 0).unwrap()
}

/// Something big that passes close by, like a car: patchy, blurred by its speed, and it grows as it comes nearer.
/// `speed` in pixels per frame. The picture `k` frames on, over ground that stands still.
fn passing(ground: &[u8], skin: &[u8], speed: f64, k: f64) -> Frame {
    const SAMPLES: usize = 12;
    let (w, h) = (W as usize, H as usize);
    // Where the shutter was open: half the time between two frames.
    let moments: Vec<[f64; 3]> = (0..SAMPLES)
        .map(|i| k + 0.5 * i as f64 / SAMPLES as f64)
        .map(|k| [1900.0 - speed * k, 900.0 + 0.1 * speed * k, 1.0 + 0.06 * k])
        .collect();
    let mut bytes = ground.to_vec();
    for y in 250..h {
        for x in 0..w {
            let mut sum = 0.0;
            for [cx, cy, size] in &moments {
                let (u, v) = ((x as f64 - cx) / size, (y as f64 - cy) / size);
                let body = (u / 620.0).powi(4) + (v / 420.0).powi(4) < 1.0;
                let at = |u: f64, v: f64| {
                    let (x, y) = ((u + 900.0) as usize, (v + 700.0) as usize);
                    f64::from(skin[y.min(h - 1) * w + x.min(w - 1)])
                };
                // The wheel turns as well.
                let wheel = f64::hypot(u + 300.0, v - 220.0);
                sum += if body && wheel < 150.0 {
                    let turn = (cx / 150.0).sin_cos();
                    let (u, v) = (u + 300.0, v - 220.0);
                    at(u * turn.1 - v * turn.0, u * turn.0 + v * turn.1) * 0.6
                } else if body {
                    at(u, v)
                } else {
                    f64::from(ground[y * w + x])
                };
            }
            bytes[y * w + x] = (sum / SAMPLES as f64).round() as u8;
        }
    }
    Frame::from_nv12(W, H, &bytes, 0, 0).unwrap()
}

/// How many pixels sit at a hard edge that is nowhere near one in any of `others`: where pieces of two pictures
/// meet that do not belong together.
fn torn_pixels(made: &Frame, others: [&Frame; 3]) -> usize {
    let (w, h) = (W as usize, H as usize);
    let step = |bytes: &[u8], at: usize| {
        let here = bytes[at];
        here.abs_diff(bytes[at + 1])
            .max(here.abs_diff(bytes[at + w]))
    };
    let made = made.read_nv12().unwrap();
    let others = others.map(|frame| frame.read_nv12().unwrap());
    let mut torn = 0;
    for y in 4..h - 4 {
        for x in 4..w - 4 {
            if step(&made, y * w + x) <= 20 {
                continue;
            }
            let near = |bytes: &Vec<u8>| {
                (y - 3..=y + 3).any(|y| (x - 3..=x + 3).any(|x| step(bytes, y * w + x) > 10))
            };
            torn += usize::from(!others.iter().any(near));
        }
    }
    torn
}

/// Seen in GTA VI at 30 fps: a car passes the camera so fast that nothing matches, and the picture became a
/// mosaic of squares from both frames. Where the motion makes no sense the real frame has to stay whole.
#[test]
fn what_passes_too_fast_is_not_torn_into_squares() {
    let gpu = Gpu::new().unwrap();
    let mut framegen = framegen(&gpu, W, H);
    let ground = fine_texture([60.0, 30.0, 10.0]);
    let skin = fine_texture([90.0, 40.0, 12.0]);
    for speed in [120.0, 220.0, 320.0] {
        let at = |k: f64| passing(&ground, &skin, speed, k);
        let (a, b) = (at(0.0), at(1.0));
        let pair = framegen.begin_pair(&a, &b, &FrameGenParams::default());
        assert_eq!(pair.verdict(), &Verdict::Ready, "{speed}");
        for phase in [0.25, 0.5, 0.75] {
            let made = finished(&mut framegen, &pair, phase);
            let truth = at(f64::from(phase));
            let nearest = if phase > 0.5 { &b } else { &a };
            let (torn, wrong) = (
                torn_pixels(&made, [&a, &b, &truth]),
                wrong_pixels(&made, &truth),
            );
            let repeat = wrong_pixels(nearest, &truth);
            println!(
                "{speed} at {phase}: {torn} torn, {wrong} far off, repeat {repeat}, {:.1} dB, repeat {:.1}",
                psnr_luma(&made, &truth).unwrap(),
                psnr_luma(nearest, &truth).unwrap()
            );
            if let Ok(folder) = std::env::var("B30_PICTURES") {
                let bytes = made.read_nv12().unwrap();
                let mut file = format!("P5\n{W} {H}\n255\n").into_bytes();
                file.extend(&bytes[..(W * H) as usize]);
                std::fs::write(format!("{folder}/passing-{speed}-{phase}.pgm"), file).unwrap();
            }
            assert!(torn <= 1_300, "{speed} at {phase}: {torn} torn");
            assert!(wrong <= repeat / 2, "{speed} at {phase}: {wrong}");
        }
    }
}

/// Looking around quickly in a game with motion blur: the faster the camera, the longer the blur, and fine
/// texture comes and goes with it all over the picture. That is motion, and no window. Such pairs were left
/// out up to 8 times in 40, each 7 to 8 dB better than the repeat that was shown instead.
#[test]
fn motion_blur_is_no_event() {
    let gpu = Gpu::new().unwrap();
    let mut framegen = framegen(&gpu, W, H);
    // The view sways by 300 pixels to each side, once in 20 frames, with the shutter open all the time.
    let sway = |k: f64| 300.0 * (k * std::f64::consts::TAU / 20.0).sin();
    // A dash at 40 pixels per frame for 6 frames out of 12, with the shutter open half of the time.
    let dash = |k: f64| {
        let rounds = (k / 12.0).floor();
        40.0 * (rounds * 6.0 + (k - rounds * 12.0).min(6.0))
    };
    type Place<'a> = &'a dyn Fn(f64) -> f64;
    let views: [(&str, [f64; 3], f64, usize, Place); 2] = [
        ("sway", [55.0, 30.0, 45.0], 1.0, 21, &sway),
        ("dash", [70.0, 30.0, 30.0], 0.5, 14, &dash),
    ];
    for (name, depths, shutter, pairs, place) in views {
        let scenery = fine_texture(depths);
        let at = |k: f64| blurred(&scenery, place(k - shutter), place(k));
        let mut a = at(0.0);
        for i in 1..=pairs {
            let (b, truth) = (at(i as f64), at(i as f64 - 0.5));
            let pair = framegen.begin_pair(&a, &b, &FrameGenParams::default());
            let what = format!("{name}, pair {i}: detail {:.3}", pair.detail_change());
            // Far from what counts as an event: 0.08.
            assert!(pair.detail_change().abs() < 0.03, "{what}");
            println!("{what} {:?}", pair.verdict());
            assert_eq!(pair.verdict(), &Verdict::Ready, "{what}");
            let quality = psnr_luma(&finished(&mut framegen, &pair, 0.5), &truth).unwrap();
            let repeat = [&a, &b].map(|real| psnr_luma(real, &truth).unwrap());
            let repeat = repeat[0].max(repeat[1]);
            println!("{what}, {quality:.1} dB, repeat {repeat:.1}");
            // Where the view turns round, the picture between is sharper than both real ones, and nothing
            // can make it from them. Where it stops, the picture between is the sharp one that follows.
            // There a repeat is as good or better.
            let moved = (place(i as f64) - place(i as f64 - 1.0)).abs();
            if moved > 20.0 {
                assert!(
                    quality >= repeat + 3.0,
                    "{what}: {quality:.1} dB, repeat {repeat:.1}"
                );
            }
            a = b;
        }
    }
}

/// What moves by its own size leaves as much empty space behind as it fills. That is no cut.
#[test]
fn things_moving_fast_over_a_flat_ground_are_no_cut() {
    let gpu = Gpu::new().unwrap();
    let mut framegen = framegen(&gpu, W, H);
    let texture = SyntheticScene::pan(W, H, 1, (0.0, 0.0));
    let texture = texture.frame(0.6).unwrap().read_nv12().unwrap();
    let sprites = [0, 1, 2, 3].map(|i| [300 + 500 * i, 300 + 150 * i, 64, 64]);
    for speed in [20.0, 80.0] {
        let better = gain_over_repeat(&mut framegen, &format!("sprites at {speed}"), |k| {
            pieces(&texture, 60, &sprites, [speed, 0.0], k)
        });
        assert!(better >= 30.0, "sprites at {speed}: {better:.1} dB");
    }

    // Lines of blocky letters scrolling up over black.
    let mut text = vec![16; (W * H) as usize];
    for (i, byte) in text.iter_mut().enumerate() {
        let (x, y) = (i % W as usize / 4, i / W as usize / 4);
        if (x * 7 + y * 13 + x * y) % 5 < 2 {
            *byte = 220;
        }
    }
    for lines in [6, 14] {
        let places: Vec<_> = (0..lines).map(|i| [900, 100 + 90 * i, 760, 28]).collect();
        for speed in [20.0, 40.0] {
            let name = format!("{lines} lines of text at {speed}");
            let better = gain_over_repeat(&mut framegen, &name, |k| {
                pieces(&text, 16, &places, [0.0, -speed], k)
            });
            assert!(better >= 30.0, "{name}: {better:.1} dB");
        }
    }
}

/// The hardware reports whole pixels, so a pan just above its smallest step is the hard case.
#[test]
fn slow_pans_keep_the_hud() {
    let gpu = Gpu::new().unwrap();
    for (w, h) in [(W, H), (3840, 2160)] {
        let mut framegen = framegen(&gpu, w, h);
        for speed in [1.0, 1.5, 2.1, 2.4, 2.9] {
            // Not less than one pixel of the motion picture, which is 1.5 pixels at 4K.
            let speed = if w > W { speed * 1.5 } else { speed };
            let scene = SyntheticScene {
                velocity: (speed / DT, 0.0),
                objects: false,
                ..SyntheticScene::new(w, h, 1)
            };
            let (a, b) = (scene.frame(0.6).unwrap(), scene.frame(0.6 + DT).unwrap());
            let pair = framegen.begin_pair(&a, &b, &FrameGenParams::default());
            let made = finished(&mut framegen, &pair, 0.5).read_nv12().unwrap();
            let real = a.read_nv12().unwrap();
            let mut wrong = 0;
            in_rect(&scene.hud_rects(), |x, y| {
                let i = y * w as usize + x;
                wrong += u32::from(real[i].abs_diff(made[i]) > 2);
            });
            assert_eq!(wrong, 0, "{w}x{h}, {speed} pixels per frame");
        }
    }
}

/// The motion grid covers 1088 rows for a 1080 row picture. Looking it up as if it covered 1080 is half a
/// block off near the bottom, which shows where the lowest rows move and the rest stands still.
#[test]
fn the_padded_grid_lines_up_at_1080p() {
    let gpu = Gpu::new().unwrap();
    let (w, h) = (1920, 1080);
    let mut framegen = framegen(&gpu, w, h);
    let band = 1008;
    let scene = SyntheticScene::pan(w, h, 7, (24.0 / DT, 0.0));
    let still = scene.frame(1.0).unwrap().read_nv12().unwrap();
    let with_band = |t: f64| {
        let moved = scene.frame(t).unwrap().read_nv12().unwrap();
        let mut mixed = still.clone();
        let (w, h) = (w as usize, h as usize);
        mixed[band * w..h * w].copy_from_slice(&moved[band * w..h * w]);
        let chroma = (h + band / 2) * w;
        mixed[chroma..].copy_from_slice(&moved[chroma..]);
        Frame::from_nv12(1920, 1080, &mixed, 0, 0).unwrap()
    };
    let (a, b) = (with_band(1.0), with_band(1.0 + DT));
    let pair = framegen.begin_pair(&a, &b, &FrameGenParams::default());
    for x in [200, 960, 1700] {
        for (y, want) in [
            (990, 0.0),
            (1005, 0.0),
            (1020, -24.0),
            (1050, -24.0),
            (1079, -24.0),
        ] {
            let v = pair.motion_at(x, y).unwrap();
            assert!(
                (v[0] - want).abs() <= 0.5 && v[1].abs() <= 0.5,
                "({x}, {y}): {v:?}"
            );
        }
    }
    let made = finished(&mut framegen, &pair, 0.5).read_nv12().unwrap();
    let truth = with_band(1.0 + DT / 2.0).read_nv12().unwrap();
    // Not right at the edge, where a cell of 8 rows has some of both.
    for y in (900..band - 4).chain(band + 4..h as usize) {
        let row = y * w as usize;
        let wrong = (100..w as usize - 100)
            .filter(|x| made[row + x].abs_diff(truth[row + x]) > 8)
            .count();
        assert!(wrong <= 20, "row {y}: {wrong} pixels");
    }
}

#[test]
fn motion_limit_generates_nothing() {
    let gpu = Gpu::new().unwrap();
    let mut framegen = framegen(&gpu, W, H);
    let scene = SyntheticScene::pan(W, H, 2, (80.0 / DT, 0.0));
    let (a, b) = (scene.frame(0.6).unwrap(), scene.frame(0.6 + DT).unwrap());
    for (limit, verdict) in [
        (MotionLimit::Rendah, Verdict::TooFast),
        (MotionLimit::Normal, Verdict::Ready),
        (MotionLimit::Tinggi, Verdict::Ready),
        (MotionLimit::TanpaBatas, Verdict::Ready),
    ] {
        let params = FrameGenParams {
            limit,
            ..Default::default()
        };
        let pair = framegen.begin_pair(&a, &b, &params);
        assert_eq!(pair.verdict(), &verdict, "{limit:?}");
        let made = framegen.render(&pair, 0.5).is_some();
        assert_eq!(made, verdict == Verdict::Ready, "{limit:?}");
    }
}

#[test]
fn strength_zero_equals_nearest_real() {
    let gpu = Gpu::new().unwrap();
    let mut framegen = framegen(&gpu, W, H);
    let scene = SyntheticScene::new(W, H, 1);
    let (a, b) = (scene.frame(0.6).unwrap(), scene.frame(0.6 + DT).unwrap());
    let params = FrameGenParams {
        strength: 0.0,
        ..Default::default()
    };
    let pair = framegen.begin_pair(&a, &b, &params);
    for (phase, real) in [(0.25, &a), (0.5, &a), (0.75, &b)] {
        let made = finished(&mut framegen, &pair, phase).read_nv12().unwrap();
        assert!(made == real.read_nv12().unwrap(), "phase {phase}");
    }
}

/// How far the texture inside the square has moved since `from`, where it was at `centre`: the shift with
/// the smallest difference, in whole pixels.
fn moved(from: &Frame, to: &Frame, centre: (f64, f64)) -> (i32, i32) {
    let (from, to) = (from.read_nv12().unwrap(), to.read_nv12().unwrap());
    let at = |x: i32, y: i32| (y * W as i32 + x) as usize;
    let (cx, cy) = (centre.0 as i32, centre.1 as i32);
    let shifts = (-4..=4).flat_map(|y| (-20..=20).map(move |x| (x, y)));
    let difference = |&(dx, dy): &(i32, i32)| -> u32 {
        (-100..100)
            .flat_map(|y| (-100..100).map(move |x| (cx + x, cy + y)))
            .map(|(x, y)| u32::from(from[at(x, y)].abs_diff(to[at(x + dx, y + dy)])))
            .sum()
    };
    shifts.min_by_key(difference).unwrap()
}

#[test]
fn phases_are_monotonic() {
    let gpu = Gpu::new().unwrap();
    let mut framegen = framegen(&gpu, W, H);
    let scene = SyntheticScene {
        hud: false,
        ..SyntheticScene::new(W, H, 1)
    };
    let (a, b) = (scene.frame(0.6).unwrap(), scene.frame(0.6 + DT).unwrap());
    let pair = framegen.begin_pair(&a, &b, &FrameGenParams::default());
    // The square moves 10 pixels to the left from one frame to the next, the scenery 20.
    let centre = scene.object_centers(0.6)[1];
    assert_eq!(moved(&a, &b, centre), (-10, 0));
    for (phase, x) in [(0.25, -2.5), (0.5, -5.0), (0.75, -7.5)] {
        // The measurement itself, on the true frames.
        let truth = scene.frame(0.6 + DT * phase).unwrap();
        let got = moved(&a, &truth, centre);
        assert!(
            (f64::from(got.0) - x).abs() <= 0.5 && got.1 == 0,
            "{got:?} at {phase}"
        );
    }
    let mut last = 0;
    for phase in [0.25, 0.5, 0.75, 1.0] {
        let (x, y) = if phase < 1.0 {
            moved(&a, &finished(&mut framegen, &pair, phase), centre)
        } else {
            moved(&a, &b, centre)
        };
        let step = f64::from(x - last);
        assert!((step + 2.5).abs() <= 1.0, "a step of {step} to {phase}");
        assert!(y.abs() <= 1, "{y} pixels down at {phase}");
        last = x;
    }
}

#[test]
fn resolution_4k_uses_2k_motion() {
    let gpu = Gpu::new().unwrap();
    let (w, h) = (3840, 2160);
    let mut framegen = framegen(&gpu, w, h);
    let scene = SyntheticScene::pan(w, h, 1, (36.0 / DT, -12.0 / DT));
    let (a, b) = (scene.frame(0.6).unwrap(), scene.frame(0.6 + DT).unwrap());
    let pair = framegen.begin_pair(&a, &b, &FrameGenParams::default());
    assert_eq!(pair.motion_size(), (2560, 1440));
    let v = pair.motion_at(1920, 1080).unwrap();
    assert!(
        (v[0] + 36.0).abs() <= 0.75 && (v[1] - 12.0).abs() <= 0.75,
        "{v:?}"
    );
    let made = finished(&mut framegen, &pair, 0.5);
    assert_eq!(made.size(), (w, h));
    let truth = scene.frame(0.6 + DT / 2.0).unwrap();
    let score = psnr_luma(&made, &truth).unwrap();
    assert!(score > 30.0, "{score:.2} dB");
}

#[test]
fn every_quality_and_protection_works() {
    let gpu = Gpu::new().unwrap();
    let scene = SyntheticScene::new(1920, 1080, 4);
    let (a, b) = (scene.frame(0.6).unwrap(), scene.frame(0.6 + DT).unwrap());
    let truth = scene.frame(0.6 + DT / 2.0).unwrap();
    for quality in [
        MotionQuality::Hemat,
        MotionQuality::Seimbang,
        MotionQuality::Tinggi,
    ] {
        let mut framegen =
            FrameGen::with_engine(&gpu, 1920, 1080, quality, FrameGenEngine::Own).unwrap();
        for hud in [
            HudProtection::Off,
            HudProtection::Normal,
            HudProtection::Kuat,
        ] {
            let params = FrameGenParams {
                hud,
                ..Default::default()
            };
            let pair = framegen.begin_pair(&a, &b, &params);
            let made = finished(&mut framegen, &pair, 0.5);
            let score = psnr_luma(&made, &truth).unwrap();
            println!("{quality:?}, HUD {hud:?}: {score:.2} dB");
            assert!(score > 28.0, "{quality:?}, HUD {hud:?}: {score:.2} dB");
        }
    }
}

#[test]
fn generated_frames_carry_time_and_colour_tags() {
    let gpu = Gpu::new().unwrap();
    let mut framegen = framegen(&gpu, 1280, 720);
    let scene = SyntheticScene::new(1280, 720, 1);
    let (a, b) = (scene.frame(1.0).unwrap(), scene.frame(1.1).unwrap());
    let pair = framegen.begin_pair(&a, &b, &FrameGenParams::default());
    let made = finished(&mut framegen, &pair, 0.5);
    assert!(made.pts_ns().abs_diff(1_050_000_000) < 1_000);
    assert_eq!(made.arrival_ns(), b.arrival_ns());
    // The scene marks its chroma as centred, which new frames are not.
    // SAFETY: the key is a constant string that CoreVideo defines.
    let key = unsafe { objc2_core_video::kCVImageBufferChromaLocationTopFieldKey };
    assert!(made.pixel_buffer().has_attachment(key));
}

#[test]
fn wrong_sizes_fail_without_a_panic() {
    let gpu = Gpu::new().unwrap();
    let mut framegen = framegen(&gpu, 1280, 720);
    let small = Frame::from_nv12(64, 64, &[100; 6144], 0, 0).unwrap();
    let pair = framegen.begin_pair(&small, &small, &FrameGenParams::default());
    let error = MediaError::SizeMismatch {
        a: (64, 64),
        b: (1280, 720),
    };
    assert_eq!(pair.verdict(), &Verdict::Failed(error));
    assert!(framegen.render(&pair, 0.5).is_none());
}

/// Pairs may overlap, and dropped ones hand back what they used.
#[test]
fn pairs_do_not_disturb_each_other() {
    let gpu = Gpu::new().unwrap();
    let mut framegen = framegen(&gpu, 1280, 720);
    let scene = SyntheticScene::new(1280, 720, 1);
    let frames: Vec<Frame> = (0..3)
        .map(|i| scene.frame(0.6 + DT * f64::from(i)).unwrap())
        .collect();
    let params = FrameGenParams::default();
    let first = framegen.begin_pair(&frames[0], &frames[1], &params);
    let alone = finished(&mut framegen, &first, 0.5).read_nv12().unwrap();
    let second = framegen.begin_pair(&frames[1], &frames[2], &params);
    let again = finished(&mut framegen, &first, 0.5).read_nv12().unwrap();
    assert!(alone == again);
    finished(&mut framegen, &second, 0.5);
    assert!(second.timings().estimate > Duration::ZERO);
}
