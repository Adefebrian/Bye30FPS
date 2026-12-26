//! The engine that puts back detail, with stand-ins for its network: they say on the CPU what the test wants to hear.

use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use b30_media::{
    Cells, DetailNet, Frame, Gpu, Levels, MediaError, Restored, Restorer, Started, SyntheticScene,
    UpscaleBase, UpscaleEngine, Upscaled, Upscaler, Weights,
};
use objc2_metal::*;

/// What comes in, and twice that. Small, because the stand-ins are slow.
const ONE: (u32, u32) = (640, 360);
const TWO: (u32, u32) = (1280, 720);
const BASES: [UpscaleBase; 2] = [UpscaleBase::Filter, UpscaleBase::MetalFx];
/// Exactly what the network makes, a little less, as in a window of 3600 by 2024, and more.
const TARGETS: [(u32, u32); 3] = [TWO, (1200, 674), (1500, 844)];

/// Numbers for each pixel, in the levels of the console: black is 16, white 235.
#[derive(Clone)]
struct Plane {
    w: usize,
    h: usize,
    all: Vec<f32>,
}

impl Plane {
    fn new((w, h): (u32, u32), at: impl Fn(usize, usize) -> f32) -> Plane {
        let (w, h) = (w as usize, h as usize);
        let all = (0..w * h).map(|i| at(i % w, i / w)).collect();
        Plane { w, h, all }
    }

    fn of(frame: &Frame) -> Plane {
        let bytes = frame.read_nv12().unwrap();
        let (w, _) = frame.size();
        Plane::new(frame.size(), |x, y| f32::from(bytes[y * w as usize + x]))
    }

    /// With grey for the colours.
    fn frame(&self) -> Frame {
        let luma = self.all.iter().map(|v| v.round().clamp(0.0, 255.0) as u8);
        let chroma = std::iter::repeat_n(128, self.w * self.h / 2);
        let bytes: Vec<u8> = luma.chain(chroma).collect();
        Frame::from_nv12(self.w as u32, self.h as u32, &bytes, 5, 7).unwrap()
    }

    fn size(&self) -> (u32, u32) {
        (self.w as u32, self.h as u32)
    }

    fn at(&self, x: i64, y: i64) -> f32 {
        let inside = |i: i64, size: usize| i.clamp(0, size as i64 - 1) as usize;
        self.all[inside(y, self.h) * self.w + inside(x, self.w)]
    }

    fn with(&self, other: &Plane, mix: impl Fn(f32, f32) -> f32) -> Plane {
        let all = self.all.iter().zip(&other.all).map(|(a, b)| mix(*a, *b));
        Plane {
            all: all.collect(),
            ..*self
        }
    }

    /// Each pixel is the mean of what it covers.
    fn shrunk(&self, (w, h): (u32, u32)) -> Plane {
        let covered = |i: usize, from: usize, to: u32| {
            let scale = from as f64 / f64::from(to);
            let (start, end) = (i as f64 * scale, (i + 1) as f64 * scale);
            (start as usize..(end.ceil() as usize).min(from)).map(move |p| {
                let share = end.min((p + 1) as f64) - start.max(p as f64);
                (p, (share / scale) as f32)
            })
        };
        let sum = |parts: &mut dyn Iterator<Item = f32>| parts.sum();
        let rows = Plane::new((w, self.h as u32), |x, y| {
            sum(&mut covered(x, self.w, w).map(|(p, share)| self.all[y * self.w + p] * share))
        });
        Plane::new((w, h), |x, y| {
            sum(&mut covered(y, self.h, h).map(|(p, share)| rows.all[p * rows.w + x] * share))
        })
    }

    /// Twice the size through Catmull-Rom, which is what the network's output is counted from.
    fn doubled(&self) -> Plane {
        let taps = |i: usize| {
            let at = (i as f32 + 0.5) / 2.0 - 0.5;
            (at.floor() as i64 - 1..at.floor() as i64 + 3).map(move |p| (p, weight(p as f32 - at)))
        };
        let (w, h) = self.size();
        let rows = Plane::new((2 * w, h), |x, y| {
            taps(x).map(|(p, share)| self.at(p, y as i64) * share).sum()
        });
        Plane::new((2 * w, 2 * h), |x, y| {
            taps(y).map(|(p, share)| rows.at(x as i64, p) * share).sum()
        })
    }

    fn psnr(&self, other: &Plane) -> f64 {
        let squares = self.with(other, |a, b| (a - b).powi(2));
        let sum: f64 = squares.all.iter().map(|v| f64::from(*v)).sum();
        10.0 * (255.0 * 255.0 * self.all.len() as f64 / sum).log10()
    }
}

/// Catmull-Rom.
fn weight(t: f32) -> f32 {
    let t = t.abs();
    if t < 1.0 {
        (1.5 * t - 2.5) * t * t + 1.0
    } else if t < 2.0 {
        ((-0.5 * t + 2.5) * t - 4.0) * t + 2.0
    } else {
        0.0
    }
}

/// 16 bit floats, for which Rust has no type yet. For numbers far below 65504.
fn to_half(value: f32) -> u16 {
    let (sign, size) = ((value.to_bits() >> 16) as u16 & 0x8000, value.abs());
    if size < 2.0_f32.powi(-14) {
        return sign | (size * 2.0_f32.powi(24)).round() as u16;
    }
    sign | (((size.to_bits() + 0x1000) >> 13) - (112 << 10)) as u16
}

fn from_half(bits: u16) -> f32 {
    let size = u32::from(bits & 0x7fff);
    let size = if size < 0x400 {
        size as f32 * 2.0_f32.powi(-24)
    } else {
        f32::from_bits((size << 13) + (112 << 23))
    };
    if bits & 0x8000 == 0 { size } else { -size }
}

/// Where the number for a pixel is, if a place holds `n` by `n` of them.
fn index(cells: &Cells, n: usize, x: usize, y: usize) -> usize {
    let [_, height, _] = cells.shape();
    let channel = y % n * n + x % n;
    (channel * height as usize + y / n) * cells.row() as usize + x / n
}

fn numbers(cells: &Cells) -> *mut u16 {
    cells.memory().contents().as_ptr().cast()
}

fn read(cells: &Cells) -> Plane {
    let [channels, height, width] = cells.shape();
    let n = channels.isqrt();
    Plane::new((width * n, height * n), |x, y| {
        // SAFETY: `Cells` checked that the memory holds its shape, and nobody writes to it now.
        255.0 * from_half(unsafe { *numbers(cells).add(index(cells, n as usize, x, y)) })
    })
}

fn write(cells: &Cells, plane: &Plane) {
    let n = cells.shape()[0].isqrt() as usize;
    assert_eq!(
        plane.w * plane.h,
        cells.shape().map(|s| s as usize).iter().product()
    );
    for (i, value) in plane.all.iter().enumerate() {
        let at = index(cells, n, i % plane.w, i / plane.w);
        // SAFETY: as above, and nobody else looks at it now.
        unsafe { numbers(cells).add(at).write(to_half(value / 255.0)) };
    }
}

/// From the luma of the frame to what the network says for each pixel of twice the size, both in levels.
type Says = dyn Fn(&Plane) -> Result<Plane, MediaError> + Send + Sync;

struct StandIn {
    cells: Arc<[Cells; 2]>,
    says: Arc<Says>,
}

impl StandIn {
    /// Lines of its memory are longer than they have to be, as those of the Neural Engine are.
    fn new(
        gpu: &Gpu,
        source: (u32, u32),
        fold: u32,
        says: impl Fn(&Plane) -> Result<Plane, MediaError> + Send + Sync + 'static,
    ) -> Box<StandIn> {
        let (width, height) = (source.0 / fold, source.1 / fold);
        let cells = [1, 4].map(|times| {
            let shape = [times * fold * fold, height, width];
            let row = width.next_multiple_of(32) + 32;
            let length = (shape[0] * height * row * 2) as usize;
            let options = MTLResourceOptions::StorageModeShared;
            let memory = gpu.device().newBufferWithLength_options(length, options);
            Cells::of(memory.unwrap(), shape, row).unwrap()
        });
        Box::new(StandIn {
            cells: Arc::new(cells),
            says: Arc::new(says),
        })
    }
}

impl Restorer for StandIn {
    fn input(&self) -> &Cells {
        &self.cells[0]
    }

    fn output(&self) -> &Cells {
        &self.cells[1]
    }

    fn start(&self, done: Restored) {
        let (cells, says) = (self.cells.clone(), self.says.clone());
        thread::spawn(move || {
            let started = Instant::now();
            let said = says(&read(&cells[0]));
            let result = said.map(|plane| write(&cells[1], &plane));
            done(result.map(|()| started.elapsed()));
        });
    }
}

/// Knows what the picture looks like at twice the size.
fn knowing(gpu: &Gpu, truth: &Plane, fold: u32) -> Box<StandIn> {
    let (w, h) = truth.size();
    let truth = truth.clone();
    let says = move |luma: &Plane| Ok(truth.with(&luma.doubled(), |truth, plain| truth - plain));
    StandIn::new(gpu, (w / 2, h / 2), fold, says)
}

/// Enlarges a frame and waits until it is complete.
fn upscaled(upscaler: &mut Upscaler, frame: &Frame, sharpness: u8) -> Upscaled {
    let (send, receive) = mpsc::channel();
    let started = upscaler.upscale(frame, sharpness, move |result| send.send(result).unwrap());
    assert!(matches!(started, Started::Later));
    let result = receive.recv_timeout(Duration::from_secs(30));
    result.expect("no answer").unwrap()
}

/// What `Fast` makes in the middle of its range, which is one of the two bases.
fn filtered(gpu: &Gpu, frame: &Frame, target: (u32, u32)) -> Frame {
    let mut fast = Upscaler::new(gpu, UpscaleEngine::Fast, frame.size(), target).unwrap();
    let (send, receive) = mpsc::channel();
    let _ = fast.upscale(frame, 50, move |result| send.send(result).unwrap());
    let result = receive.recv_timeout(Duration::from_secs(5));
    result.expect("no answer").unwrap().frame
}

/// Different in every pixel, and always the same.
fn noise(x: usize, y: usize) -> usize {
    let [x, y] = [(x, 0x9e37_79b9_7f4a_7c15), (y, 0xc2b2_ae3d_27d4_eb4f_u64)]
        .map(|(at, by)| (at as u64).wrapping_mul(by));
    let mixed = x ^ y;
    (mixed.wrapping_mul(0x1656_67b1_9e37_79f9) >> 40) as usize
}

#[test]
fn the_network_sees_each_pixel_where_it_belongs() {
    let gpu = Gpu::new().unwrap();
    let frame = Plane::new(ONE, |x, y| (noise(x, y) % 220 + 16) as f32).frame();
    let says_nothing =
        |luma: &Plane| Plane::new((2 * luma.w as u32, 2 * luma.h as u32), |_, _| 0.0);
    for fold in [1, 2, 4] {
        for levels in [Levels::Video, Levels::Squeezed] {
            let seen = Arc::new(Mutex::new(None));
            let keep = seen.clone();
            let network = StandIn::new(&gpu, ONE, fold, move |luma| {
                *keep.lock().unwrap() = Some(luma.clone());
                Ok(says_nothing(luma))
            });
            let base = UpscaleBase::Filter;
            let mut upscaler = Upscaler::with_network(&gpu, network, base, ONE, TWO).unwrap();
            upscaled(&mut upscaler, &frame.clone().with_levels(levels), 100);
            let seen = seen.lock().unwrap().take().unwrap();
            let sent = Plane::of(&frame);
            for (seen, arrived) in seen.all.iter().zip(&sent.all) {
                // The card has put 0 to 255 into 16 to 235.
                let sent = match levels {
                    Levels::Video => *arrived,
                    Levels::Squeezed => (arrived - 16.0) * 255.0 / 219.0,
                };
                assert!((seen - sent).abs() < 0.1, "{seen} instead of {sent}");
            }
        }
    }
    assert_eq!(gpu.failure_count(), 0);
}

/// Right numbers in the wrong places would make it worse.
#[test]
fn a_network_that_knows_brings_the_picture_close_to_the_truth() {
    let gpu = Gpu::new().unwrap();
    let scene = SyntheticScene::new(TWO.0, TWO.1, 1).frame(0.6).unwrap();
    let truth = Plane::of(&scene);
    let input = truth.shrunk(ONE).frame();
    let cases = [
        (2, TARGETS[0]),
        (4, TARGETS[0]),
        (4, TARGETS[1]),
        (2, TARGETS[2]),
    ];
    for base in BASES {
        for (fold, target) in cases {
            let network = knowing(&gpu, &truth, fold);
            let mut upscaler = Upscaler::with_network(&gpu, network, base, ONE, target).unwrap();
            let wanted = if target.0 < TWO.0 {
                truth.shrunk(target)
            } else {
                // Nobody knows more than the network does, so this only says that nothing is moved.
                Plane::of(&filtered(&gpu, &scene, target))
            };
            let [none, half, all] = [0, 50, 100].map(|sharpness| {
                Plane::of(&upscaled(&mut upscaler, &input, sharpness).frame).psnr(&wanted)
            });
            println!("{base:?}, {target:?}, {fold}: {none:.2}, {half:.2}, {all:.2} dB");
            assert!(half > none + 2.0 && all > half + 2.0);
        }
    }
    assert_eq!(gpu.failure_count(), 0);
}

#[test]
fn without_strength_there_is_only_the_base() {
    let gpu = Gpu::new().unwrap();
    let scene = SyntheticScene::new(ONE.0, ONE.1, 1).frame(0.6).unwrap();
    for target in TARGETS {
        let mut made = Vec::new();
        for base in BASES {
            let network = StandIn::new(&gpu, ONE, 2, |_| panic!("nobody asked"));
            let mut upscaler = Upscaler::with_network(&gpu, network, base, ONE, target).unwrap();
            let one = upscaled(&mut upscaler, &scene, 0);
            assert_eq!(one.neural, Duration::ZERO);
            assert!(one.gpu > Duration::ZERO);
            made.push(one.frame.read_nv12().unwrap());
        }
        let filtered = filtered(&gpu, &scene, target).read_nv12().unwrap();
        assert!(made[0] == filtered, "not what the fast engine makes");
        // Another picture, but not a different one.
        let luma = (target.0 * target.1) as usize;
        assert!(made[1][..luma] != filtered[..luma] && made[1][luma..] == filtered[luma..]);
        let planes = made
            .iter()
            .map(|bytes| Plane::new(target, |x, y| f32::from(bytes[y * target.0 as usize + x])));
        let [filter, metal_fx]: [Plane; 2] = planes.collect::<Vec<_>>().try_into().ok().unwrap();
        let psnr = metal_fx.psnr(&filter);
        println!("{target:?}: MetalFX is {psnr:.2} dB away from the filter");
        assert!(psnr > 30.0);
    }
    assert_eq!(gpu.failure_count(), 0);
}

/// Networks are never right about nothing: whatever they say about a sky or a wall is noise.
#[test]
fn flat_places_stay_as_the_base_has_them() {
    let gpu = Gpu::new().unwrap();
    let pictures = [
        ("grey", Plane::new(ONE, |_, _| 90.0)),
        ("black", Plane::new(ONE, |_, _| 16.0)),
        (
            "slope",
            Plane::new(ONE, |x, y| 40.0 + x as f32 / 6.0 + y as f32 / 9.0),
        ),
        (
            "grain",
            Plane::new(ONE, |x, y| 90.0 + (noise(x, y) % 4) as f32),
        ),
    ];
    for (name, picture) in &pictures {
        let frame = picture.frame();
        for base in BASES {
            let make = |sharpness| {
                let network = StandIn::new(&gpu, ONE, 2, |luma| {
                    let size = (2 * luma.w as u32, 2 * luma.h as u32);
                    Ok(Plane::new(size, |x, y| (noise(x, y) % 81) as f32 - 40.0))
                });
                let mut upscaler =
                    Upscaler::with_network(&gpu, network, base, ONE, (1200, 674)).unwrap();
                upscaled(&mut upscaler, &frame, sharpness).frame.read_nv12()
            };
            assert!(make(100).unwrap() == make(0).unwrap(), "{name}, {base:?}");
        }
    }
    assert_eq!(gpu.failure_count(), 0);
}

/// Whatever a network says about how bright a place is as a whole would make the picture pump.
#[test]
fn a_network_cannot_make_the_picture_brighter() {
    let gpu = Gpu::new().unwrap();
    let truth = Plane::of(&SyntheticScene::new(TWO.0, TWO.1, 1).frame(0.6).unwrap());
    let frame = truth.shrunk(ONE).frame();
    for base in BASES {
        let [right, brighter] = [0.0, 12.0].map(|by| {
            let truth = truth.clone();
            let network = StandIn::new(&gpu, ONE, 2, move |luma| {
                Ok(truth.with(&luma.doubled(), |truth, plain| truth - plain + by))
            });
            let mut upscaler = Upscaler::with_network(&gpu, network, base, ONE, TWO).unwrap();
            Plane::of(&upscaled(&mut upscaler, &frame, 100).frame)
        });
        let psnr = brighter.psnr(&right);
        println!("{base:?}: {psnr:.2} dB");
        assert!(psnr > 55.0);
    }
    assert_eq!(gpu.failure_count(), 0);
}

/// The most that the picture goes beyond these levels on the dark and on the bright side.
fn beyond(plane: &Plane, dark: f32, bright: f32) -> [f32; 2] {
    let least = plane.all.iter().copied().fold(f32::MAX, f32::min);
    let most = plane.all.iter().copied().fold(f32::MIN, f32::max);
    [dark - least, most - bright]
}

/// A network that overdoes it: everything goes away from the middle by 60 levels.
fn loud(gpu: &Gpu) -> Box<StandIn> {
    StandIn::new(gpu, ONE, 2, |luma| {
        let plain = luma.doubled();
        let all = plain
            .all
            .iter()
            .map(|v| if *v > 110.0 { 60.0 } else { -60.0 });
        Ok(Plane {
            all: all.collect(),
            ..plain
        })
    })
}

#[test]
fn edges_and_lines_get_no_halos() {
    const DARK: f32 = 60.0;
    const BRIGHT: f32 = 160.0;
    // Half a level for the dither, half for rounding, and what half floats lose.
    const ROUNDING: f32 = 1.1;
    let gpu = Gpu::new().unwrap();
    let side = |bright: bool| if bright { BRIGHT } else { DARK };
    let edges: [(&str, Plane); 3] = [
        ("upright", Plane::new(ONE, |x, _| side(x > 320))),
        ("level", Plane::new(ONE, |_, y| side(y > 180))),
        ("slanted", Plane::new(ONE, |x, y| side(x + y > 500))),
    ];
    let range = BRIGHT - DARK;
    for base in BASES {
        for target in TARGETS {
            let mut upscaler = Upscaler::with_network(&gpu, loud(&gpu), base, ONE, target).unwrap();
            for (name, edge) in &edges {
                let frame = edge.frame();
                let plain = Plane::of(&upscaled(&mut upscaler, &frame, 0).frame);
                let made = Plane::of(&upscaled(&mut upscaler, &frame, 100).frame);
                let [before, after] = [&plain, &made].map(|p| beyond(p, DARK, BRIGHT));
                println!("{base:?}, {target:?}, {name}: {before:?} before, {after:?} after");
                for (before, after) in before.into_iter().zip(after) {
                    assert!(after <= before.max(0.07 * range) + ROUNDING);
                    assert!(after > 0.05 * range, "the network does nothing");
                }
            }
            // A line of one pixel, which is what the scaler of a console has made pale, may stand out by more.
            for (dark, bright, line) in [(DARK, BRIGHT, BRIGHT), (DARK, BRIGHT, DARK)] {
                let picture = Plane::new(
                    ONE,
                    |x, _| if x == 320 { line } else { dark + bright - line },
                );
                let made = Plane::of(&upscaled(&mut upscaler, &picture.frame(), 100).frame);
                let beyond = beyond(&made, dark, bright);
                println!("{base:?}, {target:?}, line of {line}: {beyond:?}");
                assert!(beyond.iter().all(|b| *b <= 0.67 * range + ROUNDING));
            }
        }
    }
    assert_eq!(gpu.failure_count(), 0);
}

/// These pictures through one engine, one after the other, and then the last one through an engine that has seen nothing
/// before. The network knows them, but for so many levels up or down, different for every pixel of every picture.
fn in_a_row(gpu: &Gpu, truths: &[Plane], wrong_by: usize) -> [Plane; 2] {
    let at_hand = Arc::new(Mutex::new((0, truths[0].clone())));
    let engine = || {
        let at_hand = at_hand.clone();
        let network = StandIn::new(gpu, ONE, 2, move |luma| {
            let (turn, truth) = at_hand.lock().unwrap().clone();
            let mut said = truth.with(&luma.doubled(), |truth, plain| truth - plain);
            for (i, value) in said.all.iter_mut().enumerate() {
                let place = noise(i % said.w + 5000 * turn, i / said.w);
                *value += (place % (2 * wrong_by + 1)) as f32 - wrong_by as f32;
            }
            Ok(said)
        });
        Upscaler::with_network(gpu, network, UpscaleBase::Filter, ONE, TWO).unwrap()
    };
    let show = |upscaler: &mut Upscaler, turn: usize| {
        *at_hand.lock().unwrap() = (turn, truths[turn].clone());
        let frame = truths[turn].shrunk(ONE).frame();
        Plane::of(&upscaled(upscaler, &frame, 100).frame)
    };
    let mut one = engine();
    let last = truths.len() - 1;
    for turn in 0..last {
        show(&mut one, turn);
    }
    [show(&mut one, last), show(&mut engine(), last)]
}

/// The network is a little wrong everywhere, and each time in another way. Lines would crawl.
#[test]
fn what_stays_the_same_gets_calmer_also_when_it_moves() {
    let gpu = Gpu::new().unwrap();
    let scene = Plane::of(&SyntheticScene::new(TWO.0, TWO.1, 1).frame(0.6).unwrap());
    // Pixels of the frame per frame: standing still, a slow pan between the pixels, and a quick one.
    for by in [[0.0, 0.0], [2.5, 1.0], [-23.0, 9.5]] {
        let [across, down] = by.map(|v: f32| (2.0 * v) as i64);
        let truths: Vec<Plane> = (0..4)
            .map(|turn| {
                Plane::new(TWO, |x, y| {
                    scene.at(x as i64 + across * turn, y as i64 + down * turn)
                })
            })
            .collect();
        let [calm, alone] = in_a_row(&gpu, &truths, 12);
        let [calm, alone] = [calm, alone].map(|made| made.psnr(&truths[3]));
        println!("{by:?}: {calm:.2} dB from the truth, {alone:.2} without the frames before");
        assert!(calm > alone + 2.0);
    }
    assert_eq!(gpu.failure_count(), 0);
}

#[test]
fn what_is_gone_leaves_no_trail() {
    let gpu = Gpu::new().unwrap();
    let ground = |x: usize, y: usize| 60.0 + (noise(x / 3, y / 3) % 50) as f32;
    // A bright box that goes its way over the ground, and a cut to something else.
    let boxes = |turn: usize| {
        Plane::new(TWO, move |x, y| {
            let inside = (300 + 34 * turn..420 + 34 * turn).contains(&x) && (200..500).contains(&y);
            if inside { 200.0 } else { ground(x, y) }
        })
    };
    let mut cut: Vec<Plane> = (0..3).map(boxes).collect();
    cut.push(Plane::new(TWO, |x, y| 200.0 - ground(y, x)));
    for (name, truths) in [("box", (0..4).map(boxes).collect()), ("cut", cut)] {
        let [after, alone] = in_a_row(&gpu, &truths, 0);
        let worst = after.with(&alone, |a, b| (a - b).abs());
        let far = worst.all.iter().filter(|v| **v > 12.0).count();
        let [with, without] = [&after, &alone].map(|made| made.psnr(&truths[3]));
        println!(
            "{name}: {far} pixels are more than 12 levels off, {with:.2} dB from the truth, {without:.2} without the frames before"
        );
        assert!(far < 100 && with > without - 0.2);
    }
    assert_eq!(gpu.failure_count(), 0);
}

/// Sparks and rain are at new places in every frame. What was there before must not make them fainter.
#[test]
fn small_things_that_are_new_are_not_fainter() {
    const SPARK: f32 = 60.0;
    const RAIN: f32 = 15.0;
    let gpu = Gpu::new().unwrap();
    // Ground that stands still, a wall or a road, and what the console adds to it: another level up or down in every frame.
    let ground = |x: usize, y: usize| {
        let (x, y) = (x as f32, y as f32);
        90.0 + 10.0 * (x * 0.11).sin() * (y * 0.07).cos()
    };
    // In each square of 80 by 80 pixels one spark as large as a pixel of the frame, and one streak as wide as that.
    let place = |square: usize, turn: usize, which: usize| {
        let lot = noise(square * 7 + which, turn * 13 + which);
        (2 * (lot % 16), 2 * (lot / 16 % 10))
    };
    let thing = |x: usize, y: usize, turn: usize| {
        let (square, x, y) = (x / 80 + y / 80 * 100, x % 80, y % 80);
        let [spark, streak] = [0, 1].map(|which| place(square, turn, which));
        let inside = |at: usize, from: usize, long: usize| (from..from + long).contains(&at);
        if inside(x, spark.0 + 4, 2) && inside(y, spark.1 + 30, 2) {
            Some(SPARK)
        } else if inside(x, streak.0 + 44, 2) && inside(y, streak.1 + 20, 32) {
            Some(RAIN)
        } else {
            None
        }
    };
    let truths: Vec<Plane> = (0..4)
        .map(|turn| {
            Plane::new(TWO, |x, y| {
                let grain = (noise(x / 2 + 977 * turn, y / 2) % 3) as f32 - 1.0;
                ground(x, y) + grain + thing(x, y, turn).unwrap_or(0.0)
            })
        })
        .collect();
    let [after, alone] = in_a_row(&gpu, &truths, 0);
    for (name, contrast) in [("sparks", SPARK), ("rain", RAIN)] {
        let [with, without] = [&after, &alone].map(|made| {
            let all = (0..made.all.len()).map(|i| (i % made.w, i / made.w));
            let own = all.filter(|(x, y)| thing(*x, *y, 3) == Some(contrast));
            let above: Vec<f32> = own
                .map(|(x, y)| made.all[y * made.w + x] - ground(x, y))
                .collect();
            above.iter().sum::<f32>() / above.len() as f32
        });
        println!(
            "{name} of {contrast} levels: {with:.1} shown, {without:.1} without the frames before"
        );
        assert!(without > 0.7 * contrast, "the network does nothing");
        assert!(with > 0.9 * without);
    }
    assert_eq!(gpu.failure_count(), 0);
}

#[test]
fn tags_and_levels_go_along() {
    let gpu = Gpu::new().unwrap();
    let truth = Plane::of(&SyntheticScene::new(TWO.0, TWO.1, 1).frame(0.6).unwrap());
    let sent = truth.shrunk(ONE);
    let squeezed = sent.with(&sent, |v, _| 16.0 + v * 219.0 / 255.0);
    let size = (1200, 674);
    for base in BASES {
        let network = knowing(&gpu, &truth, 2);
        let mut upscaler = Upscaler::with_network(&gpu, network, base, ONE, size).unwrap();
        let mut make = |plane: &Plane, levels| {
            let made = upscaled(&mut upscaler, &plane.frame().with_levels(levels), 100);
            assert!(made.gpu > Duration::ZERO && made.neural > Duration::ZERO);
            let frame = made.frame;
            assert_eq!(
                (frame.pts_ns(), frame.arrival_ns(), frame.size()),
                (5, 7, size)
            );
            assert_eq!(frame.levels(), levels);
            Plane::of(&frame)
        };
        let right = make(&sent, Levels::Video);
        let back = make(&squeezed, Levels::Squeezed);
        let back = back.with(&back, |v, _| (v - 16.0) * 255.0 / 219.0);
        // The squeezed one has fewer levels.
        let psnr = back.psnr(&right);
        println!("{base:?}: {psnr:.2} dB");
        assert!(psnr > 48.0);
    }
    assert_eq!(gpu.failure_count(), 0);
}

/// A window that changes its size needs pictures of another size, but no other network.
#[test]
fn another_size_keeps_the_network() {
    let gpu = Gpu::new().unwrap();
    let truth = Plane::of(&SyntheticScene::new(TWO.0, TWO.1, 1).frame(0.6).unwrap());
    let frame = truth.shrunk(ONE).frame();
    for base in BASES {
        let network = knowing(&gpu, &truth, 2);
        let mut upscaler = Upscaler::with_network(&gpu, network, base, ONE, TWO).unwrap();
        upscaled(&mut upscaler, &frame, 100);
        for target in TARGETS {
            upscaler.resize(target).unwrap();
            let made = upscaled(&mut upscaler, &frame, 100).frame;
            assert_eq!(made.size(), target);
            let network = knowing(&gpu, &truth, 2);
            let mut new = Upscaler::with_network(&gpu, network, base, ONE, target).unwrap();
            let right = upscaled(&mut new, &frame, 100).frame;
            let psnr = Plane::of(&made).psnr(&Plane::of(&right));
            println!("{base:?}, {target:?}: {psnr:.2} dB from one that was made for it");
            assert!(psnr > 55.0);
        }
        // One that is not possible changes nothing.
        assert!(upscaler.resize((320, 180)).is_err());
        let made = upscaled(&mut upscaler, &frame, 100).frame;
        assert_eq!(made.size(), TARGETS[2]);
    }
    assert_eq!(gpu.failure_count(), 0);
}

#[test]
fn a_second_frame_is_refused_and_the_first_one_is_finished() {
    let gpu = Gpu::new().unwrap();
    let frame = Plane::new(ONE, |x, _| 60.0 + (x % 90) as f32).frame();
    for base in BASES {
        let network = StandIn::new(&gpu, ONE, 2, |luma| {
            thread::sleep(Duration::from_millis(100));
            Ok(luma.doubled())
        });
        let mut upscaler = Upscaler::with_network(&gpu, network, base, ONE, TWO).unwrap();
        let (send, receive) = mpsc::channel();
        let first = send.clone();
        let started = upscaler.upscale(&frame, 50, move |result| {
            first.send(result.is_ok()).unwrap()
        });
        assert!(matches!(started, Started::Later));
        let started = upscaler.upscale(&frame, 50, move |_| send.send(false).unwrap());
        assert!(matches!(started, Started::Busy));
        drop(upscaler);
        let mut results = receive.iter();
        assert_eq!(results.next(), Some(true), "the first frame got lost");
        assert_eq!(results.next(), None, "the refused frame was made");
    }
}

#[test]
fn a_network_that_fails_costs_one_frame() {
    let gpu = Gpu::new().unwrap();
    let frame = Plane::new(ONE, |x, _| 60.0 + (x % 90) as f32).frame();
    for base in BASES {
        let calls = Mutex::new(0);
        let network = StandIn::new(&gpu, ONE, 2, move |luma| {
            let mut calls = calls.lock().unwrap();
            *calls += 1;
            if *calls == 1 {
                return Err(MediaError::Create("answer"));
            }
            Ok(luma.doubled())
        });
        let mut upscaler = Upscaler::with_network(&gpu, network, base, ONE, TWO).unwrap();
        let (send, receive) = mpsc::channel();
        let _ = upscaler.upscale(&frame, 50, move |result| {
            send.send(result.is_err()).unwrap()
        });
        assert_eq!(receive.recv_timeout(Duration::from_secs(5)), Ok(true));
        upscaled(&mut upscaler, &frame, 50);
    }
}

#[test]
fn it_needs_a_network_that_fits() {
    let gpu = Gpu::new().unwrap();
    let with = |network, source, target| {
        let base = UpscaleBase::Filter;
        Upscaler::with_network(&gpu, network, base, source, target).map(drop)
    };
    let network = || StandIn::new(&gpu, ONE, 2, |luma| Ok(luma.doubled()));
    assert!(with(network(), ONE, TWO).is_ok());
    assert!(with(network(), (1280, 720), TWO).is_err());
    let smaller = with(network(), ONE, (320, 180));
    assert!(matches!(smaller, Err(MediaError::SizeMismatch { .. })));
    let mut upscaler =
        Upscaler::with_network(&gpu, network(), UpscaleBase::Filter, ONE, TWO).unwrap();
    let (send, receive) = mpsc::channel();
    let wrong = Plane::new((320, 180), |_, _| 90.0).frame();
    let _ = upscaler.upscale(&wrong, 50, move |result| send.send(result).unwrap());
    let result = receive.recv_timeout(Duration::from_secs(1)).unwrap();
    assert!(matches!(result, Err(MediaError::SizeMismatch { .. })));
}

/// What a console sends, and a window of a MacBook Pro whose desktop is drawn at 3600 by 2338.
const FHD: (u32, u32) = (1920, 1080);
const SCALED: (u32, u32) = (3600, 2024);

/// The network that comes with the app, over the base that it runs on there.
fn shipped(gpu: &Gpu, target: (u32, u32)) -> Upscaler {
    assert!(Upscaler::is_supported(gpu, UpscaleEngine::Detail));
    Upscaler::new(gpu, UpscaleEngine::Detail, FHD, target).unwrap()
}

/// How a console sends 1080p that it has drawn larger, and what was drawn.
fn sent(scene: &SyntheticScene) -> (Frame, Plane) {
    let truth = Plane::of(&scene.frame(0.6).unwrap());
    (truth.shrunk(FHD).frame(), truth)
}

/// Around letters a network likes to draw a second line, or a bolder one.
#[test]
fn letters_get_no_thicker() {
    let gpu = Gpu::new().unwrap();
    let scene = SyntheticScene::new(2 * FHD.0, 2 * FHD.1, 1);
    let (frame, truth) = sent(&scene);
    let mut upscaler = shipped(&gpu, truth.size());
    let [plain, made] =
        [0, 100].map(|share| Plane::of(&upscaled(&mut upscaler, &frame, share).frame));
    for rect in scene.hud_rects() {
        let inside = |plane: &Plane| {
            let rows = (rect.y..rect.y + rect.h).map(|y| (y * truth.w as u32 + rect.x) as usize);
            let row = |start: usize| plane.all[start..start + rect.w as usize].to_vec();
            rows.flat_map(row).collect::<Vec<f32>>()
        };
        let [truth, plain, made] = [&truth, &plain, &made].map(inside);
        // The ground is what most of the pixels have, the ink what is furthest from it.
        let ground = {
            let mut sorted = truth.clone();
            sorted.sort_by(f32::total_cmp);
            sorted[sorted.len() / 2]
        };
        let ink = truth.iter().fold(ground, |ink: f32, v| {
            if (v - ground).abs() > (ink - ground).abs() {
                *v
            } else {
                ink
            }
        });
        if (ink - ground).abs() < 40.0 {
            continue;
        }
        let covered = |pixels: &[f32]| {
            let inked = pixels
                .iter()
                .filter(|v| (**v - ground) / (ink - ground) > 0.5);
            inked.count() as f64
        };
        let error = |pixels: &[f32]| {
            let squares = pixels.iter().zip(&truth).map(|(a, b)| (a - b).powi(2));
            (squares.sum::<f32>() / truth.len() as f32).sqrt()
        };
        let [right, before, after] = [&truth, &plain, &made].map(|p| covered(p));
        println!(
            "{rect:?}: ink covers {right} pixels, plain {:.3}, network {:.3} of that; off by {:.2} and {:.2}",
            before / right,
            after / right,
            error(&plain),
            error(&made)
        );
        assert!(after / right < (before / right).max(1.0) + 0.05);
        assert!(error(&made) < error(&plain) + 0.5);
    }
}

/// A network makes the pixels in groups of 4 by 4. If it prefers some places in them, there is a grid on everything.
#[test]
fn groups_of_pixels_leave_no_grid() {
    let gpu = Gpu::new().unwrap();
    // Winding edges that cross every place of a group equally often, over a fine grain.
    let truth = Plane::new((2 * FHD.0, 2 * FHD.1), |x, y| {
        let (across, down) = (x as f32, y as f32);
        let wave = (across * 0.0713 + 3.0 * (down * 0.0311).sin()).sin()
            + (down * 0.0917 + 2.0 * (across * 0.0213).sin()).sin();
        let ground = if wave > 0.3 { 150.0 } else { 70.0 };
        ground + (noise(x / 2, y / 2) % 13) as f32
    });
    let frame = truth.shrunk(FHD).frame();
    let mut upscaler = shipped(&gpu, truth.size());
    let [plain, made] =
        [0, 100].map(|share| Plane::of(&upscaled(&mut upscaler, &frame, share).frame));
    let change = made.with(&plain, |made, plain| made - plain);
    let mut sums = [[0.0_f64; 8]; 8];
    let mut all = 0.0;
    for (i, by) in change.all.iter().enumerate() {
        sums[i / change.w % 8][i % change.w % 8] += f64::from(*by);
        all += f64::from(by * by);
    }
    let count = (change.all.len() / 64) as f64;
    let mean = sums.iter().flatten().sum::<f64>() / 64.0 / count;
    let off = sums.map(|row| row.map(|sum| sum / count - mean));
    let most = off
        .iter()
        .flatten()
        .fold(0.0, |most: f64, v| most.max(v.abs()));
    let change = (all / change.all.len() as f64).sqrt();
    println!("changed by {change:.2} levels, more at one place of 8 by 8 by at most {most:.3}");
    assert!(change > 1.0, "the network does nothing");
    assert!(most < 0.25);
}

/// Times at 30 frames per second, as the real frames of a game come, in milliseconds: p50, p95 and the longest.
/// `B30_SECONDS` for each, with `B30_SIZE` such as 3600x2024.
#[test]
#[ignore = "a measurement for release builds"]
fn times() {
    let seconds: u32 = std::env::var("B30_SECONDS").map_or(4, |s| s.parse().unwrap());
    let gpu = Gpu::new().unwrap();
    let scene = SyntheticScene::new(FHD.0, FHD.1, 1);
    let frames: Vec<Frame> = (0..8)
        .map(|i| scene.frame(1.0 + f64::from(i) / 30.0).unwrap())
        .collect();
    for base in BASES {
        for target in [SCALED, (2 * FHD.0, 2 * FHD.1)] {
            let network = Box::new(DetailNet::shipped(&gpu, FHD).unwrap());
            let mut upscaler = Upscaler::with_network(&gpu, network, base, FHD, target).unwrap();
            let mut columns: [Vec<f64>; 3] = Default::default();
            let start = Instant::now();
            for i in 0..30 * seconds {
                let due = start + Duration::from_secs(1) / 30 * i;
                thread::sleep(due.saturating_duration_since(Instant::now()));
                let arrived = Instant::now();
                let made = upscaled(&mut upscaler, &frames[i as usize % frames.len()], 100);
                if i >= 15 {
                    let times = [arrived.elapsed(), made.gpu, made.neural];
                    for (column, time) in columns.iter_mut().zip(times) {
                        column.push(time.as_secs_f64() * 1000.0);
                    }
                }
            }
            let [whole, gpu, neural] = columns.map(|mut times| {
                times.sort_by(f64::total_cmp);
                let at = |share: f64| times[((times.len() - 1) as f64 * share).round() as usize];
                format!("{:5.2} {:5.2} {:5.2}", at(0.5), at(0.95), at(1.0))
            });
            println!("{base:?} to {target:?}: whole {whole} | GPU {gpu} | network {neural}");
        }
    }
    assert_eq!(gpu.failure_count(), 0);
}

/// Two numbers of 32 bits for the size, then 16 bit floats.
fn halves(path: &str) -> Plane {
    let bytes = std::fs::read(path).unwrap();
    let number = |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
    let (all, _) = bytes[8..].as_chunks::<2>();
    Plane {
        w: number(0) as usize,
        h: number(4) as usize,
        all: all
            .iter()
            .map(|b| from_half(u16::from_le_bytes(*b)))
            .collect(),
    }
}

/// Enlarges `B30_FRAMES`, a list of files `kind-NAME-more.nv12` of 1920 by 1080 with spaces between them, by what
/// `B30_KNOWN/NAME.t2` says they should look like: two numbers of 32 bits for the size, twice that of the frame, and the
/// luma as 16 bit floats. Without `B30_KNOWN` by the network that comes with the app, or that of the file `B30_WEIGHTS`.
/// Writes `NAME-BASE-SHARPNESS.nv12` of `B30_SIZE`, such as 3600x2024, into `B30_OUT`. With `B30_ROW` the frames follow one
/// another, and it is `NAME-BASE-row.nv12`, all of them at 100.
#[test]
#[ignore = "needs pictures"]
fn pictures() {
    let set = |name: &str| std::env::var(name).unwrap_or_default();
    let (frames, known, out) = (set("B30_FRAMES"), set("B30_KNOWN"), set("B30_OUT"));
    if frames.is_empty() {
        return println!("B30_FRAMES is not set");
    }
    let row = !set("B30_ROW").is_empty();
    let size = set("B30_SIZE");
    let (w, h) = size.split_once('x').unwrap();
    let target = (w.parse().unwrap(), h.parse().unwrap());
    let gpu = Gpu::new().unwrap();
    for base in BASES {
        let mut engine = None;
        for path in frames.split_whitespace() {
            let name = path.rsplit('/').next().unwrap().split('-').nth(1).unwrap();
            let bytes = std::fs::read(path).unwrap();
            let frame = Frame::from_nv12(1920, 1080, &bytes, 0, 0).unwrap();
            let network = || -> Box<dyn Restorer> {
                if !known.is_empty() {
                    return knowing(&gpu, &halves(&format!("{known}/{name}.t2")), 4);
                }
                let file = set("B30_WEIGHTS");
                Box::new(if file.is_empty() {
                    DetailNet::shipped(&gpu, FHD).unwrap()
                } else {
                    let weights = Weights::read(&std::fs::read(file).unwrap()).unwrap();
                    DetailNet::new(&gpu, &weights, FHD).unwrap()
                })
            };
            if !row {
                engine = None;
            }
            let upscaler = engine.get_or_insert_with(|| {
                Upscaler::with_network(&gpu, network(), base, FHD, target).unwrap()
            });
            let sharpnesses: &[u8] = if row { &[100] } else { &[0, 50, 100] };
            for sharpness in sharpnesses {
                let made = upscaled(upscaler, &frame, *sharpness).frame;
                let kind = if row {
                    "row".to_owned()
                } else {
                    sharpness.to_string()
                };
                let path = format!("{out}/{name}-{base:?}-{kind}.nv12");
                std::fs::write(path, made.read_nv12().unwrap()).unwrap();
            }
        }
    }
    assert_eq!(gpu.failure_count(), 0);
}
