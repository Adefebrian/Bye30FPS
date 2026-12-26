//! What the screen's own command queue may read, and when. An event that the test opens stands for slow work.

use std::ffi::c_void;
use std::sync::mpsc::{Receiver, channel};

use b30_core::settings::Upscale;
use objc2_core_video::CVPixelBufferGetIOSurface;
use objc2_metal::*;

use super::*;
use crate::{CommandBuffer, FrameGen, FrameGenParams, FramePool, SyntheticScene};

const SIZE: (u32, u32) = (64, 64);
/// From one frame of the signal to the next.
const EVERY_NS: u64 = 1_000_000_000 / 60;
/// Long enough for the GPU to run what nothing holds back.
const WHILE: Duration = Duration::from_millis(100);
const LONG: Duration = Duration::from_secs(5);

type Texture = Retained<ProtocolObject<dyn MTLTexture>>;
type Done = Receiver<Result<Duration, MediaError>>;

struct Gate(Retained<ProtocolObject<dyn MTLSharedEvent>>);

impl Gate {
    fn new(gpu: &Gpu) -> Gate {
        Gate(gpu.device().newSharedEvent().unwrap())
    }

    /// Holds `commands` back until it is opened.
    fn hold(&self, commands: &CommandBuffer) {
        commands.encodeWaitForEvent_value(ProtocolObject::from_ref(&*self.0), 1);
    }

    fn open(&self) {
        self.0.setSignaledValue(1);
    }
}

/// Clears luma and chroma as a conversion would fill them. Grey if `luma` is.
fn fill(gpu: &Gpu, frame: &Frame, commands: &CommandBuffer, luma: f64) {
    let planes = [frame.luma(gpu).unwrap(), frame.chroma(gpu).unwrap()];
    for (plane, value) in planes.iter().zip([luma, 128.0 / 255.0]) {
        let pass = MTLRenderPassDescriptor::new();
        // SAFETY: every pass has a first colour attachment.
        let colour = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        colour.setTexture(Some(plane.metal()));
        colour.setLoadAction(MTLLoadAction::Clear);
        colour.setStoreAction(MTLStoreAction::Store);
        colour.setClearColor(MTLClearColor {
            red: value,
            green: value,
            blue: 0.0,
            alpha: 1.0,
        });
        let encoder = commands.renderCommandEncoderWithDescriptor(&pass);
        encoder.unwrap().endEncoding();
    }
}

fn target(gpu: &Gpu) -> Texture {
    // SAFETY: a valid size.
    let descriptor = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            Renderer::TARGET,
            SIZE.0 as usize,
            SIZE.1 as usize,
            false,
        )
    };
    descriptor.setStorageMode(MTLStorageMode::Shared);
    descriptor.setUsage(MTLTextureUsage::RenderTarget);
    gpu.device().newTextureWithDescriptor(&descriptor).unwrap()
}

/// The green of the pixel in the middle, in steps of 8 bits.
fn green(target: &Texture) -> u8 {
    let mut pixel = [0u8; 4];
    let region = MTLRegion {
        origin: MTLOrigin { x: 32, y: 32, z: 0 },
        size: MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
    };
    // SAFETY: there is room for the one pixel.
    unsafe {
        target.getBytes_bytesPerRow_fromRegion_mipmapLevel(
            NonNull::from(&mut pixel).cast::<c_void>(),
            4,
            region,
            0,
        );
    }
    let step = u32::from_le_bytes(pixel) >> 10 & 1023;
    (f64::from(step) * 255.0 / 1023.0).round() as u8
}

/// Draws as the display thread does, but to a texture.
fn show(gpu: &Gpu, frame: Frame, target: &Texture) -> Done {
    let renderer = Renderer::new(gpu).unwrap();
    let look = Look::from(&Settings::default());
    let (send, done) = channel();
    draw_to_screen(
        gpu,
        &renderer,
        (None, frame, None),
        target,
        &look,
        |_| (),
        move |result| {
            _ = send.send(result);
        },
    )
    .unwrap();
    done
}

/// The surface with the pixels. The pool wraps it anew each time.
fn memory(frame: &Frame) -> *const c_void {
    let surface = CVPixelBufferGetIOSurface(Some(frame.pixel_buffer())).unwrap();
    std::ptr::from_ref(&*surface).cast()
}

#[test]
fn the_screen_waits_for_a_frame_that_is_still_being_converted() {
    let gpu = Gpu::new().unwrap();
    let pool = FramePool::new(SIZE.0, SIZE.1).unwrap();
    let frame = pool.frame(0, 0).unwrap();
    let black = gpu.command_buffer().unwrap();
    fill(&gpu, &frame, &black, 16.0 / 255.0);
    gpu.commit(&black, frame.clone());
    black.waitUntilCompleted();

    let gate = Gate::new(&gpu);
    let conversion = gpu.command_buffer().unwrap();
    gate.hold(&conversion);
    fill(&gpu, &frame, &conversion, 235.0 / 255.0);
    gpu.commit_filling(&conversion, &frame, frame.clone(), |_| ());
    let target = target(&gpu);
    // This returns at once: only the GPU waits.
    let done = show(&gpu, frame, &target);
    let early = done.recv_timeout(WHILE).is_ok();
    gate.open();
    if !early {
        done.recv_timeout(LONG).unwrap().unwrap();
    }
    assert_eq!((early, green(&target)), (false, 255));
}

#[test]
fn a_failed_conversion_does_not_hold_up_the_screen() {
    let gpu = Gpu::new().unwrap();
    let frame = FramePool::new(SIZE.0, SIZE.1).unwrap().frame(0, 0).unwrap();
    // Nobody opens this gate, so Metal gives up on the commands after a few seconds.
    let conversion = gpu.command_buffer().unwrap();
    Gate::new(&gpu).hold(&conversion);
    gpu.commit_filling(&conversion, &frame, (), |_| ());
    conversion.waitUntilCompleted();
    assert_eq!(gpu.failure_count(), 1);
    let done = show(&gpu, frame, &target(&gpu));
    done.recv_timeout(Duration::from_secs(1)).unwrap().unwrap();
}

#[test]
fn a_buffer_is_not_reused_while_the_screen_reads_it() {
    let gpu = Gpu::new().unwrap();
    let pool = FramePool::new(SIZE.0, SIZE.1).unwrap();
    let frame = pool.frame(0, 0).unwrap();
    let shown = memory(&frame);
    // As when the display does not let go of a drawable.
    let gate = Gate::new(&gpu);
    let blocked = gpu.screen_buffer(&frame).unwrap();
    gate.hold(&blocked);
    gpu.commit(&blocked, ());
    let done = show(&gpu, frame, &target(&gpu));
    let next: Vec<_> = (0..4).map(|_| pool.frame(0, 0).unwrap()).collect();
    let reused = next.iter().any(|f| memory(f) == shown);
    gate.open();
    done.recv_timeout(LONG).unwrap().unwrap();
    assert!(!reused);
    // It is that very commit which holds it: afterwards it comes back, once Metal has let go of the commands too.
    drop(next);
    let is_back = || {
        let next: Vec<_> = (0..5).map(|_| pool.frame(0, 0).unwrap()).collect();
        next.iter().any(|f| memory(f) == shown)
    };
    let back = (0..100).any(|_| {
        std::thread::sleep(Duration::from_millis(10));
        is_back()
    });
    assert!(back);
}

/// The pipeline queues an image only when it gets it from `render_then`. That is not before it is complete, and
/// even one shown earlier would be waited for.
#[test]
fn a_generated_image_is_complete_when_it_is_shown() {
    let gpu = Gpu::new().unwrap();
    let scene = SyntheticScene::new(640, 360, 1);
    let (a, b) = (scene.frame(0.6).unwrap(), scene.frame(0.62).unwrap());
    let quality = Settings::default().quality;
    let engine = FrameGenEngine::Own;
    let mut generator = FrameGen::with_engine(&gpu, 640, 360, quality, engine).unwrap();
    let pair = generator.begin_pair(&a, &b, &FrameGenParams::default());
    let gate = Gate::new(&gpu);
    let slow = gpu.command_buffer().unwrap();
    gate.hold(&slow);
    gpu.commit(&slow, ());
    let (send, queued) = channel();
    let made = generator.render_then(&pair, 0.5, move |frame, result| {
        _ = send.send((frame, result));
    });
    let done = show(&gpu, made.unwrap(), &target(&gpu));
    let early = (queued.recv_timeout(WHILE).is_ok(), done.try_recv().is_ok());
    gate.open();
    if early == (false, false) {
        queued.recv_timeout(LONG).unwrap().1.unwrap();
        done.recv_timeout(LONG).unwrap().unwrap();
    }
    assert_eq!(early, (false, false));
}

/// Cepat, on the real thread and GPU: the picture is on its way to the screen before the GPU has begun to enlarge it.
#[test]
fn a_picture_that_is_just_being_enlarged_is_waited_for() {
    let gpu = Gpu::new().unwrap();
    let shared = Arc::new(Shared::new());
    shared.engine().apply(&Settings {
        mode: FrameGenMode::Direct,
        upscale: Upscale::Cepat,
        ..Settings::default()
    });
    let worker = enlarge::Worker::start(gpu.clone(), shared.clone()).unwrap();
    let pool = FramePool::new(SIZE.0, SIZE.1).unwrap();
    let white = || {
        let frame = pool.frame(0, 0).unwrap();
        let commands = gpu.command_buffer().unwrap();
        fill(&gpu, &frame, &commands, 235.0 / 255.0);
        gpu.commit_filling(&commands, &frame, frame.clone(), |_| ());
        frame
    };
    let spec = enlarge::Spec::new(&shared.engine().settings, SIZE, (128, 128), EVERY_NS);
    let is_made = |_| {
        std::thread::sleep(Duration::from_millis(10));
        let mut engine = shared.engine();
        engine.enlarge.want(spec, now_ns());
        engine_work(&shared, engine, now_ns());
        let engine = shared.engine();
        engine.enlarge.before_drawing(SIZE, now_ns()).is_some()
    };
    assert!((0..500).any(is_made));
    let picture = |frame: &Frame| Picture {
        before: None,
        frame: frame.clone(),
        enlarged: None,
        fast: shared.engine().enlarge.before_drawing(SIZE, now_ns()),
        new: None,
        latch_ns: 0,
        look: Look::from(&Settings::default()),
        bright: false,
        synced: true,
        push: None,
        held: false,
    };
    // Whatever was in this memory before is not to be seen.
    let first = shared.enlarge_now(picture(&white()));
    assert_eq!(first.frame.size(), (128, 128));

    let gate = Gate::new(&gpu);
    let slow = gpu.command_buffer().unwrap();
    gate.hold(&slow);
    gpu.commit(&slow, ());
    let frame = white();
    let made = shared.enlarge_now(picture(&frame));
    assert_eq!(made.enlarged, Some(UpscaleEngine::Fast));
    // Drawn again it is not enlarged again, unless it has to be sharper.
    let again = shared.enlarge_now(picture(&frame));
    let mut sharper = picture(&frame);
    sharper.look.sharpness = 90;
    let sharper = shared.enlarge_now(sharper);
    let target = target(&gpu);
    let done = show(&gpu, made.frame.clone(), &target);
    let early = done.recv_timeout(WHILE).is_ok();
    gate.open();
    if !early {
        done.recv_timeout(LONG).unwrap().unwrap();
    }
    assert_eq!((early, green(&target)), (false, 255));
    assert!(again.frame.is_same(&made.frame) && !sharper.frame.is_same(&made.frame));
    // What it took on the GPU is what images are drawn sooner by.
    drop(worker);
    let took_ns = shared.engine().enlarge.waits_ns();
    println!("enlarged to 128 x 128 in {:.3} ms", took_ns as f64 / 1e6);
    assert!(took_ns > 0);
}

/// Without a window nothing is seen, but a layer hands out drawables all the same.
#[test]
fn a_held_image_is_handed_over_when_it_is_drawn() {
    let gpu = Gpu::new().unwrap();
    let shared = Arc::new(Shared::new());
    let layer = CAMetalLayer::new();
    layer.setDevice(Some(gpu.device()));
    layer.setPixelFormat(Renderer::TARGET);
    layer.setDrawableSize(CGSize::new(SIZE.0.into(), SIZE.1.into()));
    let renderer = Renderer::new(&gpu).unwrap();
    let screen = Screen::new(gpu.clone(), renderer, layer, shared.clone());
    let pool = FramePool::new(SIZE.0, SIZE.1).unwrap();
    let gate = Gate::new(&gpu);
    let draw = |moment| {
        let frame = pool.frame(0, 0).unwrap();
        let commands = gpu.command_buffer().unwrap();
        gate.hold(&commands);
        fill(&gpu, &frame, &commands, 1.0);
        gpu.commit_filling(&commands, &frame, frame.clone(), |_| ());
        let picture = Picture {
            new: Some(New {
                arrival_ns: now_ns(),
                due: Due::Unsynced,
                moment,
                generated: false,
            }),
            before: None,
            frame,
            enlarged: None,
            fast: None,
            latch_ns: 0,
            look: Look::from(&Settings::default()),
            bright: false,
            synced: false,
            push: None,
            held: true,
        };
        screen.draw(picture).unwrap();
    };
    let holds = || screen.held.borrow().is_some();
    draw(1.0);
    assert!(holds() && shared.meter().totals.dropped == 0);
    // A newer one takes its place, and the first is never seen.
    draw(2.0);
    assert!(holds() && shared.meter().totals.dropped == 1);
    std::thread::sleep(WHILE);
    screen.hand_over();
    assert!(holds(), "it is not drawn yet");
    gate.open();
    let is_handed_over = |_| {
        std::thread::sleep(Duration::from_millis(10));
        screen.hand_over();
        !holds()
    };
    assert!((0..500).any(is_handed_over));
}

/// What it costs at the size of a game on this Mac. Not judged, as the GPU may have other work.
#[test]
#[ignore = "measures"]
fn time_of_enlarging_a_game() {
    const HD: (u32, u32) = (1920, 1080);
    let gpu = Gpu::new().unwrap();
    let shared = Arc::new(Shared::new());
    shared.engine().apply(&Settings {
        mode: FrameGenMode::Direct,
        upscale: Upscale::Cepat,
        ..Settings::default()
    });
    let worker = enlarge::Worker::start(gpu.clone(), shared.clone()).unwrap();
    let scene = SyntheticScene::new(HD.0, HD.1, 3);
    let frames: Vec<_> = (0..8)
        .map(|i| scene.frame(f64::from(i) / 60.0).unwrap())
        .collect();
    let spec = enlarge::Spec::new(&shared.engine().settings, HD, (3600, 2338), EVERY_NS);
    let start = now_ns();
    let (mut on_cpu, mut on_gpu) = (Vec::new(), Vec::new());
    let mut ready_ns = 0;
    for i in 0..600u64 {
        std::thread::sleep(Duration::from_nanos(
            (start + i * 16_666_667).saturating_sub(now_ns()),
        ));
        let mut engine = shared.engine();
        engine.enlarge.want(spec, now_ns());
        engine_work(&shared, engine, now_ns());
        let fast = shared.engine().enlarge.before_drawing(HD, now_ns());
        if fast.is_none() {
            continue;
        }
        if ready_ns == 0 {
            ready_ns = now_ns() - start;
        }
        let picture = Picture {
            before: None,
            frame: frames[i as usize % frames.len()].clone(),
            enlarged: None,
            fast,
            new: None,
            latch_ns: 0,
            look: Look::from(&Settings::default()),
            bright: false,
            synced: true,
            push: None,
            held: false,
        };
        let before = now_ns();
        let made = shared.enlarge_now(picture);
        on_cpu.push(now_ns() - before);
        assert_eq!(made.frame.size(), (3600, 2026));
        std::thread::sleep(Duration::from_millis(8));
        on_gpu.push(shared.engine().enlarge.waits_ns());
    }
    drop(worker);
    on_cpu.sort_unstable();
    let at = |part: usize| on_cpu[on_cpu.len() * part / 100] as f64 / 1e3;
    println!(
        "enlarge 1080p to 3600: ready after {:.0} ms, {} made, display thread p50 {:.0} p95 {:.0} us, GPU {:.2} ms on average at the end, {:.2} at most",
        ready_ns as f64 / 1e6,
        on_cpu.len(),
        at(50),
        at(95),
        on_gpu[on_gpu.len() - 1] as f64 / 1e6,
        on_gpu.iter().max().copied().unwrap_or(0) as f64 / 1e6,
    );
}

/// The recorded frames of a real game in this folder, in order, or a scene of our own if there is none.
fn frames_of_play() -> Vec<Frame> {
    let folder = std::env::var("FRAMES").unwrap_or_default();
    let mut names: Vec<_> = std::fs::read_dir(folder)
        .into_iter()
        .flatten()
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|path| path.extension().is_some_and(|e| e == "nv12"))
        .collect();
    names.sort();
    let read = |path: &std::path::PathBuf| {
        let name = path.file_stem()?.to_str()?.to_owned();
        let (w, h) = name.rsplit('-').next()?.split_once('x')?;
        let bytes = std::fs::read(path).ok()?;
        Frame::from_nv12(w.parse().ok()?, h.parse().ok()?, &bytes, 0, 0).ok()
    };
    let frames: Vec<Frame> = names.iter().filter_map(read).collect();
    if frames.len() > 2 {
        return frames;
    }
    let scene = SyntheticScene::new(1920, 1080, 3);
    (0..12)
        .map(|i| scene.frame(f64::from(i) / 30.0).unwrap())
        .collect()
}

/// Pairs one after the other for longer than any other test, with a picture drawn 60 times a second beside it, and what each
/// second of that took. In play every 640 pairs or so there was a second and a half in which nothing was ready in time.
#[test]
#[ignore = "takes most of a minute"]
fn probe_long_run() {
    let number = |name: &str, usual: usize| {
        let text = std::env::var(name).unwrap_or_default();
        text.parse().unwrap_or(usual)
    };
    // How often each picture is drawn, which stands for a richer picture, and how long after the last one, in nanoseconds: as
    // on a display of 120 Hz, against which the pairs drift.
    let (pairs, draws) = (number("PAIRS", 1450), number("DRAWS", 1));
    let every = number("EVERY", 16_666_667) as u64;
    let way = std::env::var("WAY").unwrap_or_default();
    let gpu = Gpu::new().unwrap();
    let frames = frames_of_play();
    let (w, h) = frames[0].size();
    let engine = FrameGenEngine::Apple;
    let quality = b30_core::settings::MotionQuality::Seimbang;
    let mut generator = FrameGen::with_engine(&gpu, w, h, quality, engine).unwrap();
    match way.as_str() {
        "quick" => generator.only_way(crate::AppleWay::Quick).unwrap(),
        "conversion" => generator.only_way(crate::AppleWay::Conversion).unwrap(),
        _ => {}
    }
    let params = FrameGenParams::default();
    let began = std::time::Instant::now();
    let loading = |generator: &mut FrameGen| {
        let pair = generator.begin_pair(&frames[0], &frames[1], &params);
        *pair.verdict() == crate::Verdict::Loading
    };
    while loading(&mut generator) && began.elapsed() < Duration::from_secs(12) {
        std::thread::sleep(Duration::from_millis(33));
    }
    println!(
        "{w}x{h}, {} frames, way {way:?}, loaded after {:.1} s",
        frames.len(),
        began.elapsed().as_secs_f64()
    );
    // There and back, so that neighbours stay neighbours.
    let turn = 2 * (frames.len() - 1);
    let at = |i: usize| (i % turn).min(turn - i % turn);
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let drawn = Arc::new(std::sync::Mutex::new(Vec::<f64>::new()));
    let start = std::time::Instant::now();
    let sleep_until = |next: std::time::Instant| {
        std::thread::sleep(next.saturating_duration_since(std::time::Instant::now()));
    };
    let drawing = (draws > 0).then(|| {
        let (gpu, frames, stop, drawn) = (gpu.clone(), frames.clone(), stop.clone(), drawn.clone());
        std::thread::spawn(move || {
            let renderer = Renderer::new(&gpu).unwrap();
            // SAFETY: a valid size.
            let descriptor = unsafe {
                MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                    Renderer::TARGET,
                    3600,
                    2260,
                    false,
                )
            };
            descriptor.setStorageMode(MTLStorageMode::Private);
            descriptor.setUsage(MTLTextureUsage::RenderTarget);
            let target = gpu.device().newTextureWithDescriptor(&descriptor).unwrap();
            let look = Look::from(&Settings::default());
            for i in 0u32.. {
                sleep_until(start + Duration::from_nanos(u64::from(i) * every));
                if stop.load(std::sync::atomic::Ordering::Relaxed) {
                    return;
                }
                for _ in 0..draws {
                    let drawn = drawn.clone();
                    let done = move |result: Result<Duration, MediaError>| {
                        let ms = result.map_or(0.0, |time| time.as_secs_f64() * 1e3);
                        drawn.lock().unwrap().push(ms);
                    };
                    let frame = (None, frames[i as usize % frames.len()].clone(), None);
                    draw_to_screen(&gpu, &renderer, frame, &target, &look, |_| (), done).unwrap();
                }
            }
        })
    });
    // Something for the GPU to do all the time on one of its cores, so that it is never idle: its clock follows that.
    let heat = number("HEAT", 0);
    let heating = (heat > 0).then(|| {
        let (gpu, stop) = (gpu.clone(), stop.clone());
        let (rounds, groups) = (number("ROUNDS", 20_000) as u32, number("GROUPS", 1));
        std::thread::spawn(move || heat_up(&gpu, &stop, heat, rounds, groups))
    });
    let usual = |times: &mut Vec<f64>| {
        times.sort_by(f64::total_cmp);
        let at = |p: usize| times.get(times.len() * p / 100).copied().unwrap_or(0.0);
        (at(50), at(95), times.last().copied().unwrap_or(0.0))
    };
    let mut last = frames[0].clone();
    let (mut found, mut ready, mut none, mut line) = (Vec::new(), Vec::new(), 0, String::new());
    for i in 0..pairs {
        let next = start + Duration::from_nanos(i as u64 * 33_366_667);
        sleep_until(next);
        // The same pixels with the time that they would have.
        let b = {
            use objc2_core_foundation::Type;
            let buffer = frames[at(i + 1)].pixel_buffer().retain();
            let pts = (i as u64 + 2) * 33_366_667;
            Frame::from_pixel_buffer(buffer, pts, pts).unwrap()
        };
        let a = std::mem::replace(&mut last, b.clone());
        let pair = generator.begin_pair(&a, &b, &params);
        found.push(next.elapsed().as_secs_f64() * 1e3);
        let (send, receive) = channel();
        let made = generator.render_then(&pair, 0.5, move |_, result| {
            _ = send.send(result.is_ok());
        });
        if made.is_some() && receive.recv_timeout(LONG) == Ok(true) {
            let ms = next.elapsed().as_secs_f64() * 1e3;
            line.push(match ms {
                ms if ms > 34.0 => 'X',
                ms if ms > 30.0 => 'x',
                _ => '.',
            });
            ready.push(ms);
        } else {
            none += 1;
            line.push('-');
        }
        if (i + 1) % 30 == 0 {
            let (f, r) = (usual(&mut found), usual(&mut ready));
            let d = usual(&mut std::mem::take(&mut *drawn.lock().unwrap()));
            // How long after the beginning of the pair something is drawn first.
            let after = (every - (i as u64 * 33_366_667) % every) as f64 / 1e6;
            println!(
                "{:4} at {after:4.1} found {:5.1} ready {:5.1} p95 {:5.1} worst {:5.1} none {none} drawn {:4.2} p95 {:4.2} {line}",
                i + 1,
                f.0,
                r.0,
                r.1,
                r.2,
                d.0,
                d.1
            );
            (found, ready, none) = (Vec::new(), Vec::new(), 0);
            line.clear();
        }
    }
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    if let Some(drawing) = drawing {
        drawing.join().unwrap();
    }
    if let Some(heating) = heating {
        heating.join().unwrap();
    }
}

/// Keeps this many small pieces of work with the GPU, one after the other on a queue of their own.
fn heat_up(
    gpu: &Gpu,
    stop: &std::sync::atomic::AtomicBool,
    in_flight: usize,
    rounds: u32,
    groups: usize,
) {
    const SOURCE: &str = "#include <metal_stdlib>\nusing namespace metal;\nkernel void heat(device atomic_uint& found [[buffer(0)]], constant uint& rounds [[buffer(1)]], uint id [[thread_position_in_grid]]) { uint x = id + rounds; for (uint i = 0; i < rounds; ++i) { x = x * 1664525u + 1013904223u; } if (x == 77u) { atomic_store_explicit(&found, x, memory_order_relaxed); } }";
    let library = gpu.compile("heat.metal", SOURCE).unwrap();
    let function = library
        .newFunctionWithName(&objc2_foundation::NSString::from_str("heat"))
        .unwrap();
    let pipeline = gpu
        .device()
        .newComputePipelineStateWithFunction_error(&function)
        .unwrap();
    let queue = gpu.device().newCommandQueue().unwrap();
    let place = gpu
        .device()
        .newBufferWithLength_options(16, MTLResourceOptions::StorageModeShared)
        .unwrap();
    let mut on_the_way = std::collections::VecDeque::new();
    let (mut count, mut busy) = (0u32, 0.0);
    while !stop.load(std::sync::atomic::Ordering::Relaxed) {
        while on_the_way.len() < in_flight {
            let commands = queue.commandBuffer().unwrap();
            let encoder = commands.computeCommandEncoder().unwrap();
            encoder.setComputePipelineState(&pipeline);
            // SAFETY: the shader has these two arguments, and Metal copies the second here.
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(&place), 0, 0);
                encoder.setBytes_length_atIndex(NonNull::from(&rounds).cast(), 4, 1);
            }
            let one = |width| MTLSize {
                width,
                height: 1,
                depth: 1,
            };
            encoder.dispatchThreadgroups_threadsPerThreadgroup(one(groups), one(32));
            encoder.endEncoding();
            commands.commit();
            on_the_way.push_back(commands);
        }
        let first = on_the_way.pop_front().unwrap();
        first.waitUntilCompleted();
        count += 1;
        busy += first.GPUEndTime() - first.GPUStartTime();
    }
    println!(
        "heat: {count} pieces of {:.0} us",
        busy * 1e6 / f64::from(count.max(1))
    );
}

#[test]
fn the_test_picture_comes_and_goes_at_any_time() {
    let gpu = Gpu::new().unwrap();
    let shared = Arc::new(Shared::new());
    let layer = CAMetalLayer::new();
    layer.setDevice(Some(gpu.device()));
    layer.setPixelFormat(Renderer::TARGET);
    layer.setDrawableSize(CGSize::new(640.0, 360.0));
    let renderer = Renderer::new(&gpu).unwrap();
    let mut screen = Screen::new(gpu.clone(), renderer, layer.clone(), shared.clone());
    let refresh = |screen: &mut Screen| {
        let next_ns = now_ns() + 8_333_333;
        let again = screen.show(Event::Refresh { next_ns });
        std::thread::sleep(Duration::from_millis(5));
        again
    };
    assert!(!screen.show(Event::Woken), "there is nothing to show");
    drop(shared.engine().test(Some(MotionSpeed::Sedang)));
    assert!(screen.show(Event::Woken), "it needs no frame to wake up");
    for size in [(640.0, 360.0), (800.0, 600.0)] {
        layer.setDrawableSize(CGSize::new(size.0, size.1));
        // The first ones are there at once, and nothing takes them away without a window.
        shared.meter().reset();
        for _ in 0..3 {
            assert!(refresh(&mut screen));
        }
        assert!(screen.test.is_some());
    }
    assert!(shared.engine().shown.is_none());
    drop(shared.engine().test(None));
    screen.show(Event::Woken);
    assert!(screen.test.is_none(), "its memory is free");
    let totals = shared.meter().totals;
    assert!(totals.repeated >= 3, "{totals:?}");
    std::thread::sleep(WHILE);
    assert_eq!(gpu.failure_count(), 0, "{:?}", gpu.last_failure());
}

/// The setting for light above white is changed in the middle of a game. The images on their way stay as they are, and the next
/// one has the other format. At the size of this screen, because that is what takes time.
#[test]
fn the_format_changes_from_one_image_to_the_next() {
    let gpu = Gpu::new().unwrap();
    let shared = Arc::new(Shared::new());
    let layer = CAMetalLayer::new();
    layer.setDevice(Some(gpu.device()));
    layer.setDrawableSize(CGSize::new(3600.0, 2338.0));
    let renderer = Renderer::new(&gpu).unwrap();
    let screen = Screen::new(gpu.clone(), renderer, layer.clone(), shared.clone());
    let frame = SyntheticScene::new(1920, 1080, 3).frame(0.0).unwrap();
    let mut times = Vec::new();
    let formats = [false, false, true, true, false, false, true];
    for (i, bright) in formats.into_iter().enumerate() {
        let light = if bright { 250 } else { 100 };
        let picture = Picture {
            // Also while two halves are compared.
            before: (i % 2 == 1).then(|| frame.clone()),
            frame: frame.clone(),
            enlarged: None,
            fast: None,
            new: None,
            latch_ns: 0,
            look: Look {
                light,
                ..Look::from(&Settings::default())
            },
            bright,
            synced: true,
            push: None,
            held: true,
        };
        let before = now_ns();
        screen.draw(picture).unwrap();
        times.push((now_ns() - before) as f64 / 1e6);
        let format = if bright {
            Renderer::BRIGHT
        } else {
            Renderer::TARGET
        };
        let held = screen.held.borrow();
        assert_eq!(
            held.as_ref().unwrap().drawable.texture().pixelFormat(),
            format
        );
    }
    println!(
        "the display thread takes {times:.2?} ms for normal, normal, bright, bright, normal, normal, bright"
    );
    std::thread::sleep(WHILE);
    assert_eq!(gpu.failure_count(), 0, "{:?}", gpu.last_failure());
}
