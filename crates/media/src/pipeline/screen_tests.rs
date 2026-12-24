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

/// The green of the pixel in the middle.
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
    pixel[1]
}

/// Draws as the display thread does, but to a texture.
fn show(gpu: &Gpu, frame: Frame, target: &Texture) -> Done {
    let renderer = Renderer::new(gpu).unwrap();
    let look = Look::from(&Settings::default());
    let (send, done) = channel();
    draw_to_screen(
        gpu,
        &renderer,
        (None, frame),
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
        frame: frame.clone(),
        enlarged: None,
        fast: shared.engine().enlarge.before_drawing(SIZE, now_ns()),
        new: None,
        latch_ns: 0,
        look: Look::from(&Settings::default()),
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
            frame,
            enlarged: None,
            fast: None,
            latch_ns: 0,
            look: Look::from(&Settings::default()),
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
            frame: frames[i as usize % frames.len()].clone(),
            enlarged: None,
            fast,
            new: None,
            latch_ns: 0,
            look: Look::from(&Settings::default()),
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
