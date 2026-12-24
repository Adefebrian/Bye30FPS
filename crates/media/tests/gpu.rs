use std::collections::HashSet;
use std::ptr::NonNull;
use std::sync::Arc;

use b30_media::{
    CommandBuffer, Frame, FramePool, Gpu, MediaError, Renderer, SyntheticScene, Texture,
};
use objc2::runtime::ProtocolObject;
use objc2_core_foundation::{CFDictionary, CFRetained, CFString, CFType};
use objc2_core_video::*;
use objc2_metal::*;

fn pattern(w: usize, h: usize) -> Vec<u8> {
    (0..w * h * 3 / 2)
        .map(|i| (16 + (i * 7 + i / w * 13) % 220) as u8)
        .collect()
}

/// A buffer straight from CoreVideo, without the attributes `Frame` needs.
fn plain_buffer(w: usize, h: usize, format: u32) -> CFRetained<CVPixelBuffer> {
    let mut out = std::ptr::null_mut();
    // SAFETY: `out` is a valid out-pointer and a null attributes dictionary is allowed.
    let code = unsafe { CVPixelBufferCreate(None, w, h, format, None, NonNull::from(&mut out)) };
    assert_eq!(code, kCVReturnSuccess);
    // SAFETY: CVPixelBufferCreate succeeded, so `out` is a buffer we own one reference to.
    unsafe { CFRetained::from_raw(NonNull::new(out).unwrap()) }
}

fn copy(gpu: &Gpu, from: &Frame, to: &Frame) {
    let commands = start_copy(gpu, from, to, None);
    commands.waitUntilCompleted();
    assert_eq!(commands.status(), MTLCommandBufferStatus::Completed);
}

/// Commits a copy that the GPU begins once `gate`, if any, is opened by setting it to 1.
fn start_copy(
    gpu: &Gpu,
    from: &Frame,
    to: &Frame,
    gate: Option<&ProtocolObject<dyn MTLSharedEvent>>,
) -> CommandBuffer {
    let pipeline = gpu.pipeline("copy_plane").unwrap();
    let commands = gpu.command_buffer().unwrap();
    if let Some(gate) = gate {
        commands.encodeWaitForEvent_value(ProtocolObject::from_ref(gate), 1);
    }
    let encoder = commands.computeCommandEncoder().unwrap();
    encoder.setComputePipelineState(&pipeline);
    let planes: [(Texture, Texture); 2] = [
        (from.luma(gpu).unwrap(), to.luma(gpu).unwrap()),
        (from.chroma(gpu).unwrap(), to.chroma(gpu).unwrap()),
    ];
    for (source, target) in &planes {
        // SAFETY: both indices are declared by `copy_plane`; `commit` keeps the frames alive.
        unsafe {
            encoder.setTexture_atIndex(Some(source.metal()), 0);
            encoder.setTexture_atIndex(Some(target.metal()), 1);
        }
        let size = MTLSize {
            width: target.metal().width(),
            height: target.metal().height(),
            depth: 1,
        };
        let group = MTLSize {
            width: 16,
            height: 16,
            depth: 1,
        };
        encoder.dispatchThreads_threadsPerThreadgroup(size, group);
    }
    encoder.endEncoding();
    gpu.commit(&commands, (from.clone(), to.clone()));
    commands
}

#[test]
fn all_shaders_compile() {
    let gpu = Gpu::new().unwrap();
    let names = gpu.shader_names();
    assert!(names.iter().any(|name| name == "copy_plane"), "{names:?}");
    // The renderer builds its two as one pipeline.
    for name in names.iter().filter(|name| !name.starts_with("present_")) {
        gpu.pipeline(name).unwrap();
    }
    Renderer::new(&gpu).unwrap();
    assert!(!gpu.name().is_empty());
}

#[test]
fn shader_error_carries_the_compiler_message() {
    let gpu = Gpu::new().unwrap();
    let error = gpu
        .compile("broken.metal", "\nkernel void x() { nonsense; }")
        .err()
        .unwrap();
    assert!(matches!(error, MediaError::ShaderCompile(_)));
    let text = error.to_string();
    assert!(text.contains("broken.metal:2"), "{text}");
    assert!(text.contains("nonsense"), "{text}");
}

#[test]
fn missing_shader_is_an_error() {
    let gpu = Gpu::new().unwrap();
    let error = gpu.pipeline("nope").err().unwrap();
    assert!(error.to_string().contains("nope"));
}

#[test]
fn nv12_round_trip() {
    for (w, h) in [(1920, 1080), (1918, 1078), (2, 2)] {
        let bytes = pattern(w, h);
        let frame = Frame::from_nv12(w as u32, h as u32, &bytes, 5, 9).unwrap();
        assert_eq!(frame.size(), (w as u32, h as u32));
        assert_eq!((frame.pts_ns(), frame.arrival_ns()), (5, 9));
        assert!(frame.read_nv12().unwrap() == bytes, "{w}x{h}");
    }
}

#[test]
fn frame_is_video_range_bt709_iosurface() {
    let pool = FramePool::new(640, 360).unwrap();
    let frames = [
        Frame::from_nv12(640, 360, &pattern(640, 360), 0, 0).unwrap(),
        pool.frame(0, 0).unwrap(),
    ];
    for frame in frames {
        let buffer = frame.pixel_buffer();
        assert_eq!(
            CVPixelBufferGetPixelFormatType(buffer),
            u32::from_be_bytes(*b"420v")
        );
        assert!(CVPixelBufferGetIOSurface(Some(buffer)).is_some());
        // SAFETY: the keys and values are constant strings and the mode pointer may be null.
        unsafe {
            for (key, value) in [
                (
                    kCVImageBufferYCbCrMatrixKey,
                    kCVImageBufferYCbCrMatrix_ITU_R_709_2,
                ),
                (
                    kCVImageBufferColorPrimariesKey,
                    kCVImageBufferColorPrimaries_ITU_R_709_2,
                ),
                (
                    kCVImageBufferTransferFunctionKey,
                    kCVImageBufferTransferFunction_ITU_R_709_2,
                ),
            ] {
                let got = buffer.attachment(key, std::ptr::null_mut()).unwrap();
                assert_eq!(got.downcast_ref::<CFString>(), Some(value));
            }
        }
    }
}

#[test]
fn unusable_buffers_are_rejected() {
    let bgra = plain_buffer(64, 64, kCVPixelFormatType_32BGRA);
    assert!(matches!(
        Frame::from_pixel_buffer(bgra, 0, 0).unwrap_err(),
        MediaError::PixelFormat(_)
    ));
    let nv12 = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
    assert!(matches!(
        Frame::from_pixel_buffer(plain_buffer(64, 64, nv12), 0, 0).unwrap_err(),
        MediaError::NoIoSurface
    ));
    for (w, h) in [(0, 64), (64, 0), (63, 64), (64, 63)] {
        assert!(matches!(
            Frame::from_nv12(w, h, &[], 0, 0).unwrap_err(),
            MediaError::Size { .. }
        ));
        assert!(matches!(
            FramePool::new(w, h).err().unwrap(),
            MediaError::Size { .. }
        ));
    }
    assert!(matches!(
        Frame::from_nv12(64, 64, &[0; 10], 0, 0).unwrap_err(),
        MediaError::ByteCount {
            expected: 6144,
            got: 10
        }
    ));
}

#[test]
fn existing_colour_tags_are_kept() {
    let empty = CFDictionary::<CFString, CFType>::empty();
    // SAFETY: the key is a constant string and an empty dictionary asks for a default IOSurface.
    let attributes = unsafe {
        CFDictionary::<CFString, CFType>::from_slices(
            &[kCVPixelBufferIOSurfacePropertiesKey],
            &[empty.as_ref()],
        )
    };
    let mut out = std::ptr::null_mut();
    // SAFETY: `out` is a valid out-pointer and `attributes` holds the types CoreVideo expects.
    let buffer = unsafe {
        let code = CVPixelBufferCreate(
            None,
            64,
            64,
            kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
            Some(attributes.as_opaque()),
            NonNull::from(&mut out),
        );
        assert_eq!(code, kCVReturnSuccess);
        CFRetained::from_raw(NonNull::new(out).unwrap())
    };
    // SAFETY: key and value are constant strings of the types CoreVideo expects.
    unsafe {
        buffer.set_attachment(
            kCVImageBufferYCbCrMatrixKey,
            kCVImageBufferYCbCrMatrix_ITU_R_601_4,
            CVAttachmentMode::ShouldPropagate,
        );
        buffer.set_attachment(
            kCVImageBufferChromaLocationTopFieldKey,
            kCVImageBufferChromaLocation_Left,
            CVAttachmentMode::ShouldPropagate,
        );
        let frame = Frame::from_pixel_buffer(buffer, 0, 0).unwrap();
        let chroma = frame.pixel_buffer().attachment(
            kCVImageBufferChromaLocationTopFieldKey,
            std::ptr::null_mut(),
        );
        assert_eq!(
            chroma.unwrap().downcast_ref::<CFString>(),
            Some(kCVImageBufferChromaLocation_Left)
        );
        let tag = frame
            .pixel_buffer()
            .attachment(kCVImageBufferYCbCrMatrixKey, std::ptr::null_mut());
        assert_eq!(
            tag.unwrap().downcast_ref::<CFString>(),
            Some(kCVImageBufferYCbCrMatrix_ITU_R_601_4)
        );
    }
}

#[test]
fn gpu_reads_and_writes_frames() {
    let gpu = Gpu::new().unwrap();
    for (w, h) in [(1920, 1080), (1918, 1078)] {
        let source = SyntheticScene::new(w, h, 1).frame(0.1).unwrap();
        let target = FramePool::new(w, h).unwrap().frame(1, 2).unwrap();
        copy(&gpu, &source, &target);
        assert!(
            target.read_nv12().unwrap() == source.read_nv12().unwrap(),
            "{w}x{h}"
        );
    }
}

#[test]
fn commit_holds_what_it_keeps_until_the_gpu_is_done() {
    let gpu = Gpu::new().unwrap();
    let gate = gpu.device().newSharedEvent().unwrap();
    let kept = Arc::new(());
    let commands = gpu.command_buffer().unwrap();
    commands.encodeWaitForEvent_value(ProtocolObject::from_ref(&*gate), 1);
    gpu.commit(&commands, kept.clone());
    std::thread::sleep(std::time::Duration::from_millis(20));
    assert_eq!(Arc::strong_count(&kept), 2);
    gate.setSignaledValue(1);
    commands.waitUntilCompleted();
    assert_eq!(Arc::strong_count(&kept), 1);
}

#[test]
fn gpu_failures_are_counted() {
    let gpu = Gpu::new().unwrap();
    let commands = gpu.command_buffer().unwrap();
    gpu.commit(&commands, ());
    commands.waitUntilCompleted();
    assert_eq!((gpu.failure_count(), gpu.last_failure()), (0, None));

    // Nobody opens this gate, so Metal gives up on the command buffer.
    let gate = gpu.device().newSharedEvent().unwrap();
    let commands = gpu.command_buffer().unwrap();
    commands.encodeWaitForEvent_value(ProtocolObject::from_ref(&*gate), 1);
    gpu.commit(&commands, ());
    let start = std::time::Instant::now();
    commands.waitUntilCompleted();
    println!(
        "gave up after {:?}: {:?}",
        start.elapsed(),
        gpu.last_failure()
    );
    assert_eq!(gpu.failure_count(), 1);
    assert!(!gpu.last_failure().unwrap().is_empty());
}

#[test]
fn frames_can_be_used_before_they_are_filled() {
    let gpu = Gpu::new().unwrap();
    let gate = gpu.device().newSharedEvent().unwrap();
    let pool = FramePool::new(1920, 1080).unwrap();
    let source = SyntheticScene::new(1920, 1080, 1).frame(0.0).unwrap();
    let steps: Vec<Frame> = (0..4).map(|i| pool.frame(i, i).unwrap()).collect();
    let mut last = start_copy(&gpu, &source, &steps[0], Some(&gate));
    for pair in steps.windows(2) {
        // A clone has to count as the same frame for Metal's ordering.
        last = start_copy(&gpu, &pair[0].clone(), &pair[1].clone(), None);
    }
    gate.setSignaledValue(1);
    last.waitUntilCompleted();
    assert!(steps[3].read_nv12().unwrap() == source.read_nv12().unwrap());
}

#[test]
fn pool_reuses_buffers() {
    let gpu = Gpu::new().unwrap();
    let pool = FramePool::new(640, 360).unwrap();
    let source = Frame::from_nv12(640, 360, &pattern(640, 360), 0, 0).unwrap();
    let mut surfaces = HashSet::new();
    for i in 0..300 {
        let frame = pool.frame(i, i).unwrap();
        copy(&gpu, &source, &frame);
        surfaces.insert(
            CVPixelBufferGetIOSurface(Some(frame.pixel_buffer()))
                .unwrap()
                .id(),
        );
    }
    println!("300 frames used {} surfaces", surfaces.len());
    assert!(surfaces.len() <= 8, "{} surfaces", surfaces.len());
}

#[test]
fn frames_cross_threads() {
    fn shared<T: Send + Sync>() {}
    shared::<Gpu>();
    shared::<Frame>();
    shared::<Texture>();
    let gpu = Gpu::new().unwrap();
    let frame = Frame::from_nv12(640, 360, &pattern(640, 360), 0, 0).unwrap();
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                let target = FramePool::new(640, 360).unwrap().frame(0, 0).unwrap();
                copy(&gpu, &frame, &target);
                assert!(target.read_nv12().unwrap() == frame.read_nv12().unwrap());
            });
        }
    });
}

/// Metal calls from Objective-C, which a panic must not reach: it would end the process.
#[test]
fn a_panic_after_the_gpu_has_finished_goes_no_further() {
    let gpu = Gpu::new().unwrap();
    let (called, calls) = std::sync::mpsc::channel();
    for panics in [true, false] {
        let called = called.clone();
        let commands = gpu.command_buffer().unwrap();
        gpu.commit_then(&commands, (), move |_| {
            called.send(panics).unwrap();
            assert!(!panics, "expected in this test");
        });
        commands.waitUntilCompleted();
    }
    let timeout = std::time::Duration::from_secs(5);
    assert_eq!(calls.recv_timeout(timeout), Ok(true));
    assert_eq!(calls.recv_timeout(timeout), Ok(false));
}
