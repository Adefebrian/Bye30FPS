//! The picture that is made richer, on frames of the card.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::time::Instant;

use b30_core::settings::{Settings, Upscale};
use b30_media::{Frame, Gpu, Levels, Look, Renderer};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;

fn target(gpu: &Gpu, w: usize, h: usize) -> Retained<ProtocolObject<dyn MTLTexture>> {
    // SAFETY: a valid size.
    let descriptor = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            Renderer::TARGET,
            w,
            h,
            false,
        )
    };
    descriptor.setStorageMode(MTLStorageMode::Shared);
    descriptor.setUsage(MTLTextureUsage::RenderTarget);
    gpu.device().newTextureWithDescriptor(&descriptor).unwrap()
}

fn pixels(target: &ProtocolObject<dyn MTLTexture>) -> Vec<u8> {
    let (w, h) = (target.width(), target.height());
    let mut bytes = vec![0; w * h * 4];
    let region = MTLRegion {
        origin: MTLOrigin { x: 0, y: 0, z: 0 },
        size: MTLSize {
            width: w,
            height: h,
            depth: 1,
        },
    };
    // SAFETY: `bytes` has room for the whole texture.
    unsafe {
        target.getBytes_bytesPerRow_fromRegion_mipmapLevel(
            NonNull::new(bytes.as_mut_ptr().cast::<c_void>()).unwrap(),
            w * 4,
            region,
            0,
        );
    }
    bytes
}

/// For developers: draws the frames B30_IN (with spaces in between) at 3600 x 2025 to B30_OUT, as RGB, with B30_STRENGTH,
/// and says how long the GPU takes.
#[test]
#[ignore = "needs B30_IN and B30_OUT"]
fn draw_frames() {
    let (from, to) = (std::env::var("B30_IN").unwrap(), std::env::var("B30_OUT").unwrap());
    let strength = std::env::var("B30_STRENGTH").map_or(60, |s| s.parse().unwrap());
    let gpu = Gpu::new().unwrap();
    let renderer = Renderer::new(&gpu).unwrap();
    let (w, h) = (3600, 2025);
    let picture = target(&gpu, w, h);
    for from in from.split(' ') {
        let size = from.trim_end_matches(".nv12").rsplit('-').next().unwrap();
        let (sw, sh) = size.split_once('x').unwrap();
        let (sw, sh) = (sw.parse().unwrap(), sh.parse().unwrap());
        let frame = Frame::from_nv12(sw, sh, &std::fs::read(from).unwrap(), 0, 0).unwrap();
        let squeezed = [(2560, 1440), (3840, 2160)].contains(&(sw, sh));
        let frame = frame.with_levels(if squeezed { Levels::Squeezed } else { Levels::Video });
        let look = Look {
            enhance: strength,
            ..Look::from(&Settings {
                upscale: Upscale::Off,
                ..Settings::default()
            })
        };
        let mut times = Vec::new();
        for _ in 0..12 {
            let commands = gpu.command_buffer().unwrap();
            renderer.draw(&commands, &frame, &picture, &look).unwrap();
            let started = Instant::now();
            gpu.commit(&commands, frame.clone());
            commands.waitUntilCompleted();
            _ = started;
            times.push((commands.GPUEndTime() - commands.GPUStartTime()) * 1e3);
        }
        assert_eq!(gpu.failure_count(), 0, "{:?}", gpu.last_failure());
        times.sort_by(f64::total_cmp);
        println!("{size}: GPU {:.2} ms (least {:.2}, most {:.2})", times[6], times[0], times[11]);
        let rgb: Vec<u8> = pixels(&picture).chunks_exact(4).flat_map(|p| [p[2], p[1], p[0]]).collect();
        let name = from.rsplit('/').next().unwrap().trim_end_matches(".nv12");
        std::fs::write(format!("{to}/{name}-{strength}.rgb"), rgb).unwrap();
    }
}
