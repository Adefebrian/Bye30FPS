//! What the renderer puts on the screen, drawn into a texture and read back.

use std::ffi::c_void;
use std::ptr::NonNull;

use b30_core::settings::{Aspect, ColorRange, Settings};
use b30_media::{Frame, Gpu, Levels, Look, Push, Renderer, Strength};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;

fn look() -> Look {
    Look::from(&Settings::default())
}

struct Picture {
    w: usize,
    bytes: Vec<u8>,
}

impl Picture {
    /// In steps of the screen, from 0 to 1023.
    fn steps(&self, x: usize, y: usize) -> [u32; 3] {
        let at = (y * self.w + x) * 4;
        let pixel = u32::from_le_bytes(*self.bytes[at..].first_chunk().unwrap());
        assert_eq!(pixel >> 30, 3, "not opaque");
        [20, 10, 0].map(|bit| pixel >> bit & 1023)
    }

    /// In steps of 8 bits.
    fn rgb(&self, x: usize, y: usize) -> [u8; 3] {
        let nearest = |step: u32| (f64::from(step) * 255.0 / 1023.0).round() as u8;
        self.steps(x, y).map(nearest)
    }
}

fn target(gpu: &Gpu, w: usize, h: usize) -> Retained<ProtocolObject<dyn MTLTexture>> {
    target_of(gpu, Renderer::TARGET, w, h)
}

fn target_of(
    gpu: &Gpu,
    format: MTLPixelFormat,
    w: usize,
    h: usize,
) -> Retained<ProtocolObject<dyn MTLTexture>> {
    // SAFETY: a valid size.
    let descriptor = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            format, w, h, false,
        )
    };
    descriptor.setStorageMode(MTLStorageMode::Shared);
    descriptor.setUsage(MTLTextureUsage::RenderTarget);
    gpu.device().newTextureWithDescriptor(&descriptor).unwrap()
}

fn draw(gpu: &Gpu, frame: &Frame, size: (usize, usize), look: &Look) -> Picture {
    draw_pushed(gpu, frame, size, look, None)
}

fn draw_pushed(
    gpu: &Gpu,
    frame: &Frame,
    (w, h): (usize, usize),
    look: &Look,
    push: Option<Push>,
) -> Picture {
    let bytes = draw_into(gpu, frame, &target(gpu, w, h), look, push);
    Picture { w, bytes }
}

fn draw_into(
    gpu: &Gpu,
    frame: &Frame,
    target: &ProtocolObject<dyn MTLTexture>,
    look: &Look,
    push: Option<Push>,
) -> Vec<u8> {
    draw_two_into(gpu, (None, frame), target, look, push)
}

/// With a frame on the left half, to compare.
fn draw_two_into(
    gpu: &Gpu,
    (before, frame): (Option<&Frame>, &Frame),
    target: &ProtocolObject<dyn MTLTexture>,
    look: &Look,
    push: Option<Push>,
) -> Vec<u8> {
    let (w, h, format) = (target.width(), target.height(), target.pixelFormat());
    let renderer = if format == MTLPixelFormat::BGRA8Unorm {
        Renderer::with_target(gpu, format)
    } else {
        Renderer::new(gpu)
    };
    let (renderer, push) = (renderer.unwrap(), push.as_ref());
    let commands = gpu.command_buffer().unwrap();
    let drawn = match before {
        Some(before) => renderer.draw_beside(&commands, before, frame, target, look, push),
        None => renderer.draw_pushed(&commands, frame, target, look, push),
    };
    drawn.unwrap();
    gpu.commit(&commands, (before.cloned(), frame.clone()));
    commands.waitUntilCompleted();
    assert_eq!(gpu.failure_count(), 0, "{:?}", gpu.last_failure());
    let pixel = if format == Renderer::BRIGHT { 8 } else { 4 };
    let mut bytes = vec![0; w * h * pixel];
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
            w * pixel,
            region,
            0,
        );
    }
    bytes
}

/// A frame of one colour per half: left and right.
fn halves(w: u32, h: u32, left: [u8; 3], right: [u8; 3]) -> Frame {
    let mut bytes = Vec::new();
    for _ in 0..h {
        bytes.extend((0..w).map(|x| if x < w / 2 { left[0] } else { right[0] }));
    }
    for _ in 0..h / 2 {
        for x in 0..w / 2 {
            let [_, cb, cr] = if x < w / 4 { left } else { right };
            bytes.extend([cb, cr]);
        }
    }
    Frame::from_nv12(w, h, &bytes, 0, 0).unwrap()
}

fn assert_near(got: [u8; 3], want: [u8; 3], tolerance: u8) {
    let near = got
        .iter()
        .zip(want)
        .all(|(g, w)| g.abs_diff(w) <= tolerance);
    assert!(near, "got {got:?}, want {want:?}");
}

#[test]
fn limited_range_black_white() {
    let gpu = Gpu::new().unwrap();
    let frame = halves(64, 64, [16, 128, 128], [235, 128, 128]);
    for range in [ColorRange::Auto, ColorRange::Limited] {
        let picture = draw(&gpu, &frame, (64, 64), &Look { range, ..look() });
        assert_near(picture.rgb(8, 32), [0; 3], 1);
        assert_near(picture.rgb(56, 32), [255; 3], 1);
    }
}

#[test]
fn full_range_passthrough() {
    let gpu = Gpu::new().unwrap();
    let full = Look {
        range: ColorRange::Full,
        ..look()
    };
    for level in [0, 1, 16, 77, 128, 235, 254] {
        let frame = halves(64, 64, [level, 128, 128], [255 - level, 128, 128]);
        let picture = draw(&gpu, &frame, (64, 64), &full);
        assert_near(picture.rgb(8, 32), [level; 3], 0);
        assert_near(picture.rgb(56, 32), [255 - level; 3], 0);
    }
}

/// The colour bars of BT.709 at 100%, in video range.
#[test]
fn colours_are_bt709() {
    let gpu = Gpu::new().unwrap();
    for (yuv, rgb) in [
        ([63, 102, 240], [255, 0, 0]),
        ([173, 42, 26], [0, 255, 0]),
        ([32, 240, 118], [0, 0, 255]),
        ([219, 16, 138], [255, 255, 0]),
    ] {
        let picture = draw(&gpu, &halves(64, 64, yuv, yuv), (64, 64), &look());
        assert_near(picture.rgb(32, 32), rgb, 2);
    }
}

/// The same colour as the MJPEG modes of the UHC08 bring it: squeezed once more.
fn squeezed([y, cb, cr]: [u8; 3]) -> [u8; 3] {
    let chroma = |c: u8| (128.0 + (f64::from(c) - 128.0) * 224.0 / 255.0).round() as u8;
    let luma = (16.0 + f64::from(y) * 219.0 / 255.0).round() as u8;
    [luma, chroma(cb), chroma(cr)]
}

#[test]
fn squeezed_levels_are_shown_like_right_ones() {
    let gpu = Gpu::new().unwrap();
    for (yuv, rgb) in [
        ([16, 128, 128], [0, 0, 0]),
        ([235, 128, 128], [255, 255, 255]),
        ([63, 102, 240], [255, 0, 0]),
        ([173, 42, 26], [0, 255, 0]),
        ([32, 240, 118], [0, 0, 255]),
        ([219, 16, 138], [255, 255, 0]),
    ] {
        let frame = halves(64, 64, squeezed(yuv), squeezed(yuv)).with_levels(Levels::Squeezed);
        // One step of the squeezed chroma is up to 2.4 steps of blue.
        let picture = draw(&gpu, &frame, (64, 64), &look());
        assert_near(picture.rgb(32, 32), rgb, 4);
        // By hand the user gets what was chosen.
        for range in [ColorRange::Limited, ColorRange::Full] {
            let look = Look { range, ..look() };
            let plain = halves(64, 64, squeezed(yuv), squeezed(yuv));
            assert_eq!(
                draw(&gpu, &frame, (64, 64), &look).bytes,
                draw(&gpu, &plain, (64, 64), &look).bytes
            );
        }
    }
}

/// A sky has large places of one level. Stretched, a level falls between two steps of the screen, and the picture must
/// have both in the right shares, always at the same pixels. It must be as rough everywhere, or the places that fall on a
/// step are seen as smooth stripes.
#[test]
fn a_fixed_pattern_makes_up_for_missing_steps() {
    let gpu = Gpu::new().unwrap();
    for level in 30..=218_u8 {
        let flat = [level, 128, 128];
        let frame = halves(64, 64, flat, flat).with_levels(Levels::Squeezed);
        let picture = draw(&gpu, &frame, (256, 256), &look());
        let want = (f64::from(level) - 30.0) * 1023.0 / 188.0;
        let off = || (0..256 * 256).map(|i| f64::from(picture.steps(i % 256, i / 256)[1]) - want);
        let mean = off().sum::<f64>() / (256.0 * 256.0);
        assert!(mean.abs() < 0.05, "{level}: {mean} from {want}");
        assert!(off().all(|v| v.abs() < 1.51), "{level}");
        let rough = (off().map(|v| v * v).sum::<f64>() / (256.0 * 256.0)).sqrt();
        if (2.0..1021.0).contains(&want) {
            assert!((rough - 0.5).abs() < 0.03, "{level}: {rough}");
        }
        let again = draw(&gpu, &frame, (256, 256), &look());
        assert_eq!(picture.bytes, again.bytes, "{level} moves");
    }
    // Black stays black, and white white.
    for (level, want) in [(16, 0), (25, 0), (30, 0), (218, 1023), (235, 1023)] {
        let frame = halves(64, 64, [level, 128, 128], [level, 128, 128]);
        let frame = frame.with_levels(Levels::Squeezed);
        let picture = draw(&gpu, &frame, (256, 256), &look());
        assert!((0..256 * 256).all(|i| picture.steps(i % 256, i / 256) == [want; 3]));
    }
}

/// A night sky and a bright one, each a slow ramp, with the picture settings that somebody plays with: against the same in 16
/// bits, which has no steps to speak of.
#[test]
fn the_ramps_of_a_sky_are_finer_than_with_8_bits() {
    const SIZE: (usize, usize) = (1920, 540);
    let gpu = Gpu::new().unwrap();
    let look = Look {
        saturation: 39,
        brightness: 7,
        contrast: 5,
        gamma: 6,
        ..look()
    };
    for (name, from) in [("dark", 30), ("bright", 190)] {
        // Each level of the signal on 40 pixels of the 960.
        let mut bytes: Vec<u8> = (0..960 * 270)
            .map(|i| from + (i % 960 / 40) as u8)
            .collect();
        bytes.resize(960 * 270 * 3 / 2, 128);
        let frame = Frame::from_nv12(960, 270, &bytes, 0, 0).unwrap();
        let frame = frame.with_levels(Levels::Squeezed);
        let drawn = |format| {
            let target = target_of(&gpu, format, SIZE.0, SIZE.1);
            draw_into(&gpu, &frame, &target, &look, None)
        };
        let truth: Vec<f64> = drawn(Renderer::BRIGHT)
            .as_chunks::<8>()
            .0
            .iter()
            .map(|pixel| half([pixel[2], pixel[3]]))
            .collect();
        let eight: Vec<f64> = drawn(MTLPixelFormat::BGRA8Unorm)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| f64::from(pixel[1]) / 255.0)
            .collect();
        let ten = Picture {
            w: SIZE.0,
            bytes: drawn(Renderer::TARGET),
        };
        let ten: Vec<f64> = (0..SIZE.0 * SIZE.1)
            .map(|i| f64::from(ten.steps(i % SIZE.0, i / SIZE.0)[1]) / 1023.0)
            .collect();
        // Of single pixels, and of places of 8x8 as the eye sees them from afar. In steps of 8 bits.
        let off = |got: &[f64]| {
            let pixels: f64 = got.iter().zip(&truth).map(|(g, t)| (g - t).powi(2)).sum();
            let mut places = 0.0;
            for y in (0..SIZE.1 / 8 * 8).step_by(8) {
                for x in (0..SIZE.0).step_by(8) {
                    let inside = (0..64).map(|i| (y + i / 8) * SIZE.0 + x + i % 8);
                    let sum: f64 = inside.map(|at| got[at] - truth[at]).sum();
                    places += (sum / 64.0).powi(2);
                }
            }
            let places = places / (SIZE.0 * (SIZE.1 / 8 * 8) / 64) as f64;
            [pixels / got.len() as f64, places].map(|v| v.sqrt() * 255.0)
        };
        let (eight, ten) = (off(&eight), off(&ten));
        println!(
            "{name} ramp, off by in steps of 8 bits: pixels {:.3} with 8 bits and {:.3} with 10, places of 8x8 {:.4} and {:.4}",
            eight[0], ten[0], eight[1], ten[1]
        );
        assert!(
            ten[0] < eight[0] / 2.0 && ten[1] < 0.03,
            "{eight:?}, {ten:?}"
        );
    }
}

fn half(bytes: [u8; 2]) -> f64 {
    let bits = u16::from_le_bytes(bytes);
    let (exponent, mantissa) = (i32::from(bits >> 10 & 31), f64::from(bits & 1023));
    match exponent {
        0 => mantissa * 2.0_f64.powi(-24),
        _ => (1.0 + mantissa / 1024.0) * 2.0_f64.powi(exponent - 15),
    }
}

const GREY: [u8; 3] = [126, 128, 128];

#[test]
fn fit_letterboxes_16_9_in_16_10() {
    let gpu = Gpu::new().unwrap();
    let picture = draw(&gpu, &halves(320, 180, GREY, GREY), (640, 400), &look());
    // 640x360 in the middle.
    for x in [0, 320, 639] {
        for y in [0, 19, 380, 399] {
            assert_eq!(picture.rgb(x, y), [0; 3], "{x},{y}");
        }
        for y in [20, 200, 379] {
            assert_near(picture.rgb(x, y), [128; 3], 1);
        }
    }
}

#[test]
fn fill_crops() {
    let gpu = Gpu::new().unwrap();
    let fill = Look {
        aspect: Aspect::Fill,
        ..look()
    };
    // Four stripes; at 400 high the picture is 711 wide, so 35 are cut off on each side.
    let mut bytes = Vec::new();
    for _ in 0..180 {
        bytes.extend((0..320).map(|x| [16, 126, 126, 235][x / 80]));
    }
    bytes.extend([128; 320 * 90]);
    let frame = Frame::from_nv12(320, 180, &bytes, 0, 0).unwrap();
    let picture = draw(&gpu, &frame, (640, 400), &fill);
    for y in [0, 399] {
        assert_near(picture.rgb(0, y), [0; 3], 1);
        assert_near(picture.rgb(320, y), [128; 3], 1);
        assert_near(picture.rgb(639, y), [255; 3], 1);
    }
    // The first stripe ends at 711 / 4 - 35 = 142 instead of 160.
    assert_near(picture.rgb(136, 200), [0; 3], 1);
    assert_near(picture.rgb(149, 200), [128; 3], 1);
}

#[test]
fn pixel_shows_every_pixel_once() {
    let gpu = Gpu::new().unwrap();
    let pixel = Look {
        aspect: Aspect::Pixel,
        range: ColorRange::Full,
        ..look()
    };
    let luma = |x: usize, y: usize| ((x * 37 + y * 91) % 256) as u8;
    let mut bytes: Vec<u8> = (0..64 * 64).map(|i| luma(i % 64, i / 64)).collect();
    bytes.extend([128; 64 * 32]);
    let frame = Frame::from_nv12(64, 64, &bytes, 0, 0).unwrap();
    // Larger and smaller, even and odd differences.
    for (w, h) in [(100, 80), (101, 81), (40, 30), (41, 31)] {
        let picture = draw(&gpu, &frame, (w, h), &pixel);
        let (left, top) = ((w as i32 - 64).div_euclid(2), (h as i32 - 64).div_euclid(2));
        for y in 0..h {
            for x in 0..w {
                let (sx, sy) = (x as i32 - left, y as i32 - top);
                let inside = (0..64).contains(&sx) && (0..64).contains(&sy);
                let want = if inside {
                    luma(sx as usize, sy as usize)
                } else {
                    0
                };
                assert_near(picture.rgb(x, y), [want; 3], 1);
            }
        }
    }
}

#[test]
fn neutral_color_controls_change_nothing() {
    let gpu = Gpu::new().unwrap();
    // Every level of the conversion as BT.709 defines it, computed here in double precision.
    for (y, cb, cr) in [
        (16, 128, 128),
        (81, 90, 200),
        (126, 128, 128),
        (180, 150, 100),
        (235, 128, 128),
    ] {
        let picture = draw(
            &gpu,
            &halves(64, 64, [y, cb, cr], [y, cb, cr]),
            (64, 64),
            &look(),
        );
        let luma = (f64::from(y) - 16.0) / 219.0;
        let [cb, cr] = [cb, cr].map(|c| (f64::from(c) - 128.0) / 224.0);
        let want = [
            luma + 1.5748 * cr,
            luma - 0.1873 * cb - 0.4681 * cr,
            luma + 1.8556 * cb,
        ]
        .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8);
        assert_near(picture.rgb(32, 32), want, 1);
    }
}

#[test]
fn color_controls_work_in_their_direction() {
    let gpu = Gpu::new().unwrap();
    let frame = halves(64, 64, [80, 110, 160], [180, 110, 160]);
    let picture = |edit: fn(&mut Look, i8), value| {
        let mut look = look();
        edit(&mut look, value);
        draw(&gpu, &frame, (64, 64), &look)
    };
    let sum = |rgb: [u8; 3]| rgb.iter().map(|v| i32::from(*v)).sum::<i32>();
    let dark = |p: &Picture| sum(p.rgb(8, 32));
    let light = |p: &Picture| sum(p.rgb(56, 32));
    let neutral = draw(&gpu, &frame, (64, 64), &look());

    for edit in [(|l, v| l.brightness = v) as fn(&mut Look, i8), |l, v| {
        l.gamma = v
    }] {
        let (less, more) = (picture(edit, -50), picture(edit, 50));
        assert!(dark(&less) < dark(&neutral) && dark(&neutral) < dark(&more));
        assert!(light(&less) < light(&neutral) && light(&neutral) < light(&more));
    }
    let more = picture(|l, v| l.contrast = v, 50);
    assert!(dark(&more) < dark(&neutral) && light(&more) > light(&neutral));
    let grey = picture(|l, v| l.saturation = v, -100);
    let [r, g, b] = grey.rgb(8, 32);
    assert!(r == g && g == b, "{r} {g} {b}");
}

/// What reaches the eye of a 4K picture in fullscreen, where macOS scales the window once more: it draws at
/// 3600 across and shows 3024. The truth is the picture scaled to the panel in one careful step.
#[test]
fn detail_survives_the_way_to_the_panel() {
    const FROM: (usize, usize) = (1920, 1280);
    const DRAWN: (usize, usize) = (1800, 1200);
    const PANEL: (usize, usize) = (1512, 1008);
    // Lines that get finer from left to right in directions that change from top to bottom, and grain.
    let luma = |x: usize, y: usize| {
        let (fx, fy) = (x as f64, y as f64);
        let angle = fy / FROM.1 as f64 * std::f64::consts::PI;
        let along = fx * angle.cos() + fy * angle.sin();
        let wave = (along * (0.2 + 1.6 * fx / FROM.0 as f64)).sin();
        let grain = ((x * 7919 + y * 104_729) % 97) as f64 / 97.0 - 0.5;
        (126.0 + 70.0 * wave + 24.0 * grain) as u8
    };
    let mut bytes: Vec<u8> = (0..FROM.0 * FROM.1)
        .map(|i| luma(i % FROM.0, i / FROM.0))
        .collect();
    bytes.resize(FROM.0 * FROM.1 * 3 / 2, 128);
    let frame = Frame::from_nv12(FROM.0 as u32, FROM.1 as u32, &bytes, 0, 0).unwrap();
    let gpu = Gpu::new().unwrap();
    let source: Vec<f64> = bytes[..FROM.0 * FROM.1]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let truth = scaled(&source, FROM, PANEL, 3.0, |t| {
        let sinc = |x: f64| {
            if x == 0.0 {
                1.0
            } else {
                (x * std::f64::consts::PI).sin() / (x * std::f64::consts::PI)
            }
        };
        sinc(t) * sinc(t / 3.0)
    });
    let seen = |sharpness: u8| {
        let look = Look {
            range: ColorRange::Full,
            sharpness,
            ..look()
        };
        let picture = draw(&gpu, &frame, DRAWN, &look);
        let drawn: Vec<f64> = (0..DRAWN.0 * DRAWN.1)
            .map(|i| f64::from(picture.rgb(i % DRAWN.0, i / DRAWN.0)[1]))
            .collect();
        let shown = scaled(&drawn, DRAWN, PANEL, 1.0, |t| 1.0 - t.abs());
        let error: f64 = shown.iter().zip(&truth).map(|(a, b)| (a - b).powi(2)).sum();
        10.0 * (255.0_f64.powi(2) / (error / truth.len() as f64)).log10()
    };
    let linear = {
        let drawn = scaled(&source, FROM, DRAWN, -1.0, |t| 1.0 - t.abs());
        let shown = scaled(&drawn, DRAWN, PANEL, 1.0, |t| 1.0 - t.abs());
        let error: f64 = shown.iter().zip(&truth).map(|(a, b)| (a - b).powi(2)).sum();
        10.0 * (255.0_f64.powi(2) / (error / truth.len() as f64)).log10()
    };
    println!("linear as before: {linear:.2} dB");
    for sharpness in [0, 25, 50, 75, 100] {
        println!("sharpness {sharpness}: {:.2} dB", seen(sharpness));
    }
    assert!(seen(Settings::default().sharpness) > linear + 1.0);
}

/// A window that is smaller than the picture: it must be nearer to the truth than a linear filter, and fine lines
/// that move slowly must not shimmer more.
#[test]
fn a_small_window_does_not_shimmer() {
    const FROM: (usize, usize) = (1440, 960);
    let gpu = Gpu::new().unwrap();
    let scene = |moved: f64| -> Vec<u8> {
        let luma = |x: usize, y: usize| {
            let (fx, fy) = (x as f64 + moved, y as f64);
            let angle = fy / FROM.1 as f64 * std::f64::consts::PI;
            let along = fx * angle.cos() + fy * angle.sin();
            (126.0 + 80.0 * (along * (0.2 + 2.2 * x as f64 / FROM.0 as f64)).sin()) as u8
        };
        let mut bytes: Vec<u8> = (0..FROM.0 * FROM.1)
            .map(|i| luma(i % FROM.0, i / FROM.0))
            .collect();
        bytes.resize(FROM.0 * FROM.1 * 3 / 2, 128);
        bytes
    };
    let sinc = |x: f64| {
        if x == 0.0 {
            1.0
        } else {
            (x * std::f64::consts::PI).sin() / (x * std::f64::consts::PI)
        }
    };
    let rms = |a: &[f64], b: &[f64]| {
        let sum: f64 = a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum();
        (sum / a.len() as f64).sqrt()
    };
    for to in [(1152, 768), (960, 640), (720, 480)] {
        let mut pictures = Vec::new();
        for moved in [0.0, 0.4] {
            let bytes = scene(moved);
            let source: Vec<f64> = bytes[..FROM.0 * FROM.1]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let frame = Frame::from_nv12(FROM.0 as u32, FROM.1 as u32, &bytes, 0, 0).unwrap();
            let look = Look {
                range: ColorRange::Full,
                sharpness: Settings::default().sharpness,
                ..look()
            };
            let picture = draw(&gpu, &frame, to, &look);
            let drawn: Vec<f64> = (0..to.0 * to.1)
                .map(|i| f64::from(picture.rgb(i % to.0, i / to.0)[1]))
                .collect();
            let truth = scaled(&source, FROM, to, 3.0, |t| sinc(t) * sinc(t / 3.0));
            let linear = scaled(&source, FROM, to, -1.0, |t| 1.0 - t.abs());
            pictures.push([drawn, linear, truth]);
        }
        let change = |k: usize| -> Vec<f64> {
            pictures[1][k]
                .iter()
                .zip(&pictures[0][k])
                .map(|(b, a)| b - a)
                .collect()
        };
        let [ours, linear] = [0, 1].map(|k| {
            (
                rms(&pictures[0][k], &pictures[0][2]),
                rms(&change(k), &change(2)),
            )
        });
        println!(
            "to {to:?}: off by {:.2}, shimmer {:.2}; linear {:.2}, {:.2}",
            ours.0, ours.1, linear.0, linear.1
        );
        assert!(ours.0 <= linear.0 && ours.1 <= linear.1, "{to:?}");
    }
}

/// Scales a picture with a filter that reaches `reach` pixels each way: of the target if that is smaller, or with a
/// negative reach always of the source, as a GPU does it.
fn scaled(
    from: &[f64],
    (w, h): (usize, usize),
    (tw, th): (usize, usize),
    reach: f64,
    filter: impl Fn(f64) -> f64,
) -> Vec<f64> {
    let line = |many: usize, few: usize| -> Vec<Vec<(usize, f64)>> {
        let step = many as f64 / few as f64;
        let wide = if reach < 0.0 { 1.0 } else { step.max(1.0) };
        (0..few)
            .map(|i| {
                let at = (i as f64 + 0.5) * step - 0.5;
                let span = reach.abs() * wide;
                let range = (at - span).ceil() as i64..=(at + span).floor() as i64;
                let shares: Vec<_> = range
                    .map(|k| {
                        (
                            k.clamp(0, many as i64 - 1) as usize,
                            filter((k as f64 - at) / wide),
                        )
                    })
                    .collect();
                let sum: f64 = shares.iter().map(|s| s.1).sum();
                shares.into_iter().map(|(k, s)| (k, s / sum)).collect()
            })
            .collect()
    };
    let (across, down) = (line(w, tw), line(h, th));
    let rows: Vec<f64> = (0..h)
        .flat_map(|y| {
            across
                .iter()
                .map(move |s| s.iter().map(|&(x, f)| from[y * w + x] * f).sum::<f64>())
                .collect::<Vec<_>>()
        })
        .collect();
    down.iter()
        .flat_map(|s| {
            (0..tw)
                .map(|x| s.iter().map(|&(y, f)| rows[y * tw + x] * f).sum::<f64>())
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Noise over ramps, in all colours.
fn busy(w: u32, h: u32, seed: u32) -> Frame {
    let noise = |i: u32| (i.wrapping_add(seed).wrapping_mul(2_654_435_761) >> 27) as u8;
    let luma = (0..w * h).map(|i| (16 + (i % w) * 200 / w) as u8 + noise(i) / 2);
    let chroma = (0..w * h / 2).map(|i| (60 + (i / w) * 120 / (h / 2)) as u8 + noise(i));
    Frame::from_nv12(w, h, &luma.chain(chroma).collect::<Vec<_>>(), 0, 0).unwrap()
}

const FRAME_NS: u64 = 16_666_667;

fn push<'a>(old: &'a Frame, new: &'a Frame, held_ns: u64) -> Option<Push<'a>> {
    Some(Push {
        old,
        new,
        strength: Strength::KUAT,
        held_ns,
    })
}

#[test]
fn a_picture_that_stands_still_is_the_same_with_a_push() {
    let gpu = Gpu::new().unwrap();
    let (now, again) = (busy(192, 108, 1), busy(192, 108, 1));
    let set = Look {
        gamma: 30,
        contrast: 10,
        saturation: 20,
        ..look()
    };
    for look in [look(), set] {
        // As it is, larger, smaller, and with bars at the sides.
        for size in [(192, 108), (300, 169), (150, 84), (300, 108)] {
            let plain = draw(&gpu, &now, size, &look);
            let pushed = draw_pushed(&gpu, &now, size, &look, push(&again, &now, FRAME_NS));
            assert!(plain.bytes == pushed.bytes, "{size:?}");
        }
    }
}

#[test]
fn noise_of_the_compression_is_not_pushed() {
    let gpu = Gpu::new().unwrap();
    // Five steps of the video are six on the screen.
    let old = halves(64, 64, [100, 128, 128], [200, 128, 128]);
    let new = halves(64, 64, [105, 128, 128], [195, 128, 128]);
    let plain = draw(&gpu, &new, (64, 64), &look());
    let pushed = draw_pushed(&gpu, &new, (64, 64), &look(), push(&old, &new, FRAME_NS));
    assert!(plain.bytes == pushed.bytes);
}

#[test]
fn a_change_goes_as_much_further_as_it_should() {
    let gpu = Gpu::new().unwrap();
    let grey = |y: u8| (f64::from(y) - 16.0) / 219.0 * 255.0;
    // Gain and most of `Strength::KUAT`.
    for (held_ns, gain) in [(8_333_333, 0.8), (FRAME_NS, 0.3), (40_000_000, 0.3)] {
        for (from, to) in [
            (60, 100),
            (100, 60),
            (40, 200),
            (200, 40),
            (16, 100),
            (180, 235),
        ] {
            let old = halves(64, 64, [from, 128, 128], [90, 128, 128]);
            let new = halves(64, 64, [to, 128, 128], [90, 128, 128]);
            let picture = draw_pushed(&gpu, &new, (64, 64), &look(), push(&old, &new, held_ns));
            let most = 40.0_f64.min(0.35 * grey(to));
            let by = (gain * (grey(to) - grey(from))).clamp(-40.0, most);
            let want = (grey(to) + by).clamp(0.0, 255.0);
            for got in picture.rgb(8, 32) {
                let off = (f64::from(got) - want).abs();
                assert!(off < 1.6, "{from} to {to}, {held_ns} ns: {got} for {want}");
            }
            assert_near(picture.rgb(56, 32), [grey(90).round() as u8; 3], 1);
        }
    }
}

/// The gamma has a shader of its own, which is as good as the other where the gamma is as good as none, and which pushes
/// by the difference that is seen, so by the one after the gamma.
#[test]
fn a_push_follows_the_gamma() {
    let gpu = Gpu::new().unwrap();
    // Small changes, and large ones from and to black and white, where the curve is steepest and flattest.
    let changes = [
        [(60, 100), (200, 160)],
        [(16, 235), (235, 16)],
        [(16, 100), (100, 16)],
        [(20, 200), (200, 20)],
        [(235, 70), (70, 235)],
    ];
    let at =
        |frame: &Frame, look: &Look, x| f64::from(draw(&gpu, frame, (64, 64), look).rgb(x, 32)[0]);
    for [(a, b), (c, d)] in changes {
        let grey = |left, right| halves(64, 64, [left, 128, 128], [right, 128, 128]);
        let (old, new) = (grey(a, c), grey(b, d));
        for gamma in [1, -60, 6, 60] {
            let look = Look { gamma, ..look() };
            let pushed = draw_pushed(&gpu, &new, (64, 64), &look, push(&old, &new, FRAME_NS));
            for x in [8, 56] {
                let (was, is) = (at(&old, &look, x), at(&new, &look, x));
                assert!((is - was).abs() > 18.0, "less does not count in full");
                let by = (0.3 * (is - was)).clamp(-40.0, 40.0_f64.min(0.35 * is));
                let (want, got) = ((is + by).clamp(0.0, 255.0), pushed.rgb(x, 32)[0]);
                let off = (f64::from(got) - want).abs();
                assert!(off < 2.0, "gamma {gamma}, {was} to {is}: {got} for {want}");
            }
        }
    }
}

/// What it costs for a window that fills the display of a MacBook Pro, with a picture in which all moves.
#[test]
fn a_push_costs_little_time() {
    let gpu = Gpu::new().unwrap();
    let renderer = Renderer::new(&gpu).unwrap();
    let (old, new) = (busy(3840, 2160, 1), busy(3840, 2160, 99));
    let target = target(&gpu, 3600, 2025);
    for (gamma, share) in [(0, 1.25), (30, 1.5)] {
        let look = Look { gamma, ..look() };
        let mut times = [Vec::new(), Vec::new()];
        for i in 0..120 {
            let push = push(&old, &new, FRAME_NS).filter(|_| i % 2 == 1);
            let commands = gpu.command_buffer().unwrap();
            renderer
                .draw_pushed(&commands, &new, &target, &look, push.as_ref())
                .unwrap();
            gpu.commit(&commands, new.clone());
            commands.waitUntilCompleted();
            times[i % 2].push((commands.GPUEndTime() - commands.GPUStartTime()) * 1e3);
        }
        let [plain, pushed] = times.map(|mut times| {
            times.sort_by(f64::total_cmp);
            times[times.len() / 2]
        });
        println!(
            "window pass at 3600x2025, gamma {gamma}: {plain:.3} ms, with a push {pushed:.3} ms"
        );
        // 0.2 ms is the aim. With a gamma it is missed on recorded frames: 0.25 ms while the GPU has much to do and 0.32 while
        // it has not. The clock changes both times, so the share says more than their difference.
        assert!(pushed - plain < 0.5, "{plain} and {pushed} ms");
        assert!(pushed < plain * share, "{plain} and {pushed} ms");
    }
}

/// To compare: on the right is what is drawn without that, pixel for pixel but for the rounding of the last of 1024 steps, and on
/// the left the frame as the card sent it, whatever is on the right. Both have the same place.
#[test]
fn two_halves_show_the_same_place() {
    const WINDOW: (usize, usize) = (1200, 675);
    const HALF: usize = WINDOW.0 / 2;
    const QUARTER: usize = WINDOW.0 / 4;
    let gpu = Gpu::new().unwrap();
    let grey: Vec<u8> = (0..640 * 360)
        .map(|i| 40 + ((i * 7919 + i / 640 * 104_729) % 97) as u8)
        .chain([128; 640 * 180])
        .collect();
    let before = Frame::from_nv12(640, 360, &grey, 0, 0).unwrap();
    // What AI made for this window, and another frame of the card.
    let (larger, other) = (busy(1200, 674, 1), busy(640, 360, 99));
    let set = Look {
        saturation: 39,
        brightness: 7,
        contrast: 5,
        gamma: 6,
        sharpness: 100,
        ..look()
    };
    let two = |frame: &Frame, look: &Look, push: Option<Push>| {
        let target = target(&gpu, WINDOW.0, WINDOW.1);
        let bytes = draw_two_into(&gpu, (Some(&before), frame), &target, look, push);
        Picture { w: WINDOW.0, bytes }
    };
    let places = || (0..WINDOW.1).flat_map(|y| (0..HALF - 2).map(move |x| (x, y)));
    for (frame, look) in [(&larger, set), (&other, set), (&other, look())] {
        for push in [None, push(&before, &other, FRAME_NS)] {
            let alone = draw_pushed(&gpu, frame, WINDOW, &look, push);
            let halves = two(frame, &look, push);
            let mut others = 0;
            for (x, y) in places() {
                let (right, usual) = (HALF + 2 + x, QUARTER + 2 + x);
                for (got, want) in halves.steps(right, y).iter().zip(alone.steps(usual, y)) {
                    let off = got.abs_diff(want);
                    assert!(off <= 1, "right half at {x}, {y}: {got} for {want}");
                    others += off;
                }
                // As macOS would enlarge it, with the right levels.
                let at = |v: usize, size: usize, of: usize| {
                    let at = (v as f64 + 0.5) * of as f64 / size as f64 - 0.5;
                    let at = at.clamp(0.0, (of - 1) as f64);
                    let first = (at as usize).min(of - 2);
                    (first, at - first as f64)
                };
                let (i, across) = at(QUARTER + x, WINDOW.0, 640);
                let (j, down) = at(y, WINDOW.1, 360);
                let pixel = |i: usize, j: usize| f64::from(grey[j * 640 + i]);
                let row = |j| pixel(i, j) * (1.0 - across) + pixel(i + 1, j) * across;
                let luma = row(j) * (1.0 - down) + row(j + 1) * down;
                let want = (luma - 16.0) / 219.0 * 1023.0;
                for got in halves.steps(x, y) {
                    let off = (f64::from(got) - want).abs();
                    assert!(off < 4.0, "left half at {x}, {y}: {got} for {want}");
                }
            }
            let share = f64::from(others) / (places().count() * 3) as f64;
            println!("rounded in another way on the right half: {share:.4}");
            assert!(share < 0.05);
            // The line is seen on any picture.
            for y in [0, 300, 674] {
                for (x, lit) in [
                    (HALF - 2, false),
                    (HALF - 1, true),
                    (HALF, true),
                    (HALF + 1, false),
                ] {
                    let step = if lit { 818 } else { 0 };
                    assert_eq!(halves.steps(x, y), [step; 3], "line at {x}, {y}");
                }
            }
        }
    }
}

/// A picture that was enlarged for this window has even sides, so it is a row too low or too high. It is not scaled by that.
#[test]
fn a_picture_made_for_the_window_is_drawn_pixel_for_pixel() {
    const WINDOW: (usize, usize) = (300, 169);
    let gpu = Gpu::new().unwrap();
    let luma = |x: usize, y: usize| ((x * 37 + y * 91) % 256) as u8;
    for h in [168, 170] {
        let mut bytes: Vec<u8> = (0..300 * h).map(|i| luma(i % 300, i / 300)).collect();
        bytes.resize(300 * h * 3 / 2, 128);
        let frame = Frame::from_nv12(300, h as u32, &bytes, 0, 0).unwrap();
        for aspect in [Aspect::Fit, Aspect::Fill] {
            let look = Look {
                aspect,
                range: ColorRange::Full,
                sharpness: 100,
                ..look()
            };
            let picture = draw(&gpu, &frame, WINDOW, &look);
            // A row that is too many is left out at the top.
            let first = h.saturating_sub(WINDOW.1);
            for y in 0..WINDOW.1.min(h) {
                for x in 0..WINDOW.0 {
                    let want = luma(x, y + first);
                    assert_near(picture.rgb(x, y), [want; 3], 0);
                }
            }
        }
    }
}

/// What it costs for a window that fills the display of a MacBook Pro: a picture that AI made for it needs no filter, and two
/// halves are not more work than the picture that costs most.
#[test]
fn a_picture_made_for_the_window_costs_less() {
    let gpu = Gpu::new().unwrap();
    let renderer = Renderer::new(&gpu).unwrap();
    let (card, made, large) = (
        busy(1920, 1080, 1),
        busy(3600, 2024, 1),
        busy(3840, 2160, 1),
    );
    let target = target(&gpu, 3600, 2025);
    let mut times: [Vec<f64>; 4] = Default::default();
    for i in 0..160 {
        let commands = gpu.command_buffer().unwrap();
        let drawn = match i % 4 {
            0 => renderer.draw(&commands, &made, &target, &look()),
            1 => renderer.draw(&commands, &large, &target, &look()),
            2 => renderer.draw_beside(&commands, &card, &made, &target, &look(), None),
            _ => renderer.draw_beside(&commands, &card, &large, &target, &look(), None),
        };
        drawn.unwrap();
        gpu.commit(&commands, (card.clone(), made.clone(), large.clone()));
        commands.waitUntilCompleted();
        times[i % 4].push((commands.GPUEndTime() - commands.GPUStartTime()) * 1e3);
    }
    let [made, large, beside, beside_large] = times.map(|mut times| {
        times.sort_by(f64::total_cmp);
        let at = |share: usize| times[times.len() * share / 100];
        (at(50), at(95))
    });
    println!("window pass at 3600x2025, ms (p50, p95): made for it {made:.3?}, 4K {large:.3?}");
    println!("two halves: {beside:.3?}, with 4K {beside_large:.3?}");
    assert!(made.0 < large.0, "{made:?} and {large:?}");
    assert!(beside.0 < large.0 * 1.1 && beside_large.0 < large.0 * 1.1);
}
