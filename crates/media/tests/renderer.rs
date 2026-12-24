//! What the renderer puts on the screen, drawn into a texture and read back.

use std::ffi::c_void;
use std::ptr::NonNull;

use b30_core::settings::{Aspect, ColorRange, Settings};
use b30_media::{Frame, Gpu, Levels, Look, Renderer};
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
    fn rgb(&self, x: usize, y: usize) -> [u8; 3] {
        let at = (y * self.w + x) * 4;
        assert_eq!(self.bytes[at + 3], 255, "not opaque");
        [self.bytes[at + 2], self.bytes[at + 1], self.bytes[at]]
    }
}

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

fn draw(gpu: &Gpu, frame: &Frame, (w, h): (usize, usize), look: &Look) -> Picture {
    let target = target(gpu, w, h);
    let commands = gpu.command_buffer().unwrap();
    Renderer::new(gpu)
        .unwrap()
        .draw(&commands, frame, &target, look)
        .unwrap();
    gpu.commit(&commands, frame.clone());
    commands.waitUntilCompleted();
    assert_eq!(gpu.failure_count(), 0, "{:?}", gpu.last_failure());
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
    Picture { w, bytes }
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
/// have both in the right shares, always at the same pixels.
#[test]
fn a_fixed_pattern_makes_up_for_missing_steps() {
    let gpu = Gpu::new().unwrap();
    for level in 30..=218_u8 {
        let flat = [level, 128, 128];
        let frame = halves(64, 64, flat, flat).with_levels(Levels::Squeezed);
        let picture = draw(&gpu, &frame, (256, 256), &look());
        let want = (f64::from(level) - 30.0) * 255.0 / 188.0;
        let greens = || (0..256 * 256).map(|i| f64::from(picture.rgb(i % 256, i / 256)[1]));
        let mean = greens().sum::<f64>() / (256.0 * 256.0);
        assert!((mean - want).abs() < 0.05, "{level}: {mean} for {want}");
        assert!(greens().all(|v| (v - want).abs() < 1.01), "{level}");
        let again = draw(&gpu, &frame, (256, 256), &look());
        assert_eq!(picture.bytes, again.bytes, "{level} moves");
    }
    // Black stays black, and white white.
    for (level, want) in [(16, 0), (25, 0), (30, 0), (218, 255), (235, 255)] {
        let frame = halves(64, 64, [level, 128, 128], [level, 128, 128]);
        let frame = frame.with_levels(Levels::Squeezed);
        let picture = draw(&gpu, &frame, (256, 256), &look());
        assert!((0..256 * 256).all(|i| picture.rgb(i % 256, i / 256) == [want; 3]));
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
