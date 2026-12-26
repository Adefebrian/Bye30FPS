//! Light above white, drawn into a texture that can hold it and read back. The numbers of lengths are pixels of a picture that is
//! 1080 high.

use std::ffi::c_void;
use std::ptr::NonNull;

use b30_core::settings::{Glow, Settings};
use b30_media::{Frame, Gpu, Look, Push, Renderer, Strength};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;

const SIZE: (usize, usize) = (3600, 2025);
const STRONG: f32 = 2.5;

thread_local! {
    /// For all that one test draws: compiling the shaders takes longer than that.
    static RENDERER: (Gpu, Renderer) = {
        let gpu = Gpu::new().unwrap();
        let renderer = Renderer::new(&gpu).unwrap();
        (gpu, renderer)
    };
}

fn look(cap: f32) -> Look {
    reaching(cap, Look::from(&Settings::default()))
}

fn reaching(cap: f32, look: Look) -> Look {
    Look {
        light: (cap * 100.0).round() as u16,
        ..look
    }
}

/// What is drawn, in times of the light of white, with the curve of sRGB taken away.
struct Picture {
    w: usize,
    light: Vec<[f32; 3]>,
}

impl Picture {
    /// By the place in the picture of 1920x1080.
    fn at(&self, x: f32, y: f32) -> [f32; 3] {
        let scale = self.w as f32 / 1920.0;
        self.light[(y * scale) as usize * self.w + (x * scale) as usize]
    }

    fn green(&self) -> impl Iterator<Item = f32> {
        self.light.iter().map(|c| c[1])
    }
}

fn target(gpu: &Gpu, format: MTLPixelFormat) -> Retained<ProtocolObject<dyn MTLTexture>> {
    // SAFETY: a valid size.
    let descriptor = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            format, SIZE.0, SIZE.1, false,
        )
    };
    descriptor.setStorageMode(MTLStorageMode::Shared);
    descriptor.setUsage(MTLTextureUsage::RenderTarget);
    gpu.device().newTextureWithDescriptor(&descriptor).unwrap()
}

fn read<T: Copy + Default>(target: &ProtocolObject<dyn MTLTexture>) -> Vec<[T; 4]> {
    let (w, h) = (target.width(), target.height());
    let mut pixels = vec![[T::default(); 4]; w * h];
    let region = MTLRegion {
        origin: MTLOrigin { x: 0, y: 0, z: 0 },
        size: MTLSize {
            width: w,
            height: h,
            depth: 1,
        },
    };
    // SAFETY: `pixels` has room for the whole texture.
    unsafe {
        target.getBytes_bytesPerRow_fromRegion_mipmapLevel(
            NonNull::new(pixels.as_mut_ptr().cast::<c_void>()).unwrap(),
            w * size_of::<[T; 4]>(),
            region,
            0,
        );
    }
    pixels
}

fn draw_into(
    format: MTLPixelFormat,
    frame: &Frame,
    look: &Look,
    push: Option<Push>,
) -> Retained<ProtocolObject<dyn MTLTexture>> {
    RENDERER.with(|(gpu, renderer)| {
        let target = target(gpu, format);
        let commands = gpu.command_buffer().unwrap();
        renderer
            .draw_pushed(&commands, frame, &target, look, push.as_ref())
            .unwrap();
        gpu.commit(&commands, frame.clone());
        commands.waitUntilCompleted();
        assert_eq!(gpu.failure_count(), 0, "{:?}", gpu.last_failure());
        target
    })
}

fn half(bits: u16) -> f32 {
    let (exponent, mantissa) = (i32::from(bits >> 10 & 31), f32::from(bits & 1023));
    assert!(exponent < 31, "no number");
    let sign = if bits >> 15 == 1 { -1.0 } else { 1.0 };
    let value = if exponent == 0 {
        mantissa / 1024.0 * 2_f32.powi(-14)
    } else {
        (1.0 + mantissa / 1024.0) * 2_f32.powi(exponent - 15)
    };
    sign * value
}

fn light(code: f32) -> f32 {
    if code <= 0.04045 {
        code / 12.92
    } else {
        ((code + 0.055) / 1.055).powf(2.4)
    }
}

fn draw(frame: &Frame, look: &Look) -> Picture {
    let pixels = read::<u16>(&draw_into(Renderer::BRIGHT, frame, look, None));
    Picture {
        w: SIZE.0,
        light: pixels
            .iter()
            .map(|p| {
                assert_eq!(half(p[3]), 1.0, "not opaque");
                [0, 1, 2].map(|c| light(half(p[c])))
            })
            .collect(),
    }
}

/// How much brighter a picture is with light above white than without, for each pixel of the window.
fn gains(frame: &Frame, cap: f32) -> (Vec<f32>, Picture) {
    let (plain, more) = (draw(frame, &look(1.0)), draw(frame, &look(cap)));
    let gains = plain.green().zip(more.green());
    (
        gains
            .map(|(plain, more)| if plain > 0.0 { more / plain } else { 1.0 })
            .collect(),
        plain,
    )
}

fn most(gains: &[f32]) -> f32 {
    gains.iter().copied().fold(0.0, f32::max)
}

/// Grey levels from 0 to 1, as a card sends them, with noise of so many steps up and down.
fn grey(noise: f32, level: impl Fn(f32, f32) -> f32) -> Frame {
    coloured(noise, |x, y| [level(x, y); 3])
}

fn coloured(noise: f32, colour: impl Fn(f32, f32) -> [f32; 3]) -> Frame {
    let mut seed = 1_u32;
    let mut random = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / 8_388_608.0 - 1.0
    };
    let (w, h) = (1920, 1080);
    let luma = |[r, g, b]: [f32; 3]| 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let mut bytes = Vec::with_capacity(w * h * 3 / 2);
    for i in 0..w * h {
        let y = luma(colour((i % w) as f32, (i / w) as f32));
        bytes.push(
            (16.0 + 219.0 * y + noise * random())
                .round()
                .clamp(16.0, 235.0) as u8,
        );
    }
    for i in 0..w * h / 4 {
        let [r, g, b] = colour((i % (w / 2) * 2) as f32, (i / (w / 2) * 2) as f32);
        let y = luma([r, g, b]);
        for (part, share) in [(b, 1.8556), (r, 1.5748)] {
            bytes.push((128.0 + 224.0 * (part - y) / share).round() as u8);
        }
    }
    Frame::from_nv12(w as u32, h as u32, &bytes, 0, 0).unwrap()
}

/// 1 inside of a round thing, 0 outside, and in between at its edge as a game draws it.
fn disc(x: f32, y: f32, centre: (f32, f32), wide: f32) -> f32 {
    (wide / 2.0 + 0.5 - (x - centre.0).hypot(y - centre.1)).clamp(0.0, 1.0)
}

fn lamp(ground: f32, wide: f32) -> Frame {
    grey(0.0, |x, y| {
        ground + (1.0 - ground) * disc(x, y, (960.3, 540.4), wide)
    })
}

#[test]
fn a_lamp_gets_the_light_and_nothing_around_it() {
    for cap in [1.1, 1.6, STRONG] {
        let (gains, plain) = gains(&lamp(0.3, 20.0), cap);
        let found = most(&gains);
        assert!(
            (cap * 0.97..=cap * 1.003).contains(&found),
            "{found} for {cap}"
        );
        for (gain, light) in gains.iter().zip(plain.green()) {
            assert!(light > 0.52 || *gain == 1.0, "{gain} where it is {light}");
        }
    }
}

/// What is not a lamp stays as it was to the last bit.
#[test]
fn everything_up_to_three_quarters_of_white_stays() {
    let frame = coloured(1.0, |x, y| {
        let wave = |v: f32| 0.36 + 0.34 * v.sin();
        [wave(x / 7.0), wave(y / 11.0), wave((x + y) / 23.0)]
    });
    let draw = |cap| read::<u16>(&draw_into(Renderer::BRIGHT, &frame, &look(cap), None));
    assert!(draw(1.0) == draw(STRONG), "something changed");
}

/// Without light above white the picture in the larger format is the usual one, but for the steps of the smaller one.
#[test]
fn without_it_the_picture_is_the_usual_one() {
    let frame = coloured(1.0, |x, y| {
        let wave = |v: f32| 0.5 + 0.5 * v.sin();
        [wave(x / 90.0), wave(y / 110.0), wave((x + y) / 230.0)]
    });
    let bright = read::<u16>(&draw_into(Renderer::BRIGHT, &frame, &look(1.0), None));
    // It takes no notice of the setting.
    let usual = read::<u8>(&draw_into(Renderer::TARGET, &frame, &look(STRONG), None));
    for (bright, usual) in bright.iter().zip(&usual) {
        for (c, bit) in [(0, 20), (1, 10), (2, 0)] {
            let want = (u32::from_le_bytes(*usual) >> bit & 1023) as f32;
            let got = half(bright[c]) * 1023.0;
            assert!((got - want).abs() < 1.8, "{got} for {want}");
        }
    }
}

/// A sky into the sun. The signal has 8 bits and noise: neither may become steps or boiling by a curve that rises steeply.
#[test]
fn a_ramp_into_white_gets_no_steps_and_no_noise() {
    // In a strip, because a picture that is mostly white gets little.
    let inside = |y: f32| (440.0..640.0).contains(&y);
    let frame = grey(1.0, |x, y| {
        if inside(y) {
            (190.0 + 65.0 * x / 1920.0) / 255.0
        } else {
            0.1
        }
    });
    for cap in [1.6, STRONG] {
        let [plain, more] = [1.0, cap].map(|cap| {
            let picture = draw(&frame, &look(cap));
            let rows = 900..1100;
            let columns: Vec<(f32, f32)> = (0..SIZE.0)
                .map(|x| {
                    let column = || rows.clone().map(|y| picture.light[y * SIZE.0 + x][1]);
                    let mean = column().sum::<f32>() / rows.len() as f32;
                    let squares = column().map(|v| (v - mean).powi(2)).sum::<f32>();
                    (mean, (squares / rows.len() as f32).sqrt() / mean)
                })
                .collect();
            let step = columns.windows(2).map(|w| (w[1].0 / w[0].0 - 1.0).abs());
            let noise = columns.iter().map(|c| c.1).sum::<f32>() / SIZE.0 as f32;
            (step.fold(0.0, f32::max), noise, columns[SIZE.0 - 10].0)
        });
        println!(
            "ramp to {cap}: largest step {:.2} %, plain {:.2} %; noise {:.2} times; at the end {:.2} times white",
            more.0 * 100.0,
            plain.0 * 100.0,
            more.1 / plain.1,
            more.2
        );
        assert!(more.0 < 0.01, "a step of {}", more.0);
        assert!(more.1 < plain.1 * 1.5, "noise {} and {}", plain.1, more.1);
        assert!(more.2 > cap * 0.95, "white is only {}", more.2);
    }
}

#[test]
fn a_dark_roof_before_a_bright_sky_stays_as_it_was() {
    for (dark, bright) in [(0.2, 0.95), (0.6, 0.95), (0.74, 1.0)] {
        // A roof, a gutter and a wire of 3 pixels.
        let roof = |x: f32, y: f32| {
            let slope = 0.3 * (x - 960.0);
            y > 540.0 + slope || y < 300.0 + slope || (400.0..403.0).contains(&x)
        };
        let frame = grey(0.5, |x, y| if roof(x, y) { dark } else { bright });
        let (gains, plain) = gains(&frame, STRONG);
        let (mut shade, mut sky) = (0_f32, (f32::MAX, 0_f32));
        for (gain, light_of) in gains.iter().zip(plain.green()) {
            if light_of < light(dark + 0.01) {
                shade = shade.max((gain - 1.0).abs());
            }
            if light_of > light(bright - 0.01) {
                sky = (sky.0.min(*gain), sky.1.max(*gain));
            }
        }
        println!(
            "roof {dark} before {bright}: roof {shade:.4}, sky {:.2} to {:.2}",
            sky.0, sky.1
        );
        assert!(shade < 0.01, "the roof changed by {shade}");
        assert!(sky.0 > 1.2, "the sky is only {} at its edge", sky.0);
    }
}

/// Subtitles, the numbers of a HUD, lines of a map.
#[test]
fn thin_strokes_do_not_glare() {
    for ground in [0.1, 0.3, 0.72, 0.8] {
        for wide in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0] {
            let over = |on: f32| ground + (1.0 - ground) * on;
            let line = grey(0.0, |x, y| {
                over((wide / 2.0 + 0.5 - (y + 0.3 * x - 700.0).abs() / 1.044).clamp(0.0, 1.0))
            });
            // As a bold face has them: seven strokes high, with gaps a little wider than the strokes.
            let letters = grey(0.0, |x, y| {
                let inside = (300.0..900.0).contains(&x) && (200.0..800.0).contains(&y);
                let on = inside && y % 120.0 < wide * 7.0 && x % (wide * 2.6) < wide;
                over(f32::from(u8::from(on)))
            });
            for (name, frame) in [("line", line), ("letters", letters)] {
                // Wide strokes on a sky are not told from the sky.
                if name == "letters" && wide > 5.0 && ground > 0.75 {
                    continue;
                }
                let found = most(&gains(&frame, STRONG).0);
                assert!(found < 1.2, "{name} of {wide} on {ground}: {found}");
            }
        }
    }
}

/// A menu, a loading screen or a map that is mostly white.
#[test]
fn a_white_screen_is_no_lamp() {
    let gains = gains(&grey(0.0, |_, _| 1.0), STRONG).0;
    let (least, most) = (gains.iter().copied().fold(f32::MAX, f32::min), most(&gains));
    assert!(least > 1.29 && most < 1.31, "{least} to {most}");
    // A display with less room than that.
    let least_room = most_of(&grey(0.0, |_, _| 1.0), 1.1);
    assert!((1.09..1.11).contains(&least_room), "{least_room}");
}

fn most_of(frame: &Frame, cap: f32) -> f32 {
    most(&gains(frame, cap).0)
}

/// Neon and brake lights keep their colour, and paint is no light.
#[test]
fn colours_keep_their_hue() {
    let [red_paint, amber, cyan] = [[0.95, 0.05, 0.05], [1.0, 0.8, 0.3], [0.5, 1.0, 1.0]];
    let sign = |colour: [f32; 3]| {
        coloured(0.0, move |x, y| {
            let on = disc(x, y, (960.3, 540.4), 60.0);
            colour.map(|c| 0.1 + (c - 0.1) * on)
        })
    };
    let middle = |frame: &Frame, cap| draw(frame, &look(cap)).at(960.0, 540.0);
    let frame = sign(red_paint);
    assert_eq!(middle(&frame, STRONG), middle(&frame, 1.0));
    for colour in [amber, cyan] {
        let frame = sign(colour);
        let (plain, more) = (middle(&frame, 1.0), middle(&frame, STRONG));
        let gain = more[1] / plain[1];
        assert!(gain > 1.3, "{colour:?} is only {gain} times as bright");
        for (plain, more) in plain.iter().zip(more) {
            assert!(
                (more / plain / gain - 1.0).abs() < 0.01,
                "{plain} to {more} with {gain}"
            );
        }
    }
}

/// The sliders of a user push a wall in the sun up to white. It is no lamp because of that.
#[test]
fn the_sliders_make_no_lamps() {
    let sliders = Settings {
        brightness: 7,
        contrast: 5,
        saturation: 39,
        gamma: 6,
        ..Settings::default()
    };
    let wall = |level: f32| {
        grey(0.0, move |x, y| {
            if (700.0..1100.0).contains(&x) && y > 300.0 {
                level
            } else {
                0.2
            }
        })
    };
    let gain = |frame: &Frame, look: &Look| {
        let [plain, more] =
            [1.0, STRONG].map(|cap| draw(frame, &reaching(cap, *look)).at(900.0, 700.0)[1]);
        more / plain
    };
    let (plain, set) = (look(1.0), Look::from(&sliders));
    for level in [0.7, 0.85, 0.92, 1.0] {
        let (plain, set) = (gain(&wall(level), &plain), gain(&wall(level), &set));
        assert!(
            (plain - set).abs() < 0.01,
            "{level}: {plain} and with sliders {set}"
        );
    }
}

/// While the camera turns, the light of a lamp does not flicker with the cells of the map.
#[test]
fn a_moving_lamp_keeps_its_light() {
    let mut shares = Vec::new();
    for step in 0..8 {
        let by = step as f32 * 0.7;
        let frame = grey(0.0, |x, y| {
            0.2 + 0.8 * disc(x, y, (960.3 + by, 540.4 + by * 0.6), 20.0)
        });
        let sum = |cap| {
            let picture = draw(&frame, &look(cap));
            picture
                .green()
                .map(|l| f64::from(l - light(0.2)))
                .sum::<f64>()
        };
        shares.push(sum(STRONG) / sum(1.0));
    }
    let (least, most) = shares
        .iter()
        .fold((f64::MAX, 0_f64), |(a, b), v| (a.min(*v), b.max(*v)));
    println!("a moving lamp is {least:.3} to {most:.3} times as bright as the plain one");
    assert!(least > 2.0, "{least}");
    assert!(most / least < 1.02, "{least} to {most}");
}

/// The size of the picture does not matter: a generated image is made at 1440p, and the network gives one as large as the window.
#[test]
fn every_size_of_a_picture_gets_the_same_light() {
    let sized = |w: usize, h: usize| {
        let mut bytes = Vec::with_capacity(w * h * 3 / 2);
        let scale = 1080.0 / h as f32;
        for i in 0..w * h {
            let (x, y) = ((i % w) as f32 + 0.5, (i / w) as f32 + 0.5);
            let on = disc(x * scale, y * scale, (960.0, 540.0), 30.0);
            bytes.push((16.0 + 219.0 * (0.2 + 0.8 * on)).round() as u8);
        }
        bytes.resize(w * h * 3 / 2, 128);
        Frame::from_nv12(w as u32, h as u32, &bytes, 0, 0).unwrap()
    };
    let light = |frame: &Frame| {
        let picture = draw(frame, &look(STRONG));
        picture.green().map(f64::from).sum::<f64>()
    };
    let want = light(&sized(1920, 1080));
    for (w, h) in [(1280, 720), (2560, 1440), (3600, 2024), (3840, 2160)] {
        let got = light(&sized(w, h));
        assert!(
            (got / want - 1.0).abs() < 0.005,
            "{w}x{h}: {got} for {want}"
        );
    }
}

/// A push for slow pixels works on the picture, and the light comes on top.
#[test]
fn a_push_goes_with_it() {
    let (still, dark) = (lamp(0.3, 30.0), lamp(0.2, 30.0));
    let draw = |old: &Frame, push: bool| {
        let push = push.then_some(Push {
            old,
            new: &still,
            strength: Strength::KUAT,
            held_ns: 16_666_667,
        });
        read::<u16>(&draw_into(Renderer::BRIGHT, &still, &look(STRONG), push))
    };
    assert!(
        draw(&still, true) == draw(&still, false),
        "a push where nothing moves"
    );
    let (plain, pushed) = (draw(&dark, false), draw(&dark, true));
    let at = |p: &[[u16; 4]], x: usize, y: usize| half(p[y * SIZE.0 + x][1]);
    assert!(
        at(&pushed, 900, 500) > at(&plain, 900, 500) + 0.01,
        "no push"
    );
    assert!(
        (light(at(&pushed, 1800, 1012)) - STRONG).abs() < 0.05,
        "no light"
    );
}

#[test]
fn the_setting_says_how_far_and_the_display_how_much_of_it() {
    let look = |glow| {
        Look::from(&Settings {
            glow,
            ..Settings::default()
        })
    };
    assert_eq!(look(Glow::Off).with_room(5.0).light, 100);
    assert_eq!(look(Glow::Lembut).with_room(5.0).light, 160);
    assert_eq!(look(Glow::Kuat).with_room(5.0).light, 250);
    assert_eq!(look(Glow::Kuat).with_room(1.25).light, 125);
    assert_eq!(look(Glow::Kuat).with_room(f32::INFINITY).light, 250);
    for nothing in [1.0, 0.0, -1.0, f32::NAN] {
        assert_eq!(look(Glow::Kuat).with_room(nothing).light, 100);
    }
}

#[test]
fn the_light_costs_little_time() {
    let gpu = Gpu::new().unwrap();
    let started = std::time::Instant::now();
    let renderer = Renderer::new(&gpu).unwrap();
    println!("a renderer is made in {:.1?}", started.elapsed());
    let eight = Renderer::with_target(&gpu, MTLPixelFormat::BGRA8Unorm).unwrap();
    let frame = grey(1.0, |x, y| {
        if y < 400.0 {
            0.96
        } else {
            0.4 + 0.3 * (x / 9.0).sin()
        }
    });
    let targets = [
        MTLPixelFormat::BGRA8Unorm,
        Renderer::TARGET,
        Renderer::BRIGHT,
        Renderer::BRIGHT,
    ];
    let targets = targets.map(|format| target(&gpu, format));
    let looks = [1.0, 1.0, 1.0, STRONG].map(look);
    let mut times = [const { Vec::new() }; 4];
    for i in 0..240 {
        let kind = i % 4;
        let renderer = if kind == 0 { &eight } else { &renderer };
        let commands = gpu.command_buffer().unwrap();
        renderer
            .draw(&commands, &frame, &targets[kind], &looks[kind])
            .unwrap();
        gpu.commit(&commands, frame.clone());
        commands.waitUntilCompleted();
        times[kind].push((commands.GPUEndTime() - commands.GPUStartTime()) * 1e3);
    }
    let [eight, ten, wide, lit] = times.map(|mut times| {
        times.sort_by(f64::total_cmp);
        (times[times.len() / 2], times[times.len() * 95 / 100])
    });
    println!(
        "window pass at 3600x2025, p50 and p95 in ms: 8 bits {eight:.3?}, 10 bits {ten:.3?}, 16 bits {wide:.3?}, with light above white {lit:.3?}"
    );
    // The clock of the GPU changes all of them.
    assert!(ten.0 < eight.0 * 1.15, "{eight:?} and {ten:?} ms");
    assert!(lit.0 < eight.0 * 2.5, "{eight:?} and {lit:?} ms");
}
