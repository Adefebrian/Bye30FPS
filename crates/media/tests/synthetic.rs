use b30_media::{Frame, MediaError, Rect, SyntheticScene, psnr_luma};
use objc2_core_foundation::CFString;
use objc2_core_video::*;

const W: usize = 1920;
const H: usize = 1080;

fn full() -> SyntheticScene {
    SyntheticScene::new(W as u32, H as u32, 7)
}

fn bytes(scene: &SyntheticScene, t: f64) -> Vec<u8> {
    scene.frame(t).unwrap().read_nv12().unwrap()
}

fn flat(luma: u8, chroma: u8) -> Frame {
    let mut data = vec![luma; 64 * 48];
    data.resize(64 * 48 * 3 / 2, chroma);
    Frame::from_nv12(64, 48, &data, 0, 0).unwrap()
}

fn inside(r: &Rect, x: usize, y: usize) -> bool {
    let (x, y) = (x as u32, y as u32);
    x >= r.x && x < r.x + r.w && y >= r.y && y < r.y + r.h
}

/// Largest difference between `b(p)` and `a(p - shift)` over the pixels both have.
fn worst_shift_error(a: &[u8], b: &[u8], w: usize, h: usize, shift: (i32, i32)) -> u8 {
    let mut worst = 0;
    let mut compare = |start: usize, h: usize, step: usize, dx: i32, dy: i32| {
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let (sx, sy) = (x - dx * step as i32, y - dy);
                if sx < 0 || sy < 0 || sx >= w as i32 || sy >= h as i32 {
                    continue;
                }
                let at = |x: i32, y: i32| start + y as usize * w + x as usize;
                worst = worst.max(a[at(sx, sy)].abs_diff(b[at(x, y)]));
            }
        }
    };
    compare(0, h, 1, shift.0, shift.1);
    compare(w * h, h / 2, 2, shift.0 / 2, shift.1 / 2);
    worst
}

#[test]
fn scene_is_deterministic() {
    for (w, h) in [(2560, 1440), (1920, 1080), (1918, 1078)] {
        let scene = SyntheticScene::new(w, h, 7);
        let first = bytes(&scene, 0.123);
        assert_eq!(first.len(), (w * h * 3 / 2) as usize);
        assert!(first == bytes(&scene, 0.123), "{w}x{h}");
        assert!(
            first != bytes(&SyntheticScene::new(w, h, 8), 0.123),
            "seed is ignored"
        );
    }
}

#[test]
fn scene_moves() {
    let scene = full();
    let psnr = psnr_luma(
        &scene.frame(0.0).unwrap(),
        &scene.frame(1.0 / 30.0).unwrap(),
    )
    .unwrap();
    assert!(psnr < 30.0, "{psnr}");
    assert!(psnr > 5.0, "{psnr}");
}

#[test]
fn frame_time_is_the_scene_time() {
    let frame = full().frame(0.5).unwrap();
    assert_eq!(
        (frame.pts_ns(), frame.arrival_ns()),
        (500_000_000, 500_000_000)
    );
}

#[test]
fn odd_size_is_rejected() {
    let error = SyntheticScene::new(641, 360, 0).frame(0.0).unwrap_err();
    assert!(matches!(error, MediaError::Size { w: 641, h: 360 }));
}

#[test]
fn psnr_identical_is_infinite() {
    let scene = full();
    let psnr = psnr_luma(&scene.frame(0.2).unwrap(), &scene.frame(0.2).unwrap()).unwrap();
    assert_eq!(psnr, f64::INFINITY);
}

#[test]
fn psnr_matches_the_formula_and_skips_chroma() {
    let psnr = psnr_luma(&flat(100, 128), &flat(104, 128)).unwrap();
    assert!(
        (psnr - 10.0 * (255.0f64 * 255.0 / 16.0).log10()).abs() < 1e-9,
        "{psnr}"
    );
    assert_eq!(
        psnr_luma(&flat(100, 128), &flat(100, 90)).unwrap(),
        f64::INFINITY
    );
}

#[test]
fn psnr_ignores_row_padding() {
    let (w, h) = (1918, 1078);
    let data = bytes(&SyntheticScene::new(w, h, 3), 0.0);
    let [a, b] = [0, 1].map(|_| Frame::from_nv12(w, h, &data, 0, 0).unwrap());
    let buffer = b.pixel_buffer();
    let stride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0);
    assert!(
        stride > w as usize,
        "this size has no padding, so the test proves nothing"
    );
    // SAFETY: the buffer is locked for the writes, which stay between the end of the image and the
    // end of the row.
    unsafe {
        CVPixelBufferLockBaseAddress(buffer, CVPixelBufferLockFlags(0));
        let base = CVPixelBufferGetBaseAddressOfPlane(buffer, 0).cast::<u8>();
        for y in 0..h as usize {
            let padding = base.add(y * stride + w as usize);
            padding.write_bytes(0xAB, stride - w as usize);
        }
        CVPixelBufferUnlockBaseAddress(buffer, CVPixelBufferLockFlags(0));
    }
    assert_eq!(psnr_luma(&a, &b).unwrap(), f64::INFINITY);
}

#[test]
fn psnr_needs_equal_sizes() {
    let other = Frame::from_nv12(2, 2, &[100; 6], 0, 0).unwrap();
    assert!(matches!(
        psnr_luma(&flat(100, 128), &other).unwrap_err(),
        MediaError::SizeMismatch { .. }
    ));
}

#[test]
fn pan_is_an_exact_shift() {
    // 24 right and 8 up per 1/30 s, so the frame in between is 12 right and 4 up.
    let scene = SyntheticScene::pan(W as u32, H as u32, 7, (720.0, -240.0));
    let start = bytes(&scene, 0.0);
    for (t, shift) in [(1.0 / 30.0, (24, -8)), (1.0 / 60.0, (12, -4))] {
        let worst = worst_shift_error(&start, &bytes(&scene, t), W, H, shift);
        assert!(worst <= 1, "{shift:?}: {worst}");
    }
}

#[test]
fn vertical_pan_is_an_exact_shift() {
    let scene = SyntheticScene::pan(1918, 1078, 7, (0.0, 1800.0));
    let worst = worst_shift_error(
        &bytes(&scene, 0.0),
        &bytes(&scene, 1.0 / 30.0),
        1918,
        1078,
        (0, 60),
    );
    assert!(worst <= 1, "{worst}");
}

#[test]
fn half_pixel_steps_are_smooth() {
    let scene = SyntheticScene::pan(W as u32, H as u32, 7, (600.0, 0.0));
    let at = |pixels: f64| scene.frame(pixels / 600.0).unwrap();
    let (zero, half, one) = (at(0.0), at(0.5), at(1.0));
    let whole_step = psnr_luma(&zero, &one).unwrap();
    let first = psnr_luma(&zero, &half).unwrap();
    let second = psnr_luma(&half, &one).unwrap();
    // Halving a small motion must halve the error: 6 dB. Snapping to whole pixels gives 0 or infinity.
    assert!(
        first > whole_step + 4.0 && second > whole_step + 4.0,
        "{first} {second} {whole_step}"
    );
    assert!((first - second).abs() < 1.0, "{first} {second}");
}

/// Whether a pixel is within `reach` of the centre of any object except `skip`.
fn near_other(centers: &[(f64, f64)], skip: usize, x: f64, y: f64) -> bool {
    // The large ones first, as in `object_centers`; half a diagonal covers the square one.
    let reach = |object| match object {
        0 => H as f64 * 0.15 + 2.0,
        1 => H as f64 * 0.11 * 1.42 + 2.0,
        _ => 8.0,
    };
    let near = |(i, c): (usize, &(f64, f64))| i != skip && (x - c.0).hypot(y - c.1) < reach(i);
    centers.iter().enumerate().any(near)
}

#[test]
fn large_objects_are_opaque_and_carry_their_texture() {
    let scene = SyntheticScene {
        hud: false,
        ..full()
    };
    // The large objects move 42 and 30 pixels left, and the background 60 pixels right.
    let t = 0.1;
    let (a, b) = (bytes(&scene, 0.0), bytes(&scene, t));
    let (before, after) = (scene.object_centers(0.0), scene.object_centers(t));
    for (object, radius) in [(0, H as f64 * 0.15), (1, H as f64 * 0.11)] {
        let (from, to) = (before[object], after[object]);
        let shift = (to.0 - from.0).round() as i32;
        assert!((to.0 - from.0 - f64::from(shift)).abs() < 1e-6 && shift % 2 == 0);
        assert_eq!(from.1, to.1);
        let (mut compared, mut darkest, mut brightest) = (0, 255, 0);
        for y in (from.1 - radius) as usize..(from.1 + radius) as usize {
            for x in (from.0 - radius) as usize..(from.0 + radius) as usize {
                let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                // Stay inside the edge, far enough that chroma samples hold no background.
                let inside = (px - from.0).hypot(py - from.1) < radius - 3.0;
                let moved = px + f64::from(shift);
                if !inside
                    || near_other(&before, object, px, py)
                    || near_other(&after, object, moved, py)
                {
                    continue;
                }
                let moved = (x as i32 + shift) as usize;
                let luma = (y * W + x, y * W + moved);
                let chroma = |x: usize| W * H + y / 2 * W + x;
                for (was, is) in [luma, (chroma(x), chroma(moved))] {
                    assert!(
                        a[was].abs_diff(b[is]) <= 1,
                        "object {object} at ({x}, {y}): {} -> {}",
                        a[was],
                        b[is]
                    );
                }
                compared += 1;
                darkest = darkest.min(a[luma.0]);
                brightest = brightest.max(a[luma.0]);
            }
        }
        let area = std::f64::consts::PI * radius * radius;
        assert!(f64::from(compared) > area * 0.6, "{compared} of {area}");
        assert!(brightest - darkest > 40, "{darkest}..{brightest}");
    }
}

#[test]
fn half_pixel_object_steps_are_smooth() {
    // The objects move left, then up, over a background that stands still.
    for velocity in [(0.0, 0.0), (0.0, 1e-9)] {
        let scene = SyntheticScene {
            hud: false,
            velocity,
            ..full()
        };
        for (object, speed, radius) in [(0, 420.0, 0.15), (1, 300.0, 0.11)] {
            let radius = H as f64 * radius + 3.0;
            let (x, y) = scene.object_centers(0.0)[object];
            let centers = scene.object_centers(0.5 / speed);
            let [zero, half, one] = [0.0, 0.5, 1.0].map(|pixels| bytes(&scene, pixels / speed));
            let error = |a: &[u8], b: &[u8]| {
                let mut squares = 0.0;
                for py in (y - radius) as usize..(y + radius) as usize {
                    for px in (x - radius) as usize..(x + radius) as usize {
                        if !near_other(&centers, object, px as f64 + 0.5, py as f64 + 0.5) {
                            let i = py * W + px;
                            squares += f64::from(a[i].abs_diff(b[i])).powi(2);
                        }
                    }
                }
                10.0 * f64::log10(squares)
            };
            let whole_step = error(&zero, &one);
            let (first, second) = (error(&zero, &half), error(&half, &one));
            let text = format!("{velocity:?} object {object}: {first} {second} {whole_step}");
            assert!(
                first < whole_step - 4.0 && second < whole_step - 4.0,
                "{text}"
            );
            assert!((first - second).abs() < 1.0, "{text}");
        }
    }
}

#[test]
fn large_objects_keep_their_texture_in_small_scenes() {
    let scene = SyntheticScene {
        hud: false,
        ..SyntheticScene::new(128, 72, 7)
    };
    let data = bytes(&scene, 0.0);
    let (x, y) = scene.object_centers(0.0)[0];
    // A row in the upper half of the disc, because a small object covers part of its middle.
    let row = &data[(y as usize - 6) * 128 + x as usize - 6..][..12];
    let (min, max) = (row.iter().min().unwrap(), row.iter().max().unwrap());
    assert!(max - min > 5, "{row:?}");
}

#[test]
fn every_hud_pixel_stays_put() {
    let scene = full();
    let without = SyntheticScene {
        hud: false,
        ..full()
    };
    let (with, plain) = (bytes(&scene, 0.0), bytes(&without, 0.0));
    let hud: Vec<usize> = (0..W * H).filter(|i| with[*i] != plain[*i]).collect();
    for t in [0.05, 0.4] {
        let later = bytes(&scene, t);
        for i in &hud {
            assert_eq!(with[*i], later[*i], "({}, {}) at {t}", i % W, i / W);
        }
    }
    // The title and the crosshair have no panel, so make sure they were among the pixels.
    let title = Rect {
        x: W as u32 - 200,
        y: 30,
        w: 200,
        h: 50,
    };
    let crosshair = Rect {
        x: W as u32 / 2 - 30,
        y: H as u32 / 2 - 30,
        w: 60,
        h: 60,
    };
    for part in [title, crosshair] {
        let count = hud
            .iter()
            .filter(|i| inside(&part, **i % W, **i / W))
            .count();
        assert!(count > 100, "{part:?}: {count}");
    }
}

#[test]
fn chroma_is_tagged_as_centred() {
    let frame = SyntheticScene::new(64, 48, 1).frame(0.0).unwrap();
    // SAFETY: the keys and value are constant strings and the mode pointer may be null.
    unsafe {
        for key in [
            kCVImageBufferChromaLocationTopFieldKey,
            kCVImageBufferChromaLocationBottomFieldKey,
        ] {
            let tag = frame.pixel_buffer().attachment(key, std::ptr::null_mut());
            let tag = tag.unwrap();
            assert_eq!(
                tag.downcast_ref::<CFString>(),
                Some(kCVImageBufferChromaLocation_Center)
            );
        }
    }
}

#[test]
fn hud_stays_put_and_can_be_turned_off() {
    let scene = full();
    let (a, b) = (bytes(&scene, 0.0), bytes(&scene, 0.4));
    let panels = scene.hud_rects();
    assert!(panels.len() >= 2);
    for panel in &panels {
        let mut levels = [false; 256];
        for y in panel.y..panel.y + panel.h {
            for x in panel.x..panel.x + panel.w {
                let at = y as usize * W + x as usize;
                assert_eq!(a[at], b[at], "({x}, {y})");
                levels[a[at] as usize] = true;
            }
        }
        // Sharp text on a flat panel has a handful of levels, not a gradient.
        let used = levels.iter().filter(|used| **used).count();
        assert!((2..=4).contains(&used), "{used} levels");
    }

    let without = SyntheticScene {
        hud: false,
        ..scene
    };
    assert!(without.hud_rects().is_empty());
    assert!(a != bytes(&without, 0.0));
}

#[test]
fn objects_hide_the_background_and_move_against_it() {
    let scene = SyntheticScene {
        hud: false,
        ..full()
    };
    let empty = SyntheticScene {
        objects: false,
        ..scene.clone()
    };
    assert!(empty.object_centers(0.0).is_empty());

    let (now, later) = (scene.object_centers(0.0), scene.object_centers(0.01));
    for (a, b) in now.iter().zip(&later) {
        assert!(
            b.0 < a.0,
            "the background moves right, {a:?} -> {b:?} should move left"
        );
    }

    let (with, background) = (bytes(&scene, 0.0), bytes(&empty, 0.0));
    let changed = (0..W * H).filter(|i| with[*i] != background[*i]).count();
    assert!(changed > W * H / 50, "{changed}");
    for (x, y) in now {
        assert!((0.0..W as f64).contains(&x) && (0.0..H as f64).contains(&y));
    }
}

#[test]
fn smallest_objects_are_12_pixels_wide() {
    let scene = SyntheticScene {
        hud: false,
        velocity: (0.0, 0.0),
        ..full()
    };
    let empty = SyntheticScene {
        objects: false,
        ..scene.clone()
    };
    let (with, without) = (bytes(&scene, 0.0), bytes(&empty, 0.0));
    let (x, y) = *scene.object_centers(0.0).last().unwrap();
    let row = y as usize * W;
    let changed: Vec<usize> = (x as usize - 30..x as usize + 30)
        .filter(|i| with[row + i].abs_diff(without[row + i]) > 2)
        .collect();
    let width = changed.last().unwrap() - changed[0] + 1;
    assert!((11..=13).contains(&width), "{width}");
}

#[test]
fn objects_leave_and_return_without_a_jump() {
    let scene = SyntheticScene {
        hud: false,
        velocity: (0.0, 0.0),
        ..full()
    };
    let (step, w) = (1.0 / 1000.0, W as f64);
    let mut returns = [0; 8];
    for i in 0..12_000 {
        let (t, next) = (i as f64 * step, (i + 1) as f64 * step);
        let (now, later) = (scene.object_centers(t), scene.object_centers(next));
        for (object, (a, b)) in now.iter().zip(&later).enumerate() {
            if (a.0 - b.0).abs() < 2.0 {
                continue;
            }
            returns[object] += 1;
            assert!(
                a.0 <= -6.0 && b.0 >= w + 6.0,
                "object {object}: {a:?} -> {b:?}"
            );
            // The background stands still, so a large object that vanished in view would show here.
            let psnr = psnr_luma(&scene.frame(t).unwrap(), &scene.frame(next).unwrap()).unwrap();
            assert!(psnr > 34.0, "object {object} at {t}: {psnr}");
        }
    }
    assert!(returns.iter().all(|count| *count > 0), "{returns:?}");
}

#[test]
fn popup_appears_at_its_time_and_only_in_its_box() {
    let scene = SyntheticScene {
        popup_at: Some(0.5),
        ..full()
    };
    let without = full();
    assert!(bytes(&scene, 0.499) == bytes(&without, 0.499));
    let (with, plain) = (bytes(&scene, 0.5), bytes(&without, 0.5));
    let popup = scene.popup_rect();
    let mut changed = 0;
    for y in 0..H {
        for x in 0..W {
            if with[y * W + x] != plain[y * W + x] {
                assert!(inside(&popup, x, y), "({x}, {y})");
                changed += 1;
            }
        }
    }
    assert!(changed > 2000, "{changed}");
}

#[test]
fn levels_stay_in_video_range_and_use_it() {
    let data = bytes(&full(), 0.0);
    let (luma, chroma) = data.split_at(W * H);
    let (min, max) = (luma.iter().min().unwrap(), luma.iter().max().unwrap());
    assert!(*min >= 16 && *max <= 235 && max - min > 180, "{min}..{max}");
    assert!(chroma.iter().all(|c| (16..=240).contains(c)));
    assert!(chroma.iter().max().unwrap() - chroma.iter().min().unwrap() > 40);
}

#[test]
fn tiny_scenes_render() {
    for (w, h) in [(2, 2), (64, 48), (320, 180)] {
        let scene = SyntheticScene {
            popup_at: Some(0.0),
            ..SyntheticScene::new(w, h, 1)
        };
        assert_eq!(bytes(&scene, 1.0).len(), (w * h * 3 / 2) as usize);
        for r in scene.hud_rects().iter().chain([&scene.popup_rect()]) {
            assert!(r.x + r.w <= w && r.y + r.h <= h, "{r:?} in {w}x{h}");
        }
    }
}
