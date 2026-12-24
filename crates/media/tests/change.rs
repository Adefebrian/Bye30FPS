use b30_core::cadence::{Cadence, ContentRate};
use b30_media::{ChangeMeter, Frame, FrameSample, SyntheticScene};

const W: u32 = 1280;
const H: u32 = 720;
const GRID: usize = (W as usize / 8) * (H as usize / 8);

/// A textured picture, brighter by `add` levels.
fn textured(add: u8) -> Frame {
    let mut bytes: Vec<u8> = (0..W * H).map(|i| 60 + (i * 7 % 101) as u8 + add).collect();
    bytes.resize((W * H * 3 / 2) as usize, 128);
    frame(W, H, &bytes)
}

fn flat(luma: u8) -> Frame {
    let mut bytes = vec![luma; (W * H) as usize];
    bytes.resize((W * H * 3 / 2) as usize, 128);
    frame(W, H, &bytes)
}

fn frame(w: u32, h: u32, bytes: &[u8]) -> Frame {
    Frame::from_nv12(w, h, bytes, 0, 0).unwrap()
}

fn changed(sample: &FrameSample) -> f32 {
    sample.change.changed.expect("always measured")
}

#[test]
fn grid_is_every_eighth_pixel() {
    assert_eq!(ChangeMeter::grid_points(1920, 1080), 32_400);
    assert_eq!(ChangeMeter::grid_points(2560, 1440), 57_600);
    assert_eq!(ChangeMeter::grid_points(2, 2), 0);
}

#[test]
fn the_same_picture_does_not_change() {
    let mut meter = ChangeMeter::new(60);
    meter.measure(&textured(0)).unwrap();
    let sample = meter.measure(&textured(0)).unwrap();
    assert_eq!(sample.change.strength, 0.0);
    assert_eq!(changed(&sample), 0.0);
}

#[test]
fn strength_and_changed_follow_the_definition() {
    let mut meter = ChangeMeter::new(60);
    meter.measure(&textured(0)).unwrap();
    // Three levels are not more than three.
    let sample = meter.measure(&textured(3)).unwrap();
    assert_eq!(sample.change.strength, 9.0 * GRID as f64);
    assert_eq!(changed(&sample), 0.0);
    let sample = meter.measure(&textured(7)).unwrap();
    assert_eq!(sample.change.strength, 16.0 * GRID as f64);
    assert_eq!(changed(&sample), 1.0);
    // Darker counts as much as brighter, and large differences do not wrap.
    let sample = meter.measure(&flat(0)).unwrap();
    assert_eq!(changed(&sample), 1.0);
    let sample = meter.measure(&flat(255)).unwrap();
    assert_eq!(sample.change.strength, 65_025.0 * GRID as f64);
}

/// Two small steps in the same direction: each is noise, together they are a change.
#[test]
fn changed_is_measured_from_the_last_new_frame() {
    let mut meter = ChangeMeter::new(120);
    // A 40 fps game whose duplicates differ by 2 levels.
    for i in 0..60 {
        let game = if i / 3 % 2 == 0 { 0 } else { 40 };
        let noise = if i % 3 == 1 { 2 } else { 0 };
        meter.measure(&textured(game + noise)).unwrap();
    }
    meter.measure(&textured(0)).unwrap();
    assert_eq!(changed(&meter.measure(&textured(2)).unwrap()), 0.0);
    let drifted = meter.measure(&textured(4)).unwrap();
    assert_eq!(drifted.change.strength, 4.0 * GRID as f64);
    assert_eq!(changed(&drifted), 1.0);
}

/// The pipeline runs its own `Cadence` over the same changes and has to see the game's rate.
#[test]
fn a_30_fps_game_in_a_60_hz_signal_is_recognized() {
    let scene = SyntheticScene::new(W, H, 7);
    let mut meter = ChangeMeter::new(60);
    let mut cadence = Cadence::new(60, ChangeMeter::grid_points(W, H));
    let mut readings = Vec::new();
    for i in 0..60 {
        let game_frame = scene.frame(f64::from(i / 2) / 30.0).unwrap();
        // The card's noise: one level up or down, different in every frame.
        let mut bytes = game_frame.read_nv12().unwrap();
        for (at, byte) in bytes[..(W * H) as usize].iter_mut().enumerate() {
            let noise = (at as u32 ^ (i * 40_503)).wrapping_mul(2_654_435_761) >> 30;
            *byte = byte.saturating_add_signed(noise as i8 - 1);
        }
        let sample = meter.measure(&frame(W, H, &bytes)).unwrap();
        if i % 2 == 1 {
            assert!(changed(&sample) < 0.02, "duplicate {i}: {sample:?}");
        }
        readings.push((i, cadence.read(sample.change)));
    }
    for (i, reading) in &readings[30..] {
        assert_eq!(reading.rate, ContentRate::F30, "frame {i}");
        assert_eq!(reading.is_new, i % 2 == 0, "frame {i}");
    }
}

#[test]
fn black_is_told_from_dark() {
    let mut meter = ChangeMeter::new(60);
    for luma in [0, 16, 18] {
        assert!(meter.measure(&flat(luma)).unwrap().black, "{luma}");
    }
    assert!(!meter.measure(&flat(40)).unwrap().black);
    // A black picture with a small logo in it is a picture.
    let mut bytes = vec![16; (W * H * 3 / 2) as usize];
    for y in 300..340 {
        for x in 600..680 {
            bytes[(y * W + x) as usize] = 200;
        }
    }
    let sample = meter.measure(&frame(W, H, &bytes)).unwrap();
    assert!(!sample.black);
    assert!(sample.luma > 16.0 && sample.luma < 20.0, "{sample:?}");
    assert_eq!((sample.lowest, sample.highest), (16, 200));
}

#[test]
fn a_new_size_starts_over() {
    let mut meter = ChangeMeter::new(60);
    meter.measure(&textured(0)).unwrap();
    let small = frame(640, 360, &vec![128; 640 * 360 * 3 / 2]);
    let sample = meter.measure(&small).unwrap();
    assert_eq!(changed(&sample), 1.0);
    let sample = meter.measure(&small).unwrap();
    assert_eq!((sample.change.strength, changed(&sample)), (0.0, 0.0));
}
