use std::sync::mpsc;

use b30_core::settings::MotionQuality;
use b30_media::{Frame, MediaError, MotionEstimator, MotionField, SyntheticScene};

const DT: f64 = 1.0 / 30.0;

fn estimate(
    estimator: &mut MotionEstimator,
    reference: &Frame,
    current: &Frame,
) -> Result<MotionField, MediaError> {
    let (send, receive) = mpsc::channel();
    estimator.estimate(reference, current, move |field| {
        send.send(field).unwrap();
    });
    receive.recv().unwrap()
}

/// Two frames of a background that moves `shift` pixels from the first to the second.
fn shifted(w: u32, h: u32, shift: (f64, f64)) -> (Frame, Frame) {
    let scene = SyntheticScene::pan(w, h, 7, (shift.0 / DT, shift.1 / DT));
    (scene.frame(1.0).unwrap(), scene.frame(1.0 + DT).unwrap())
}

fn assert_near(got: [f32; 2], want: [f32; 2], tolerance: f32, what: &str) {
    assert!(
        (got[0] - want[0]).abs() <= tolerance && (got[1] - want[1]).abs() <= tolerance,
        "{what}: got {got:?}, want {want:?}"
    );
}

#[test]
fn known_shift() {
    let (a, b) = shifted(2560, 1440, (24.0, -8.0));
    for quality in [
        MotionQuality::Hemat,
        MotionQuality::Seimbang,
        MotionQuality::Tinggi,
    ] {
        let mut estimator = MotionEstimator::new(2560, 1440, quality).unwrap();
        // B(p) = A(p + v): the content moved right and up, so A has it to the left and below.
        let forward = estimate(&mut estimator, &a, &b).unwrap();
        let backward = estimate(&mut estimator, &b, &a).unwrap();
        let what = format!("{quality:?}");
        assert_near(forward.at(1280, 720).unwrap(), [-24.0, 8.0], 0.5, &what);
        assert_near(backward.at(1280, 720).unwrap(), [24.0, -8.0], 0.5, &what);
    }
}

/// The grid covers 1088 rows for a 1080 row picture. A lookup that spreads it over 1080 rows is a block
/// off near the bottom, which shows when the bottom moves differently from the rest.
#[test]
fn motion_grid_1080() {
    let (w, h) = (1920, 1080);
    let (a, b) = shifted(w, h, (24.0, -8.0));
    let mut estimator = MotionEstimator::new(w, h, MotionQuality::Seimbang).unwrap();
    let field = estimate(&mut estimator, &a, &b).unwrap();
    assert_eq!(field.block(), 16);
    assert_eq!(field.grid(), (120, 68));
    // Content enters from the left and the bottom, so the outermost blocks there have no match.
    for y in (8..h - 16).step_by(16) {
        for x in [200, 960, 1700] {
            assert_near(
                field.at(x, y).unwrap(),
                [-24.0, 8.0],
                0.5,
                &format!("({x}, {y})"),
            );
        }
    }

    // The lowest rows move alone: a band that starts on a block edge, and content that stays inside.
    let band = 1008;
    let still = a.read_nv12().unwrap();
    let mut mixed = still.clone();
    let moved = b.read_nv12().unwrap();
    let from = band * w as usize;
    let to = h as usize * w as usize;
    mixed[from..to].copy_from_slice(&moved[from..to]);
    let mixed = Frame::from_nv12(w, h, &mixed, 0, 0).unwrap();
    let field = estimate(&mut estimator, &a, &mixed).unwrap();
    for x in [200, 960, 1700] {
        // Close to the edge, because a stretched lookup is only half a block off there.
        for y in [990, 1002, 1007] {
            assert_near(field.at(x, y).unwrap(), [0.0, 0.0], 0.5, "above the band");
        }
        for y in [1008, 1040] {
            assert_near(field.at(x, y).unwrap(), [-24.0, 8.0], 0.5, "in the band");
        }
    }
}

#[test]
fn wrong_sizes_are_reported() {
    let small = Frame::from_nv12(64, 64, &[100; 6144], 0, 0).unwrap();
    let mut estimator = MotionEstimator::new(1280, 720, MotionQuality::Hemat).unwrap();
    let error = estimate(&mut estimator, &small, &small).err().unwrap();
    assert_eq!(
        error,
        MediaError::SizeMismatch {
            a: (64, 64),
            b: (1280, 720)
        }
    );
}
