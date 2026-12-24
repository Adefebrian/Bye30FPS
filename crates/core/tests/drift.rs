use b30_core::drift::{DelayFollower, DriftController};

const RATE: f64 = 48_000.0;

#[test]
fn ratio_stays_within_0_3_percent() {
    let mut drift = DriftController::new(2000.0);
    for fill in [-1e9, 0.0, 1000.0, 1999.0, 2000.0, 2001.0, 4000.0, 1e9] {
        let ratio = drift.ratio(fill);
        assert!((ratio - 1.0).abs() <= 0.003 + 1e-12, "{fill}: {ratio}");
        // Too much waits: play faster.
        assert_eq!(ratio > 1.0, fill > 2000.0, "{fill}");
        assert_eq!(ratio < 1.0, fill < 2000.0, "{fill}");
    }
    assert_eq!(drift.ratio(1e9), 1.003);
    assert_eq!(drift.ratio(-1e9), 0.997);
    drift.set_target(3000.0);
    assert_eq!(drift.ratio(3000.0), 1.0);
}

/// Ten minutes in which the card's clock is off, seen through timestamps that jitter.
fn worst_deviation_ms(ppm: f64) -> f64 {
    let target = 0.040 * RATE;
    let mut drift = DriftController::new(target);
    let (mut fill, mut worst) = (target, 0.0_f64);
    for i in 0..(600.0 * RATE / 128.0) as u64 {
        let jitter = [0.0, 9.0, -5.0, 2.0, -11.0, 7.0, -3.0][i as usize % 7];
        fill += 128.0 * (1.0 + ppm / 1e6) - 128.0 * drift.ratio(fill + jitter);
        worst = worst.max((fill - target).abs() * 1000.0 / RATE);
    }
    worst
}

#[test]
fn converges_with_100ppm_drift() {
    for ppm in [100.0, -100.0] {
        let worst = worst_deviation_ms(ppm);
        assert!(worst < 5.0, "{ppm} ppm: {worst} ms");
        assert!(worst < 0.7, "{ppm} ppm: {worst} ms");
    }
    // No crystal is this far off.
    assert!(worst_deviation_ms(900.0) < 5.0);
}

const MS: u64 = 1_000_000;

/// Frames at 60 per second with these delays. Returns what to follow, and after how many frames.
fn follow(follower: &mut DelayFollower, start_ns: &mut u64, delays: &[f32]) -> Vec<(usize, f32)> {
    let mut changes = Vec::new();
    for (i, delay) in delays.iter().enumerate() {
        *start_ns += 16_666_667;
        changes.extend(follower.add(*delay, *start_ns).map(|to| (i, to)));
    }
    changes
}

fn settled(delay: f32) -> (DelayFollower, u64) {
    let (mut follower, mut now) = (DelayFollower::new(), 1000 * MS);
    let first = follow(&mut follower, &mut now, &[delay; 60]);
    assert_eq!(first.len(), 1);
    // Sound can start soon after the picture.
    assert!(first[0].0 < 20 && first[0].1 == delay, "{first:?}");
    (follower, now)
}

#[test]
fn small_movements_are_not_followed() {
    // Without delay a frame waits for the next refresh. 59.94 Hz passes through all phases of one in 8 seconds.
    let sweep = |i: usize| 9.0 + (i as f32 * 8.33 / 500.0) % 8.33;
    let jitter = |i: usize| [0.0, 0.9, 0.3, 1.5, 0.1, 0.7][i % 6];
    let direct: Vec<f32> = (0..6000).map(|i| sweep(i) + jitter(i)).collect();
    let (mut follower, mut now) = (DelayFollower::new(), 0);
    let changes = follow(&mut follower, &mut now, &direct);
    assert_eq!(changes.len(), 1, "{changes:?}");

    // The lead goes up and down.
    let (mut follower, mut now) = settled(38.0);
    let lead: Vec<f32> = (0..6000)
        .map(|i| 38.0 + 8.3 * (i as f32 / 200.0).sin())
        .collect();
    assert_eq!(follow(&mut follower, &mut now, &lead), []);
}

#[test]
fn short_spikes_are_not_followed() {
    let (mut follower, mut now) = settled(40.0);
    for frames in [1, 5, 20] {
        assert_eq!(follow(&mut follower, &mut now, &vec![139.0; frames]), []);
        assert_eq!(follow(&mut follower, &mut now, &[40.0; 60]), []);
    }
    // The picture comes and goes in turn: no reason for the sound to jump.
    let flapping: Vec<f32> = (0..1200)
        .map(|i| if i / 20 % 2 == 0 { 13.0 } else { 40.0 })
        .collect();
    let changes = follow(&mut follower, &mut now, &flapping);
    assert!(changes.len() <= 1, "{changes:?}");
}

#[test]
fn lasting_changes_are_followed_within_a_second() {
    let (mut follower, mut now) = settled(13.0);
    // Smooth starts, generation rests after a failed retry, and comes back one refresh at a time.
    let back: Vec<f32> = [21.0, 29.0].into_iter().chain([37.0; 118]).collect();
    for (delays, to) in [
        (vec![45.0; 120], 45.0),
        (vec![13.0; 120], 13.0),
        (back, 37.0),
    ] {
        let changes = follow(&mut follower, &mut now, &delays);
        assert_eq!(changes.len(), 1, "to {to}: {changes:?}");
        assert!(changes[0].0 < 60 && changes[0].1 == to, "{changes:?}");
    }
}

#[test]
fn frames_from_before_a_pause_do_not_count() {
    let (mut follower, mut now) = settled(13.0);
    assert_eq!(follow(&mut follower, &mut now, &[60.0; 12]), []);
    now += 30_000 * MS;
    assert_eq!(follow(&mut follower, &mut now, &[13.0; 120]), []);
    // Few frames are enough at a low rate.
    let mut changes = 0;
    for _ in 0..30 {
        now += 33 * MS;
        changes += usize::from(follower.add(45.0, now).is_some());
    }
    assert_eq!(changes, 1);
}
