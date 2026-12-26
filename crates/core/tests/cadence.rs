//! Cadence tests. The recordings in `data/` and several of the synthetic series are adapted from
//! GTAVI-FRAMEGEN-MACOS (MIT), see THIRD_PARTY.md.

use b30_core::cadence::{Cadence, Change, ContentRate, Reading};
use b30_core::settings::ContentOverride;

/// The 8 px grid at 1920x1080, which the recordings and thresholds were measured on.
const GRID: usize = 32_400;
/// A frame with little motion, and two duplicates (motion 282, 140 and 145).
const NEW: f64 = 79_524.0;
const DUP_A: f64 = 19_600.0;
const DUP_B: f64 = 21_025.0;
/// Six luma levels RMS: clearly motion even without a duplicate to compare with.
const MOVING: f64 = 36.0 * GRID as f64;

fn change(strength: f64) -> Change {
    Change {
        strength,
        changed: None,
    }
}

fn feed(cadence: &mut Cadence, strengths: impl IntoIterator<Item = f64>) -> Vec<Reading> {
    strengths
        .into_iter()
        .map(|s| cadence.read(change(s)))
        .collect()
}

fn run(hz: u32, strengths: impl IntoIterator<Item = f64>) -> Vec<Reading> {
    feed(&mut Cadence::new(hz, GRID), strengths)
}

fn count(readings: &[Reading], rate: ContentRate) -> usize {
    readings.iter().filter(|r| r.rate == rate).count()
}

fn all_new_rate(hz: u32) -> ContentRate {
    if hz == 60 {
        ContentRate::F60
    } else {
        ContentRate::F120
    }
}

/// Repeats `pattern` until `frames` strengths are out.
fn cycle(pattern: &[f64], frames: usize) -> Vec<f64> {
    pattern.iter().copied().cycle().take(frames).collect()
}

/// Repeatable random numbers, so the tests always give the same result.
struct Random(u64);

impl Random {
    fn next(&mut self, min: f64, max: f64) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        min + (max - min) * (self.0 >> 33) as f64 / (1u64 << 31) as f64
    }
}

/// Each line of a recording is the square root of a frame's strength.
fn recording(text: &str) -> Vec<f64> {
    text.lines()
        .map(|l| l.trim().parse::<f64>().expect("one integer per line"))
        .map(|motion| motion * motion)
        .collect()
}

fn game_30() -> Vec<f64> {
    recording(include_str!("data/game-30fps.txt"))
}

fn menu_60() -> Vec<f64> {
    recording(include_str!("data/menu-60fps.txt"))
}

fn card_repeats() -> Vec<f64> {
    recording(include_str!("data/game-card-repeats.txt"))
}

fn slow_game() -> Vec<f64> {
    recording(include_str!("data/game-slow.txt"))
}

/// Indices of hidden frames that carry motion, judged as the reference project does: against the noise
/// (10th percentile) in the second before and the second after, whichever is larger, so the duplicate next
/// to a scene cut does not count as motion.
fn hidden_with_motion(series: &[f64], readings: &[Reading]) -> Vec<usize> {
    let noise = |part: &[f64]| {
        let mut sorted = part.to_vec();
        sorted.sort_by(f64::total_cmp);
        sorted[sorted.len() / 10]
    };
    (0..series.len())
        .filter(|&i| {
            let before = noise(&series[i.saturating_sub(60)..=i]);
            let after = noise(&series[i..=(i + 60).min(series.len() - 1)]);
            !readings[i].is_new && series[i] > before.max(after) * 2.0 + 50.0
        })
        .collect()
}

fn assert_mostly_30(name: &str, readings: &[Reading], percent: usize) {
    let settled = &readings[60..];
    let at_30 = count(settled, ContentRate::F30);
    println!("{name}: {at_30} of {} at 30", settled.len());
    assert!(
        at_30 * 100 >= settled.len() * percent,
        "{name}: {at_30} of {} read as 30 fps",
        settled.len()
    );
}

// Recordings

#[test]
fn game_30_is_detected() {
    let series = game_30();
    let readings = run(60, series.iter().copied());
    assert_mostly_30("game-30fps", &readings, 90);
    let hidden = hidden_with_motion(&series, &readings);
    println!("hidden: {hidden:?}");
    assert!(hidden.is_empty(), "hidden: {hidden:?}");
}

#[test]
fn menu_60_never_reads_as_30() {
    let series = menu_60();
    let readings = run(60, series.iter().copied());
    let at_30 = count(&readings, ContentRate::F30);
    let hidden = hidden_with_motion(&series, &readings);
    println!("menu: {at_30} of {} at 30, hidden {hidden:?}", series.len());
    assert!(at_30 * 100 <= series.len(), "{at_30} frames read as 30 fps");
    assert!(hidden.is_empty(), "hidden: {hidden:?}");
}

#[test]
fn repeats_do_not_break_rate() {
    let series = card_repeats();
    let readings = run(60, series.iter().copied());
    assert_mostly_30("game-card-repeats", &readings, 90);
    let hidden = hidden_with_motion(&series, &readings);
    println!("hidden: {hidden:?}");
    assert!(hidden.is_empty(), "hidden: {hidden:?}");
    assert!(readings.iter().any(|r| r.exact_repeat));
}

#[test]
fn slow_game_hides_no_real_frame() {
    let series = slow_game();
    let readings = run(60, series.iter().copied());
    for rate in [ContentRate::F30, ContentRate::F60, ContentRate::Unknown] {
        println!("game-slow: {rate:?} {}", count(&readings, rate));
    }
    let hidden = hidden_with_motion(&series, &readings);
    assert!(hidden.is_empty(), "hidden: {hidden:?}");
}

// Patterns

#[test]
fn pattern_40_in_120() {
    let readings = run(120, cycle(&[NEW, DUP_A, DUP_B], 240));
    assert!(readings[47..].iter().all(|r| r.rate == ContentRate::F40));
    for (i, r) in readings.iter().enumerate().skip(48) {
        assert_eq!(r.is_new, i % 3 == 0, "frame {i}");
    }
}

#[test]
fn pattern_30_in_120() {
    let readings = run(120, cycle(&[NEW, DUP_A, DUP_B, DUP_A], 240));
    assert!(readings[47..].iter().all(|r| r.rate == ContentRate::F30));
    for (i, r) in readings.iter().enumerate().skip(48) {
        assert_eq!(r.is_new, i % 4 == 0, "frame {i}");
    }
}

#[test]
fn pattern_60_in_120() {
    let readings = run(120, cycle(&[NEW, DUP_A, NEW, DUP_B], 240));
    assert!(readings[47..].iter().all(|r| r.rate == ContentRate::F60));
    for (i, r) in readings.iter().enumerate().skip(48) {
        assert_eq!(r.is_new, i % 2 == 0, "frame {i}");
    }
}

#[test]
fn all_new_120() {
    let readings = run(120, cycle(&[MOVING], 240));
    assert!(readings[47..].iter().all(|r| r.rate == ContentRate::F120));
    assert!(readings.iter().all(|r| r.is_new));
}

#[test]
fn all_new_60() {
    let readings = run(60, cycle(&[MOVING], 120));
    assert!(readings[23..].iter().all(|r| r.rate == ContentRate::F60));
    assert!(readings.iter().all(|r| r.is_new));
}

#[test]
fn pattern_without_a_rate_passes_everything() {
    // 20 fps in 60 Hz has no name here, so nothing downstream could use it: do not hide anything either.
    let readings = run(60, cycle(&[NEW, DUP_A, DUP_B], 240));
    assert!(
        readings
            .iter()
            .all(|r| r.is_new && r.rate == ContentRate::Unknown)
    );
}

#[test]
fn noiseless_duplicates_are_recognized() {
    let readings = run(60, cycle(&[NEW, 0.0], 120));
    assert!(readings[47..].iter().all(|r| r.rate == ContentRate::F30));
    for (i, r) in readings.iter().enumerate().skip(48) {
        assert_eq!((r.is_new, r.exact_repeat), (i % 2 == 0, i % 2 == 1));
    }
}

/// Reads `(strength, changed)` pairs, with or without passing `changed` on.
fn run_with(hz: u32, series: &[(f64, f32)], with_changed: bool) -> Vec<Reading> {
    let mut cadence = Cadence::new(hz, GRID);
    series
        .iter()
        .map(|&(strength, changed)| {
            cadence.read(Change {
                strength,
                changed: with_changed.then_some(changed),
            })
        })
        .collect()
}

#[test]
fn many_exact_repeats_keep_the_noise_floor() {
    // A 30 fps game at 120 Hz where the card repeats every other frame exactly.
    let pattern = [(NEW, 0.2), (0.0, 0.0), (DUP_A, 0.0), (0.0, 0.0)];
    let series: Vec<_> = pattern.into_iter().cycle().take(480).collect();
    for with_changed in [false, true] {
        let readings = run_with(120, &series, with_changed);
        for (i, r) in readings.iter().enumerate().skip(48) {
            assert_eq!(
                (r.rate, r.is_new),
                (ContentRate::F30, i % 4 == 0),
                "frame {i}, changed {with_changed}"
            );
        }
        // On 60 Hz the same frames are a 15 fps game, which has no name: not a 30 fps one.
        let readings = run_with(60, &series, with_changed);
        assert!(
            readings
                .iter()
                .all(|r| r.is_new && r.rate == ContentRate::Unknown)
        );
    }
}

/// A 30 fps game at 120 Hz where every other frame is an exact repeat. `duplicate` gives the strength of the
/// noisy duplicate of game frame `n`.
fn game_with_exact_repeats(new: f64, mut duplicate: impl FnMut(usize) -> f64) -> Vec<(f64, f32)> {
    (0..228)
        .flat_map(|n| [(new, 0.2), (0.0, 0.0), (duplicate(n), 0.0), (0.0, 0.0)])
        .collect()
}

/// Checks the frames after warm-up of a 30 fps game at 120 Hz: no real frame hidden, no rate but 30 or
/// `Unknown`. Returns how many read as 30.
fn game_30_in_120(name: &str, series: &[(f64, f32)], with_changed: bool) -> usize {
    let readings = &run_with(120, series, with_changed)[48..];
    let at_30 = count(readings, ContentRate::F30);
    let unknown = count(readings, ContentRate::Unknown);
    println!("{name}, changed {with_changed}: F30 {at_30}, Unknown {unknown}");
    assert_eq!(at_30 + unknown, readings.len(), "{name}: wrong rate");
    let real = readings
        .iter()
        .zip(&series[48..])
        .filter(|(_, f)| f.1 > 0.1);
    assert!(real.into_iter().all(|(r, _)| r.is_new), "{name}: hidden");
    at_30
}

#[test]
fn exact_repeats_with_jittered_noise_never_read_as_60() {
    for with_changed in [false, true] {
        let mut random = Random(17);
        let series = game_with_exact_repeats(NEW, |_| DUP_A * random.next(0.8, 1.3));
        // Noise that varies more than 1.5 times looks like weak motion, so part of it stays `Unknown`.
        assert!(game_30_in_120("jitter", &series, with_changed) > 0);
    }
}

#[test]
fn exact_repeats_with_an_unusual_duplicate_never_read_as_60() {
    for with_changed in [false, true] {
        let series = game_with_exact_repeats(NEW, |n| DUP_A * if n % 10 == 5 { 1.6 } else { 1.0 });
        assert_eq!(game_30_in_120("unusual", &series, with_changed), 864);
    }
}

#[test]
fn exact_repeats_with_implausible_noise_never_read_as_60() {
    for with_changed in [false, true] {
        let series = game_with_exact_repeats(MOVING, |_| 3.2 * 3.2 * GRID as f64);
        game_30_in_120("3.2 RMS", &series, with_changed);
    }
}

#[test]
fn exact_repeats_in_a_slow_game_never_read_as_60() {
    // Game frames held 4 or 6 refreshes in turn: no steady distance, and still not 60.
    let held: [(f64, f32); 10] = [
        (NEW, 0.2),
        (0.0, 0.0),
        (DUP_A, 0.0),
        (0.0, 0.0),
        (NEW, 0.2),
        (0.0, 0.0),
        (DUP_A, 0.0),
        (0.0, 0.0),
        (DUP_B, 0.0),
        (0.0, 0.0),
    ];
    let series: Vec<_> = held.into_iter().cycle().take(912).collect();
    for with_changed in [false, true] {
        game_30_in_120("slow", &series, with_changed);
    }
}

/// A game of 30 fps at 1080p120, as the card gives it: four frames for each picture, and three or five now and then. Neither
/// may a new picture be hidden for that, nor the game be taken for another one for long.
#[test]
fn a_picture_that_stays_for_three_or_five_frames_changes_nothing() {
    for (name, odd) in [
        ("one in ten", 10),
        ("one in twenty", 20),
        ("one in four", 4),
    ] {
        for exact in [false, true] {
            for with_changed in [false, true] {
                let mut random = Random(5);
                let mut series = Vec::new();
                for picture in 0..600 {
                    let length = match picture % (2 * odd) {
                        i if i == odd / 2 => 3,
                        i if i == odd + odd / 2 => 5,
                        _ => 4,
                    };
                    series.push((MOVING * random.next(0.2, 1.5), 0.2));
                    for repeat in 1..length {
                        let noise = DUP_A * random.next(0.9, 1.1);
                        let is_exact = exact && repeat % 2 == 1;
                        series.push((if is_exact { 0.0 } else { noise }, 0.0));
                    }
                }
                let readings = &run_with(120, &series, with_changed)[48..];
                let at_30 = count(readings, ContentRate::F30) as f64 / readings.len() as f64;
                let frames = || readings.iter().zip(&series[48..]);
                let hidden = frames().filter(|(r, f)| f.1 > 0.1 && !r.is_new).count();
                let doubled = frames().filter(|(r, f)| f.1 < 0.1 && r.is_new).count();
                println!(
                    "{name}, exact {exact}, changed {with_changed}: {:.1} % at 30, {hidden} hidden, {doubled} doubled of {}",
                    at_30 * 100.0,
                    readings.len()
                );
                assert_eq!(hidden, 0, "{name}");
            }
        }
    }
}

/// A card loses one frame in 60 or so on its way. If it was a new picture the next one shows it, one frame later, and if it was a
/// repeat the next picture comes one frame sooner. Neither may hide a picture or look like another game.
#[test]
fn a_frame_that_never_came_changes_nothing() {
    for (hz, frames, rate) in [
        (60, 2, ContentRate::F30),
        (60, 1, ContentRate::F60),
        (120, 4, ContentRate::F30),
        (120, 2, ContentRate::F60),
    ] {
        for exact in [false, true] {
            for with_changed in [false, true] {
                let mut random = Random(9);
                let mut series = Vec::new();
                // The motion of a picture that was lost, which the next frame has then.
                let mut missed = None;
                for i in 0..60 * hz as usize {
                    let new = (i % frames == 0).then(|| MOVING * random.next(0.2, 1.5));
                    let noise = DUP_A * random.next(0.9, 1.1);
                    if i % 59 == 58 {
                        missed = new.or(missed);
                        continue;
                    }
                    series.push(match new.or(missed.take()) {
                        Some(motion) => (motion, 0.2),
                        None => (if exact { 0.0 } else { noise }, 0.0),
                    });
                }
                let readings = &run_with(hz, &series, with_changed)[48..];
                let what = format!("{hz} Hz, {rate:?}, exact {exact}, changed {with_changed}");
                let frames = || readings.iter().zip(&series[48..]);
                let hidden = frames().filter(|(r, f)| f.1 > 0.1 && !r.is_new).count();
                // Nothing but motion and exact repeats, without a word about how many points moved, may as well be a card with
                // noise: then no rate is named. The app always knows how many.
                let unsure = exact && !with_changed;
                let is_other =
                    |r: &&Reading| r.rate != rate && !(unsure && r.rate == ContentRate::Unknown);
                let other = readings.iter().filter(is_other).count();
                println!(
                    "{what}: {hidden} hidden, {other} at another rate of {}",
                    readings.len()
                );
                assert_eq!((hidden, other), (0, 0), "{what}");
            }
        }
    }
}

#[test]
fn slow_fade_without_changed_points_is_still_a_game() {
    // No point moves more than 3 levels, so the fraction says nothing and the strength decides.
    let series: Vec<_> = [(NEW, 0.0), (DUP_A, 0.0)]
        .into_iter()
        .cycle()
        .take(240)
        .collect();
    let readings = run_with(60, &series, true);
    for (i, r) in readings.iter().enumerate().skip(24) {
        assert_eq!((r.rate, r.is_new), (ContentRate::F30, i % 2 == 0));
    }
}

#[test]
fn noise_in_the_changed_fraction_keeps_the_rate() {
    // One duplicate in four changes 0.6% of the points.
    let series: Vec<_> = (0..480)
        .map(|i| match i % 8 {
            1 => (DUP_A, 0.006),
            3 | 5 | 7 => (DUP_A, 0.0),
            _ => (NEW, 0.2),
        })
        .collect();
    let readings = run_with(60, &series, true);
    for (i, r) in readings.iter().enumerate().skip(24) {
        assert_eq!(r.rate, ContentRate::F30, "frame {i}");
        // In doubt the noisy duplicate passes as new.
        assert_eq!(r.is_new, matches!(i % 8, 0 | 1 | 2 | 4 | 6), "frame {i}");
    }
}

#[test]
fn noiseless_duplicates_with_varying_motion_are_recognized() {
    let mut random = Random(13);
    // Steady motion, motion that swells 40 times and fades again every 2 s, and unrelated frames.
    let steady: Vec<_> = (0..600).map(|_| random.next(0.8, 1.2)).collect();
    let swelling: Vec<_> = (0..600)
        .map(|n| {
            let phase = f64::from(n) / 60.0 * std::f64::consts::TAU;
            40f64.powf(0.5 - 0.5 * phase.cos()) * random.next(0.9, 1.1)
        })
        .collect();
    let unrelated: Vec<_> = (0..600).map(|_| random.next(1.0, 40.0)).collect();
    // Strengths that vary alone could also be noisy duplicates. It takes `changed` to tell, and without it
    // only steady motion is named.
    for (name, factors, changed, percent) in [
        ("steady", &steady, None, 98),
        ("steady, small area", &steady, Some(0.01), 98),
        ("steady", &steady, Some(0.2), 98),
        ("swelling", &swelling, None, 0),
        ("swelling", &swelling, Some(0.2), 98),
        ("unrelated", &unrelated, None, 0),
        ("unrelated", &unrelated, Some(0.2), 98),
    ] {
        let mut cadence = Cadence::new(60, GRID);
        let readings: Vec<_> = factors
            .iter()
            .flat_map(|f| [(NEW * f, changed), (0.0, changed.map(|_| 0.0))])
            .map(|(strength, changed)| cadence.read(Change { strength, changed }))
            .skip(60)
            .collect();
        let at_30 = count(&readings, ContentRate::F30);
        let unknown = count(&readings, ContentRate::Unknown);
        println!("noiseless {name}, changed {changed:?}: F30 {at_30}, Unknown {unknown}");
        assert!(at_30 * 100 >= readings.len() * percent, "{name}: {at_30}");
        assert_eq!(at_30 + unknown, readings.len(), "{name}: wrong rate");
        assert!(readings.iter().step_by(2).all(|r| r.is_new), "{name}");
    }
}

/// Every width of noise from narrow to four times, against weak and strong motion.
#[test]
fn exact_repeats_never_turn_noise_into_a_rate() {
    for new in [DUP_A * 1.2, DUP_A * 2.0, NEW, MOVING] {
        for (low, high) in [(0.97, 1.03), (0.8, 1.3), (0.7, 1.6), (0.5, 2.0)] {
            for with_changed in [false, true] {
                if new < DUP_A * 1.5 && !with_changed {
                    // Known limit: by strength this equals a noiseless card with slightly uneven motion.
                    continue;
                }
                let mut random = Random(7);
                let series = game_with_exact_repeats(new, |_| DUP_A * random.next(low, high));
                game_30_in_120(&format!("{new} {low}-{high}"), &series, with_changed);
            }
        }
    }
}

#[test]
fn still_image_with_exact_repeats_is_unknown() {
    let series: Vec<_> = [(DUP_A, 0.0), (0.0, 0.0)]
        .into_iter()
        .cycle()
        .take(240)
        .collect();
    for hz in [60, 120] {
        let readings = run_with(hz, &series, true);
        assert!(readings.iter().all(|r| r.rate == ContentRate::Unknown));
    }
}

#[test]
fn strong_alternating_motion_is_not_a_duplicate_pattern() {
    // 4.5 levels RMS is far above any duplicate noise, so both halves are real frames.
    let weak = 4.5 * 4.5 * GRID as f64;
    for (hz, rate) in [(60, ContentRate::F60), (120, ContentRate::F120)] {
        let readings = run(hz, cycle(&[weak * 2.0, weak], 480));
        assert!(readings.iter().all(|r| r.is_new), "{hz} Hz");
        assert!(readings[48..].iter().all(|r| r.rate == rate), "{hz} Hz");
    }
}

#[test]
fn alternating_motion_on_a_small_area_is_not_a_duplicate_pattern() {
    let series: Vec<_> = [(NEW * 2.0, 0.015), (NEW, 0.015)]
        .into_iter()
        .cycle()
        .take(480)
        .collect();
    for hz in [60, 120] {
        let readings = run_with(hz, &series, true);
        assert!(readings.iter().all(|r| r.is_new), "{hz} Hz");
        assert!(
            readings.iter().all(|r| r.rate == ContentRate::Unknown),
            "{hz} Hz"
        );
    }
}

#[test]
fn alternating_motion_between_exact_repeats_hides_no_real_frame() {
    // 60 fps in 120 Hz: the exact repeats change nothing, the frames between them all move as many points.
    let shown = [(NEW * 2.0, 0.015), (0.0, 0.0), (NEW, 0.015), (0.0, 0.0)];
    let series: Vec<_> = shown.into_iter().cycle().take(480).collect();
    let readings = run_with(120, &series, true);
    assert_eq!(count(&readings, ContentRate::F30), 0);
    let real = readings.iter().step_by(2);
    assert!(real.into_iter().all(|r| r.is_new));
}

#[test]
fn small_motion_in_a_game_is_still_a_game() {
    // Under 2% of the picture moves, but duplicates change clearly less than new frames.
    let series: Vec<_> = [(NEW, 0.015), (DUP_A, 0.003)]
        .into_iter()
        .cycle()
        .take(240)
        .collect();
    let readings = run_with(60, &series, true);
    for (i, r) in readings.iter().enumerate().skip(24) {
        assert_eq!((r.rate, r.is_new), (ContentRate::F30, i % 2 == 0));
    }
}

#[test]
fn still_image_is_unknown() {
    let mut random = Random(5);
    let still = |random: &mut Random| {
        let motion = random.next(140.0, 146.0).round();
        motion * motion
    };
    for hz in [60, 120] {
        let readings = run(hz, (0..200).map(|_| still(&mut random)));
        assert!(readings.iter().all(|r| r.rate == ContentRate::Unknown));
        assert!(readings.iter().all(|r| r.is_new));
    }
}

#[test]
fn still_image_after_a_game_is_unknown() {
    let mut cadence = Cadence::new(60, GRID);
    feed(&mut cadence, cycle(&[MOVING, DUP_A], 300));
    // The noise of another scene, 1.5 times higher per point than the one remembered from the game.
    let readings = feed(&mut cadence, cycle(&[DUP_A * 2.2, DUP_B * 2.2], 300));
    assert!(
        readings[60..]
            .iter()
            .all(|r| r.rate == ContentRate::Unknown)
    );
}

#[test]
fn warmup_passes_everything() {
    for hz in [60, 120] {
        let readings = run(hz, cycle(&[NEW, DUP_A], 12));
        assert!(readings.iter().all(|r| r.is_new));
        assert!(readings.iter().all(|r| r.rate == ContentRate::Unknown));
    }
}

// Changed fraction

#[test]
fn changed_fraction_separates_all_new_from_still() {
    for (changed, rate) in [(0.2, ContentRate::F60), (0.0, ContentRate::Unknown)] {
        for strength in [DUP_A, NEW, MOVING] {
            let mut cadence = Cadence::new(60, GRID);
            let mut last = None;
            for _ in 0..60 {
                let r = cadence.read(Change {
                    strength,
                    changed: Some(changed),
                });
                assert!(r.is_new);
                last = Some(r.rate);
            }
            assert_eq!(last, Some(rate), "changed {changed}, strength {strength}");
        }
    }
}

#[test]
fn changed_fraction_rescues_a_frame_on_the_noise_floor() {
    let mut cadence = Cadence::new(60, GRID);
    for i in 0..60 {
        let new = i % 2 == 0;
        cadence.read(Change {
            strength: if new { NEW } else { DUP_A },
            changed: Some(if new { 0.3 } else { 0.001 }),
        });
    }
    cadence.read(Change {
        strength: NEW,
        changed: Some(0.3),
    });
    let r = cadence.read(Change {
        strength: DUP_A,
        changed: Some(0.3),
    });
    assert_eq!((r.is_new, r.rate), (true, ContentRate::F30));
}

// Transitions

#[test]
fn menu_to_game_and_back() {
    for with_changed in [false, true] {
        let mut random = Random(3);
        let mut cadence = Cadence::new(60, GRID);
        for (phase, rate) in [ContentRate::F60, ContentRate::F30, ContentRate::F60]
            .into_iter()
            .enumerate()
        {
            let mut hidden = 0;
            for i in 0..600 {
                let new = rate == ContentRate::F60 || i % 2 == 0;
                let strength = if new {
                    MOVING * random.next(0.7, 1.4)
                } else {
                    DUP_A * random.next(0.97, 1.1)
                };
                let r = cadence.read(Change {
                    strength,
                    changed: with_changed.then_some(if new { 0.2 } else { 0.0 }),
                });
                hidden += usize::from(new && !r.is_new);
                assert!(
                    i < 60 || r.rate == rate,
                    "phase {phase}, frame {i}: {:?}",
                    r.rate
                );
            }
            assert!(hidden <= 1, "phase {phase}: {hidden} real frames hidden");
        }
    }
}

#[test]
fn game_to_weak_60_motion() {
    // 60 fps motion only 1.2 times as strong as the duplicates of the game before it.
    let mut series: Vec<_> = [(MOVING, 0.2), (DUP_A, 0.0)]
        .into_iter()
        .cycle()
        .take(300)
        .collect();
    series.extend([(DUP_A * 1.2, 0.015); 300]);
    let hidden = |with_changed| {
        run_with(60, &series, with_changed)[300..]
            .iter()
            .filter(|r| !r.is_new)
            .count()
    };
    assert_eq!(hidden(true), 0);
    // Known limit: strength alone cannot tell this from more duplicates until the pattern has run out.
    // The capture path always sends `changed`; only these recordings do without.
    assert_eq!(hidden(false), 4);
}

// Series adapted from the reference tests, on 60 and 120 Hz signals

/// A game that sends each frame `repeat` times. `late` lists the game frames held one refresh longer, and
/// `early` the ones cut one refresh short.
fn game(
    repeat: usize,
    frames: usize,
    floor: f64,
    motion: (f64, f64),
    late: &[usize],
    early: &[usize],
) -> Vec<(f64, bool)> {
    let mut random = Random(7);
    let mut series = Vec::new();
    for n in 0..frames {
        let length = repeat + usize::from(late.contains(&n)) - usize::from(early.contains(&n));
        for i in 0..length {
            let noise = floor * random.next(0.97, 1.03);
            let factor = if i == 0 {
                random.next(motion.0, motion.1)
            } else {
                1.0
            };
            series.push((noise * factor, i == 0));
        }
    }
    series
}

/// After the first second, how many frames missed the expected rate and how many were misjudged.
fn errors(hz: u32, rate: ContentRate, series: &[(f64, bool)]) -> (usize, usize) {
    let readings = run(hz, series.iter().map(|f| f.0));
    let settled = readings.iter().zip(series).skip(hz as usize);
    (
        settled.clone().filter(|(r, _)| r.rate != rate).count(),
        settled.filter(|(r, f)| r.is_new != f.1).count(),
    )
}

const SHAPES: [(u32, usize, ContentRate); 4] = [
    (60, 2, ContentRate::F30),
    (120, 2, ContentRate::F60),
    (120, 3, ContentRate::F40),
    (120, 4, ContentRate::F30),
];

#[test]
fn strong_and_weak_motion_have_no_errors() {
    for (hz, repeat, rate) in SHAPES {
        for motion in [(4.0, 120.0), (1.6, 2.5)] {
            let series = game(repeat, 300, 68_000.0, motion, &[], &[]);
            assert_eq!(errors(hz, rate, &series), (0, 0), "{hz} Hz, {repeat}x");
        }
    }
}

#[test]
fn late_and_early_frames_do_not_break_the_rate() {
    let late: Vec<_> = (22..300).step_by(20).collect();
    let early: Vec<_> = (27..300).step_by(20).collect();
    for (hz, repeat, rate) in SHAPES {
        let series = game(repeat, 300, 21_000.0, (180.0, 190.0), &late, &early);
        assert_eq!(errors(hz, rate, &series), (0, 0), "{hz} Hz, {repeat}x");
    }
}

#[test]
fn noisy_duplicate_after_a_new_frame_stays_a_duplicate() {
    for (hz, repeat, rate) in SHAPES {
        let mut series = game(repeat, 300, 21_000.0, (180.0, 190.0), &[], &[]);
        for n in (30..300).step_by(10) {
            series[n * repeat + 1].0 = 21_000.0 * 1.6;
        }
        assert_eq!(errors(hz, rate, &series), (0, 0), "{hz} Hz, {repeat}x");
    }
}

#[test]
fn random_60_motion_is_not_taken_for_a_game() {
    for hz in [60, 120] {
        for (scale, range) in [
            (1.0, (4.0, 120.0)),
            (30.0, (0.8, 1.2)),
            // Weak enough to pass for noise by strength.
            (3.0, (0.8, 1.2)),
        ] {
            let mut random = Random(9);
            let readings = run(
                hz,
                (0..60_000).map(|_| 68_000.0 * scale * random.next(range.0, range.1)),
            );
            let hidden = readings.iter().filter(|r| !r.is_new).count();
            let all_new = count(&readings, all_new_rate(hz));
            let slower = readings.len() - all_new - count(&readings, ContentRate::Unknown);
            println!(
                "{hz} Hz random {scale} x {range:?}: {hidden} hidden, {slower} at a lower rate"
            );
            assert!(slower * 2000 < readings.len());
            assert!(hidden * 5000 < readings.len(), "{hz} Hz: {hidden} hidden");
        }
    }
}

#[test]
fn scene_cut_with_other_noise_recovers() {
    for (hz, repeat, rate) in SHAPES {
        for (before, after) in [(68_000.0, 204_000.0), (204_000.0, 68_000.0)] {
            let mut series = game(repeat, 150, before, (4.0, 120.0), &[], &[]);
            let cut = series.len();
            series.extend(game(repeat, 150, after, (4.0, 120.0), &[], &[]));
            let readings = run(hz, series.iter().map(|f| f.0));
            let lost = readings[cut..].iter().filter(|r| r.rate != rate).count();
            let hidden = readings
                .iter()
                .zip(&series)
                .filter(|(r, f)| !r.is_new && f.1)
                .count();
            assert!(lost <= hz as usize / 2, "{hz} Hz, {repeat}x: lost {lost}");
            assert_eq!(hidden, 0, "{hz} Hz, {repeat}x");
        }
    }
}

#[test]
fn scene_that_calms_down_hides_nothing() {
    for (hz, repeat, _) in SHAPES {
        let mut series = game(repeat, 150, 68_000.0, (60.0, 120.0), &[], &[]);
        series.extend(game(repeat, 150, 68_000.0, (2.0, 4.0), &[], &[]));
        let readings = run(hz, series.iter().map(|f| f.0));
        assert!(readings.iter().zip(&series).all(|(r, f)| r.is_new || !f.1));
    }
}

// Override and scaling

#[test]
fn override_wins() {
    let series = cycle(&[NEW, DUP_A], 240);
    let auto = run(60, series.iter().copied());
    let mut cadence = Cadence::new(60, GRID);
    for (o, rate) in [
        (ContentOverride::F30, ContentRate::F30),
        (ContentOverride::F60, ContentRate::F60),
        (ContentOverride::F40, ContentRate::F40),
    ] {
        cadence.set_override(o);
        assert_eq!(cadence.read(change(NEW)).rate, rate);
    }
    let mut fast = Cadence::new(120, GRID);
    fast.set_override(ContentOverride::F120);
    assert_eq!(fast.read(change(NEW)).rate, ContentRate::F120);
    let mut cadence = Cadence::new(60, GRID);
    cadence.set_override(ContentOverride::F30);
    for (forced, auto) in feed(&mut cadence, series.iter().copied()).iter().zip(&auto) {
        assert_eq!(
            (forced.rate, forced.is_new),
            (ContentRate::F30, auto.is_new)
        );
    }
    cadence.set_override(ContentOverride::Auto);
    assert_eq!(cadence.read(change(NEW)).rate, ContentRate::F30);
}

/// Someone who wants 60 images on the screen may take this for the place to say so. Nothing would be generated for a game at
/// 30 then, and the app would say that the game runs at 60.
#[test]
fn a_rate_that_the_frames_speak_against_is_given_up() {
    use ContentRate::*;
    let sixty = vec![MOVING; 1_200];
    for (hz, forced, rate, pattern, real) in [
        (60, ContentOverride::F60, F60, &[NEW, DUP_A][..], F30),
        (60, ContentOverride::F40, F40, &[NEW, DUP_A], F30),
        (120, ContentOverride::F120, F120, &[NEW, DUP_A], F60),
        (
            120,
            ContentOverride::F60,
            F60,
            &[NEW, DUP_A, DUP_B, DUP_A],
            F30,
        ),
        (
            120,
            ContentOverride::F40,
            F40,
            &[NEW, DUP_A, DUP_B, DUP_A],
            F30,
        ),
    ] {
        let what = format!("{forced:?} in {hz}, really {real:?}");
        let mut cadence = Cadence::new(hz, GRID);
        cadence.set_override(forced);
        let frames = hz as usize;
        let got = feed(&mut cadence, cycle(pattern, 5 * frames));
        let until = got.iter().take_while(|r| r.rate == rate).count();
        // The rhythm needs a moment itself, and then it has to be steady for two seconds.
        assert!((2 * frames..3 * frames).contains(&until), "{what}: {until}");
        assert_eq!(count(&got[until..], real), got.len() - until, "{what}");
        // In a still picture nobody knows, and what was found out before still holds.
        let still = feed(&mut cadence, vec![DUP_A; 2 * frames]);
        assert_eq!(count(&still, rate), 0, "{what}");
        // Chosen while it is known already, it does not even begin.
        let mut cadence = Cadence::new(hz, GRID);
        feed(&mut cadence, cycle(pattern, 3 * frames));
        cadence.set_override(forced);
        let got = feed(&mut cadence, cycle(pattern, 5 * frames));
        assert_eq!(count(&got, real), got.len(), "{what}");
    }
    // Nor for a game that runs faster, or a menu: Smooth would delay everything for images that cannot be made.
    for (hz, forced, rate, real) in [
        (60, ContentOverride::F30, F30, F60),
        (60, ContentOverride::F40, F40, F60),
        (120, ContentOverride::F60, F60, F120),
    ] {
        let mut cadence = Cadence::new(hz, GRID);
        cadence.set_override(forced);
        let got = feed(&mut cadence, sixty.iter().copied());
        let until = got.iter().take_while(|r| r.rate == rate).count();
        assert!(until <= hz as usize / 2, "{forced:?} in {hz}: {until}");
        assert_eq!(count(&got[until..], real), got.len() - until, "{forced:?}");
        assert!(got.iter().all(|r| r.is_new));
        // In a still picture nobody knows.
        let still = feed(&mut cadence, vec![DUP_A; 2 * hz as usize]);
        assert_eq!(count(&still[hz as usize..], Unknown), hz as usize);
        // And back in the game it counts again.
        let game = feed(&mut cadence, cycle(&[NEW, DUP_A], hz as usize));
        assert_eq!(
            count(&game[hz as usize / 2..], rate),
            hz as usize / 2,
            "{forced:?}"
        );
    }
    // Once the game runs as fast as was chosen, that counts again, also while nobody can tell.
    let mut cadence = Cadence::new(60, GRID);
    cadence.set_override(ContentOverride::F60);
    feed(&mut cadence, cycle(&[NEW, DUP_A], 300));
    feed(&mut cadence, sixty.iter().copied().take(300));
    let still = feed(&mut cadence, vec![DUP_A; 120]);
    assert_eq!(count(&still, F60), still.len());
}

/// What the choice is for: repeats that differ too much from each other to be recognized without it.
#[test]
fn a_rate_by_hand_finds_repeats_that_nobody_recognizes() {
    use ContentRate::*;
    for (hz, distance, forced, rate) in [
        (60, 2, ContentOverride::F30, F30),
        (120, 2, ContentOverride::F60, F60),
        (120, 3, ContentOverride::F40, F40),
        (120, 4, ContentOverride::F30, F30),
    ] {
        let mut random = Random(5);
        let mut frames = Vec::new();
        // One in 127 is lost.
        for i in (0..2_400).filter(|i| i % 127 != 126) {
            let new = i % distance == 0;
            let strength = if new {
                random.next(0.5, 2.0) * MOVING
            } else {
                random.next(0.4, 3.0) * DUP_A
            };
            frames.push((strength, new));
        }
        let auto = run(hz, frames.iter().map(|f| f.0));
        assert!(
            count(&auto, rate) * 10 < auto.len(),
            "{hz}, {distance}: found anyway"
        );
        let mut cadence = Cadence::new(hz, GRID);
        cadence.set_override(forced);
        let got = feed(&mut cadence, frames.iter().map(|f| f.0));
        assert!(
            count(&got, rate) * 100 >= got.len() * 97,
            "{hz}, {distance}: {}",
            count(&got, rate)
        );
        let wrong = got.iter().zip(&frames).skip(hz as usize / 5);
        let hidden = wrong.clone().filter(|(r, f)| f.1 && !r.is_new).count();
        let doubled = wrong.filter(|(r, f)| !f.1 && r.is_new).count();
        println!(
            "{hz}, {distance}: {hidden} hidden and {doubled} doubled of {}",
            frames.len()
        );
        assert_eq!(hidden, 0, "{hz}, {distance}");
        assert!(doubled * 100 <= frames.len(), "{hz}, {distance}: {doubled}");
    }
}

/// Nothing of a recorded menu at 60 is hidden, and of a game at 30 no more than its repeats.
#[test]
fn a_rate_by_hand_hides_nothing_of_a_menu() {
    let forced = |series: Vec<f64>| {
        let mut cadence = Cadence::new(60, GRID);
        cadence.set_override(ContentOverride::F30);
        feed(&mut cadence, series)
    };
    assert!(forced(menu_60()).iter().all(|r| r.is_new));
    let (forced, auto) = (forced(game_30()), run(60, game_30()));
    let hidden = |r: &[Reading]| r.iter().filter(|r| !r.is_new).count();
    let in_a_row = |r: &[Reading]| {
        r.windows(2)
            .filter(|w| !w[0].is_new && !w[1].is_new)
            .count()
    };
    assert!(hidden(&forced) >= hidden(&auto));
    assert!(in_a_row(&forced) <= in_a_row(&auto));
}

/// With 120 chosen and a signal of 60 nothing was generated for 40 minutes of play, and at 60 images a second every
/// second frame would have been left out.
#[test]
fn a_rate_that_the_signal_cannot_carry_is_detected_instead() {
    let game = cycle(&[NEW, DUP_A], 240);
    let auto = run(60, game.iter().copied());
    assert_mostly_30("auto", &auto, 80);
    for (hz, forced, same) in [
        (60, ContentOverride::F120, true),
        (60, ContentOverride::F60, false),
        (50, ContentOverride::F60, true),
        (30, ContentOverride::F40, true),
        (30, ContentOverride::F30, false),
        (120, ContentOverride::F120, false),
    ] {
        let mut cadence = Cadence::new(hz, GRID);
        cadence.set_override(forced);
        let got = feed(&mut cadence, game.iter().copied());
        assert_eq!(
            got == run(hz, game.iter().copied()),
            same,
            "{forced:?} in {hz}"
        );
    }
}

#[test]
fn forced_40_in_60_finds_every_third_frame_repeated() {
    let forced = |series: Vec<f64>| {
        let mut cadence = Cadence::new(60, GRID);
        cadence.set_override(ContentOverride::F40);
        feed(&mut cadence, series)
    };
    for (first, dups) in [(0, [DUP_A, DUP_B]), (1, [DUP_B, DUP_A]), (2, [0.0, 0.0])] {
        let series: Vec<_> = (first..first + 300)
            .map(|i| if i % 3 == 2 { dups[i / 3 % 2] } else { NEW })
            .collect();
        for (i, r) in forced(series).iter().enumerate().skip(24) {
            assert_eq!(r.is_new, (first + i) % 3 != 2, "{first}: frame {i}");
        }
    }
    // Nothing is hidden when the game runs at 60 after all, or stands still, or shows no motion but noise.
    for series in [
        vec![MOVING; 300],
        vec![0.0; 300],
        cycle(&[DUP_A, DUP_B, DUP_A], 300),
    ] {
        assert!(forced(series).iter().all(|r| r.is_new));
    }
    // Nor for weak and strong motion in turn that has too few or too many weak frames.
    let weak = cycle(
        &[MOVING, MOVING, MOVING, MOVING, MOVING, MOVING, DUP_A],
        300,
    );
    assert!(forced(weak).iter().all(|r| r.is_new));
}

#[test]
fn exact_repeat_threshold_scales_with_the_grid() {
    let repeat = |grid, strength| Cadence::new(60, grid).read(change(strength)).exact_repeat;
    assert!(repeat(GRID, 49.0) && !repeat(GRID, 51.0));
    assert!(repeat(GRID * 2, 99.0) && !repeat(GRID * 2, 101.0));
}
