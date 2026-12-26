//! Pacing tests: the parts alone, and simulations of capture, processing and display.

use std::collections::VecDeque;

use b30_core::cadence::ContentRate;
use b30_core::pacer::{AdaptiveLead, Pacer, Schedule, Slot, Take, VblankClock};
use b30_core::plan::{GenPlan, stretched_phases};
use b30_core::settings::{FrameGenMode, OutputFps};

const MS: u64 = 1_000_000;
/// By how much a miss raises the lead.
const STEP: i64 = 500_000;
const HZ_120: f64 = 1e9 / 120.0;
const HZ_60: f64 = 1e9 / 60.0;
/// 60000/1001 frames per second.
const NTSC: f64 = 1e9 * 1001.0 / 60_000.0;

fn smooth(rate: ContentRate, output: OutputFps) -> GenPlan {
    GenPlan::new(FrameGenMode::Smooth, rate, output, 120)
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

// Queue

#[test]
fn images_come_out_at_their_slot() {
    let mut p = Pacer::new();
    p.push("a", 5, true);
    p.push("b", 6, false);
    p.push("c", 8, true);
    let shown: Vec<_> = (4..=9).map(|slot| p.take(slot)).collect();
    use Take::*;
    assert_eq!(
        shown,
        [Repeat, New("a"), New("b"), Repeat, New("c"), Repeat]
    );
    assert_eq!((p.missed(), p.len(), p.is_empty()), (0, 0, true));
}

#[test]
fn late_generated_is_dropped_real_is_shown() {
    let mut p = Pacer::new();
    assert_eq!(p.take(5), Take::Repeat);
    p.push("gen", 4, false);
    assert_eq!(p.take(6), Take::Repeat);
    assert_eq!((p.missed(), p.len()), (1, 0));

    assert_eq!(p.take(7), Take::Repeat);
    p.push("gen", 6, false);
    p.push("real", 7, true);
    assert_eq!(p.take(8), Take::New("real"));
    assert_eq!((p.missed(), p.len()), (3, 0));
}

#[test]
fn only_images_pushed_up_to_a_slot_late_call_for_lead() {
    let mut p = Pacer::new();
    let mut lead = AdaptiveLead::new(8 * MS);
    let mut lead_after = |p: &mut Pacer<_>, image, slot, real| {
        p.push(image, slot, real);
        lead.on_refresh(p, 0);
        lead.lead_ns()
    };
    assert_eq!(lead_after(&mut p, "before the first refresh", 1, true), 0);
    assert_eq!(p.take(10), Take::New("before the first refresh"));
    assert_eq!(lead_after(&mut p, "two late", 9, false), 0);
    assert_eq!(lead_after(&mut p, "one late", 10, false), STEP);
    assert_eq!(lead_after(&mut p, "no slot of its own", 10, false), STEP);
    assert_eq!(lead_after(&mut p, "in time", 11, false), STEP);
    assert_eq!(p.missed(), 2);
}

#[test]
fn refreshes_the_display_skips_are_not_missed() {
    for skipped in [1, 4, 8, 12] {
        let mut p = Pacer::new();
        for slot in 1..=14 {
            p.push(slot, slot, slot % 2 == 0);
        }
        assert_eq!(p.take(1), Take::New(1));
        assert_ne!(p.take(2 + skipped), Take::Repeat);
        assert_eq!(p.missed(), 0, "{skipped} skipped");
    }
}

#[test]
fn late_real_frames_all_show_in_order_when_there_is_room() {
    // Direct at 60 fps: a frame two refreshes late arrives with its successor.
    let mut p = Pacer::new();
    assert_eq!(p.take(11), Take::Repeat);
    p.push(1, 10, true);
    p.push(2, 12, true);
    assert_eq!(p.take(12), Take::New(1));
    assert_eq!(p.take(13), Take::New(2));
    p.push(3, 14, true);
    assert_eq!(p.take(14), Take::New(3));
    assert_eq!(p.missed(), 1, "only the first frame came too late");
}

#[test]
fn lasting_crowding_drops_one_real_frame() {
    // At 120 fps there is no room to catch up, so the delay would stay one refresh longer for good.
    let mut p = Pacer::new();
    p.push(9, 10, true);
    let mut shown = Vec::new();
    for slot in 10..30 {
        p.push(slot, slot, true);
        match p.take(slot) {
            Take::New(n) => shown.push(n),
            Take::Repeat => panic!("nothing at {slot}"),
        }
    }
    assert!(shown.is_sorted());
    assert_eq!(shown.last(), Some(&29));
    assert_eq!((shown.len(), p.missed(), p.len()), (20, 0, 0));
}

#[test]
fn backlog_resyncs() {
    let mut p = Pacer::new();
    for slot in 1..=6 {
        p.push(slot, slot, slot % 2 == 0);
    }
    assert_eq!(p.take(6), Take::New(6));
    assert_eq!(p.len(), 0);

    // Two slots are not a backlog yet.
    p.push(10, 10, true);
    p.push(12, 12, true);
    assert_eq!(p.take(12), Take::New(10));
    assert_eq!(p.len(), 1);

    // A single frame is shown however late it is, and images still to come stay.
    p.reset();
    p.push(20, 20, true);
    p.push(31, 31, false);
    assert_eq!(p.take(30), Take::New(20));
    assert_eq!(p.take(31), Take::New(31));
}

#[test]
fn colliding_slots_favor_real_frames_and_keep_their_order() {
    let mut p = Pacer::new();
    p.push(1, 10, true);
    p.push(2, 10, false);
    p.push(3, 9, true);
    assert_eq!(p.len(), 2);
    assert_eq!(p.take(10), Take::New(1));
    assert_eq!(p.take(11), Take::New(3));
    assert_eq!(p.missed(), 0, "planned collisions are not missed slots");
    p.push(4, 12, false);
    p.push(5, 12, true);
    assert_eq!(p.take(12), Take::New(5));
}

#[test]
fn queue_is_bounded_and_keeps_the_newest_real_frame() {
    let mut p = Pacer::new();
    for slot in 0..10_000u64 {
        p.push(slot, slot, slot % 4 == 0);
    }
    assert!(p.len() <= 16, "{}", p.len());
    assert_eq!(p.take(20_000), Take::New(9_996));
    assert_eq!(p.len(), 0);
}

#[test]
fn reset_forgets_images_and_slots() {
    let mut p = Pacer::new();
    p.push(1, 1000, true);
    p.reset();
    assert_eq!(p.len(), 0);
    p.push(2, 3, false);
    assert_eq!(p.take(3), Take::New(2));
}

#[test]
fn sleep_or_occlusion_resets() {
    for (gap_ms, interrupted) in [(16, false), (249, false), (251, true), (60_000, true)] {
        let mut clock = VblankClock::new(120);
        let mut p = Pacer::new();
        assert!(!clock.tick(1_000 * MS));
        let resumed = 1_000 * MS + gap_ms * MS;
        // Capture goes on while the display is away.
        for k in 0..12 {
            let real = k % 4 == 3;
            p.push(k, clock.slot_at(resumed) + k - 6, real);
        }
        assert_eq!(clock.tick(resumed), interrupted, "{gap_ms} ms");
        if interrupted {
            p.resync();
            assert!(p.len() <= 1);
            let slot = clock.slot() + 10;
            assert_eq!(p.take(slot), Take::New(11), "the newest real frame");
        }
    }
}

#[test]
fn a_generated_image_finds_its_place_before_the_real_frame() {
    let mut p = Pacer::new();
    p.push("a", 4, true);
    assert_eq!(p.take(4), Take::New("a"));
    // The real frame does not wait for the images before it, nor they for each other.
    p.push("b", 8, true);
    assert_eq!(p.insert("3/4", 7.into(), 7), Ok(()));
    assert_eq!(p.insert("1/4", 5.into(), 5), Ok(()));
    let shown: Vec<_> = (5..=8).map(|slot| p.take(slot)).collect();
    use Take::*;
    assert_eq!(shown, [New("1/4"), Repeat, New("3/4"), New("b")]);
    assert_eq!(p.missed(), 0);
}

#[test]
fn an_image_that_is_finished_too_late_is_left_out() {
    let mut p = Pacer::new();
    let mut lead = AdaptiveLead::new(8 * MS);
    p.push("a", 4, true);
    assert_eq!(p.take(4), Take::New("a"));
    p.push("b", 8, true);
    assert_eq!(p.take(5), Take::Repeat);
    assert_eq!(p.take(6), Take::Repeat);
    assert!(p.insert("two late", 5.into(), 5).is_err());
    lead.on_refresh(&mut p, 0);
    assert_eq!((p.missed(), lead.lead_ns()), (1, 0));
    assert!(p.insert("excused", Slot::from(6).excused(), 6).is_err());
    lead.on_refresh(&mut p, 0);
    assert_eq!((p.missed(), lead.lead_ns()), (2, 0));
    assert!(p.insert("late", 6.into(), 6).is_err());
    lead.on_refresh(&mut p, 0);
    assert_eq!((p.missed(), lead.lead_ns()), (3, STEP));
    assert!(
        p.insert("in the slot of a real frame", 8.into(), 8)
            .is_err()
    );
    assert_eq!((p.missed(), p.len()), (3, 1));
    // One that was not even begun counts just the same.
    p.miss(5.into());
    p.miss(Slot::from(6).excused());
    lead.on_refresh(&mut p, 0);
    assert_eq!((p.missed(), lead.lead_ns()), (5, STEP));
    p.miss(6.into());
    lead.on_refresh(&mut p, 200 * MS);
    assert_eq!((p.missed(), lead.lead_ns()), (6, 2 * STEP));
}

/// With four refreshes for each frame of the game an image between two of them has two. When it comes too late for the first,
/// it is still what belongs on the screen at the second.
#[test]
fn a_late_image_is_shown_for_what_is_left_of_its_time() {
    let mut p = Pacer::new();
    let mut lead = AdaptiveLead::new(8 * MS);
    p.push("a", 4, true);
    assert_eq!(p.take(4), Take::New("a"));
    p.push("b", 8, true);
    assert_eq!(p.insert("in time", 6.into(), 7), Ok(()));
    assert_eq!(p.take(5), Take::Repeat);
    assert_eq!(p.take(6), Take::New("in time"));
    assert_eq!(p.take(7), Take::Repeat, "it stays by itself");
    assert_eq!(p.take(8), Take::New("b"));
    lead.on_refresh(&mut p, 0);
    assert_eq!((p.missed(), lead.lead_ns()), (0, 0));

    p.push("c", 12, true);
    assert_eq!(p.take(9), Take::Repeat);
    assert_eq!(p.take(10), Take::Repeat);
    assert_eq!(p.insert("late", 10.into(), 11), Ok(()));
    // The ones after it need more time all the same.
    lead.on_refresh(&mut p, 0);
    assert_eq!((p.missed(), lead.lead_ns()), (1, STEP));
    assert_eq!(p.take(11), Take::New("late"));
    assert_eq!(p.take(12), Take::New("c"));

    p.push("d", 16, true);
    for slot in 13..=15 {
        assert_eq!(p.take(slot), Take::Repeat);
    }
    assert!(p.insert("too late", 14.into(), 15).is_err());
    assert_eq!(p.take(16), Take::New("d"));
    assert_eq!((p.missed(), p.len()), (2, 0));
}

#[test]
fn an_image_outlasts_a_refresh_that_nobody_takes() {
    let mut p = Pacer::new();
    p.push("a", 4, true);
    assert_eq!(p.take(4), Take::New("a"));
    p.push("b", 8, true);
    p.insert("a refresh was skipped", 6.into(), 7).unwrap();
    assert_eq!(p.take(5), Take::Repeat);
    assert_eq!(p.take(7), Take::New("a refresh was skipped"));
    assert_eq!(p.take(8), Take::New("b"));
    p.push("c", 12, true);
    p.insert("two were", 10.into(), 11).unwrap();
    assert_eq!(p.take(12), Take::New("c"));
    assert_eq!((p.missed(), p.len()), (0, 0));
}

/// On a display with 240 Hz every image has two refreshes, and a real frame takes the place of the last one if that is missing.
#[test]
fn an_image_that_comes_after_its_real_frame_is_not_shown() {
    let mut p = Pacer::new();
    p.push("a", 8, true);
    assert_eq!(p.take(8), Take::New("a"));
    p.push_early("b", 16, 14);
    for slot in 9..=13 {
        assert_eq!(p.take(slot), Take::Repeat);
    }
    assert_eq!(p.take(14), Take::New("b"), "it is nearer than a");
    assert!(p.insert("3/4", 14.into(), 15).is_err());
    assert_eq!(p.take(15), Take::Repeat);
    assert_eq!(p.take(16), Take::Repeat);
}

#[test]
fn a_real_frame_takes_the_slots_nobody_fills() {
    let mut p = Pacer::new();
    p.push("a", 4, true);
    p.push_early("b", 8, 7);
    // Never before the frame ahead of it.
    assert_eq!(p.take(4), Take::New("a"));
    assert_eq!(p.take(5), Take::Repeat);
    assert_eq!(p.take(6), Take::Repeat);
    assert_eq!(p.take(7), Take::New("b"));
    assert!(p.insert("3/4", 7.into(), 7).is_err());
    assert_eq!(p.take(8), Take::Repeat);

    p.push_early("c", 12, 11);
    assert_eq!(p.insert("3/4", 11.into(), 11), Ok(()));
    assert_eq!(p.take(11), Take::New("3/4"));
    assert_eq!(p.take(12), Take::New("c"));
}

#[test]
fn inserting_keeps_the_queue_bounded() {
    let mut p = Pacer::new();
    for slot in 1..100u64 {
        p.push(slot * 2, slot * 2, true);
        let generated = p.insert(slot * 2 - 1, Slot::from(slot * 2 - 1), slot * 2 - 1);
        assert!(generated.is_ok() || p.len() == 16);
        assert!(p.len() <= 16, "{}", p.len());
    }
    assert_eq!(p.take(1_000), Take::New(198));
}

// Clock

#[test]
fn slot_is_the_next_refresh() {
    let mut c = VblankClock::new(120);
    for n in 1..=100u64 {
        let _ = c.tick(n * 8_333_333);
    }
    let (now, slot) = (100 * 8_333_333, c.slot());
    assert_eq!(c.slot_at(now), slot);
    assert_eq!(c.slot_at(now + 1), slot + 1);
    assert_eq!(c.slot_at(now + 8_333_333), slot + 1);
    assert_eq!(c.slot_at(now + 8_333_334), slot + 2);
    assert_eq!(c.slot_at(now - 1), slot);
    assert_eq!(c.slot_at(now - 8_333_333), slot - 1);
    // A refresh without a tick still counts, a tick that goes back does not.
    let _ = c.tick(now + 2 * 8_333_333 + 40_000);
    assert_eq!((c.slot(), c.period_ns()), (slot + 2, 8_333_333));
    let _ = c.tick(now);
    assert_eq!(c.slot(), slot + 2);
}

#[test]
fn display_60hz_switch() {
    let mut c = VblankClock::new(120);
    let mut random = Random(3);
    let mut now = 5_000.0 * MS as f64;
    for (period, first) in [(HZ_120, true), (HZ_60, false), (HZ_120, false)] {
        let mut needed = None;
        for tick in 1..=200 {
            now += period;
            let before = c.slot();
            let _ = c.tick((now + random.next(-50_000.0, 50_000.0)) as u64);
            assert!(first && tick == 1 || c.slot() > before);
            let right = (c.period_ns() as f64 - period).abs() < 100_000.0;
            match needed {
                None if right => needed = Some(tick),
                Some(at) => assert!(right, "left the period {at} -> {tick}"),
                None => {}
            }
        }
        println!("to {:.2} ms in {needed:?} ticks", period / 1e6);
        assert!(needed.is_some_and(|n| n <= 10));
    }
}

// Lead

/// One refresh after the other for so many seconds, each image finished after as long as `took` says.
fn lead_after(
    lead: &mut AdaptiveLead,
    now: &mut u64,
    seconds: u64,
    took: impl Fn(u64) -> i64,
) -> i64 {
    let mut p = Pacer::<()>::new();
    for i in 0..seconds * 120 {
        *now += 8_333_333;
        if i % 2 == 0 {
            lead.finished(took(i / 2));
        }
        lead.on_refresh(&mut p, *now);
    }
    lead.lead_ns()
}

#[test]
fn a_period_that_is_measured_anew_does_not_forget_the_lead() {
    let mut lead = AdaptiveLead::new(8_333_333);
    let mut pacer = Pacer::<u32>::new();
    let mut now = 1_000 * MS;
    for i in 0..1200_u64 {
        now += 8_333_333;
        // Times of refreshes are never exactly even.
        lead.set_slot_ns(8_333_000 + i % 7 * 100);
        if i.is_multiple_of(2) {
            lead.finished(10_000_000);
        }
        lead.on_refresh(&mut pacer, now);
    }
    let ns = lead.lead_ns();
    assert!((1_300_000..=2_100_000).contains(&ns), "{ns}");
}

#[test]
fn the_lead_is_what_nearly_all_images_need() {
    const US: i64 = 1_000;
    let mut lead = AdaptiveLead::new(8_333_333);
    let mut now = 1_000 * MS;
    // One in 40 takes 30 ms: more lead for all would not be worth it.
    let slow = |i: u64| {
        if i.is_multiple_of(40) {
            30_000 * US
        } else {
            8_800 * US
        }
    };
    let ns = lead_after(&mut lead, &mut now, 5, slow);
    assert!((ns - 567 * US).abs() <= 250 * US, "{ns}");
    // Quicker than a refresh: the plan's delay can be cut.
    let ns = lead_after(&mut lead, &mut now, 10, |_| 6_000 * US);
    assert!((ns + 2_233 * US).abs() <= 250 * US, "{ns}");
    // Never more than a refresh.
    let ns = lead_after(&mut lead, &mut now, 10, |_| 40_000 * US);
    assert_eq!(ns, 8_333_333);
    lead.set_slot_ns(4 * MS);
    assert_eq!(lead.lead_ns(), 4_000_000);
}

#[test]
fn one_disturbance_costs_delay_for_a_moment_only() {
    let mut lead = AdaptiveLead::new(8_333_333);
    let mut now = 1_000 * MS;
    let before = lead_after(&mut lead, &mut now, 5, |_| 8_800_000);
    // Five images in a row are late, and what they needed goes into the measurement as well.
    let mut p = Pacer::new();
    p.push("a", 1, true);
    assert_eq!(p.take(1), Take::New("a"));
    for _ in 0..5 {
        p.miss(1.into());
        lead.finished(12_000_000);
        now += 8_333_333;
        lead.on_refresh(&mut p, now);
    }
    let raised = lead.lead_ns() - before;
    assert!((250_000..=1_000_000).contains(&raised), "{raised}");
    let after = lead_after(&mut lead, &mut now, 3, |_| 8_800_000);
    assert!(after <= before + 250_000, "{before} {after}");
}

/// In play the GPU goes to its lowest clock for a second or two, every 24 s or so, and nearly all images of that time need more.
#[test]
fn the_lead_follows_a_slow_moment_at_once_and_comes_back() {
    let mut lead = AdaptiveLead::new(8_333_333);
    let mut now = 1_000 * MS;
    let before = lead_after(&mut lead, &mut now, 20, |_| 6_000_000);
    assert!((before + 2_233_000).abs() <= 250_000, "{before}");
    let mut p = Pacer::new();
    p.push("a", 1, true);
    assert_eq!(p.take(1), Take::New("a"));
    // The images of a game with 30 fps. That each of a slow moment is late is no reason to be careful when it is over.
    let mut images = |count: usize, took_ns: i64, late: bool| {
        let mut most = 0;
        for _ in 0..count {
            if late {
                p.miss(1.into());
            }
            lead.finished(took_ns);
            let start = lead.lead_ns();
            for _ in 0..4 {
                now += 8_333_333;
                lead.on_refresh(&mut p, now);
            }
            most = most.max((lead.lead_ns() - start).abs());
        }
        (lead.lead_ns(), most)
    };
    // Within a third of a second, in steps that move no frame by more than a refresh.
    let (slow, step) = images(10, 15_000_000, true);
    assert!((slow - 6_767_000).abs() <= 250_000, "{slow}");
    assert!(step < 8_333_333, "{step}");
    let (still, _) = images(40, 15_000_000, true);
    assert!((still - 6_767_000).abs() <= 250_000, "{still}");
    let (after, step) = images(20, 6_000_000, false);
    assert!((after - before).abs() <= 250_000, "{before} {after}");
    assert!(step < 8_333_333, "{step}");
}

/// The way back takes a second if it was a long one. That does not make more of the moment than it was: the real ones last for up to
/// 2.3 s, which is 69 images of a game with 30 fps.
#[test]
fn after_a_slow_moment_the_delay_is_what_it_was_however_long_it_took() {
    for count in [40, 60, 69, 80] {
        let mut lead = AdaptiveLead::new(8_333_333);
        lead.set_room(4);
        let mut p = Pacer::<()>::new();
        let mut now = 1_000 * MS;
        let mut images = |count: usize, took_ns: i64| {
            for _ in 0..count {
                lead.finished(took_ns);
                for _ in 0..4 {
                    now += 8_333_333;
                    lead.on_refresh(&mut p, now);
                }
            }
            lead.lead_ns()
        };
        let before = images(300, 2_000_000);
        assert!((before + 6_233_000).abs() <= 500_000, "{before}");
        assert_eq!(images(count, 18_000_000), 8_333_333, "{count}");
        for second in 1..=10 {
            let after = images(30, 2_000_000);
            let is_back = (after - before).abs() <= 500_000;
            assert!(is_back, "{count}: {before} {after} after {second} s");
        }
    }
}

/// Apple's engine has four refreshes in the plan, and may need little more than two.
#[test]
fn the_lead_takes_away_what_the_plan_has_too_much() {
    let mut lead = AdaptiveLead::new(8_333_333);
    lead.set_room(4);
    let mut now = 1_000 * MS;
    // Three seconds of images that are ready 15 ms before they have to be. It is there within a second of that.
    let after = lead_after(&mut lead, &mut now, 3, |_| -7_000_000);
    assert!((after + 15_233_000).abs() <= 500_000, "{after}");
    // Never more than what the plan has beyond one refresh.
    let after = lead_after(&mut lead, &mut now, 12, |_| -30_000_000);
    assert!((after + 3 * 8_333_333).abs() < 100, "{after}");
    // Another plan has less.
    lead.set_room(1);
    assert_eq!(lead.lead_ns(), -8_333_333);
}

/// What goes on for longer than a moment is how it is now, and is forgotten as slowly as always.
#[test]
fn a_slow_moment_that_does_not_end_is_none() {
    let mut lead = AdaptiveLead::new(8_333_333);
    let mut now = 1_000 * MS;
    lead_after(&mut lead, &mut now, 20, |_| 6_000_000);
    let slow = lead_after(&mut lead, &mut now, 5, |_| 12_000_000);
    assert!((slow - 3_767_000).abs() <= 250_000, "{slow}");
    let after = lead_after(&mut lead, &mut now, 1, |_| 6_000_000);
    assert!((after - slow).abs() <= 250_000, "{after}");
}

// Simulations

#[derive(Clone, Copy)]
struct Arrival {
    at: f64,
    /// Since the previous frame, as counted in frames of the signal.
    interval: f64,
}

struct Sim {
    plan: GenPlan,
    refresh: f64,
    processing: f64,
    nominal: f64,
    stretch: bool,
    /// Refreshes at which the display does not call.
    skipped: std::ops::Range<u32>,
}

#[derive(Default)]
struct Outcome {
    /// Slot and image of everything shown; the phase of a real frame is 1.
    shown: Vec<(u64, usize, f32)>,
    /// Refreshes from the arrival of a real frame to its slot.
    delays: Vec<f64>,
    missed: u64,
    lead_ns: i64,
    max_lead_ns: i64,
}

impl Outcome {
    fn real_frames(&self) -> Vec<usize> {
        let real = self.shown.iter().filter(|s| s.2 == 1.0);
        real.map(|s| s.1).collect()
    }

    fn generated(&self) -> usize {
        self.shown.iter().filter(|s| s.2 < 1.0).count()
    }

    /// (slot, refreshes since the image before) for every image that did not come after `even` refreshes.
    fn uneven(&self, even: u64) -> Vec<(u64, u64)> {
        let gaps = self.shown.windows(2).map(|w| (w[1].0, w[1].0 - w[0].0));
        gaps.filter(|g| g.1 != even).collect()
    }

    fn assert_no_real_frame_lost(&self) {
        let real = self.real_frames();
        assert!(!real.is_empty());
        assert!(real.windows(2).all(|w| w[1] == w[0] + 1), "lost or moved");
    }

    fn max_delay(&self) -> f64 {
        self.delays.iter().copied().fold(0.0, f64::max)
    }
}

impl Sim {
    fn new(plan: GenPlan, nominal: f64) -> Self {
        Self {
            plan,
            refresh: HZ_120,
            processing: 6.5e6,
            nominal,
            stretch: false,
            skipped: 0..0,
        }
    }

    fn run(&self, arrivals: &[Arrival]) -> Outcome {
        let mut clock = VblankClock::new((1e9 / self.refresh).round() as u32);
        let mut schedule = Schedule::new();
        let mut lead = AdaptiveLead::new(self.refresh as u64);
        let mut pacer = Pacer::new();
        let mut out = Outcome::default();
        let mut processing = VecDeque::new();
        let mut next = 0;
        let end = arrivals.last().unwrap().at + 2.0 * self.nominal;
        let mut refresh = 0;
        loop {
            refresh += 1;
            let vblank = f64::from(refresh) * self.refresh;
            if vblank > end {
                break;
            }
            while next < arrivals.len() && arrivals[next].at <= vblank {
                let a = arrivals[next];
                let phases = if self.stretch {
                    stretched_phases(&self.plan, a.interval as u64, self.nominal as u64)
                } else {
                    self.plan.phases().collect()
                };
                let real = self.plan.real_slot(schedule.place(
                    &clock,
                    a.at as u64,
                    lead.lead_ns(),
                    a.interval as u64,
                ));
                let count = phases.len() as u32;
                let ready = a.at + self.processing;
                let beat = schedule.beat_ns(&clock).unwrap() as f64;
                let first = real.number() + 1 - u64::from(self.plan.delay_refreshes);
                for (i, phase) in phases.into_iter().enumerate() {
                    let at = self.plan.generated_slot(real, i as u32, count);
                    let spare = (at.number() - first.min(at.number())) as f64 * self.refresh;
                    processing.push_back((ready, at, next, phase, ready - beat - spare));
                }
                processing.push_back((ready, real, next, 1.0, ready - beat + self.refresh));
                next += 1;
            }
            while processing.front().is_some_and(|p| p.0 <= vblank) {
                let (_, slot, frame, phase, took) = processing.pop_front().unwrap();
                // Without delay the real frame itself has to be finished for its slot.
                let counts = phase < 1.0 || self.plan.delay_refreshes == 0;
                if counts && !slot.held_up() {
                    lead.finished(took as i64);
                }
                pacer.push((frame, phase), slot, phase == 1.0);
            }
            if self.skipped.contains(&refresh) {
                continue;
            }
            assert!(!clock.tick(vblank as u64));
            if let Take::New((frame, phase)) = pacer.take(clock.slot()) {
                out.shown.push((clock.slot(), frame, phase));
                if phase == 1.0 {
                    let arrived = arrivals[frame].at;
                    out.delays.push((vblank - arrived) / self.refresh);
                }
            }
            lead.on_refresh(&mut pacer, vblank as u64);
            out.max_lead_ns = out.max_lead_ns.max(lead.lead_ns());
        }
        out.missed = pacer.missed();
        out.lead_ns = lead.lead_ns();
        out
    }
}

/// Frames at `interval` from `start`, each up to `jitter` early or late.
fn steady(interval: f64, seconds: f64, start: f64, jitter: f64, seed: u64) -> Vec<Arrival> {
    let mut random = Random(seed);
    (0..(seconds * 1e9 / interval) as usize)
        .map(|k| Arrival {
            at: start + k as f64 * interval + random.next(-jitter, jitter),
            interval,
        })
        .collect()
}

#[test]
fn even_spacing() {
    let plan = smooth(ContentRate::F30, OutputFps::F120).with_reserve(1);
    // Every phase between arrivals and refreshes, among them the ones right at a refresh.
    for phase in 0..32 {
        let start = 20e6 + HZ_120 * f64::from(phase) / 32.0;
        let arrivals = steady(4.0 * HZ_120, 60.0, start, 3e6, 11 + phase as u64);
        let out = Sim::new(plan, 4.0 * HZ_120).run(&arrivals);
        assert_eq!(out.missed, 0, "phase {phase}");
        out.assert_no_real_frame_lost();
        let uneven = out.uneven(1);
        // The lead may still take a step when it knows the jitter better, and moves the schedule at most once.
        assert!(uneven.len() <= 1, "{phase}: {uneven:?}");
        if phase % 8 == 0 {
            println!(
                "phase {phase}: {} images, {} uneven while settling, max delay {:.2} refreshes",
                out.shown.len(),
                uneven.len(),
                out.max_delay()
            );
        }
        assert!(out.max_delay() < 5.0 + 1.25 + 0.4);
    }
}

#[test]
fn ntsc_drift() {
    for (name, plan, processing, jitter) in [
        (
            "smooth",
            smooth(ContentRate::F60, OutputFps::F120),
            6.5e6,
            0.0,
        ),
        ("direct", smooth(ContentRate::F60, OutputFps::F60), 0.0, 0.0),
        (
            "smooth, 1 ms jitter",
            smooth(ContentRate::F60, OutputFps::F120),
            6.5e6,
            1e6,
        ),
        (
            "direct, 1 ms jitter",
            smooth(ContentRate::F60, OutputFps::F60),
            0.0,
            1e6,
        ),
    ] {
        let arrivals = steady(NTSC, 600.0, 20e6, jitter, 5);
        let mut sim = Sim::new(plan, HZ_60);
        sim.processing = processing;
        let arrivals: Vec<_> = arrivals
            .into_iter()
            .map(|a| Arrival {
                interval: HZ_60,
                ..a
            })
            .collect();
        let out = sim.run(&arrivals);
        out.assert_no_real_frame_lost();
        assert_eq!(out.real_frames().len(), arrivals.len());
        let even = u64::from(plan.refreshes_per_image);
        let uneven = out.uneven(even);
        let closest = uneven.windows(2).map(|w| w[1].0 - w[0].0).min().unwrap();
        println!(
            "{name}: {} uneven in 600 s, closest {:.2} s apart, missed {}, lead {} us, max delay {:.2}",
            uneven.len(),
            closest as f64 / 120.0,
            out.missed,
            out.lead_ns / 1000,
            out.max_delay()
        );
        assert!(uneven.len() <= 75, "{name}: {}", uneven.len());
        if jitter == 0.0 {
            assert!(uneven.iter().all(|u| u.1 == even + 1), "{uneven:?}");
            assert!(closest >= 8 * 120, "{closest}");
        }
    }
}

#[test]
fn source_faster_than_the_display_drops_only_what_it_must() {
    // 60.06 fps gains 0.12 refreshes per second. At 60 fps there is room to shorten a gap instead.
    let arrivals = steady(1e9 / 60.06, 600.0, 20e6, 0.0, 5);
    let out = Sim::new(smooth(ContentRate::F60, OutputFps::F120), HZ_60).run(&arrivals);
    out.assert_no_real_frame_lost();
    assert!(out.max_delay() < 2.0 + 1.25 + 1.0, "{}", out.max_delay());
    // At 120 fps one frame per 8.3 s has no refresh left.
    let arrivals = steady(1e9 / 120.12, 600.0, 20e6, 0.0, 5);
    let mut sim = Sim::new(smooth(ContentRate::F120, OutputFps::F120), HZ_120);
    sim.processing = 0.0;
    let out = sim.run(&arrivals);
    let real = out.real_frames();
    let lost = arrivals.len() - real.len();
    println!("120.12 fps: {lost} lost, max delay {:.2}", out.max_delay());
    assert!(real.is_sorted());
    assert!((70..=75).contains(&lost), "{lost}");
    assert!(out.max_delay() < 2.3, "{}", out.max_delay());
}

#[test]
fn usb_burst_does_not_reset() {
    for (name, output, processing) in [
        ("smooth", OutputFps::F120, 6.5e6),
        ("direct", OutputFps::F60, 0.0),
    ] {
        let plan = smooth(ContentRate::F60, output);
        let even = u64::from(plan.refreshes_per_image);
        for phase in 0..16 {
            let start = 20e6 + HZ_120 * (f64::from(phase) + 0.5) / 16.0;
            let mut arrivals = steady(HZ_60, 4.0, start, 0.0, 1);
            // Frame 120 arrives 33 ms after frame 119, together with frame 121.
            arrivals[120].at = arrivals[121].at - 1.0;
            let mut sim = Sim::new(plan, HZ_60);
            sim.processing = processing;
            let out = sim.run(&arrivals);
            out.assert_no_real_frame_lost();

            let slot_of = |frame| {
                out.shown
                    .iter()
                    .find(|s| s.1 == frame && s.2 == 1.0)
                    .unwrap()
                    .0
            };
            let burst = slot_of(119);
            let uneven = out.uneven(even);
            if phase == 0 {
                println!("{name}: {uneven:?} after slot {burst}");
            }
            assert!(
                uneven.iter().all(|u| (burst..=burst + 12).contains(&u.0)),
                "{name} {phase}: {uneven:?} after slot {burst}"
            );
            // The frames afterwards are where they would have been without the burst.
            assert_eq!(slot_of(130) - burst, 22, "{name} {phase}");
            // No more than the margin it always keeps.
            assert!(out.max_lead_ns <= 250_000, "{name} {phase}");
        }
    }
}

#[test]
fn skipped_refreshes_add_no_delay() {
    let plan = smooth(ContentRate::F60, OutputFps::F120);
    let arrivals = steady(HZ_60, 6.0, 21e6, 0.0, 1);
    for skipped in [1, 4, 8, 12] {
        let mut sim = Sim::new(plan, HZ_60);
        sim.skipped = 300..300 + skipped;
        let out = sim.run(&arrivals);
        assert_eq!((out.missed, out.max_lead_ns), (0, 0), "{skipped} skipped");
        assert!((out.delays.last().unwrap() - out.delays[60]).abs() < 0.01);
        assert!((2.0..3.0).contains(&out.delays[60]), "two and the wait");
        let uneven = out.uneven(1);
        assert_eq!(uneven.len(), 1, "{skipped} skipped: {uneven:?}");
    }
}

#[test]
fn slow_processing_raises_the_lead_until_it_fits() {
    // 9 ms do not fit into the one refresh the plan has for it.
    let arrivals = steady(HZ_60, 20.0, 21e6, 0.0, 1);
    for phase in 0..16 {
        let start = 20e6 + HZ_120 * (f64::from(phase) + 0.5) / 16.0;
        let arrivals: Vec<_> = arrivals
            .iter()
            .map(|a| Arrival {
                at: a.at - 21e6 + start,
                ..*a
            })
            .collect();
        let mut sim = Sim::new(smooth(ContentRate::F60, OutputFps::F120), HZ_60);
        sim.processing = 9e6;
        let out = sim.run(&arrivals);
        out.assert_no_real_frame_lost();
        assert!(out.missed <= 5, "{phase}: {} missed", out.missed);
        assert!(out.max_lead_ns <= 2_000_000, "{phase}: {}", out.max_lead_ns);
    }
}

/// The lowest percentage of generated images shown and the highest lead for arrivals that alternate, over 16
/// phases that each begin with either kind of arrival.
fn alternating(sim: &Sim, arrival: impl Fn(u32) -> f64) -> (f64, i64) {
    let (mut worst, mut max_lead) = (f64::INFINITY, 0);
    for (phase, first) in (0..32).map(|i| (i / 2, i % 2)) {
        let start = 40e6 + sim.refresh * (f64::from(phase) + 0.5) / 16.0;
        let arrivals: Vec<_> = (first..first + 1200)
            .map(|k| Arrival {
                at: start + arrival(k),
                interval: sim.nominal,
            })
            .collect();
        let out = sim.run(&arrivals);
        out.assert_no_real_frame_lost();
        let generated = arrivals.len() * (sim.plan.factor as usize - 1);
        worst = worst.min(out.generated() as f64 * 100.0 / generated as f64);
        max_lead = max_lead.max(out.max_lead_ns);
    }
    (worst, max_lead)
}

#[test]
fn forced_40_fps_on_a_60_hz_signal_shows_its_images() {
    // The signal shows the frames after one and two of its own in turn.
    for processing in [6.5e6, 9e6, 12e6] {
        let mut sim = Sim::new(smooth(ContentRate::F40, OutputFps::F120), 25e6);
        sim.processing = processing;
        let (worst, lead) = alternating(&sim, |k| f64::from(k * 3 / 2) * HZ_60);
        println!("40 in 60, {processing:.1e} ns: {worst:.2}% at worst, lead {lead} ns");
        assert!(worst >= 98.0, "{processing}: {worst:.2}% shown");
    }
}

#[test]
fn alternating_jitter_at_240_hz_raises_the_lead() {
    let refresh = HZ_120 / 2.0;
    let plan = GenPlan::new(FrameGenMode::Smooth, ContentRate::F60, OutputFps::F120, 240);
    for (jitter, processing) in [
        (1.6e6, 3e6),
        (2.5e6, 3e6),
        (3.5e6, 3e6),
        (1.6e6, 6.0e6),
        (3.5e6, 6.5e6),
    ] {
        let mut sim = Sim::new(plan, HZ_60);
        sim.refresh = refresh;
        sim.processing = processing;
        let (worst, lead) = alternating(&sim, |k| {
            f64::from(k) * HZ_60 + if k % 2 == 0 { jitter } else { -jitter }
        });
        println!("+-{jitter:.1e}, {processing:.1e} ns: {worst:.2}% at worst, lead {lead} ns");
        // One refresh to process and at most one of lead.
        if jitter + processing < 2.0 * refresh {
            assert!(worst >= 98.0, "{jitter} {processing}: {worst:.2}% shown");
        } else {
            assert_eq!(lead, refresh as i64);
        }
    }
}

#[test]
fn processing_slower_than_a_refresh_raises_the_lead_to_its_maximum() {
    // 17 ms take 2.04 refreshes: one for processing, one of lead, and the rest of the last one.
    let plan = smooth(ContentRate::F60, OutputFps::F120);
    let mut highest = 0;
    for phase in 0..32 {
        let start = 20e6 + HZ_120 * f64::from(phase) / 32.0;
        let arrivals = steady(HZ_60, 40.0, start, 0.0, 1);
        let mut sim = Sim::new(plan, HZ_60);
        sim.processing = 17e6;
        let out = sim.run(&arrivals);
        out.assert_no_real_frame_lost();
        highest = highest.max(out.max_lead_ns);
        // How far the arrivals lie before a refresh, in refreshes. That time helps as well.
        let before = 1.0 - (start / HZ_120).fract();
        let shown = out.generated() as f64 * 100.0 / arrivals.len() as f64;
        println!(
            "17 ms, {before:.2} before a refresh: {shown:.2}%, lead {} us",
            out.max_lead_ns / 1000
        );
        if before % 1.0 > 0.05 {
            assert!(shown >= 98.0, "{before}: {shown:.2}% shown");
        } else {
            assert_eq!(out.max_lead_ns, HZ_120 as i64);
        }
    }
    assert_eq!(highest, HZ_120 as i64);
}

#[test]
fn held_up_frames_are_excused_only_now_and_then() {
    let mut clock = VblankClock::new(120);
    assert!(!clock.tick(1_000 * MS));
    let mut schedule = Schedule::new();
    let mut place = |frame: u64, late: bool| {
        let arrival = 1_001 * MS + frame * 16_666_667 + u64::from(late) * 15 * MS;
        schedule.place(&clock, arrival, 0, 16_666_667).held_up()
    };
    // One frame a second.
    for frame in 0..600 {
        let late = frame % 60 == 59;
        assert_eq!(place(frame, late), late, "{frame}");
    }
    // Every third frame: that is how this source arrives.
    let excused = (660..900).filter(|&f| place(f, f % 3 == 2)).count();
    assert_eq!(excused, 3);
}

#[test]
fn lasting_shift_is_followed() {
    // The game drops one 60 Hz tick and stays two refreshes later.
    let mut arrivals = steady(4.0 * HZ_120, 4.0, 21e6, 0.0, 1);
    for a in &mut arrivals[60..] {
        a.at += 2.0 * HZ_120;
    }
    let out = Sim::new(smooth(ContentRate::F30, OutputFps::F120), 4.0 * HZ_120).run(&arrivals);
    out.assert_no_real_frame_lost();
    let uneven = out.uneven(1);
    println!("shift: {uneven:?}");
    let first = uneven[0].0;
    assert!(uneven.iter().all(|u| u.0 <= first + 12), "{uneven:?}");
    let before = out.delays[40];
    assert!((out.delays.last().unwrap() - before).abs() < 0.01);
}

#[test]
fn pause_restarts_the_schedule() {
    let mut arrivals = steady(HZ_60, 3.0, 21e6, 0.0, 1);
    for a in &mut arrivals[60..] {
        a.at += 1.303e9;
    }
    let out = Sim::new(smooth(ContentRate::F60, OutputFps::F120), HZ_60).run(&arrivals);
    out.assert_no_real_frame_lost();
    assert!(out.uneven(1).len() <= 2, "{:?}", out.uneven(1));
    assert!(out.max_delay() < 3.3, "{}", out.max_delay());
}

#[test]
fn stutter_guard_fills_a_late_game_frame() {
    for (output, even) in [(OutputFps::F60, 2), (OutputFps::F120, 1)] {
        let mut arrivals = steady(4.0 * HZ_120, 4.0, 21e6, 0.0, 1);
        for a in &mut arrivals[60..] {
            a.at += 2.0 * HZ_120;
        }
        arrivals[60].interval = 6.0 * HZ_120;
        let plan = smooth(ContentRate::F30, output).with_stutter_guard();
        let mut sim = Sim::new(plan, 4.0 * HZ_120);
        sim.stretch = true;
        let out = sim.run(&arrivals);
        out.assert_no_real_frame_lost();
        assert_eq!((out.uneven(even), out.missed), (vec![], 0), "{output:?}");
        let phases: Vec<f32> = out
            .shown
            .iter()
            .filter(|s| s.1 == 60)
            .map(|s| s.2)
            .collect();
        assert_eq!(phases.len(), if even == 2 { 3 } else { 6 });
        assert_eq!(phases[0], 1.0 / phases.len() as f32);
    }
}

#[test]
fn uneven_content_on_a_60_hz_display_keeps_every_frame() {
    // 40 fps alternates between one and two refreshes.
    let plan = GenPlan::new(FrameGenMode::Smooth, ContentRate::F40, OutputFps::F60, 60);
    let arrivals = steady(25e6, 20.0, 21e6, 0.0, 1);
    let mut sim = Sim::new(plan, 25e6);
    sim.refresh = HZ_60;
    sim.processing = 0.0;
    let out = sim.run(&arrivals);
    out.assert_no_real_frame_lost();
    let gaps = out.shown.windows(2).map(|w| w[1].0 - w[0].0);
    assert!(gaps.into_iter().all(|g| g == 1 || g == 2));
    assert!(out.max_delay() < 2.3, "{}", out.max_delay());
}

#[test]
fn a_caller_that_is_held_up_is_not_a_slower_display() {
    const REFRESH: u64 = 8_333_333;
    let mut clock = VblankClock::new(120);
    let _ = clock.tick(1_000_000_000);
    let first = clock.slot();
    for i in 1..60 {
        clock.held_up();
        let _ = clock.tick(1_000_000_000 + i * 2 * REFRESH);
    }
    assert_eq!((clock.period_ns(), clock.slot() - first), (REFRESH, 118));
    // Without that it is one.
    for i in 60..120 {
        let _ = clock.tick(1_000_000_000 + i * 2 * REFRESH);
    }
    assert_eq!(clock.period_ns(), 2 * REFRESH);
}
