//! Generation plan tests. The recordings in `data/` are from GTAVI-FRAMEGEN-MACOS (MIT), see THIRD_PARTY.md.

use b30_core::cadence::{Cadence, Change, ContentRate};
use b30_core::plan::{Able, GenPlan, PlanInput, PlanSelector, stretched_images, stretched_phases};
use b30_core::settings::{FrameGenMode, OutputFps};

const MS: u64 = 1_000_000;

fn values(p: GenPlan) -> (u32, u32, u32, u32) {
    (
        p.factor,
        p.refreshes_per_image,
        p.delay_refreshes,
        p.keep_every,
    )
}

fn input(rate: ContentRate) -> PlanInput {
    PlanInput {
        mode: FrameGenMode::Smooth,
        rate,
        output: OutputFps::F120,
        display_hz: 120,
        reserve: 0,
        stutter_guard: false,
        able: Able::ALL,
    }
}

#[test]
fn plan_table_at_120_hz() {
    use ContentRate::*;
    use FrameGenMode::*;
    for (mode, rate, at_60, at_120) in [
        (Smooth, F30, (2, 2, 3, 1), (4, 1, 4, 1)),
        (Smooth, F40, (1, 3, 0, 1), (3, 1, 3, 1)),
        (Smooth, F60, (1, 2, 0, 1), (2, 1, 2, 1)),
        (Smooth, F120, (1, 2, 0, 2), (1, 1, 0, 1)),
        (Direct, F30, (1, 4, 0, 1), (1, 4, 0, 1)),
        (Direct, F60, (1, 2, 0, 1), (1, 2, 0, 1)),
        (Direct, F120, (1, 2, 0, 2), (1, 1, 0, 1)),
        (Smooth, Unknown, (1, 1, 0, 1), (1, 1, 0, 1)),
        (Direct, Unknown, (1, 1, 0, 1), (1, 1, 0, 1)),
    ] {
        for (output, expected) in [(OutputFps::F60, at_60), (OutputFps::F120, at_120)] {
            let plan = GenPlan::new(mode, rate, output, 120);
            assert_eq!(values(plan), expected, "{mode:?} {rate:?} {output:?}");
        }
    }
}

#[test]
fn plan_on_other_displays() {
    use ContentRate::*;
    for (hz, rate, expected) in [
        (60, F30, (2, 1, 2, 1)),
        (59, F30, (2, 1, 2, 1)),
        (60, F40, (1, 1, 0, 1)),
        (60, F60, (1, 1, 0, 1)),
        (60, F120, (1, 1, 0, 2)),
        (0, F60, (1, 1, 0, 1)),
    ] {
        for output in [OutputFps::F60, OutputFps::F120] {
            let plan = GenPlan::new(FrameGenMode::Smooth, rate, output, hz);
            assert_eq!(values(plan), expected, "{rate:?} at {hz} Hz, {output:?}");
        }
    }
    let plan = |rate, hz| {
        values(GenPlan::new(
            FrameGenMode::Smooth,
            rate,
            OutputFps::F120,
            hz,
        ))
    };
    assert_eq!(plan(F30, 119), (4, 1, 4, 1));
    assert_eq!(plan(F60, 240), (2, 2, 3, 1));
    assert_eq!(plan(F60, 144), (1, 2, 0, 1), "no even spacing at 144 Hz");
}

#[test]
fn phases_and_slots() {
    let plan = |rate| GenPlan::new(FrameGenMode::Smooth, rate, OutputFps::F120, 120);
    let phases: Vec<f32> = plan(ContentRate::F30).phases().collect();
    assert_eq!(phases, [0.25, 0.5, 0.75]);
    assert_eq!(plan(ContentRate::F120).phases().count(), 0);

    // The first generated image comes one refresh, for processing, after the arrival at slot 100.
    let p = plan(ContentRate::F30);
    let real = p.real_slot(100.into());
    let slots: Vec<u64> = (0..3)
        .map(|i| p.generated_slot(real, i, 3).number())
        .collect();
    assert_eq!((slots, real.number()), (vec![101, 102, 103], 104));
}

#[test]
fn reserve_and_stutter_guard_add_delay() {
    let plan = |rate, out| GenPlan::new(FrameGenMode::Smooth, rate, out, 120);
    let f30 = plan(ContentRate::F30, OutputFps::F120);
    assert_eq!(values(f30.with_reserve(2)), (4, 1, 6, 1));
    // Half a content frame, rounded up: 2 of 4, 1.5 of 3 and 1 of 2 refreshes.
    for (rate, out, delay) in [
        (ContentRate::F30, OutputFps::F120, 6),
        (ContentRate::F30, OutputFps::F60, 5),
        (ContentRate::F40, OutputFps::F120, 5),
        (ContentRate::F60, OutputFps::F120, 3),
        // Nothing is generated, so there is nothing to stretch.
        (ContentRate::F60, OutputFps::F60, 0),
    ] {
        let guarded = plan(rate, out).with_stutter_guard();
        assert_eq!(guarded.delay_refreshes, delay, "{rate:?} {out:?}");
        assert_eq!(guarded.with_stutter_guard(), guarded, "added only once");
    }
}

#[test]
fn late_game_frame_gets_extra_images() {
    let plan = GenPlan::new(FrameGenMode::Smooth, ContentRate::F30, OutputFps::F60, 120);
    // Without the delay of the guard the extra images would come too late.
    assert_eq!(stretched_phases(&plan, 50 * MS, 33_333_333), [0.5]);
    let plan = plan.with_stutter_guard();
    let phases = |ms_100: u64| stretched_phases(&plan, ms_100 * MS / 100, 33_333_333);
    assert_eq!(phases(5000), [1.0 / 3.0, 2.0 / 3.0]);
    assert_eq!(phases(3333), [0.5]);
    assert_eq!(phases(3600), [0.5], "jitter");
    assert_eq!(phases(1667), [0.5], "early");
    assert_eq!(phases(5833).len(), 2, "1.75 times is still stretched");
    assert_eq!(phases(5840), [0.5], "beyond 1.75 times is not");
    assert_eq!(stretched_phases(&plan, 50 * MS, 0), [0.5]);
    let direct = GenPlan::new(FrameGenMode::Direct, ContentRate::F30, OutputFps::F60, 120);
    let direct = direct.with_stutter_guard();
    assert!(stretched_phases(&direct, 50 * MS, 33_333_333).is_empty());
}

#[test]
fn new_rate_needs_one_second() {
    let mut s = PlanSelector::new();
    assert_eq!(s.update(input(ContentRate::F60), 0).factor, 1);
    assert_eq!(s.update(input(ContentRate::F60), 500 * MS).factor, 1);
    assert_eq!(s.update(input(ContentRate::F60), 999 * MS).factor, 1);
    assert_eq!(s.update(input(ContentRate::F60), 1000 * MS).factor, 2);
    // A blip of another rate starts nothing, and returning to it starts over.
    for (ms, rate, factor) in [
        (1100, ContentRate::F30, 2),
        (1500, ContentRate::F30, 2),
        (1900, ContentRate::F60, 2),
        (2000, ContentRate::F30, 2),
        (2400, ContentRate::F30, 2),
        (2800, ContentRate::F30, 2),
        (2999, ContentRate::F30, 2),
        (3000, ContentRate::F30, 4),
    ] {
        assert_eq!(s.update(input(rate), ms * MS).factor, factor, "{ms} ms");
    }
}

#[test]
fn user_changes_apply_at_once() {
    let mut s = PlanSelector::new();
    for ms in [0, 400, 800, 1200] {
        s.update(input(ContentRate::F30), ms * MS);
    }
    let mut i = input(ContentRate::Unknown);
    let mut at = |i: PlanInput| values(s.update(i, 1300 * MS));
    assert_eq!(at(i), (4, 1, 4, 1));
    i.output = OutputFps::F60;
    assert_eq!(at(i), (2, 2, 3, 1));
    i.reserve = 1;
    assert_eq!(at(i), (2, 2, 4, 1));
    i.stutter_guard = true;
    assert_eq!(at(i), (2, 2, 6, 1));
    i.display_hz = 60;
    assert_eq!(at(i), (2, 1, 4, 1));
    i.mode = FrameGenMode::Direct;
    assert_eq!(
        at(i),
        (1, 2, 1, 1),
        "whether it counts in Direct is up to the caller"
    );
}

#[test]
fn unknown_keeps_current_plan() {
    let mut s = PlanSelector::new();
    for ms in 0..=1000 {
        s.update(input(ContentRate::F30), ms * MS);
    }
    let plan = s.update(input(ContentRate::F30), 1000 * MS);
    assert_eq!(plan.factor, 4);
    // For less than four seconds, and as often as that happens if the rate is seen as long in between.
    for ms in 1000..20_000 {
        let rate = match ms % 8000 {
            1000..4900 => ContentRate::Unknown,
            _ => ContentRate::F30,
        };
        assert_eq!(s.update(input(rate), ms * MS), plan, "{ms} ms");
    }
    // One reading in three is `Unknown`, also when the second is over.
    for frame in 0..=70 {
        let rate = match frame % 3 {
            0 => ContentRate::Unknown,
            _ => ContentRate::F60,
        };
        let now = 20_000 * MS + frame * 16_666_667;
        let factor = s.update(input(rate), now).factor;
        // First seen in frame 1, and one second later is frame 61.
        assert_eq!(factor, if frame < 61 { 4 } else { 2 }, "frame {frame}");
    }
}

/// A menu, or a game that runs unevenly: nothing is generated, so there is nothing to wait for. In one evening of play that was
/// 127 of 690 seconds, with 87 ms of delay instead of 24.
#[test]
fn a_rate_that_stays_unknown_ends_the_plan() {
    // So many of ten readings still find the rate. When the plan ends, after how many tenths of a second.
    for (known, ends) in [
        (0, Some(40)),
        (1, Some(50)),
        (3, Some(100)),
        (5, None),
        (7, None),
    ] {
        let mut s = PlanSelector::new();
        for ms in (0..2000).step_by(10) {
            s.update(input(ContentRate::F30), ms * MS);
        }
        let mut factors = Vec::new();
        for frame in 0..6000u64 {
            let rate = if frame % 10 < known {
                ContentRate::F30
            } else {
                ContentRate::Unknown
            };
            let plan = s.update(input(rate), (2000 + frame * 10) * MS);
            assert!(plan.factor == 4 || values(plan) == (1, 1, 0, 1));
            factors.push(plan.factor);
        }
        let first = factors.iter().position(|f| *f == 1);
        let near = |f: usize, tenths: usize| f.abs_diff(tenths * 10) <= 10;
        assert!(
            first.is_none() == ends.is_none() && first.zip(ends).is_none_or(|(f, t)| near(f, t)),
            "{known} of 10: {first:?}"
        );
        // It does not come and go.
        let changes = factors.windows(2).filter(|w| w[0] != w[1]).count();
        assert_eq!(changes, usize::from(ends.is_some()), "{known} of 10");
        // One second of the rate brings it back.
        let back = (0..200u64).find(|i| {
            let now = (62_000 + i * 10) * MS;
            s.update(input(ContentRate::F30), now).factor == 4
        });
        let wanted = if ends.is_some() { 95..=105 } else { 0..=0 };
        assert!(wanted.contains(&back.unwrap()), "{known} of 10: {back:?}");
    }
}

#[test]
fn in_smooth_a_reserve_is_only_for_generated_images() {
    use ContentRate::*;
    let with = |rate, output, able, reserve| {
        let i = PlanInput {
            output,
            able,
            reserve,
            ..input(rate)
        };
        let mut s = PlanSelector::new();
        for ms in 0..=100 {
            s.update(i, ms * 10 * MS);
        }
        s.plan(i).delay_refreshes
    };
    let slow = Able {
        first_ns: 33 * MS,
        pair_ns: 31 * MS,
        factor: 2,
        only_middle: false,
        punctual: false,
    };
    for (rate, output, able, more) in [
        (F30, OutputFps::F60, Able::ALL, 2),
        (F60, OutputFps::F120, Able::ALL, 2),
        (F30, OutputFps::F120, slow, 2),
        // Frames as they are.
        (F60, OutputFps::F60, Able::ALL, 0),
        (F60, OutputFps::F120, slow, 0),
        (F120, OutputFps::F60, Able::ALL, 0),
        (Unknown, OutputFps::F60, Able::ALL, 0),
    ] {
        let delay = |reserve| with(rate, output, able, reserve);
        assert_eq!(delay(2) - delay(0), more, "{rate:?} {output:?}");
    }
}

#[test]
fn two_blips_far_apart_are_not_a_stable_rate() {
    use ContentRate::*;
    // From a fresh selector (factor 1) and from an established 30 fps (factor 4).
    for (established, before) in [(false, 1), (true, 4)] {
        let mut s = PlanSelector::new();
        if established {
            for ms in [0, 400, 800, 1200] {
                s.update(input(F30), ms * MS);
            }
        }
        for (ms, rate, factor) in [
            (2000, F60, before),
            (2400, Unknown, before),
            (2800, Unknown, before),
            // Over a second after the first reading, but with silence in between: the second starts anew.
            (3200, F60, before),
            (3700, F60, before),
            (4199, F60, before),
            (4200, F60, 2),
        ] {
            let plan = s.update(input(rate), ms * MS);
            assert_eq!(plan.factor, factor, "{ms} ms, established {established}");
        }
    }
}

#[test]
fn first_rate_is_found_between_unknown_readings() {
    for every in [2, 3, 10, 30, 50] {
        let mut s = PlanSelector::new();
        let found = (0..3600u64).find(|&frame| {
            let rate = match frame % every {
                0 => ContentRate::Unknown,
                _ => ContentRate::F30,
            };
            s.update(input(rate), frame * 16_666_667).factor == 4
        });
        // First seen in frame 1, and one second later is frame 61.
        assert_eq!(found, Some(61), "every {every}");
    }
}

#[test]
fn recordings_move_the_plan_only_while_there_is_no_rate() {
    for (name, text) in [
        ("game", include_str!("data/game-30fps.txt")),
        ("repeats", include_str!("data/game-card-repeats.txt")),
        ("slow", include_str!("data/game-slow.txt")),
    ] {
        let mut cadence = Cadence::new(60, 32_400);
        let mut selector = PlanSelector::new();
        let mut previous = None;
        let (mut changes, mut unknown, mut run, mut longest) = (Vec::new(), 0, 0, 0);
        for (frame, line) in text.lines().enumerate() {
            let motion: f64 = line.trim().parse().unwrap();
            let rate = cadence
                .read(Change {
                    strength: motion * motion,
                    changed: None,
                })
                .rate;
            run = if rate == ContentRate::Unknown {
                run + 1
            } else {
                0
            };
            unknown += usize::from(run > 0);
            longest = longest.max(run);
            let plan = selector.update(input(rate), frame as u64 * 16_683_333);
            if previous != Some(plan) {
                changes.push((frame, values(plan)));
                previous = Some(plan);
            }
        }
        let frames = text.lines().count();
        println!("{name}: {unknown} of {frames} unknown, longest {longest}, {changes:?}");
        let plans: Vec<_> = changes.iter().map(|c| c.1).collect();
        let (direct, smooth) = ((1, 1, 0, 1), (4, 1, 4, 1));
        if name == "slow" {
            // It has no steady rate for 11 s, and only there it goes without the delay for images.
            assert_eq!(plans, [direct, smooth, direct, smooth]);
            assert!(changes[2].0 > 4000 && changes[3].0 < 5000);
        } else {
            assert_eq!(plans, [direct, smooth], "{name}");
        }
    }
}

#[test]
fn a_reduced_plan_keeps_its_delay_and_the_time_it_covers() {
    let f30 = GenPlan::new(FrameGenMode::Smooth, ContentRate::F30, OutputFps::F120, 120);
    let steps: Vec<_> = (0..4).map(|n| values(f30.reduced(n))).collect();
    assert_eq!(
        steps,
        [(4, 1, 4, 1), (2, 2, 4, 1), (1, 4, 4, 1), (1, 4, 4, 1)]
    );
    let f40 = GenPlan::new(FrameGenMode::Smooth, ContentRate::F40, OutputFps::F120, 120);
    assert_eq!(values(f40.reduced(1)), (1, 3, 3, 1));
    // With fewer images there is more time for each: this one may take two refreshes.
    let half = f30.reduced(1);
    let real = half.real_slot(100.into());
    assert_eq!(half.generated_slot(real, 0, 1).number(), 102);
}

#[test]
fn stretched_images_are_the_phases_and_the_real_frame() {
    let plan = GenPlan::new(FrameGenMode::Smooth, ContentRate::F30, OutputFps::F120, 120);
    let guarded = plan.with_stutter_guard();
    for (plan, interval, images) in [
        (plan, 50, 4),
        (guarded, 33, 4),
        (guarded, 50, 6),
        (guarded, 67, 4),
    ] {
        let (interval, nominal) = (interval * MS, 33 * MS);
        assert_eq!(stretched_images(&plan, interval, nominal), images);
        let phases = stretched_phases(&plan, interval, nominal);
        assert_eq!(phases.len() as u32 + 1, images);
    }
}

#[test]
fn the_selector_can_plan_for_another_mode() {
    let mut selector = PlanSelector::new();
    for i in 0..=61 {
        let _ = selector.update(input(ContentRate::F60), i * 16_666_667);
    }
    assert_eq!(selector.rate(), ContentRate::F60);
    let direct = PlanInput {
        mode: FrameGenMode::Direct,
        ..input(ContentRate::Unknown)
    };
    assert_eq!(values(selector.plan(direct)), (1, 2, 0, 1));
    assert_eq!(
        values(selector.plan(input(ContentRate::Unknown))),
        (2, 1, 2, 1)
    );
}

#[test]
fn a_plan_asks_no_more_than_the_generator_can_do() {
    use ContentRate::*;
    let slow = Able {
        first_ns: 33 * MS,
        pair_ns: 31 * MS,
        factor: 2,
        only_middle: false,
        punctual: false,
    };
    for (rate, out, hz, want) in [
        // Two images per frame, each for two refreshes, and four refreshes to work in.
        (F30, OutputFps::F120, 120, (2, 2, 6, 1)),
        (F30, OutputFps::F60, 120, (2, 2, 6, 1)),
        (F30, OutputFps::F60, 60, (2, 1, 3, 1)),
        // Too fast for it: the frames as they are, without delay.
        (F40, OutputFps::F120, 120, (1, 3, 0, 1)),
        (F60, OutputFps::F120, 120, (1, 2, 0, 1)),
        (F120, OutputFps::F120, 120, (1, 1, 0, 1)),
    ] {
        let plan = GenPlan::new(FrameGenMode::Smooth, rate, out, hz);
        assert_eq!(values(plan.within(slow, hz)), want, "{rate:?} {out:?} {hz}");
        assert_eq!(plan.within(Able::ALL, hz), plan);
    }
    // What else delays frames comes on top, but only if there are images.
    let input = |rate| PlanInput {
        able: slow,
        stutter_guard: true,
        ..input(rate)
    };
    let selector = PlanSelector::new();
    assert_eq!(selector.plan(input(Unknown)).delay_refreshes, 0);
    for (rate, delay, working) in [(F30, 8, 4), (F60, 0, 1)] {
        let mut selector = PlanSelector::new();
        selector.update(input(rate), 0);
        for i in 0..=11 {
            selector.update(input(rate), i * 100 * MS);
        }
        let plan = selector.plan(input(rate));
        assert_eq!(
            (plan.delay_refreshes, plan.working_refreshes),
            (delay, working)
        );
    }
    // More images, if it can make them in time.
    let four = Able { factor: 4, ..slow };
    let plan = GenPlan::new(FrameGenMode::Smooth, F30, OutputFps::F120, 120).within(four, 120);
    assert_eq!(values(plan), (4, 1, 7, 1));
}

/// In 225 s with the card 15 of 6467 images of Apple's engine were late without either, which cost 25 ms together.
#[test]
fn an_engine_that_is_in_time_gets_no_spare_refreshes() {
    let of = |mode, rate, punctual, reserve, stutter_guard| {
        let input = PlanInput {
            mode,
            reserve,
            stutter_guard,
            able: Able {
                first_ns: 33 * MS,
                pair_ns: 31 * MS,
                factor: 2,
                only_middle: true,
                punctual,
            },
            ..input(rate)
        };
        input.plan(rate)
    };
    use ContentRate::*;
    use FrameGenMode::{Direct, Smooth};
    for (reserve, guard, late) in [(0, false, 6), (2, false, 8), (0, true, 7), (2, true, 9)] {
        let plan = of(Smooth, F30, true, reserve, guard);
        assert_eq!((plan.delay_refreshes, plan.stutter_guard), (6, false));
        let plan = of(Smooth, F30, false, reserve, guard);
        assert_eq!((plan.delay_refreshes, plan.stutter_guard), (late, guard));
        // Nothing is generated.
        assert_eq!(of(Smooth, F60, true, reserve, guard).delay_refreshes, 0);
        // It says nothing about frames that wait until they are enlarged.
        let direct = of(Direct, F30, true, reserve, guard);
        assert_eq!(direct.delay_refreshes, u32::from(reserve));
    }
}

/// While someone played the guard asked Apple's engine for images at a third and two thirds after every late frame, and a pair
/// has time for only one.
#[test]
fn an_engine_for_the_middle_is_asked_for_nothing_else() {
    let slow = Able {
        first_ns: 33 * MS,
        pair_ns: 31 * MS,
        factor: 2,
        only_middle: true,
        punctual: false,
    };
    let f30 = |hz| GenPlan::new(FrameGenMode::Smooth, ContentRate::F30, OutputFps::F60, hz);
    let plan = f30(120).within(slow, 120);
    assert_eq!((plan.delay_refreshes, plan.only_middle), (6, true));
    let guarded = plan.with_stutter_guard();
    // For a refresh less than the guard adds otherwise: the image is not needed before the middle of 50 ms.
    assert_eq!(guarded.delay_refreshes, 7);
    let at_60 = f30(60).within(slow, 60);
    assert_eq!(
        at_60.with_stutter_guard().delay_refreshes,
        at_60.delay_refreshes
    );
    for interval in [17, 33, 50, 67] {
        assert_eq!(stretched_images(&guarded, interval * MS, 33_333_333), 2);
    }
    // Refreshes from one real frame to the next, and from the one to the image.
    let shown = |plan: GenPlan, refreshes: u64| {
        let between = plan.between(100, (100 + refreshes).into(), 2);
        let images: Vec<_> = between.collect();
        assert!(images.iter().all(|(_, _, phase)| *phase == 0.5));
        let slots = images.iter().map(|(_, slot, _)| slot.number() - 100);
        slots.collect::<Vec<_>>()
    };
    for (refreshes, with, without) in [
        (1, vec![], vec![]),
        (2, vec![1], vec![1]),
        (3, vec![2], vec![2]),
        (4, vec![2], vec![2]),
        (5, vec![3], vec![3]),
        // The late frame: both for the same time with the guard. Without it there is no time to be ready sooner.
        (6, vec![3], vec![4]),
        (7, vec![4], vec![5]),
        (8, vec![6], vec![6]),
    ] {
        assert_eq!(shown(guarded, refreshes), with, "{refreshes}");
        assert_eq!(shown(plan, refreshes), without, "{refreshes}");
    }
}

#[test]
fn after_a_short_interval_images_show_the_moment_that_it_is() {
    let f30 = GenPlan::new(FrameGenMode::Smooth, ContentRate::F30, OutputFps::F120, 120);
    let phases = |refreshes: u64| -> Vec<(u64, f32)> {
        let between = f30.between(100, (100 + refreshes).into(), 4);
        let images = between.map(|(_, slot, phase)| (slot.number() - 100, phase));
        images.collect()
    };
    assert_eq!(phases(4), [(1, 0.25), (2, 0.5), (3, 0.75)]);
    assert_eq!(phases(3), [(1, 1.0 / 3.0), (2, 2.0 / 3.0)]);
    // As with 30 set by hand for a game at 60: it was at 0.75 before, a step of three quarters and one of a quarter.
    assert_eq!(phases(2), [(1, 0.5)]);
    assert_eq!(phases(1), []);
    assert_eq!(phases(0), []);
    // After a long one the images keep their distance from each other.
    assert_eq!(phases(6), [(3, 0.25), (4, 0.5), (5, 0.75)]);
}
