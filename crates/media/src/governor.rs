//! When to make fewer or simpler images: the GPU does not keep up, or a pair of frames gives none worth showing.

use b30_core::plan::GenPlan;
use b30_core::settings::MotionQuality;

use crate::Verdict;
use crate::meter::ScreenLoad;

/// The first pairs of a new generator are slow, which says nothing about the ones after them.
pub(crate) const WARM_UP: u32 = 30;
/// Apple's engine is given frames until it has loaded, before the first pair.
pub(crate) const WARM_UP_APPLE: u32 = 8;
/// Pairs that still suffer from what was before, after a change.
const SETTLE: u32 = 8;
/// So many of the last `WINDOW` pairs too slow: the GPU does not keep up.
const TOO_MANY: u32 = 12;
const WINDOW: u32 = 24;
/// So many, if the user does not want anything lowered: then most images come late, and more of them only add delay. It has
/// to go on for this long, or it is a hitch.
const FAR_TOO_MANY: u32 = 20;
const OVERLOADED_NS: u64 = 1_000_000_000;
/// Fewer than this is an accident. With as many, it is not time to try more: nor with half of them, if nothing should be
/// lowered.
const UNEASY: u32 = 4;
const UNEASY_AT_ALL_COSTS: u32 = 12;
/// After this long without trouble everything is tried again.
const CALM_NS: u64 = 5_000_000_000;
/// If that fails this soon, the next try comes after twice the time, up to `MAX_CALM_NS`.
const FAILED_NS: u64 = 10_000_000_000;
const MAX_CALM_NS: u64 = 60_000_000_000;

/// Fewer images are made as soon as so many of the last `PLACED` pairs had no time for all of theirs. Each of those was
/// halved by itself; going back and forth between the two would be seen.
const NO_ROOM: u32 = 4;
const PLACED: u32 = 8;
/// After this long all are tried again, twice as long after each failure up to `MAX_ROOM_NS`. A failure costs little:
/// a pair without enough time is halved before anything is lost.
const ROOM_NS: u64 = 2_000_000_000;
const MAX_ROOM_NS: u64 = 16_000_000_000;
/// Images that take less than three quarters of what they took when there was no time are a reason to try after this long.
const FASTER_NS: u64 = 500_000_000;
/// When all are tried again the lead first has to grow for them, unless it cannot be enough.
const LEAD_GROWS_NS: u64 = 700_000_000;

/// A generator that is used as it is or not at all keeps up if a pair takes no longer than there is until the next one. When so
/// many more pairs were too slow than were not, half a second with 30 fps, it is given up: it never catches up, and all frames
/// are delayed for images of which some are always missing.
const PATIENCE: u32 = 14;
/// One that has kept up for a while gets more, up to this. In the middle of a game the GPU goes to its lowest clock now and
/// then, for up to 2.3 s, and is as fast as before after that. Without images for a moment the delay would go and come back,
/// which is seen more than what is missing until then.
const MOST_PATIENCE: u32 = 80;
/// If it is still at the pair before the last when another one comes, it hangs, and that counts for so many.
const HANGS: u32 = 5;
/// Nor is there a reason to delay frames if it keeps up but hardly any image is shown for this long.
const FOR_NOTHING_NS: u64 = 3_000_000_000;
/// After ten seconds of good work it is given up for this long,
const SHORT_REST_NS: u64 = 1_000_000_000;
/// and if it is no better, or never was, for this long, twice as long each time. A try delays frames for half a second, which
/// is better than to go on for minutes without images when there is time for them again.
const GIVEN_UP_NS: u64 = 4_000_000_000;
const MAX_GIVEN_UP_NS: u64 = 32_000_000_000;

/// Whether there is time for the images of a pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Room {
    ForAll,
    /// More lead would help.
    NotYet,
    Never,
}

/// How long to wait before something that did not work is tried again: twice as long each time.
pub(crate) struct Backoff {
    first_ns: u64,
    max_ns: u64,
    pub(crate) wait_ns: u64,
}

impl Backoff {
    pub(crate) const fn new(first_ns: u64, max_ns: u64) -> Backoff {
        Backoff {
            first_ns,
            max_ns,
            wait_ns: first_ns,
        }
    }

    pub(crate) fn failed(&mut self) {
        self.wait_ns = (self.wait_ns * 2).min(self.max_ns);
    }

    pub(crate) fn reset(&mut self) {
        self.wait_ns = self.first_ns;
    }
}

/// What does not keep up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slow {
    /// The GPU, so quality is lowered, then the number of images.
    Gpu,
    /// The compositor or the display: it does not show all images, so there are fewer.
    Screen,
}

/// The screen is judged by this many refreshes at a time, one second at 120 Hz.
const SCREEN_WINDOW: u64 = 120;
/// And not at all by the first ones with images: macOS and [`crate::pipeline::way::Pace`] take a moment to find their pace,
/// and what is lost meanwhile is no reason to do without images for the five seconds after it.
const SCREEN_SETTLES: u64 = 240;

/// How the screen did lately.
#[derive(Default)]
struct Watch {
    all: ScreenLoad,
    /// The last part of it, and whether the one before that was bad.
    part: ScreenLoad,
    bad: bool,
}

impl Watch {
    /// Whether it keeps up, once per [`SCREEN_WINDOW`]. A single hitch of a quarter of a second does not matter, nor does what
    /// is over when it is found out.
    fn add(&mut self, load: ScreenLoad) -> Option<bool> {
        let count = |s: &ScreenLoad| s.shown + s.lost;
        let bad = |s: &ScreenLoad| s.lost * 4 > count(s);
        for sum in [&mut self.all, &mut self.part] {
            sum.shown += load.shown;
            sum.lost += load.lost;
        }
        if count(&self.part) >= SCREEN_WINDOW / 4 {
            self.bad = bad(&std::mem::take(&mut self.part));
        }
        if count(&self.all) < SCREEN_WINDOW {
            return None;
        }
        let all = std::mem::take(&mut self.all);
        Some(!(self.bad && bad(&all)))
    }
}

/// Lowers the quality of the motion search, then the number of images, while the GPU does not keep up. For a screen
/// that does not it lowers only the number. All of it comes back after a while in which they do.
///
/// Whether the user allows it or not is about the quality. Images that cannot be ready are not made in either case.
pub(crate) struct Governor {
    quality: MotionQuality,
    auto: bool,
    /// The generator has one quality and makes one image per pair, so it is used as it is or not at all.
    pub(crate) all_or_nothing: bool,
    /// Images per real frame when nothing is lowered.
    factor: u32,
    /// Steps down from what the user chose.
    level: u32,
    /// Halvings of the images because the screen does not show them all.
    screen_level: u32,
    screen: Watch,
    /// Refreshes to come that say nothing about the screen.
    settling: u64,
    /// Only every second image is made, because there is no time for all.
    halved: bool,
    /// One bit for each of the last pairs, set if it had no time for all of its images.
    no_room: u32,
    /// When there last was no time, or that changed.
    no_room_ns: u64,
    all_again_ns: Option<u64>,
    room: Backoff,
    /// How long it took to an image then.
    slow_ns: u64,
    /// Pairs to come that do not count.
    ignored: u32,
    /// One bit for each of the last pairs, set if it was too slow.
    recent: u32,
    /// Since when far too many were too slow.
    overloaded_ns: Option<u64>,
    /// The pair whose images are being finished, and whether one of them was too slow.
    pair: Option<(f64, bool)>,
    /// When there last was trouble or a change.
    uneasy_ns: u64,
    raised_ns: Option<u64>,
    calm: Backoff,
    /// Trying again has failed, so more tries will come and go.
    in_vain: bool,
    /// How many pairs in a row may still take too long to keep up.
    patience: u32,
    /// Nothing is generated until then, because of this.
    given_up: Option<(u64, Slow)>,
    /// That has just begun.
    gives_up: bool,
    /// Since when it is tried, for the first time or after a rest.
    tried_ns: Option<u64>,
    again: Backoff,
}

impl Governor {
    pub(crate) fn new() -> Governor {
        Governor {
            quality: MotionQuality::Seimbang,
            auto: true,
            all_or_nothing: false,
            factor: 1,
            level: 0,
            screen_level: 0,
            screen: Watch::default(),
            settling: SCREEN_SETTLES,
            halved: false,
            no_room: 0,
            no_room_ns: 0,
            all_again_ns: None,
            room: Backoff::new(ROOM_NS, MAX_ROOM_NS),
            slow_ns: 0,
            ignored: WARM_UP,
            recent: 0,
            overloaded_ns: None,
            pair: None,
            uneasy_ns: 0,
            raised_ns: None,
            calm: Backoff::new(CALM_NS, MAX_CALM_NS),
            in_vain: false,
            patience: PATIENCE,
            given_up: None,
            gives_up: false,
            tried_ns: None,
            again: Backoff::new(GIVEN_UP_NS, MAX_GIVEN_UP_NS),
        }
    }

    /// What the user chose, and the factor of the plan.
    pub(crate) fn follow(&mut self, quality: MotionQuality, auto: bool, factor: u32) {
        if (quality, auto) != (self.quality, self.auto) {
            *self = Governor {
                quality,
                auto,
                all_or_nothing: self.all_or_nothing,
                ..Governor::new()
            };
        }
        if self.factor <= 1 && factor > 1 {
            self.settle();
        }
        self.factor = factor;
    }

    /// A new generator is ready. So many pairs say nothing about the ones after them.
    pub(crate) fn warm_up(&mut self, pairs: u32) {
        self.settling = SCREEN_SETTLES;
        self.ignored = pairs;
        (self.patience, self.tried_ns) = (PATIENCE, None);
        self.recent = 0;
        self.no_room = 0;
        self.pair = None;
    }

    /// Images begin, or do so again. The first ones are late, because the engine and the GPU need a moment to get going, and the
    /// screen has to find its pace.
    fn settle(&mut self) {
        (self.screen, self.settling) = (Watch::default(), SCREEN_SETTLES);
        self.ignored = self.ignored.max(SETTLE);
    }

    /// While this is so, late images say nothing about the ones to come.
    pub(crate) fn is_warming_up(&self) -> bool {
        self.ignored > 0
    }

    /// The user or the window changed what the screen has to do, so what is known about it does not count.
    pub(crate) fn start_afresh(&mut self) {
        self.screen_level = 0;
        self.screen = Watch::default();
        self.settling = SCREEN_SETTLES;
        self.calm.reset();
        self.in_vain = false;
        self.raised_ns = None;
        (self.halved, self.no_room, self.all_again_ns) = (false, 0, None);
        self.room.reset();
        (self.patience, self.given_up, self.tried_ns) = (PATIENCE, None, None);
        self.again.reset();
    }

    /// Whether to show frames as in Direct for now. After the first step down the delay stays, so that nothing
    /// jumps if it was a moment. If trying again has failed as well, delaying frames for images that nobody makes
    /// is no longer worth it.
    pub(crate) fn rests(&self) -> bool {
        self.given_up.is_some()
            || self.in_vain && self.is_degraded() && self.factor >> self.halvings() <= 1
    }

    /// What is to blame that images are fewer or simpler than chosen. Nothing if none are wanted.
    pub(crate) fn slow(&self) -> Option<Slow> {
        let given_up = self.given_up.map(|(_, slow)| slow);
        match (self.level, self.screen_level) {
            _ if self.factor <= 1 => None,
            _ if given_up.is_some() => given_up,
            (0, 0) => self.halved.then_some(Slow::Gpu),
            (0, _) if !self.halved => Some(Slow::Screen),
            _ => Some(Slow::Gpu),
        }
    }

    fn is_degraded(&self) -> bool {
        self.level > 0 || self.screen_level > 0
    }

    pub(crate) fn quality(&self) -> MotionQuality {
        match (self.quality, self.level) {
            (quality, 0) => quality,
            (quality, _) if !self.auto => quality,
            (MotionQuality::Tinggi, 1) => MotionQuality::Seimbang,
            _ => MotionQuality::Hemat,
        }
    }

    pub(crate) fn reduce(&self, plan: GenPlan) -> GenPlan {
        plan.reduced(self.halvings())
    }

    fn halvings(&self) -> u32 {
        let of_gpu = self.level.saturating_sub(self.quality_steps());
        of_gpu.max(u32::from(self.halved)) + self.screen_level
    }

    /// Without permission the quality stays as it is chosen.
    fn quality_steps(&self) -> u32 {
        match self.quality {
            _ if !self.auto => 0,
            MotionQuality::Tinggi => 2,
            MotionQuality::Seimbang => 1,
            MotionQuality::Hemat => 0,
        }
    }

    /// An image of a pair is finished. Pairs come one after the other.
    pub(crate) fn image(&mut self, pair: f64, slow: bool, now_ns: u64) {
        match &mut self.pair {
            Some((same, was_slow)) if *same == pair => *was_slow |= slow,
            other => {
                let before = other.replace((pair, slow));
                if let Some((_, slow)) = before {
                    self.pair(slow, now_ns);
                }
            }
        }
    }

    /// A pair is finished, or was given up because the ones before it took too long.
    pub(crate) fn pair(&mut self, slow: bool, now_ns: u64) {
        if self.ignored > 0 {
            self.ignored -= 1;
            return;
        }
        self.recent = (self.recent << 1 | u32::from(slow)) & ((1 << WINDOW) - 1);
        let slow = self.recent.count_ones();
        // How many are too many, and for how long.
        let (uneasy, many, lasts_ns) = match (self.all_or_nothing, self.auto) {
            (true, _) => (UNEASY_AT_ALL_COSTS, FAR_TOO_MANY, FOR_NOTHING_NS),
            (false, true) => (UNEASY, TOO_MANY, 0),
            (false, false) => (UNEASY_AT_ALL_COSTS, FAR_TOO_MANY, OVERLOADED_NS),
        };
        if slow >= uneasy {
            self.uneasy_ns = now_ns;
        }
        if slow < many {
            self.overloaded_ns = None;
        }
        let too_slow = slow >= many
            && now_ns.saturating_sub(*self.overloaded_ns.get_or_insert(now_ns)) >= lasts_ns;
        // Without images there is nothing left to lower.
        if too_slow && self.factor >> self.halvings() > 1 {
            if self.all_or_nothing {
                self.give_up(Slow::Gpu, now_ns);
            } else {
                self.level += 1;
                self.lowered(now_ns);
            }
        }
    }

    /// Whether there is time for all images of a pair, asked before the first one is begun, which takes `image_ns`. True if
    /// from now on there are fewer.
    pub(crate) fn placed(&mut self, room: Room, image_ns: u64, now_ns: u64) -> bool {
        let growing = |since| now_ns.saturating_sub(since) < LEAD_GROWS_NS;
        if self.ignored > 0 || room == Room::NotYet && self.all_again_ns.is_some_and(growing) {
            return false;
        }
        let none = u32::from(room != Room::ForAll);
        self.no_room = (self.no_room << 1 | none) & ((1 << PLACED) - 1);
        if self.no_room.count_ones() < NO_ROOM {
            return false;
        }
        self.no_room = 0;
        if self.level < self.quality_steps() {
            self.level += 1;
            self.lowered(now_ns);
            return false;
        }
        self.halved = true;
        (self.no_room_ns, self.slow_ns) = (now_ns, image_ns);
        match self.all_again_ns.take() {
            Some(tried) if now_ns.saturating_sub(tried) < FAILED_NS => self.room.failed(),
            Some(_) => self.room.reset(),
            None => {}
        }
        // What came before says nothing about pairs with fewer images.
        self.recent = 0;
        self.ignored = self.ignored.max(SETTLE);
        true
    }

    /// A pair of a generator that is used as it is or not at all. `behind` says that it takes too long to keep up.
    pub(crate) fn single(&mut self, behind: bool, now_ns: u64) {
        if behind {
            self.lose_patience(1, now_ns);
        } else if self.ignored == 0 {
            self.patience = (self.patience + 1).min(MOST_PATIENCE);
        }
    }

    /// The same for a pair that it could not even take, because it is still at the one before the last.
    pub(crate) fn hangs(&mut self, now_ns: u64) {
        self.lose_patience(HANGS, now_ns);
    }

    fn lose_patience(&mut self, pairs: u32, now_ns: u64) {
        if self.ignored > 0 || self.given_up.is_some() {
            return;
        }
        self.patience = self.patience.saturating_sub(pairs);
        if self.patience == 0 {
            self.give_up(Slow::Gpu, now_ns);
        }
    }

    /// Until it is tried again frames are not delayed for it.
    fn give_up(&mut self, slow: Slow, now_ns: u64) {
        let has_worked = self
            .tried_ns
            .is_some_and(|tried| now_ns.saturating_sub(tried) >= FAILED_NS);
        let rest_ns = if has_worked {
            self.again.reset();
            SHORT_REST_NS
        } else {
            let wait_ns = self.again.wait_ns;
            self.again.failed();
            wait_ns
        };
        self.given_up = Some((now_ns + rest_ns, slow));
        self.gives_up = true;
        // What was slow has had its answer.
        (self.patience, self.recent, self.overloaded_ns) = (PATIENCE, 0, None);
    }

    /// True once after the generator was given up. What is known of its times is no use for the next try.
    pub(crate) fn has_given_up(&mut self) -> bool {
        std::mem::take(&mut self.gives_up)
    }

    /// How the screen did since the last call. More images than it can show only make each one later: they wait for
    /// each other before the display, and the GPU need not be slow for that.
    pub(crate) fn screen(&mut self, load: ScreenLoad, now_ns: u64) {
        if self.given_up.is_some() {
            return;
        }
        if self.settling > 0 {
            self.settling = self.settling.saturating_sub(load.shown + load.lost);
            return;
        }
        let Some(keeps_up) = self.screen.add(load) else {
            return;
        };
        if !keeps_up {
            self.uneasy_ns = now_ns;
        }
        // Without permission not even then: images that the compositor shows late are no fewer if there are fewer of them.
        if self.auto && !keeps_up && self.factor >> self.halvings() > 1 {
            if self.all_or_nothing {
                self.give_up(Slow::Screen, now_ns);
            } else {
                self.screen_level += 1;
                self.lowered(now_ns);
            }
        }
    }

    /// Images come to it in another way from now on. What it lost before says nothing about that.
    pub(crate) fn another_pace(&mut self) {
        self.screen = Watch::default();
    }

    fn lowered(&mut self, now_ns: u64) {
        // More steps down after the first one belong to the same try.
        if let Some(raised) = self.raised_ns.take() {
            self.in_vain = now_ns - raised < FAILED_NS;
            if self.in_vain {
                self.calm.failed();
            } else {
                self.calm.reset();
            }
        }
        self.changed(now_ns);
    }

    fn changed(&mut self, now_ns: u64) {
        self.screen = Watch::default();
        self.uneasy_ns = now_ns;
        self.recent = 0;
        self.overloaded_ns = None;
        self.ignored = self.ignored.max(SETTLE);
    }

    /// Time passes, and it takes `image_ns` to an image. Call it for every frame. True if all images are tried again after
    /// there was no time for them.
    pub(crate) fn tick(&mut self, image_ns: u64, now_ns: u64) -> bool {
        if self.given_up.is_some_and(|(until, _)| now_ns >= until) {
            self.given_up = None;
            self.settle();
        }
        if self.rests() {
            // That is no proof that it keeps up.
            self.tried_ns = None;
        } else {
            self.tried_ns.get_or_insert(now_ns);
        }
        let faster = image_ns * 4 < self.slow_ns * 3;
        let wait_ns = if faster { FASTER_NS } else { self.room.wait_ns };
        let again = self.halved && now_ns.saturating_sub(self.no_room_ns) >= wait_ns;
        if again {
            self.halved = false;
            self.all_again_ns = Some(now_ns);
        }
        if self.is_degraded() && now_ns.saturating_sub(self.uneasy_ns) >= self.calm.wait_ns {
            // All at once: if it was too much, the steps down stop where it fits.
            (self.level, self.screen_level) = (0, 0);
            self.changed(now_ns);
            self.raised_ns = Some(now_ns);
        }
        again
    }
}

/// What was found out about a pair.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Judgement {
    pub(crate) verdict: Verdict,
    pub(crate) confidence: f32,
    pub(crate) brightness_change: f32,
    pub(crate) detail_change: f32,
    /// How far the picture moved, as a share of the motion limit.
    pub(crate) speed: f32,
}

/// Decides which pairs get images between them, so that a value on the edge of its limit does not switch them on
/// and off from pair to pair. An event that is over at the next pair costs only its own.
#[derive(Default)]
pub(crate) struct Gate {
    closed: Option<Closed>,
    /// Pairs since the last [`Verdict::PartCut`]. `None` before the first.
    since_part_cut: Option<u32>,
}

/// What has to be over before images are made again.
enum Closed {
    Cut,
    Fade,
    TooFast,
    /// Goes down with every pair that is ready, twice as fast when it is calm.
    PartCuts(u32),
}

/// The verdicts are given below 0.55, above 0.45 and above 1. These leave room on the other side.
const CLEAR_CONFIDENCE: f32 = 0.6;
const CLEAR_BRIGHTNESS: f32 = 0.3;
const CLEAR_SPEED: f32 = 0.85;
/// Detail that comes and goes with ordinary motion, see `SUDDEN_DETAIL` in framegen.rs, which is 0.08.
const CALM_DETAIL: f32 = 0.05;
/// Two part cuts this close are no single event.
const TOGETHER: u32 = 8;

impl Gate {
    pub(crate) fn allows(&mut self, found: &Judgement) -> bool {
        let closed = match found.verdict {
            Verdict::Ready => {
                self.since_part_cut = self.since_part_cut.map(|pairs| pairs + 1);
                match self.closed.take() {
                    Some(Closed::Cut) if found.confidence < CLEAR_CONFIDENCE => Some(Closed::Cut),
                    Some(Closed::Fade) if found.brightness_change.abs() > CLEAR_BRIGHTNESS => {
                        Some(Closed::Fade)
                    }
                    Some(Closed::TooFast) if found.speed > CLEAR_SPEED => Some(Closed::TooFast),
                    Some(Closed::PartCuts(left)) => {
                        let calm = found.detail_change.abs() < CALM_DETAIL;
                        let left = left.saturating_sub(if calm { 2 } else { 1 });
                        (left > 0).then_some(Closed::PartCuts(left))
                    }
                    _ => None,
                }
            }
            Verdict::SceneCut => Some(Closed::Cut),
            Verdict::Fade => Some(Closed::Fade),
            Verdict::TooFast => Some(Closed::TooFast),
            Verdict::PartCut => {
                let before = self.since_part_cut.replace(0);
                // A single one is an event. What goes on after it is motion, and that comes first.
                before
                    .is_some_and(|pairs| pairs < TOGETHER)
                    .then_some(Closed::PartCuts(TOGETHER))
            }
            Verdict::Failed(_) | Verdict::Loading => None,
        };
        self.closed = closed;
        found.verdict == Verdict::Ready && self.closed.is_none()
    }
}

#[cfg(test)]
mod tests {
    use b30_core::cadence::ContentRate;
    use b30_core::settings::{FrameGenMode, OutputFps};

    use super::*;

    const S: u64 = 1_000_000_000;
    const PAIR: u64 = S / 60;

    fn governor(quality: MotionQuality, factor: u32) -> Governor {
        let mut governor = Governor::new();
        governor.follow(quality, true, factor);
        governor.warm_up(WARM_UP);
        governor
    }

    /// Runs pairs from `start` to `end`. When the level changed, and to what.
    fn run(g: &mut Governor, start: u64, end: u64, slow: impl Fn(u32) -> bool) -> Vec<(u64, u32)> {
        let mut changes = Vec::new();
        for (i, now) in (start..end).step_by(PAIR as usize).enumerate() {
            let before = g.level;
            g.tick(0, now);
            g.pair(slow(i as u32), now);
            if g.level != before {
                changes.push((now, g.level));
            }
        }
        changes
    }

    /// A generator that makes one image per pair of a game with 30 fps, or none.
    struct Single {
        g: Governor,
        now: u64,
    }

    impl Single {
        const PAIR: u64 = S / 30;

        fn new() -> Single {
            let mut g = governor(MotionQuality::Hemat, 2);
            g.all_or_nothing = true;
            g.warm_up(0);
            let mut single = Single { g, now: S };
            single.g.tick(0, S);
            single
        }

        /// So many pairs, each of them too slow to keep up or not, and their images shown or not. How many it took until it
        /// was given up, if it was.
        fn pairs(&mut self, count: u32, behind: bool, shown: bool) -> Option<u32> {
            (1..=count).find(|_| {
                self.now += Self::PAIR;
                self.g.tick(0, self.now);
                self.g.single(behind, self.now);
                self.g.pair(!shown, self.now);
                self.g.rests()
            })
        }

        /// How long it rests.
        fn rest(&mut self) -> f64 {
            let from = self.now;
            while self.g.rests() {
                self.now += Self::PAIR;
                self.g.tick(0, self.now);
            }
            (self.now - from) as f64 / S as f64
        }
    }

    #[test]
    fn a_generator_that_falls_behind_is_given_up_and_tried_ever_less_often() {
        let mut s = Single::new();
        assert_eq!(s.pairs(100, true, true), Some(PATIENCE));
        for wait in [4.0, 8.0, 16.0, 32.0, 32.0] {
            assert!(s.g.has_given_up() && !s.g.has_given_up());
            assert_eq!((s.g.slow(), s.g.level), (Some(Slow::Gpu), 0));
            // Never longer than 32 s, or it would do nothing for minutes after what kept the Mac busy is over.
            assert!((s.rest() - wait).abs() < 0.04, "{wait}");
            assert_eq!(s.g.slow(), None);
            // Each time it is seen within a second.
            assert_eq!(s.pairs(100, true, true), Some(SETTLE + PATIENCE));
        }
        // What the user changes is tried at once.
        s.g.start_afresh();
        assert!(!s.g.rests());
        assert_eq!(s.pairs(100, true, true), Some(PATIENCE));
        assert!((s.rest() - 4.0).abs() < 0.04);
    }

    /// While someone played nearly every pair of up to 2.3 s was too late, every 24 s or so, while the GPU was at its lowest clock.
    #[test]
    fn a_generator_that_has_kept_up_is_not_given_up_for_a_slow_moment() {
        let mut s = Single::new();
        for _ in 0..5 {
            assert_eq!(s.pairs(22 * 30, false, true), None);
            assert_eq!(s.pairs(69, true, false), None);
        }
        // Nor for hitches one after the other, new as it may be.
        let mut s = Single::new();
        for _ in 0..20 {
            assert_eq!(s.pairs(PATIENCE - 1, true, false), None);
            assert_eq!(s.pairs(PATIENCE, false, true), None);
        }
    }

    #[test]
    fn one_that_has_kept_up_and_does_not_any_more_gets_a_short_rest_first() {
        let mut s = Single::new();
        assert_eq!(s.pairs(11 * 30, false, true), None);
        assert_eq!(s.pairs(100, true, true), Some(MOST_PATIENCE));
        assert!((s.rest() - 1.0).abs() < 0.04);
        assert_eq!(s.pairs(100, true, true), Some(SETTLE + PATIENCE));
        assert!((s.rest() - 4.0).abs() < 0.04);
        // It works again, and the next time is another matter.
        assert_eq!(s.pairs(11 * 30, false, true), None);
        assert_eq!(s.pairs(100, true, true), Some(MOST_PATIENCE));
        assert!((s.rest() - 1.0).abs() < 0.04);
        assert_eq!(s.pairs(100, true, true), Some(SETTLE + PATIENCE));
        assert!((s.rest() - 4.0).abs() < 0.04);
    }

    #[test]
    fn a_generator_that_hangs_is_given_up_sooner() {
        let mut s = Single::new();
        assert_eq!(s.pairs(11 * 30, false, true), None);
        let hangs = (1..).find(|_| {
            s.now += Single::PAIR;
            s.g.hangs(s.now);
            s.g.rests()
        });
        assert_eq!(hangs, Some(MOST_PATIENCE / HANGS));
        assert!(u64::from(MOST_PATIENCE / HANGS) * Single::PAIR < S * 6 / 10);
    }

    /// Late images are for the lead to make up for, but when none at all is shown there is nothing to wait for.
    #[test]
    fn a_generator_that_keeps_up_for_nothing_is_given_up_after_three_seconds() {
        let mut s = Single::new();
        assert_eq!(s.pairs(300, false, true), None);
        let from = s.now;
        assert!(s.pairs(200, false, false).is_some());
        let took = (s.now - from) as f64 / S as f64;
        assert!((3.0..3.8).contains(&took), "{took}");
        // As long as one in four is shown it is worth while.
        let mut s = Single::new();
        for _ in 0..200 {
            assert_eq!(s.pairs(3, false, false), None);
            assert_eq!(s.pairs(1, false, true), None);
        }
    }

    #[test]
    fn quality_goes_before_images() {
        let mut g = governor(MotionQuality::Tinggi, 4);
        let plan = GenPlan::new(FrameGenMode::Smooth, ContentRate::F30, OutputFps::F120, 120);
        let mut steps = Vec::new();
        for i in 0..400 {
            let now = i * PAIR / 10;
            g.pair(true, now);
            let step = (g.quality(), g.reduce(plan).factor);
            if steps.last() != Some(&step) {
                steps.push(step);
            }
        }
        use MotionQuality::*;
        assert_eq!(
            steps,
            [
                (Tinggi, 4),
                (Seimbang, 4),
                (Hemat, 4),
                (Hemat, 2),
                (Hemat, 1)
            ]
        );
        assert!(g.is_degraded());
    }

    #[test]
    fn a_new_generator_is_not_judged_by_its_first_pairs() {
        let mut g = governor(MotionQuality::Seimbang, 2);
        assert!(g.is_warming_up());
        assert_eq!(run(&mut g, S, 20 * S, |i| i < 30), []);
        assert!(!g.is_warming_up());
        let changes = run(&mut g, 20 * S, 21 * S, |i| i < 12);
        assert_eq!(changes.len(), 1, "{changes:?}");
    }

    #[test]
    fn single_slow_pairs_change_nothing() {
        let mut g = governor(MotionQuality::Seimbang, 2);
        assert_eq!(run(&mut g, S, 60 * S, |i| i % 3 == 0), []);
    }

    #[test]
    fn a_pair_is_as_slow_as_its_slowest_image() {
        let mut g = governor(MotionQuality::Hemat, 4);
        for i in 0..80 {
            for image in 0..3 {
                g.image(f64::from(i), image == 2, S);
            }
        }
        assert!(g.is_degraded());
    }

    #[test]
    fn it_recovers_after_five_calm_seconds() {
        let mut g = governor(MotionQuality::Hemat, 2);
        let slow = run(&mut g, S, 3 * S, |_| true);
        assert!(matches!(slow[..], [(_, 1)]), "{slow:?}");
        // Now and then a slow one does not keep it down.
        let calm = run(&mut g, 3 * S, 20 * S, |i| i % 50 == 0);
        let [(raised, 0)] = calm[..] else {
            panic!("{calm:?}");
        };
        // Counted from the last slow pairs.
        assert!((8 * S..8 * S + S / 2).contains(&raised), "{raised}");
    }

    #[test]
    fn trying_in_vain_gets_rarer() {
        let mut g = governor(MotionQuality::Hemat, 2);
        // What it lowered to makes no images, so it only finds out by trying.
        let mut raised = Vec::new();
        for now in (S..200 * S).step_by(PAIR as usize) {
            let before = g.level;
            g.tick(0, now);
            if before == 1 && g.level == 0 {
                raised.push(now);
            }
            if g.level == 0 {
                g.pair(true, now);
            }
        }
        let gaps: Vec<u64> = raised.windows(2).map(|w| (w[1] - w[0]) / S).collect();
        assert_eq!(gaps, [10, 20, 40, 60, 60]);
    }

    /// One second after the other in which so many of 120 refreshes were lost. The factor after each.
    fn screen(g: &mut Governor, start: u64, lost: &[u64]) -> Vec<u32> {
        let plan = GenPlan::new(FrameGenMode::Smooth, ContentRate::F30, OutputFps::F120, 120);
        let seconds = lost.iter().zip(start..).map(|(&lost, second)| {
            for part in 0..4 {
                let now = second * S + part * S / 4;
                g.tick(0, now);
                let load = ScreenLoad {
                    shown: (120 - lost) / 4,
                    lost: lost / 4,
                };
                g.screen(load, now);
            }
            g.reduce(plan).factor
        });
        seconds.collect()
    }

    #[test]
    fn the_first_moments_of_a_screen_say_nothing_about_it() {
        let mut g = governor(MotionQuality::Tinggi, 4);
        assert_eq!(screen(&mut g, 1, &[60, 120, 0, 60]), [4, 4, 4, 2]);
        // Nor do those after there was nothing to generate, or with another window.
        let begins: [fn(&mut Governor); 3] = [
            |g| {
                g.follow(MotionQuality::Tinggi, true, 1);
                g.follow(MotionQuality::Tinggi, true, 4);
            },
            |g| g.warm_up(WARM_UP),
            Governor::start_afresh,
        ];
        for begins in begins {
            let mut g = governor(MotionQuality::Tinggi, 4);
            screen(&mut g, 1, &[0; 3]);
            begins(&mut g);
            assert_eq!(screen(&mut g, 4, &[60, 60, 60]), [4, 4, 2]);
        }
        // Another rate with images as before is no new beginning.
        let mut g = governor(MotionQuality::Tinggi, 2);
        screen(&mut g, 1, &[0; 3]);
        g.follow(MotionQuality::Tinggi, true, 4);
        assert_eq!(screen(&mut g, 4, &[60]), [2]);
    }

    #[test]
    fn what_was_lost_before_another_pace_does_not_count() {
        let mut g = governor(MotionQuality::Tinggi, 4);
        screen(&mut g, 1, &[0; 2]);
        let plan = GenPlan::new(FrameGenMode::Smooth, ContentRate::F30, OutputFps::F120, 120);
        let lose = |g: &mut Governor, shown, lost| {
            g.screen(ScreenLoad { shown, lost }, 4 * S);
            g.reduce(plan).factor
        };
        assert_eq!(lose(&mut g, 60, 59), 4);
        g.another_pace();
        assert_eq!(lose(&mut g, 60, 0), 4);
        assert_eq!(lose(&mut g, 60, 0), 4);
        assert_eq!(lose(&mut g, 60, 60), 2);
    }

    #[test]
    fn a_screen_that_does_not_keep_up_gets_fewer_images_of_the_same_quality() {
        let mut g = governor(MotionQuality::Tinggi, 4);
        assert_eq!(screen(&mut g, 1, &[0, 12, 28, 12]), [4; 4]);
        assert!(!g.is_degraded());
        assert_eq!(screen(&mut g, 5, &[48, 48, 48, 48]), [2, 1, 1, 1]);
        assert_eq!(g.quality(), MotionQuality::Tinggi);
        assert!(g.is_degraded());
        // Then it is tried again, and after a failure not as soon.
        assert_eq!(screen(&mut g, 9, &[0; 5]), [1, 1, 1, 1, 4]);
        assert_eq!(screen(&mut g, 14, &[48, 48]), [2, 1]);
        let factors = screen(&mut g, 16, &[0; 12]);
        assert_eq!(factors.iter().position(|&f| f == 4), Some(9));
        // Without permission it stays as chosen.
        g.follow(MotionQuality::Tinggi, false, 4);
        assert_eq!(screen(&mut g, 30, &[60; 3]), [4; 3]);
    }

    #[test]
    fn a_screen_that_has_recovered_already_loses_no_images() {
        let mut g = governor(MotionQuality::Tinggi, 4);
        g.settling = 0;
        let mut now = S;
        // Of four parts of a second the first three are bad, then the last three.
        for (parts, factor) in [([30, 30, 30, 0], 4), ([0, 30, 30, 30], 2)] {
            for lost in parts {
                now += S / 4;
                let shown = 30 - lost;
                g.screen(ScreenLoad { shown, lost }, now);
            }
            let plan = GenPlan::new(FrameGenMode::Smooth, ContentRate::F30, OutputFps::F120, 120);
            assert_eq!(g.reduce(plan).factor, factor, "{parts:?}");
        }
    }

    #[test]
    fn the_delay_stays_until_trying_again_has_failed() {
        let mut g = governor(MotionQuality::Tinggi, 4);
        g.settling = 0;
        assert_eq!(screen(&mut g, 1, &[48, 48]), [2, 1]);
        assert_eq!((g.slow(), g.rests()), (Some(Slow::Screen), false));
        // It is tried again after five seconds.
        screen(&mut g, 3, &[0; 5]);
        assert_eq!((g.slow(), g.rests()), (None, false));
        screen(&mut g, 8, &[48, 48]);
        assert_eq!((g.slow(), g.rests()), (Some(Slow::Screen), true));
        // Not while it is tried.
        screen(&mut g, 10, &[0; 11]);
        assert!(!g.rests() && g.slow().is_none());
        // It went well for long, so the next time is the first one again.
        screen(&mut g, 21, &[0; 20]);
        screen(&mut g, 41, &[48, 48]);
        assert_eq!((g.slow(), g.rests()), (Some(Slow::Screen), false));
    }

    #[test]
    fn what_makes_one_image_or_none_makes_none_for_a_screen_that_does_not_keep_up() {
        let mut g = governor(MotionQuality::Seimbang, 2);
        g.all_or_nothing = true;
        g.settling = 0;
        screen(&mut g, 1, &[0, 48]);
        assert_eq!((g.slow(), g.rests()), (Some(Slow::Screen), true));
        // What is lost meanwhile does not count, nor right after it is tried again.
        screen(&mut g, 3, &[60, 60, 60]);
        assert!(g.rests());
        g.tick(0, 7 * S);
        assert_eq!((g.slow(), g.rests()), (None, false));
        screen(&mut g, 7, &[60, 60]);
        assert!(!g.rests());
        screen(&mut g, 9, &[60]);
        assert_eq!((g.slow(), g.rests()), (Some(Slow::Screen), true));
        // Without permission it stays.
        let mut g = governor(MotionQuality::Seimbang, 2);
        g.follow(MotionQuality::Seimbang, false, 2);
        (g.all_or_nothing, g.settling) = (true, 0);
        screen(&mut g, 1, &[60; 4]);
        assert_eq!((g.slow(), g.rests()), (None, false));
    }

    #[test]
    fn what_was_slow_is_forgotten_with_another_output() {
        let mut g = governor(MotionQuality::Tinggi, 4);
        for second in [1, 8, 20] {
            screen(&mut g, second, &[48, 48]);
        }
        assert!(g.is_degraded() && g.calm.wait_ns > CALM_NS);
        g.start_afresh();
        assert!(!g.is_degraded() && !g.rests());
        assert_eq!(g.calm.wait_ns, CALM_NS);
        // Nothing is counted from before.
        assert_eq!(screen(&mut g, 30, &[28]), [4]);
    }

    #[test]
    fn it_says_what_is_slow() {
        let mut g = governor(MotionQuality::Hemat, 4);
        assert_eq!(g.slow(), None);
        g.settling = 0;
        screen(&mut g, 1, &[48]);
        assert_eq!(g.slow(), Some(Slow::Screen));
        run(&mut g, 2 * S, 3 * S, |_| true);
        assert_eq!(g.slow(), Some(Slow::Gpu), "it is the first to help");
        // Nobody wants images, so nothing is missing.
        g.follow(MotionQuality::Hemat, true, 1);
        assert_eq!(g.slow(), None);
    }

    #[test]
    fn without_permission_only_what_is_hopeless_is_lowered() {
        let mut g = governor(MotionQuality::Seimbang, 4);
        g.follow(MotionQuality::Seimbang, false, 4);
        // Two in three.
        assert_eq!(run(&mut g, S, 20 * S, |i| i % 3 > 0), []);
        // Late on the screen is not late in the making, so fewer images are of no use.
        assert_eq!(screen(&mut g, 21, &[60, 72, 100]), [4, 4, 4]);
        let mut g = governor(MotionQuality::Seimbang, 2);
        g.follow(MotionQuality::Seimbang, false, 2);
        // A hitch.
        assert_eq!(run(&mut g, S, 2 * S + S / 2, |i| i > 40), []);
        assert_eq!(run(&mut g, 2 * S + S / 2, 4 * S, |_| false), []);
        let plan = GenPlan::new(FrameGenMode::Smooth, ContentRate::F60, OutputFps::F120, 120);
        assert!(!run(&mut g, 4 * S, 10 * S, |_| true).is_empty());
        // Fewer images, but as good as chosen.
        assert_eq!(g.reduce(plan).factor, 1);
        assert_eq!(g.quality(), MotionQuality::Seimbang);
        // It comes back although some are always late.
        let back = run(&mut g, 10 * S, 30 * S, |i| i % 24 < 5);
        assert!(matches!(back[..], [(at, 0)] if at < 16 * S), "{back:?}");
        // Turning it off gives back what was lowered.
        g.follow(MotionQuality::Seimbang, true, 2);
        assert!(!run(&mut g, 30 * S, 34 * S, |_| true).is_empty());
        g.follow(MotionQuality::Seimbang, false, 2);
        assert!(!g.is_degraded());
    }

    /// Pairs at 30 fps from `start` on, `count` of them. When there are fewer images, and when all again.
    fn place(
        g: &mut Governor,
        start: u64,
        count: u64,
        room: impl Fn(u64) -> Room,
    ) -> Vec<(u64, bool)> {
        let mut changes = Vec::new();
        for i in 0..count {
            let now = start + i * S / 30;
            if g.tick(10, now) {
                changes.push((i, false));
            }
            // With fewer images there is time.
            if !g.halved && g.placed(room(i), 10, now) {
                changes.push((i, true));
            }
            g.pair(false, now);
        }
        changes
    }

    #[test]
    fn without_time_for_all_images_there_are_fewer_and_the_quality_stays() {
        for auto in [false, true] {
            let mut g = Governor::new();
            g.follow(MotionQuality::Hemat, auto, 4);
            g.ignored = 0;
            assert_eq!(
                place(&mut g, S, 40, |i| if i % 3 == 0 {
                    Room::Never
                } else {
                    Room::ForAll
                }),
                []
            );
            assert_eq!(place(&mut g, 3 * S - S / 3, 8, |_| Room::ForAll), []);
            let plan = GenPlan::new(FrameGenMode::Smooth, ContentRate::F30, OutputFps::F120, 120);
            assert_eq!(place(&mut g, 3 * S, 6, |_| Room::NotYet), [(3, true)]);
            assert_eq!((g.reduce(plan).factor, g.slow()), (2, Some(Slow::Gpu)));
            assert_eq!(g.reduce(plan).delay_refreshes, plan.delay_refreshes);
            assert_eq!(g.quality(), MotionQuality::Hemat);
        }
    }

    #[test]
    fn all_images_are_tried_again_ever_more_rarely() {
        let mut g = Governor::new();
        g.follow(MotionQuality::Seimbang, false, 4);
        g.ignored = 0;
        let changes = place(&mut g, S, 60 * 30, |_| Room::Never);
        // From fewer images to all of them, in seconds.
        let waits: Vec<_> = changes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| (c[1].0 - c[0].0) / 30)
            .collect();
        assert_eq!(waits, [2, 4, 8, 16, 16], "{changes:?}");
        // While the lead grows it is not judged, and then all fit.
        g.start_afresh();
        g.ignored = 0;
        assert_eq!(place(&mut g, 100 * S, 4, |_| Room::Never), [(3, true)]);
        let room = |i| if i < 80 { Room::NotYet } else { Room::ForAll };
        assert_eq!(place(&mut g, 100 * S, 300, room), [(63, false)]);
    }

    #[test]
    fn a_gpu_that_is_faster_again_is_noticed_at_once() {
        let mut g = Governor::new();
        g.follow(MotionQuality::Seimbang, false, 4);
        g.ignored = 0;
        for i in 0..4 {
            g.placed(Room::Never, 18, S + i * S / 30);
        }
        assert!(g.halved);
        assert!(!g.tick(14, 2 * S));
        assert!(!g.tick(10, S + S / 2));
        assert!(g.tick(10, 2 * S));
    }

    fn found(verdict: Verdict) -> Judgement {
        Judgement {
            verdict,
            confidence: 0.9,
            brightness_change: 0.0,
            detail_change: 0.01,
            speed: 0.2,
        }
    }

    #[test]
    fn one_event_costs_one_pair() {
        for verdict in [
            Verdict::SceneCut,
            Verdict::PartCut,
            Verdict::Fade,
            Verdict::TooFast,
        ] {
            let mut gate = Gate::default();
            assert!(gate.allows(&found(Verdict::Ready)));
            assert!(!gate.allows(&found(verdict.clone())));
            assert!(gate.allows(&found(Verdict::Ready)), "{verdict:?}");
        }
    }

    #[test]
    fn a_value_on_the_edge_does_not_switch() {
        let ready = || found(Verdict::Ready);
        for (verdict, edge, clear) in [
            (
                Verdict::Fade,
                Judgement {
                    brightness_change: -0.4,
                    ..ready()
                },
                Judgement {
                    brightness_change: -0.2,
                    ..ready()
                },
            ),
            (
                Verdict::TooFast,
                Judgement {
                    speed: 0.95,
                    ..ready()
                },
                Judgement {
                    speed: 0.8,
                    ..ready()
                },
            ),
            (
                Verdict::SceneCut,
                Judgement {
                    confidence: 0.56,
                    ..ready()
                },
                Judgement {
                    confidence: 0.7,
                    ..ready()
                },
            ),
        ] {
            let mut gate = Gate::default();
            assert!(gate.allows(&edge), "nothing happened before");
            for _ in 0..5 {
                assert!(!gate.allows(&found(verdict.clone())));
                assert!(!gate.allows(&edge), "{verdict:?}");
            }
            assert!(gate.allows(&clear));
            assert!(gate.allows(&edge), "{verdict:?} is over");
        }
    }

    #[test]
    fn part_cuts_one_after_the_other_hold_until_it_is_calm() {
        let mut gate = Gate::default();
        let edge = Judgement {
            detail_change: 0.07,
            ..found(Verdict::Ready)
        };
        assert!(!gate.allows(&found(Verdict::PartCut)));
        // Motion that goes on is no event, however much it covers.
        assert!(gate.allows(&edge));
        assert!(!gate.allows(&found(Verdict::PartCut)));
        let waited =
            |gate: &mut Gate, next: &Judgement| (0..20).take_while(|_| !gate.allows(next)).count();
        assert_eq!(waited(&mut gate, &found(Verdict::Ready)), 3);
        for _ in 0..2 {
            assert!(!gate.allows(&found(Verdict::PartCut)));
        }
        assert_eq!(waited(&mut gate, &edge), 7, "and longer on the edge");
    }
}
