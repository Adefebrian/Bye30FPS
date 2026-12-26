//! Puts every image on a display refresh. Refreshes are numbered: a slot is one of them.
//!
//! Per real frame, `Schedule::place` gives the slot for a frame shown without delay. `GenPlan::real_slot` turns
//! it into the slot of the real frame, and `GenPlan::generated_slot` that into those of the images before it.
//! All of them go into the `Pacer`, the real frame at once and generated images as they are finished. Per refresh,
//! `VblankClock::tick` counts, and `Pacer::take` hands out the image that is due. `AdaptiveLead` learns from how
//! long images take, and from those that came too late.

use std::collections::VecDeque;

/// Without refreshes for this long, the display slept or the window was hidden.
const INTERRUPTED_NS: u64 = 250_000_000;
/// Intervals between refreshes the period is taken from. Four in a row turn it over towards a slower display,
/// five towards a faster one.
const INTERVALS: usize = 8;

/// A display refresh to show an image at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slot {
    number: u64,
    held_up: bool,
}

impl Slot {
    pub fn number(self) -> u64 {
        self.number
    }

    /// Whether the source held up the real frame this slot was made for, or it is `excused`. If its images come
    /// too late, more lead would not help the frames after it.
    pub fn held_up(self) -> bool {
        self.held_up
    }

    /// The same slot, for an image whose lateness says nothing about the ones after it.
    pub fn excused(self) -> Slot {
        Slot {
            held_up: true,
            ..self
        }
    }

    /// So many refreshes later, or earlier if negative.
    pub fn moved(self, refreshes: i64) -> Slot {
        Slot {
            number: self.number.saturating_add_signed(refreshes),
            ..self
        }
    }
}

impl From<u64> for Slot {
    fn from(number: u64) -> Self {
        Slot {
            number,
            held_up: false,
        }
    }
}

/// Counts display refreshes and predicts the coming ones.
pub struct VblankClock {
    slot: u64,
    /// Time of `slot`.
    last_ns: u64,
    ticked: bool,
    period_ns: u64,
    intervals: [u64; INTERVALS],
    next: usize,
    held_up: bool,
}

impl VblankClock {
    pub fn new(display_hz: u32) -> Self {
        let period_ns = 1_000_000_000 / u64::from(display_hz.clamp(1, 1000));
        Self {
            slot: 0,
            last_ns: 0,
            ticked: false,
            period_ns,
            intervals: [period_ns; INTERVALS],
            next: 0,
            held_up: false,
        }
    }

    /// Whoever calls `tick` was held up and missed refreshes. The time until the next one says nothing about the
    /// display: held up at every second refresh, it would look like one of half the rate.
    pub fn held_up(&mut self) {
        self.held_up = true;
    }

    /// Takes the time of a refresh. True after an interruption of more than 250 ms: the images waiting are
    /// outdated, so call `Pacer::resync` and `Schedule::reset`.
    #[must_use = "after an interruption the pacer and the schedule have to start over"]
    pub fn tick(&mut self, vblank_ns: u64) -> bool {
        let interval = vblank_ns.saturating_sub(self.last_ns);
        // Under a millisecond it is the same refresh again.
        if interval < 1_000_000 {
            return false;
        }
        let interrupted = self.ticked && interval > INTERRUPTED_NS;
        let held_up = std::mem::take(&mut self.held_up);
        if self.ticked && !interrupted && !held_up {
            self.intervals[self.next] = interval;
            self.next = (self.next + 1) % INTERVALS;
            // The median, so a refresh without a tick does not count as a slower display.
            let mut sorted = self.intervals;
            sorted.sort_unstable();
            self.period_ns = sorted[INTERVALS / 2];
        }
        self.slot += ((interval + self.period_ns / 2) / self.period_ns).max(1);
        self.last_ns = vblank_ns;
        self.ticked = true;
        interrupted
    }

    /// The latest refresh.
    pub fn slot(&self) -> u64 {
        self.slot
    }

    /// The first refresh at or after `ns`, the earliest that can show an image finished at that time.
    pub fn slot_at(&self, ns: u64) -> u64 {
        match ns.checked_sub(self.last_ns) {
            Some(after) => self.slot + after.div_ceil(self.period_ns),
            None => {
                let before = (self.last_ns - ns) / self.period_ns;
                self.slot.saturating_sub(before)
            }
        }
    }

    pub fn period_ns(&self) -> u64 {
        self.period_ns
    }

    /// When the refresh `slot` is, or was.
    pub fn ns_of(&self, slot: u64) -> u64 {
        let ahead = (slot as i64 - self.slot as i64) * self.period_ns as i64;
        self.last_ns.saturating_add_signed(ahead)
    }

    /// `ns` in slots, with the fraction.
    fn position(&self, ns: u64) -> f64 {
        let offset = if ns >= self.last_ns {
            (ns - self.last_ns) as f64
        } else {
            -((self.last_ns - ns) as f64)
        };
        self.slot as f64 + offset / self.period_ns as f64
    }
}

/// Distance in refreshes from the expected arrival above which a frame counts as off beat. More than the
/// jitter of a card, less than one refresh at 60 Hz.
const OFF_BEAT: f64 = 0.75;
/// Two frames in a row off by about the same show that the beat itself moved.
const SAME_SHIFT: f64 = 0.75;
/// So many off beat frames are put down to a source held up for a moment, until the beat has been steady for
/// `STEADY_NS`. Any more are how this source arrives: they count for the beat, and their misses for the lead.
const EXCUSED: u32 = 3;
const STEADY_NS: f64 = 500_000_000.0;
/// Off by this many nanoseconds, the source paused.
const PAUSED_NS: f64 = 250_000_000.0;
/// The beat is an average over about this many frames.
const SMOOTHING: f64 = 16.0;
/// How much further than one refresh ahead a frame may be scheduled before the schedule moves back. This is
/// the hysteresis that keeps a source on the edge of a refresh from alternating between two slots.
const SLACK: f64 = 0.25;

struct Placed {
    slot: u64,
    /// The expected arrival, in slots, with the jitter averaged out.
    beat: f64,
    /// Frames averaged so far.
    frames: f64,
    /// How far this frame was off beat, if the source was held up.
    shift: Option<f64>,
    /// Arrival of the latest frame that was off beat, and how many were excused up to it.
    off_beat: f64,
    excused: u32,
}

/// Turns jittering arrival times into evenly spaced slots.
///
/// The schedule follows the average beat of the source and moves by one refresh only when that beat has left
/// its refresh. A 59.94 Hz source on a 120 Hz display so repeats one refresh every 8.3 s, and a frame held
/// up on USB changes nothing for the ones after it.
#[derive(Default)]
pub struct Schedule {
    last: Option<Placed>,
}

impl Schedule {
    pub fn new() -> Self {
        Self::default()
    }

    /// The slot for a real frame that arrived at `arrival_ns`, before the plan's delay. Slots never decrease.
    ///
    /// `interval_ns` is the nominal time since the previous real frame passed to this function. Count it in
    /// frames of the signal when the content rate divides the signal rate: 50 ms for a 30 fps frame that the
    /// game delivered one 60 Hz tick late. Otherwise, as with 40 fps in a 60 Hz signal, pass the interval of
    /// the content (25 ms): the signal shows such frames after 17 and 33 ms in turn, and the schedule would
    /// follow that instead of evening it out. `stretched_phases` takes the same interval.
    ///
    /// `lead_ns` is spare time to finish the image, see `AdaptiveLead`.
    #[must_use]
    pub fn place(
        &mut self,
        clock: &VblankClock,
        arrival_ns: u64,
        lead_ns: i64,
        interval_ns: u64,
    ) -> Slot {
        let period = clock.period_ns() as f64;
        let arrived = clock.position(arrival_ns);
        let lead = lead_ns as f64 / period;
        let first_slot = |beat: f64| (beat + lead).ceil().max(0.0) as u64;

        let mut step = interval_ns as f64 / period;
        // The measured period is slightly off, which would add up.
        if (step - step.round()).abs() < step * 0.02 {
            step = step.round();
        }
        let next = self.last.as_ref().and_then(|last| {
            let expected = last.beat + step;
            let error = arrived - expected;
            if error.abs() * period > PAUSED_NS {
                return None;
            }
            let (mut off_beat, mut excused) = (last.off_beat, last.excused);
            if (arrived - off_beat) * period > STEADY_NS {
                excused = 0;
            }
            let on_beat = error.abs() <= OFF_BEAT;
            if !on_beat {
                off_beat = arrived;
            }
            let (beat, frames, shift) = match last.shift {
                Some(shift) if !on_beat && (error - shift).abs() <= SAME_SHIFT => {
                    (expected + (error + shift) / 2.0, 2.0, None)
                }
                _ if !on_beat && excused < EXCUSED => {
                    excused += 1;
                    (expected, last.frames, Some(error))
                }
                _ => {
                    let frames = (last.frames + 1.0).min(SMOOTHING);
                    (expected + error / frames, frames, None)
                }
            };
            let even = last.slot + step.round() as u64;
            let ahead = even as f64 - (beat + lead);
            let slot = if (0.0..=1.0 + SLACK).contains(&ahead) {
                even
            } else {
                first_slot(beat)
            };
            Some(Placed {
                // Real frames only share a slot when there is no room for one each.
                slot: slot.max(last.slot + u64::from(step >= 1.5)),
                beat,
                frames,
                shift,
                off_beat,
                excused,
            })
        });
        let placed = next.unwrap_or_else(|| Placed {
            slot: first_slot(arrived).max(self.last.as_ref().map_or(0, |l| l.slot)),
            beat: arrived,
            frames: 1.0,
            shift: None,
            off_beat: arrived,
            excused: 0,
        });
        let slot = Slot {
            number: placed.slot,
            held_up: placed.shift.is_some(),
        };
        self.last = Some(placed);
        slot
    }

    /// When the latest frame was expected, with the jitter averaged out: what its slot was made for.
    pub fn beat_ns(&self, clock: &VblankClock) -> Option<u64> {
        let slots = self.last.as_ref()?.beat - clock.slot as f64;
        Some((clock.last_ns as f64 + slots * clock.period_ns as f64).max(0.0) as u64)
    }

    /// Forgets the beat. Use it with a new source or clock and after an interruption.
    pub fn reset(&mut self) {
        self.last = None;
    }
}

/// The lead follows the latest images, this many of them, and leaves out the slowest 5 %.
const MEASURED: usize = 256;
/// From fewer than this nothing is concluded.
const ENOUGH: usize = 3;
/// When all but `BUT` of so many images in a row need more than there is, everything is slower at the moment, as when the GPU
/// goes to a lower clock for a second or two. The lead goes there at once, and back at once when all but `BUT` need no more
/// than usual: in steps it would be there when it is over, and not back when it happens again.
const IN_A_ROW: usize = 8;
const BUT: usize = 2;
/// What goes on for more images than this is how it is from now on. After as many it goes down at once as well, if they were
/// ready so much earlier that it is worth a step.
const MOMENT: usize = 90;
/// Kept free on top, until [`AdaptiveLead::set_margin_ns`].
const MARGIN_NS: i64 = 100_000;
/// The lead changes in steps. Upwards at most one per `LEAD_SETTLE_NS`: images still come that were placed before
/// the last one, and say nothing about it. Downwards at most one per `LEAD_DOWN_EVERY_NS`.
const LEAD_UP_NS: i64 = 500_000;
const LEAD_DOWN_NS: i64 = 250_000;
const LEAD_SETTLE_NS: u64 = 25_000_000;
/// Larger steps are so far apart that there are never two for one frame, down to 24 fps.
const LARGE_SETTLE_NS: u64 = 50_000_000;
const LEAD_DOWN_EVERY_NS: u64 = 250_000_000;
/// Misses this close together have one cause, and count once.
const SAME_CAUSE_NS: u64 = 100_000_000;
/// Those since then may all belong to a slow moment that has just been found out.
const SAME_MOMENT_NS: u64 = 500_000_000;
/// After so long without a miss, what was added for misses goes down by a step.
const CALM_NS: u64 = 1_000_000_000;

/// Spare time for processing: as much as nearly all images need beyond the one refresh that the plan has for it.
/// Less than none if they need less, for then the plan's delay is longer than it has to be.
///
/// Where arrivals and refreshes keep their distance, the slowest 5 % can all be late. So misses add to it for a
/// while.
pub struct AdaptiveLead {
    lead_ns: i64,
    /// Added for misses.
    extra_ns: i64,
    /// Between two refreshes, and the most the lead is.
    slot_ns: i64,
    /// How many refreshes the plan has for processing. Of all but the last one the lead may take away what is not needed, and
    /// of a single one as well: a frame then has part of the refresh before.
    refreshes: i64,
    margin_ns: i64,
    /// How long the latest images took. Not less a slot, whose measured length changes all the time.
    took: Latest,
    /// The same for the images of a slow moment, the newest first, which say nothing about those after it. Empty if there is none.
    slow: VecDeque<i64>,
    /// A slow moment is over, and the lead is on its way back.
    returns: bool,
    /// When a miss last added to it, and what it was before the first of these that belong together.
    missed_ns: Option<u64>,
    before_misses_ns: i64,
    raised_ns: Option<u64>,
    lowered_ns: u64,
    /// Since when there was no miss or change of `extra_ns`.
    calm_since_ns: Option<u64>,
}

/// The latest times of a kind, the newest first, and the same in order: that is asked for at every refresh, and to sort them anew
/// each time took ten times as long as to keep them so.
struct Latest {
    times: VecDeque<i64>,
    sorted: Vec<i64>,
}

impl Latest {
    fn new() -> Self {
        Self {
            times: VecDeque::with_capacity(MEASURED),
            sorted: Vec::with_capacity(MEASURED),
        }
    }

    /// The oldest one goes if there are enough.
    fn add(&mut self, ns: i64) {
        if self.times.len() == MEASURED
            && let Some(oldest) = self.times.pop_back()
        {
            self.sort_out(oldest);
        }
        self.times.push_front(ns);
        let at = self.sorted.partition_point(|time| *time < ns);
        self.sorted.insert(at, ns);
    }

    fn take_newest(&mut self) -> Option<i64> {
        let newest = self.times.pop_front()?;
        self.sort_out(newest);
        Some(newest)
    }

    fn sort_out(&mut self, ns: i64) {
        let at = self.sorted.partition_point(|time| *time < ns);
        self.sorted.remove(at);
    }

    fn clear(&mut self) {
        self.times.clear();
        self.sorted.clear();
    }
}

impl AdaptiveLead {
    pub fn new(slot_ns: u64) -> Self {
        Self {
            lead_ns: 0,
            extra_ns: 0,
            slot_ns: slot_ns as i64,
            refreshes: 1,
            margin_ns: MARGIN_NS,
            took: Latest::new(),
            slow: VecDeque::with_capacity(MOMENT),
            returns: false,
            missed_ns: None,
            before_misses_ns: 0,
            raised_ns: None,
            lowered_ns: 0,
            calm_since_ns: None,
        }
    }

    /// Follows a display that changed its refresh rate.
    pub fn set_slot_ns(&mut self, slot_ns: u64) {
        self.slot_ns = slot_ns as i64;
        self.lead_ns = self.within(self.lead_ns);
        self.extra_ns = self.extra_ns.min(self.slot_ns);
    }

    /// The plan has this many refreshes for processing.
    pub fn set_room(&mut self, refreshes: u32) {
        self.refreshes = refreshes.into();
        self.lead_ns = self.within(self.lead_ns);
    }

    fn within(&self, lead_ns: i64) -> i64 {
        lead_ns.clamp(-self.slot_ns * (self.refreshes - 1).max(1), self.slot_ns)
    }

    /// Begins again for a display with another rate. The plan for that has other room for images, so how long they took so
    /// far says nothing, and neither does the lead that came of it.
    pub fn start_over(&mut self, slot_ns: u64) {
        self.forget();
        self.lead_ns = 0;
        self.set_slot_ns(slot_ns);
    }

    /// How much to keep free beyond what nearly all images need. The more, the fewer are late, and the later is
    /// everything.
    pub fn set_margin_ns(&mut self, margin_ns: u64) {
        self.margin_ns = margin_ns as i64;
    }

    /// The images to come are others than so far: how long the ones before took says nothing about them. The lead itself
    /// stays until they are known.
    pub fn forget(&mut self) {
        self.took.clear();
        self.slow.clear();
        self.returns = false;
        self.extra_ns = 0;
    }

    /// A generated image was finished this long after `Schedule::beat_ns` of its later frame, less the time that
    /// its slot is after the first one it could have. Not for images whose lateness says nothing about others.
    pub fn finished(&mut self, took_ns: i64) {
        if self.slow.is_empty() {
            self.took.add(took_ns);
        } else {
            self.slow.push_front(took_ns);
        }
        if self.slow.len() > MOMENT {
            while let Some(took_ns) = self.slow.pop_back() {
                self.took.add(took_ns);
            }
        }
    }

    fn needed_ns(&self) -> i64 {
        let sorted = &self.took.sorted;
        if sorted.len() < ENOUGH {
            return 0;
        }
        // A single one is an accident, however few there are.
        let at = ((sorted.len() * 95).div_ceil(100) - 1).min(sorted.len() - 2);
        sorted[at] - self.slot_ns + self.margin_ns
    }

    /// The least and the most that all but `BUT` of the last images in a row needed.
    fn lately_ns(&self) -> Option<(i64, i64)> {
        let images = if self.slow.is_empty() {
            &self.took.times
        } else {
            &self.slow
        };
        let mut last = [0; IN_A_ROW];
        if images.len() < IN_A_ROW {
            return None;
        }
        last.iter_mut().zip(images).for_each(|(l, t)| *l = *t);
        last.sort_unstable();
        let needed = |took: i64| took - self.slot_ns + self.margin_ns;
        Some((needed(last[BUT]), needed(last[IN_A_ROW - 1 - BUT])))
    }

    /// What the lead should be, and the most it may change for that at a time.
    fn wanted_ns(&mut self) -> (i64, i64) {
        let usual = self.within(self.needed_ns() + self.extra_ns);
        // Then no frame moves by more than a refresh.
        let at_once = self.slot_ns * 3 / 4;
        let Some((least, most)) = self.lately_ns() else {
            return (usual, 0);
        };
        let (least, most) = (self.within(least), self.within(most));
        if !self.slow.is_empty() && most <= usual + LEAD_UP_NS {
            // The images from now on are none of it, however long the way back takes.
            self.slow.clear();
            self.returns = true;
            return (usual, at_once);
        }
        self.returns &= self.lead_ns > usual + LEAD_DOWN_NS;
        if self.slow.is_empty() {
            if least <= self.lead_ns + LEAD_UP_NS {
                if self.returns {
                    return (usual, at_once);
                }
                // With a single refresh there is less to win than what the step costs.
                let is_early = self.refreshes > 1 && usual < self.lead_ns - self.slot_ns / 2;
                let is_sure = is_early && self.took.times.len() >= MOMENT;
                return (usual, if is_sure { at_once } else { 0 });
            }
            let row = std::iter::from_fn(|| self.took.take_newest());
            self.slow.extend(row.take(IN_A_ROW));
        }
        (most.max(self.lead_ns), at_once)
    }

    /// Call on every refresh, after `Pacer::take`.
    pub fn on_refresh<T>(&mut self, pacer: &mut Pacer<T>, now_ns: u64) {
        let missed = std::mem::take(&mut pacer.lead_misses) > 0;
        let settle_ns = if self.slow.is_empty() {
            LEAD_SETTLE_NS
        } else {
            LARGE_SETTLE_NS
        };
        let may_raise = self
            .raised_ns
            .is_none_or(|raised| now_ns.saturating_sub(raised) >= settle_ns);
        let calm_since = *self.calm_since_ns.get_or_insert(now_ns);
        if missed && self.slow.is_empty() && !self.returns {
            self.calm_since_ns = Some(now_ns);
            let since = self.missed_ns.map(|missed| now_ns.saturating_sub(missed));
            if since.is_none_or(|since| since >= SAME_MOMENT_NS) {
                self.before_misses_ns = self.extra_ns;
            }
            if since.is_none_or(|since| since >= SAME_CAUSE_NS) {
                self.missed_ns = Some(now_ns);
                self.extra_ns = (self.extra_ns + LEAD_UP_NS).min(self.slot_ns);
            }
        } else if now_ns.saturating_sub(calm_since) >= CALM_NS {
            self.calm_since_ns = Some(now_ns);
            self.extra_ns = (self.extra_ns - LEAD_DOWN_NS).max(0);
        }
        let may_lower = now_ns.saturating_sub(self.lowered_ns) >= LEAD_DOWN_EVERY_NS;
        if !may_raise && !may_lower {
            return;
        }
        let was_usual = self.slow.is_empty();
        let (wanted, at_once) = self.wanted_ns();
        let has_missed = |missed| now_ns.saturating_sub(missed) < SAME_MOMENT_NS;
        if was_usual && !self.slow.is_empty() && self.missed_ns.is_some_and(has_missed) {
            self.extra_ns = self.before_misses_ns.min(self.extra_ns);
        }
        let step = LEAD_DOWN_NS.min(self.slot_ns - self.lead_ns).max(1);
        if wanted >= self.lead_ns + step && may_raise {
            self.lead_ns = wanted.min(self.lead_ns + at_once.max(LEAD_UP_NS));
            self.raised_ns = Some(now_ns);
        } else if wanted <= self.lead_ns - LEAD_DOWN_NS && may_lower {
            self.lead_ns = if at_once > 0 {
                wanted.max(self.lead_ns - at_once)
            } else {
                self.lead_ns - LEAD_DOWN_NS
            };
            self.lowered_ns = now_ns;
        }
    }

    pub fn lead_ns(&self) -> i64 {
        self.lead_ns
    }
}

/// More images than any plan has waiting at once.
const CAPACITY: usize = 16;
/// An image this many slots late means that a backlog built up.
const BACKLOG_SLOTS: u64 = 2;
/// After this many refreshes in a row with another real frame already due, there is no gap coming to catch
/// up in, and one frame has to go. Otherwise the delay would stay for good.
const MAX_CROWDED: u32 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Take<T> {
    New(T),
    /// Keep showing the last image.
    Repeat,
}

struct Image<T> {
    image: T,
    slot: u64,
    /// The first slot it may take if there is nothing else to show.
    from: u64,
    /// The last one it may take, for a generated image.
    until: u64,
    real: bool,
}

/// The images waiting for their slots, in the order they are shown.
///
/// Real frames that come late are still shown, one per refresh; generated ones only as long as nothing else belongs there.
pub struct Pacer<T> {
    queue: VecDeque<Image<T>>,
    /// Slot of the newest image accepted.
    newest: Option<u64>,
    /// The latest slot handed out.
    taken: Option<u64>,
    /// The slot that the latest image was for.
    shown: Option<u64>,
    crowded: u32,
    missed: u64,
    /// Misses that `AdaptiveLead` has not seen yet.
    lead_misses: u32,
}

impl<T> Default for Pacer<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Pacer<T> {
    pub fn new() -> Self {
        Self {
            queue: VecDeque::with_capacity(CAPACITY),
            newest: None,
            taken: None,
            shown: None,
            crowded: 0,
            missed: 0,
            lead_misses: 0,
        }
    }

    /// Queues an image. Push them in the order they are shown. A generated image without a slot of its own,
    /// because the schedule moved closer to the previous frame, is left out.
    ///
    /// Pass the slot as `Schedule::place` and `GenPlan` made it, not a bare number: it also says whether a
    /// late image calls for more lead.
    pub fn push(&mut self, image: T, slot: impl Into<Slot>, real: bool) {
        let slot = slot.into();
        self.queue_up(image, slot, slot.number, real);
    }

    /// Queues a real frame that takes the refreshes from slot `from` on if no other image comes for them: it is
    /// nearer to what belongs there than the real frame before it.
    pub fn push_early(&mut self, image: T, slot: impl Into<Slot>, from: u64) {
        self.queue_up(image, slot.into(), from, true);
    }

    fn queue_up(&mut self, image: T, slot: Slot, from: u64, real: bool) {
        let Slot {
            number: slot,
            held_up,
        } = slot;
        let slot = match self.newest {
            Some(newest) if !real && slot <= newest => return,
            Some(newest) => slot.max(newest),
            None => slot,
        };
        if self.queue.len() == CAPACITY {
            let generated = self.queue.iter().position(|i| !i.real);
            self.queue.remove(generated.unwrap_or(0));
        }
        self.newest = Some(slot);
        self.queue.push_back(Image {
            image,
            slot,
            from: from.min(slot),
            until: slot,
            real,
        });
        // The next refresh is the first that could show the image.
        self.missed += u64::from(self.taken.is_some_and(|taken| slot <= taken));
        // The lead is at most one refresh and cannot save an image that is later than that.
        self.lead_misses += u32::from(!held_up && self.taken == Some(slot));
    }

    /// Changes from when on the real frame at `slot` may be shown if there is nothing else, see
    /// [`Pacer::push_early`]: not in place of images that are left out on purpose.
    pub fn show_from(&mut self, slot: u64, from: u64) {
        if let Some(real) = self.queue.iter_mut().find(|i| i.real && i.slot == slot) {
            real.from = from.min(slot);
        }
    }

    /// Counts a generated image that nobody started on because its slot had passed, as [`Pacer::insert`] counts one
    /// that was finished too late.
    pub fn miss(&mut self, slot: Slot) {
        self.missed += 1;
        self.lead_misses += u32::from(!slot.held_up && self.taken == Some(slot.number));
    }

    /// Puts a generated image in its place among those that are waiting, whatever was queued before it. So real
    /// frames need not wait for the images that lead up to them. Its slot must be after the real frame before it, and it may
    /// be shown up to slot `until`, before the one of the next image. If it comes too late for its own slot, which counts as
    /// with `push`, it still is what belongs there, and nearer to it than a repeat of the frame before.
    ///
    /// Returns it if it will not be shown: it came too late for that as well, or there is something in its slot.
    pub fn insert(&mut self, image: T, slot: Slot, until: u64) -> Result<(), T> {
        let number = slot.number;
        if let Some(taken) = self.taken.filter(|&taken| number <= taken) {
            self.miss(slot);
            if until <= taken || self.shown.is_some_and(|shown| number <= shown) {
                return Err(image);
            }
        }
        let mut at = self.queue.partition_point(|i| i.slot < number);
        if self.queue.get(at).is_some_and(|i| i.slot == number) {
            return Err(image);
        }
        if self.queue.len() == CAPACITY {
            let Some(generated) = self.queue.iter().position(|i| !i.real) else {
                return Err(image);
            };
            self.queue.remove(generated);
            at -= usize::from(generated < at);
        }
        let image = Image {
            image,
            slot: number,
            from: number,
            until,
            real: false,
        };
        self.queue.insert(at, image);
        Ok(())
    }

    /// The image to show at refresh `slot`. Call it once per refresh.
    #[must_use]
    pub fn take(&mut self, slot: u64) -> Take<T> {
        let due = self.queue.iter().take_while(|i| i.slot <= slot).count();
        let backlog = self
            .queue
            .front()
            .is_some_and(|i| i.slot.saturating_add(BACKLOG_SLOTS) < slot);
        let mut real = (0..due).filter(|&i| self.queue[i].real);
        let chosen = if backlog || self.crowded >= MAX_CROWDED {
            real.next_back()
        } else {
            real.next()
        };
        // Without a real frame only a generated image whose time is not over is left to show.
        let chosen = chosen.or_else(|| (0..due).rfind(|&i| self.queue[i].until >= slot));
        // Nothing for this refresh, but the next real frame is near enough.
        let early = || due == 0 && self.queue.front().is_some_and(|i| i.from <= slot);
        let chosen = chosen.or_else(|| early().then_some(0));

        let mut shown = Take::Repeat;
        let dropped = match chosen {
            Some(i) if !backlog => i + 1,
            _ => due,
        };
        for i in 0..dropped {
            let image = self.queue.pop_front();
            if let Some(image) = image.filter(|_| chosen == Some(i)) {
                self.shown = Some(image.slot);
                shown = Take::New(image.image);
            }
        }
        let mut waiting = self.queue.iter().take_while(|i| i.slot <= slot);
        let crowded = waiting.any(|i| i.real);
        self.taken = Some(slot);
        self.crowded = if crowded { self.crowded + 1 } else { 0 };
        shown
    }

    /// Drops everything but the newest real frame.
    pub fn resync(&mut self) {
        let newest = self.queue.iter().rposition(|i| i.real);
        let kept = newest.and_then(|i| self.queue.remove(i));
        let (taken, shown) = (self.taken, self.shown);
        self.reset();
        (self.taken, self.shown) = (taken, shown);
        if let Some(kept) = kept {
            self.newest = Some(kept.slot);
            self.queue.push_back(kept);
        }
    }

    /// Drops everything. Needed before slots of another clock are used.
    pub fn reset(&mut self) {
        self.queue.clear();
        (self.newest, self.taken, self.shown) = (None, None, None);
        self.crowded = 0;
        self.lead_misses = 0;
    }

    /// Images that came after their slot was over, in total. Neither images dropped on purpose count, nor those
    /// that were in time while the display skipped the refresh; `VblankClock::slot` jumps over such refreshes.
    pub fn missed(&self) -> u64 {
        self.missed
    }

    pub fn len(&self) -> usize {
        self.queue.len()
    }

    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_that_come_and_go_stay_in_order() {
        let mut latest = Latest::new();
        let room = latest.sorted.capacity();
        for i in 0..3_000_i64 {
            // Few enough different ones that many are there twice.
            latest.add(i * 7_919 % 97);
            if i % 400 > 380 {
                let newest = latest.times.front().copied();
                assert_eq!(latest.take_newest(), newest);
            }
            let mut anew: Vec<_> = latest.times.iter().copied().collect();
            anew.sort_unstable();
            assert_eq!(latest.sorted, anew, "{i}");
        }
        assert_eq!(latest.times.len(), MEASURED);
        assert_eq!(latest.sorted.capacity(), room, "nothing is allocated");
        latest.clear();
        assert_eq!((latest.take_newest(), latest.sorted.len()), (None, 0));
    }
}
