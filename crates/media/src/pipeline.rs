//! From captured frames to the screen: frames come in through [`FrameSink`], and at every refresh of the
//! display the one that is due is drawn.
//!
//! There are two ways to the screen. Without delay (Direct) a frame is drawn the moment it arrives, which is
//! the earliest that the next refresh can be reached, and the display thread sleeps in between. If the user wants that,
//! it does not even wait for the refresh. With delay
//! (Smooth, or a reserve) an image has a refresh of its own, and the display thread draws at every one of them.
//!
//! For Smooth each pair of real frames also goes to the generator, see generator.rs. The real frames never wait
//! for it: they are in the schedule already, and what it makes is put between them if it is finished in time.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Duration;

use b30_core::cadence::{Cadence, Change, ContentRate};
use b30_core::pacer::{AdaptiveLead, Pacer, Schedule, Slot, Take, VblankClock};
use b30_core::plan::{Able, GenPlan, PlanInput, PlanSelector, stretched_images};
use b30_core::settings::{FrameGenMode, OutputFps, Settings};
use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject, Sel};
use objc2_core_foundation::CGSize;
use objc2_core_graphics::{CGColorSpace, kCGColorSpaceSRGB};
#[cfg(feature = "measure")]
use objc2_metal::MTLDevice;
use objc2_metal::{MTLCommandBuffer, MTLDrawable, MTLTexture};
use objc2_quartz_core::{CADisplayLink, CAMetalDrawable, CAMetalLayer};

use crate::capture::now_ns;
use crate::display::{self, DisplayLoop, Event, Waker, ns};
use crate::generator::{self, Generation, Job, Making, Planned, Room, Task, Worker};
use crate::governor::{self, Backoff, Judgement, Slow};
use crate::meter::{Due, Meter, New, SETTLE_NS, Stats, Tally, Totals, Trouble};
use crate::{
    ChangeMeter, Controls, Frame, FrameGenEngine, FrameSink, Gpu, Look, MediaError, Renderer,
    UpscaleEngine, guard,
};

use enlarge::{Coming, Enlarge};
use way::Line;

/// Without a frame for this long the display thread sleeps until the next one.
const IDLE_NS: u64 = 250_000_000;
/// Until [`Pipeline::set_display_hz`].
const DISPLAY_HZ: u32 = 120;
/// How long before the display link's `targetTimestamp` an image is drawn. The later, the less delay Smooth adds:
/// Direct draws at any time until macOS takes images no more, about 1.7 ms before the link's time. The rest is for
/// waking up (p95 0.02 ms on the real-time thread) and drawing (0.2 ms).
///
/// The image is not seen at that time but about 7 ms after it at 120 Hz: 10 ms after it is handed over, or a
/// refresh more if the compositor is slow. This is the same for every slot, so distances between images are
/// right, and `VblankClock` need not know. The slot that a callback takes is the refresh after its
/// `targetTimestamp`.
pub(crate) const LATCH_NS: u64 = 2_200_000;
/// Without delay, when frames come as often as the display refreshes, two can come for one refresh and none for the
/// next. The second one is then kept for that. When the next one comes this long before its refresh, it is
/// shown instead and the one before left out, so that nothing stays behind for good.
const STEADY_NS: u64 = 2_000_000;
/// Not for more frames in a row than this. If they go on coming just before the refresh, one is left out.
const MAX_STEADY: u32 = 120;
/// A frame is expected so much later than an even signal would bring it.
const JITTER_NS: u64 = 1_000_000;
/// An image that is expected to be late by this much is begun all the same: if that is wrong nothing is lost, and leaving
/// out every second one loses more than one that is late.
const DOUBT_NS: u64 = 300_000;
/// Refreshes per step, when the delay of real frames comes or goes. A step in every fourth is a quarter of the game's speed.
const EASY: u64 = 4;

/// Shows frames in a Metal layer. Use it from the main thread, like the layer.
pub struct Pipeline {
    pub(crate) shared: Arc<Shared>,
    layer: Retained<CAMetalLayer>,
    gpu: Gpu,
    /// Of the window, in pixels.
    size: Cell<(f64, f64)>,
    /// See [`Pipeline::rest`].
    resting: Cell<bool>,
    // Its thread ends when this goes.
    display: DisplayLoop,
    // So does this one.
    _generator: Worker,
    _enlarger: enlarge::Worker,
}

/// What the user may have to know about the picture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Condition {
    pub trouble: Option<Trouble>,
    /// See [`Stats::degraded`].
    pub degraded: Option<Slow>,
    /// Whether `degraded` has gone so far that nothing is generated.
    pub paused: bool,
}

type Listener = Box<dyn Fn(Condition) + Send + Sync>;

/// Used by the capture queue, the display thread, the generator, the main thread and Metal's threads. The locks are held
/// for microseconds, and never one inside the other. Only `engine` may be locked while `fast` is.
pub(crate) struct Shared {
    engine: Mutex<Engine>,
    meter: Mutex<Meter>,
    fast: Mutex<Option<enlarge::Fast>>,
    waker: OnceLock<Waker>,
    listener: OnceLock<Listener>,
    /// Tells the generator that there is a task. Used with `engine`.
    pub(crate) work: Condvar,
    /// The same for the upscaler.
    pub(crate) enlarging: Condvar,
    /// The generator has to end.
    pub(crate) stop: AtomicBool,
    /// The GPU is drawing an image for the generator.
    pub(crate) drawing: AtomicBool,
    /// See [`Pipeline::compare`].
    comparing: AtomicBool,
    #[cfg(feature = "measure")]
    pub(crate) keep: crate::measure::Keep,
}

impl Shared {
    fn new() -> Shared {
        Shared {
            engine: Mutex::new(Engine::new()),
            meter: Mutex::new(Meter::new()),
            fast: Mutex::new(None),
            waker: OnceLock::new(),
            listener: OnceLock::new(),
            work: Condvar::new(),
            enlarging: Condvar::new(),
            stop: AtomicBool::new(false),
            drawing: AtomicBool::new(false),
            comparing: AtomicBool::new(false),
            #[cfg(feature = "measure")]
            keep: crate::measure::Keep::default(),
        }
    }

    pub(crate) fn engine(&self) -> MutexGuard<'_, Engine> {
        self.engine.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn meter(&self) -> MutexGuard<'_, Meter> {
        self.meter.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn listen(&self, listener: impl Fn(Condition) + Send + Sync + 'static) {
        _ = self.listener.set(Box::new(listener));
    }

    fn condition(&self) -> Condition {
        let cannot_draw = self.meter().cannot_draw();
        let engine = self.engine();
        let degraded = engine.slow();
        let generating = engine.generation.is_unavailable();
        Condition {
            trouble: if cannot_draw {
                Some(Trouble::Drawing)
            } else {
                generating.then_some(Trouble::Generating)
            },
            degraded,
            paused: degraded.is_some() && engine.factor <= 1,
        }
    }

    fn wake(&self, needed: bool) {
        if needed && let Some(waker) = self.waker.get() {
            waker.wake();
        }
    }
}

/// An image in the pacer.
struct Queued {
    frame: Frame,
    /// Where it should be shown. The pacer may take it later.
    slot: u64,
    moment: f64,
    generated: bool,
}

/// Decides whether a display is really slower than it says. The clock measures it only while the link runs, which it
/// does not in Direct. So without a second look a few lost refreshes would end Smooth for good.
struct DisplayRate {
    /// What the display says.
    hz: u32,
    slow_since_ns: Option<u64>,
    /// How long to believe it.
    believe: Backoff,
}

/// It has to be slow for this long.
const SLOW_NS: u64 = 1_000_000_000;
const BELIEVE_NS: u64 = 5_000_000_000;
const MAX_BELIEVE_NS: u64 = 80_000_000_000;

impl DisplayRate {
    fn new(hz: u32) -> DisplayRate {
        DisplayRate {
            hz,
            slow_since_ns: None,
            believe: Backoff::new(BELIEVE_NS, MAX_BELIEVE_NS),
        }
    }

    /// The rate to plan for, and whether to measure anew. While the clock is `ticking` it does so all the time.
    fn update(&mut self, measured_hz: u32, ticking: bool, now_ns: u64) -> (u32, bool) {
        if measured_hz * 5 >= self.hz * 4 {
            self.slow_since_ns = None;
            return (self.hz, false);
        }
        let slow_ns = now_ns.saturating_sub(*self.slow_since_ns.get_or_insert(now_ns));
        if slow_ns < SLOW_NS {
            (self.hz, false)
        } else if ticking || slow_ns < SLOW_NS + self.believe.wait_ns {
            (measured_hz, false)
        } else {
            self.slow_since_ns = None;
            self.believe.failed();
            (self.hz, true)
        }
    }
}

/// The latest real frame, for images between it and the next.
struct Real {
    frame: Frame,
    slot: u64,
    moment: f64,
}

/// A frame that is shown without delay.
struct Waiting {
    frame: Frame,
    moment: f64,
    /// When it came, or was enlarged.
    ready_ns: u64,
    /// When that is expected of the next one, if the signal is even.
    next_ns: u64,
}

/// How to show a frame.
#[derive(Clone, Copy, Debug)]
struct Showing {
    plan: GenPlan,
    /// The nominal time since the previous frame.
    interval_ns: u64,
    /// From one picture of the game to the next, as far as its rate is known.
    game_ns: u64,
    /// How many images there are for it, itself included.
    images: u32,
    /// Whether the plan's delay is there for images, even if there are none for this frame.
    generating: bool,
    /// Whether it only shows the frame before once more.
    same: bool,
}

/// Frames that are not needed any more. Drop them without holding a lock: that can take a while, and the
/// capture queue would wait.
#[must_use = "drop it after the lock"]
struct Unused {
    _newest: Option<Waiting>,
    _before: Option<Waiting>,
    _shown: Option<Frame>,
    _previous: Option<Real>,
    _enlarged: [Option<Frame>; 3],
    _started_over: StartedOver,
}

/// What had a slot.
type StartedOver = (Pacer<Queued>, VecDeque<Job>);

/// What is not needed any more when a frame came.
type Arrived = (Option<StartedOver>, Option<Frame>);

/// Decides what each refresh shows. Knows neither the screen nor real time, so tests can run it.
pub(crate) struct Engine {
    clock: VblankClock,
    display: DisplayRate,
    schedule: Schedule,
    lead: AdaptiveLead,
    pub(crate) enlarge: Enlarge,
    /// Of the window, in pixels.
    window: (u32, u32),
    /// When the display thread was last called for a refresh.
    called_ns: u64,
    /// Without waiting for the display: how long before a refresh images are handed over, so that they change between two
    /// of them. 0 to do it as soon as they are drawn.
    hold_ns: u64,
    /// How many images may be on their way to the screen, and whether they come at every refresh.
    pace: way::Pace,
    /// Whether that leaves fewer images than the plan has for the chosen output.
    halved_for_screen: bool,
    /// Whether an image may wait behind another one.
    cushion: way::Cushion,
    pacer: Pacer<Queued>,
    /// For the next refresh, when frames are shown without delay.
    newest: Option<Waiting>,
    /// The one before it, if that was not shown yet.
    before: Option<Waiting>,
    /// How often in a row `before` was shown and `newest` kept.
    kept: u32,
    /// Whether `newest` came since the display thread was woken last.
    fresh: bool,
    /// Whether frames have a slot instead.
    scheduled: bool,
    /// Whether they should have one. They get it when the clock runs.
    delayed: bool,
    /// Whether the plan wanted frames without delay until now. Then the delay for images comes in steps.
    plain: bool,
    /// How many refreshes later than without delay the plan wants real frames, and whether they are still on the way there.
    /// When there was a step last.
    wanted: u32,
    eases: bool,
    stepped_ns: u64,
    /// How many refreshes later the last one came than without delay.
    apart: u64,
    /// The slot of the last real frame.
    last_slot: u64,
    /// Whether the clock runs with the display.
    ticking: bool,
    previous: Option<Real>,
    /// Real frames so far.
    count: u64,
    /// Which moment is on the screen. Nothing earlier is shown after it.
    shown_moment: f64,
    /// Counts up when slots lose their meaning.
    epoch: u64,
    pub(crate) generation: Generation,
    /// Images per real frame at the moment, for the statistics.
    factor: u32,
    settings: Settings,
    /// On the screen now, to draw it again when the window or the settings change.
    shown: Option<Frame>,
    redraw: bool,
    visible: bool,
    /// Whether the display thread draws at every refresh. If not it has to be woken.
    refreshing: bool,
    /// Whether the next refresh is the first after a pause.
    resumed: bool,
    /// What was not shown since the meter was told.
    tally: Tally,
    /// `Pacer::missed` of the pacers before this one.
    overdue: u64,
    last_arrival_ns: u64,
    wire: Wire,
}

/// How long the last frames were on their way here, by the stamp that the card puts on each. More than half of what the
/// player waits for is over by then, and at 4K it is 13 ms more than at 1080p.
#[derive(Debug, Default)]
struct Wire(VecDeque<u64>);

impl Wire {
    /// About a second.
    const FRAMES: usize = 60;
    /// Below that it says nothing.
    const ENOUGH: usize = 10;

    fn came(&mut self, frame: &Frame) {
        // A frame that has no stamp says that it was made when it came.
        let took_ns = frame.arrival_ns().saturating_sub(frame.pts_ns());
        if took_ns > 0 {
            self.0.truncate(Self::FRAMES - 1);
            self.0.push_front(took_ns);
        }
    }

    /// The middle one, as one that was held up says nothing about the others.
    fn usual_ns(&self) -> Option<u64> {
        let mut all: Vec<_> = self.0.iter().copied().collect();
        let middle = all.len() / 2;
        (all.len() >= Self::ENOUGH).then(|| *all.select_nth_unstable(middle).1)
    }
}

#[derive(Debug)]
enum Next {
    Draw {
        frame: Frame,
        /// False when it is on the screen already.
        new: bool,
        /// How many refreshes ago its slot was.
        behind: u64,
        moment: f64,
        generated: bool,
    },
    Nothing,
}

impl Engine {
    fn new() -> Engine {
        let clock = VblankClock::new(DISPLAY_HZ);
        Engine {
            display: DisplayRate::new(DISPLAY_HZ),
            schedule: Schedule::new(),
            lead: AdaptiveLead::new(clock.period_ns()),
            clock,
            enlarge: Enlarge::new(),
            window: (0, 0),
            called_ns: 0,
            hold_ns: 0,
            pace: way::Pace::new(),
            halved_for_screen: false,
            cushion: way::Cushion::new(),
            pacer: Pacer::new(),
            newest: None,
            before: None,
            kept: 0,
            fresh: false,
            plain: false,
            wanted: 0,
            eases: false,
            stepped_ns: 0,
            apart: 0,
            last_slot: 0,
            scheduled: false,
            delayed: false,
            ticking: false,
            previous: None,
            count: 0,
            shown_moment: 0.0,
            epoch: 0,
            generation: Generation::new(),
            factor: 1,
            settings: Settings::default(),
            shown: None,
            redraw: false,
            visible: true,
            refreshing: false,
            resumed: true,
            tally: Tally::default(),
            overdue: 0,
            last_arrival_ns: 0,
            wire: Wire::default(),
        }
    }

    /// The refresh rate to plan for, and what had a slot if it is to be measured anew.
    fn display_hz(&mut self, now_ns: u64) -> (u32, Option<StartedOver>) {
        let measured = (1e9 / self.clock.period_ns() as f64).round() as u32;
        let (hz, again) = self.display.update(measured, self.ticking, now_ns);
        (hz, again.then(|| self.restart_clock()))
    }

    /// The new clock counts refreshes anew, from another number. What goes by those of the one before ends here, or a frame
    /// would wait for a refresh that comes in minutes.
    fn restart_clock(&mut self) -> StartedOver {
        self.clock = VblankClock::new(self.display.hz);
        self.lead.start_over(self.clock.period_ns());
        self.resumed = true;
        (self.ticking, self.scheduled) = (false, false);
        (self.wanted, self.apart, self.eases) = (0, 0, false);
        self.previous = None;
        self.start_over()
    }

    /// Starts over on another display.
    fn set_display_hz(&mut self, hz: u32) -> StartedOver {
        self.display = DisplayRate::new(hz);
        self.start_afresh();
        self.restart_clock()
    }

    /// Slots so far mean nothing any more. Returns what had one.
    fn start_over(&mut self) -> StartedOver {
        self.overdue += self.pacer.missed();
        self.schedule.reset();
        self.epoch += 1;
        (
            std::mem::take(&mut self.pacer),
            self.generation.forget_jobs(),
        )
    }

    /// A real frame came. It is taken in now, or when it is enlarged. Returns whether the display thread has to be woken,
    /// and what is not needed any more.
    fn arrive(&mut self, frame: Frame, showing: Showing) -> (bool, Arrived) {
        if !self.visible {
            return (false, (None, None));
        }
        let arrival_ns = frame.arrival_ns();
        let coming = Coming {
            frame,
            showing,
            ready_ns: arrival_ns,
        };
        let offered = self.enlarge.offer(coming, arrival_ns);
        self.leave_out(offered.left_out, showing.interval_ns);
        let (wake, unused) = match offered.show {
            Some(coming) => self.take_in(coming),
            None => (false, None),
        };
        (wake, (unused, offered.unused))
    }

    /// The frame with this number is enlarged, or could not be.
    fn enlarged(&mut self, number: u64, made: Option<Frame>, now_ns: u64) -> (bool, Arrived) {
        let offered = self.enlarge.finished(number, made, now_ns);
        let (wake, unused) = match offered.show.filter(|_| self.visible) {
            Some(coming) => self.take_in(coming),
            None => (false, None),
        };
        (wake, (unused, offered.unused))
    }

    /// The slot of a real frame that without delay would get `placed`. When the delay goes away, or comes after frames without
    /// one, it is at most a refresh off the usual distance in `EASY` of them: the game runs a quarter faster or slower for a
    /// moment, instead of leaving something out or standing still. More delay for other images comes at once.
    fn ease(&mut self, placed: Slot, delay: u32, interval_ns: u64, now_ns: u64) -> Slot {
        self.eases |= delay < std::mem::replace(&mut self.wanted, delay);
        let wanted = placed.moved(delay.into());
        // Whatever the last slot was. The beat may have moved by a refresh.
        let most = placed.number() + self.apart.max(delay.into()) + 1;
        self.apart = delay.into();
        if !self.eases {
            return wanted;
        }
        let period_ns = self.clock.period_ns();
        let since = now_ns.saturating_sub(self.stepped_ns);
        let step = u64::from(2 * since >= (2 * EASY - 1) * period_ns);
        let even = self.last_slot + (interval_ns + period_ns / 2) / period_ns;
        let number = wanted
            .number()
            .clamp(even.saturating_sub(step), even + step)
            .min(most)
            .max(placed.number());
        self.apart = number - placed.number();
        if number != even {
            self.stepped_ns = now_ns;
        }
        self.eases = number != wanted.number();
        placed.moved(number as i64 - placed.number() as i64)
    }

    /// Takes a real frame to show. Returns whether the display thread has to be woken, and what is not needed any more.
    fn take_in(&mut self, coming: Coming) -> (bool, Option<StartedOver>) {
        let Coming {
            frame,
            showing,
            ready_ns,
        } = coming;
        let plan = showing.plan;
        let paused = ready_ns.saturating_sub(self.last_arrival_ns) > IDLE_NS;
        self.last_arrival_ns = ready_ns;
        self.count += 1;
        // Images begin while frames are delayed already, as they are in Direct for AI and a reserve.
        let more = self.scheduled && self.factor <= 1 && plan.factor > 1;
        self.factor = plan.factor;
        let moment = self.count as f64;
        let previous = self.previous.take().filter(|_| !paused);

        let begins = !self.delayed;
        let wanted = plan.factor > 1 || plan.delay_refreshes > 0;
        // A delay that is not needed any more goes in steps too, or as many refreshes of the game would be left out at once.
        let late = self.scheduled && (self.eases || self.wanted > 0);
        let leaves = !wanted && late && !paused && self.settings.is_synced();
        self.delayed = wanted || leaves;
        self.plain |= leaves;
        // The first one is drawn as it comes, or there would be a gap: images lead up to the second one. Without a clock
        // a slot would be a guess, so then the next ones are as well.
        let scheduled = self.delayed && self.ticking && !begins;
        let mut unused = None;
        if scheduled != self.scheduled {
            self.scheduled = scheduled;
            (self.newest, self.before) = (None, None);
            unused = Some(self.start_over());
            self.eases = scheduled && std::mem::take(&mut self.plain) && !paused;
            (self.wanted, self.stepped_ns) = (0, ready_ns);
        }
        let (slot, wake) = if scheduled {
            // It comes back before it was gone.
            self.eases |= more || wanted && std::mem::take(&mut self.plain);
            // Less than none only takes from the delay for images, not from a reserve.
            let least = if showing.generating || leaves {
                i64::MIN
            } else {
                0
            };
            let lead_ns = self.lead.lead_ns().max(least);
            let placed = self
                .schedule
                .place(&self.clock, ready_ns, lead_ns, showing.interval_ns);
            let slot = self.ease(placed, plan.delay_refreshes, showing.interval_ns, ready_ns);
            // Enough for the images that lead up to it. What the plan has on top is for hitches.
            let least = plan.working_refreshes + (plan.factor - 1) * plan.refreshes_per_image;
            let in_time = slot.number() >= placed.number() + u64::from(least);
            let number = slot.number().max(previous.as_ref().map_or(0, |p| p.slot));
            let from = match previous {
                Some(previous) if showing.images > 1 && in_time => {
                    self.plan_images(previous, &frame, slot, placed.number() + 1, showing)
                }
                _ => number,
            };
            let waiting = self.pacer.len();
            let queued = Queued {
                frame: frame.clone(),
                slot: number,
                moment,
                generated: false,
            };
            self.pacer.push_early(queued, slot, from);
            // When it is full, another one goes.
            self.tally.replaced += u64::from(self.pacer.len() == waiting);
            (number, !self.refreshing)
        } else {
            self.plain |= !wanted;
            let waiting = Waiting {
                frame: frame.clone(),
                moment,
                ready_ns,
                next_ns: ready_ns + showing.interval_ns,
            };
            // Two are enough to choose from, and without a clock there is no choice.
            let outdated = match self.newest.replace(waiting) {
                Some(newest) if self.ticking => self.before.replace(newest).is_some(),
                newest => newest.is_some(),
            };
            self.leave_out(outdated, showing.interval_ns);
            self.fresh = true;
            (self.clock.slot_at(ready_ns), true)
        };
        self.last_slot = slot;
        // Only as long as it is needed: a capture device has few buffers.
        self.previous = (plan.factor > 1).then_some(Real {
            frame,
            slot,
            moment,
        });
        (wake, unused)
    }

    /// Asks the generator for the images before the real frame `b` at `real`. After one refresh to work in the first that
    /// there is time for is `first`. Returns the first slot that `b` may take when they are missing, because it is nearer
    /// to it than the frame before.
    fn plan_images(&mut self, a: Real, b: &Frame, real: Slot, first: u64, showing: Showing) -> u64 {
        let plan = showing.plan;
        let mut from = real.number();
        let mut job = Job::new(self.epoch, a.frame, b.clone(), a.moment);
        job.beat_ns = self.schedule.beat_ns(&self.clock).unwrap_or(b.arrival_ns());
        (job.last, job.real) = (a.slot, real.number().max(a.slot));
        let mut images = 0;
        for (index, slot, phase) in plan.between(a.slot, real, showing.images) {
            if phase > 0.5 {
                from = from.min(slot.number());
            }
            let spare = slot.number().saturating_sub(first);
            // The plan has more than one refresh to work in if the generator needs that.
            let after_first =
                u64::from(index * plan.refreshes_per_image + plan.working_refreshes - 1);
            let spare_ns = spare * self.clock.period_ns();
            job.add(Planned {
                slot,
                phase,
                spare_ns,
                room: Room {
                    spare_ns,
                    after_first_ns: after_first * self.clock.period_ns(),
                },
            });
            images += 1;
        }
        // While there is no generator frames pass as they are.
        if images > 0 && self.generation.is_ready() {
            self.tally.planned += images;
            if !self.generation.push(job) {
                self.tally.unready += images;
                let governor = &mut self.generation.governor;
                governor.pair(true, b.arrival_ns());
                // The generator is still at an earlier one, and says nothing about its time before that is done.
                if governor.all_or_nothing {
                    governor.single(true, b.arrival_ns());
                }
            }
        }
        from
    }

    /// What the generator has to do.
    pub(crate) fn next_task(&mut self, now_ns: u64) -> Task {
        let first_done = self.generation.pace.first_done(now_ns);
        let refresh = self.clock.slot_at(first_done.saturating_sub(DOUBT_NS));
        if let Some(job) = self.generation.waiting() {
            // Only a pair that had to wait. If another one is too slow it has to be tried, to find out when it no longer is.
            job.hopeless = job.has_waited_at(now_ns)
                && job.images().all(|image| image.slot.number() < refresh);
        }
        let task = self
            .generation
            .next(now_ns, self.clock.slot(), &self.settings);
        if let Task::Skip(job) = &task
            && job.epoch == self.epoch
        {
            self.tally.unready += job.images().count() as u64;
            if self.generation.is_ready() {
                self.generation.governor.pair(true, now_ns);
                self.keeps_up(job, now_ns);
            }
        }
        task
    }

    /// The generator knows what is between two frames. False if no images are wanted.
    pub(crate) fn judged(&mut self, job: &Job, found: &Judgement, now_ns: u64) -> bool {
        let images = job.images().count() as u64;
        if found.verdict == crate::Verdict::Loading {
            // The picture has another margin now. From the next frame on there is no delay until it is there again.
            self.generation.loading(true);
            self.tally.withheld += if job.epoch == self.epoch { images } else { 0 };
            return false;
        }
        self.generation.pace.found(now_ns);
        let failed = matches!(found.verdict, crate::Verdict::Failed(_));
        if failed {
            self.generation.pair_failed(now_ns);
        } else {
            self.generation.pair_worked();
        }
        let allowed = self.generation.gate.allows(found);
        if job.epoch != self.epoch {
            return false;
        }
        if failed {
            self.tally.unready += images;
        } else if !allowed {
            self.tally.withheld += images;
        }
        allowed
    }

    /// The generator looked at a frame while its engine was loading.
    pub(crate) fn looked(&mut self, found: &Judgement, now_ns: u64) {
        if matches!(found.verdict, crate::Verdict::Failed(_)) {
            self.generation.pair_failed(now_ns);
        } else {
            self.generation.pair_worked();
            self.generation
                .loading(found.verdict == crate::Verdict::Loading);
        }
    }

    /// The next image of a pair to begin with, if there is one that can still be ready.
    ///
    /// If there is no time for all of them, every second one is left out before the first is begun, so that the others stay
    /// evenly spaced and come in time.
    pub(crate) fn next_image(&mut self, job: &mut Job, now_ns: u64) -> Option<Planned> {
        if job.epoch != self.epoch {
            return None;
        }
        if job.is_new() && !job.is_done() {
            self.make_room(job, now_ns);
        }
        loop {
            let image = *job.images().peekable().peek()?;
            if image.slot.number() <= self.clock.slot() {
                self.tally.unready += 1;
                let slot = self
                    .judge_time(job.moment, &image, job.b.arrival_ns(), now_ns)
                    .0;
                self.pacer.miss(slot);
            } else if !job.is_new() && !self.fits(job, 1, now_ns) {
                // The GPU has something better to do.
                self.tally.unready += 1;
            } else {
                return job.begin(now_ns);
            }
            job.leave_out();
        }
    }

    /// Whether the next `count` images of a pair are likely to be ready in time.
    fn fits(&self, job: &Job, count: usize, now_ns: u64) -> bool {
        let mut done = self.generation.pace.done(job, now_ns).take(count);
        done.all(|(image, done_ns)| done_ns <= self.clock.ns_of(image.slot.number()) + DOUBT_NS)
    }

    /// Tells the governor whether a generator that makes one image per pair takes longer for it than there is from one pair to
    /// the next. A twentieth more means that one in twenty images is missing, however long frames wait for them.
    fn keeps_up(&mut self, job: &Job, now_ns: u64) {
        let (takes_ns, _) = self.generation.pace.takes(job);
        let behind = takes_ns * 20 > job.interval_ns(self.clock.period_ns()) * 21;
        if self.generation.governor.all_or_nothing && job.images().count() == 1 {
            self.generation.governor.single(behind, now_ns);
        }
    }

    fn make_room(&mut self, job: &mut Job, now_ns: u64) {
        self.keeps_up(job, now_ns);
        let count = job.images().count();
        let all = self.fits(job, count, now_ns);
        let (takes_ns, needs_ns) = self.generation.pace.takes(job);
        let period_ns = self.clock.period_ns();
        // Pairs that take longer than the time from one to the next pile up. Those that need more than a refresh to work
        // in and the most lead there is come late anyway.
        let too_much = job.has_waited() && takes_ns > job.interval_ns(period_ns);
        let room = if too_much || needs_ns > 2 * period_ns + DOUBT_NS {
            governor::Room::Never
        } else if all {
            governor::Room::ForAll
        } else {
            governor::Room::NotYet
        };
        let image_ns = self.generation.pace.first_done(0);
        if count > 1 && self.generation.governor.placed(room, image_ns, now_ns) {
            self.lead.forget();
        }
        if all {
            return;
        }
        let mut fewer = job.halved();
        if fewer
            .as_ref()
            .is_none_or(|job| !self.fits(job, usize::MAX, now_ns))
        {
            // Not even those: only the last ones, down to a single one, which is always tried.
            let mut last = job.without_first();
            while let Some(next) = last
                .as_ref()
                .filter(|job| !self.fits(job, usize::MAX, now_ns))
                .and_then(Job::without_first)
            {
                last = Some(next);
            }
            fewer = last;
        }
        let Some(fewer) = fewer else {
            return;
        };
        self.tally.fewer += (count - fewer.images().count()) as u64;
        // Nothing takes the place of an image that is left out on purpose.
        let near = fewer.images().find(|image| image.phase > 0.5);
        let from = near.map_or(job.real, |image| image.slot.number());
        self.pacer.show_from(job.real, from);
        *job = fewer;
    }

    /// Tells the governor how long an image took so far. It counts from the arrival of the later frame, as if the
    /// image were for the first slot there is: where in a refresh frames arrive is for the lead to make up for. A
    /// refresh and a half is more than it can without a delay that is no longer worth it. Returns the slot, which
    /// tells the lead whether to make up for it, and the same as a value: not for that, nor for a new generator,
    /// which is slow at first.
    fn judge_time(
        &mut self,
        pair: f64,
        image: &Planned,
        arrival_ns: u64,
        now_ns: u64,
    ) -> (Slot, bool) {
        let took_ns = now_ns.saturating_sub(arrival_ns + image.spare_ns);
        let slow = took_ns > self.clock.period_ns() * 3 / 2;
        let governor = &mut self.generation.governor;
        let excused = slow || governor.is_warming_up();
        governor.image(pair, slow, now_ns);
        if excused {
            (image.slot.excused(), false)
        } else {
            (image.slot, !image.slot.held_up())
        }
    }

    /// The GPU has finished an image, or failed to. Returns it if it is not needed.
    pub(crate) fn generated(
        &mut self,
        job: &Making,
        image: &Planned,
        made: Option<Frame>,
        now_ns: u64,
    ) -> Option<Frame> {
        let Some(frame) = made else {
            self.generation.image_failed(job.moment, now_ns);
            self.tally.unready += u64::from(job.epoch == self.epoch);
            return None;
        };
        self.generation.image_worked(now_ns);
        self.generation.pace.made(job, now_ns);
        if job.epoch != self.epoch {
            return Some(frame);
        }
        let (slot, counts) = self.judge_time(job.moment, image, frame.arrival_ns(), now_ns);
        if counts {
            // An image needs more lead if its slot is too early. It needs less only as far as the plan has time
            // for processing: what a reserve or the stutter guard adds is for something else.
            let took_ns = now_ns as i64 - job.beat_ns as i64;
            let period_ns = self.clock.period_ns() as i64;
            let least = took_ns - image.room.spare_ns as i64;
            let as_planned = took_ns - image.room.after_first_ns as i64;
            self.lead.finished(least.max(as_planned.min(period_ns)));
        }
        let queued = Queued {
            frame,
            slot: slot.number(),
            moment: job.moment + f64::from(image.phase),
            generated: true,
        };
        let late = self.pacer.insert(queued, slot).err();
        self.tally.unready += u64::from(late.is_some());
        late.map(|queued| queued.frame)
    }

    /// Something of the generator's broke in the middle.
    pub(crate) fn generation_failed(&mut self, now_ns: u64) {
        // Wherever that was, it counts until an image is finished.
        self.generation.image_failed(f64::NAN, now_ns);
    }

    /// The display thread was woken. What to draw now, without waiting for a refresh.
    fn woken(&mut self, line: Line) -> Next {
        let fresh = std::mem::take(&mut self.fresh);
        if self.scheduled || line.on_the_way >= way::FEWER_ON_THE_WAY {
            // Without a clock, showing an image makes room for the next one, and wakes the thread again.
            return Next::Nothing;
        }
        if !self.settings.is_synced() {
            return self.without_delay(u64::MAX);
        }
        match line.latch_ns.filter(|_| self.ticking) {
            Some(latch_ns) => {
                // What is not drawn now has its turn just before the refresh, and by then there may be a newer one.
                let another = |w: &Waiting| w.next_ns + JITTER_NS < latch_ns;
                if !fresh || line.waits || self.newest.as_ref().is_some_and(another) {
                    return Next::Nothing;
                }
                self.without_delay(latch_ns)
            }
            None => self.without_delay(u64::MAX),
        }
    }

    /// A frame without delay is not shown, because a newer one came first.
    fn leave_out(&mut self, left_out: bool, interval_ns: u64) {
        let spare = interval_ns * 10 < self.clock.period_ns() * 9;
        self.tally.replaced += u64::from(left_out);
        self.tally.spare += u64::from(left_out && spare);
    }

    /// Draws the newest frame, or the one before if that is steadier: see [`STEADY_NS`].
    fn without_delay(&mut self, latch_ns: u64) -> Next {
        let Some(newest) = self.newest.take() else {
            return self.same_picture();
        };
        let interval_ns = newest.next_ns - newest.ready_ns;
        let steady = newest.ready_ns + STEADY_NS > latch_ns
            && interval_ns * 10 > self.clock.period_ns() * 9
            && self.kept < MAX_STEADY;
        let Waiting { frame, moment, .. } = match self.before.take() {
            Some(before) if steady => {
                self.kept += 1;
                self.newest = Some(newest);
                before
            }
            before => {
                self.kept = 0;
                self.leave_out(before.is_some(), interval_ns);
                newest
            }
        };
        self.new_picture(frame, 0, moment, false)
    }

    /// What to draw for the refresh that is `LATCH_NS` after `now_ns`, and how many were skipped before it.
    ///
    /// If no drawable is free nothing is taken. A real frame then comes at the next refresh, in place of a generated
    /// image, whose time is over: so it is always one of those that goes.
    fn refresh(&mut self, now_ns: u64, line: Line) -> (Next, u64) {
        let (slot, period_ns) = (self.clock.slot(), self.clock.period_ns());
        let waiting = self.pacer.len();
        if self.clock.tick(now_ns) {
            self.pacer.resync();
            self.schedule.reset();
        }
        self.ticking = true;
        self.called_ns = now_ns;
        let skipped = if std::mem::take(&mut self.resumed) || !self.refreshing {
            0
        } else {
            (self.clock.slot() - slot).saturating_sub(1)
        };
        if self.clock.period_ns() != period_ns {
            self.lead.set_slot_ns(self.clock.period_ns());
        }
        if !self.scheduled {
            // Frames that do not wait for the display were drawn when they came, but for one that had no room.
            let synced = self.settings.is_synced();
            let next = if line.on_the_way >= way::FEWER_ON_THE_WAY || line.waits && synced {
                Next::Nothing
            } else {
                self.without_delay(if synced { now_ns } else { u64::MAX })
            };
            return (next, skipped);
        }
        let full = line.on_the_way >= self.pace.on_the_way();
        let without = skipped + u64::from(full);
        if self.pace.refreshed(1 + skipped, without, now_ns) {
            self.generation.governor.another_pace();
        }
        let three = self.pace.on_the_way() == way::MAX_ON_THE_WAY;
        if full || three && self.cushion.is_enough(line.waits, now_ns) {
            self.tally.replaced += (waiting - self.pacer.len()) as u64;
            return (Next::Nothing, skipped);
        }
        let taken = self.pacer.take(self.clock.slot());
        self.lead.on_refresh(&mut self.pacer, now_ns);
        let gone = waiting - self.pacer.len();
        let next = match taken {
            Take::New(image) => {
                self.tally.replaced += gone as u64 - 1;
                let behind = self.clock.slot().saturating_sub(image.slot);
                self.new_picture(image.frame, behind, image.moment, image.generated)
            }
            Take::Repeat => {
                self.tally.replaced += gone as u64;
                self.same_picture()
            }
        };
        (next, skipped)
    }

    fn new_picture(&mut self, frame: Frame, behind: u64, moment: f64, generated: bool) -> Next {
        // After a change of plan. Going back would be worse than a repeat.
        if moment <= self.shown_moment {
            return self.same_picture();
        }
        self.redraw = false;
        self.shown = Some(frame.clone());
        self.shown_moment = moment;
        Next::Draw {
            frame,
            new: true,
            behind,
            moment,
            generated,
        }
    }

    /// It stays on the screen by itself, unless it has to look different.
    fn same_picture(&mut self) -> Next {
        match &self.shown {
            Some(frame) if std::mem::take(&mut self.redraw) => Next::Draw {
                frame: frame.clone(),
                new: false,
                behind: 0,
                moment: self.shown_moment,
                generated: false,
            },
            _ => Next::Nothing,
        }
    }

    /// Whether to come back at the next refresh. Ask after everything else is done.
    fn wants_refreshes(&mut self, now_ns: u64) -> bool {
        let idle = self.pacer.is_empty()
            && !self.redraw
            && now_ns.saturating_sub(self.last_arrival_ns) > IDLE_NS;
        // Also without delay. Only so it is known what the display has taken, and it stays at its highest rate: without
        // the link a display with 120 Hz went down to 60 for 60 fps, where the way to the screen takes twice as long.
        let refreshing = self.visible && !idle;
        self.resumed |= !self.refreshing;
        self.ticking &= refreshing;
        self.refreshing = refreshing;
        refreshing
    }

    /// Images that came to the pacer after their slot, in total.
    fn overdue(&self) -> u64 {
        self.overdue + self.pacer.missed()
    }

    /// Why there are fewer images than the user chose, or worse ones.
    fn slow(&self) -> Option<Slow> {
        self.generation
            .governor
            .slow()
            .or(self.halved_for_screen.then_some(Slow::Screen))
    }

    /// What was too slow so far says nothing about what comes now.
    fn start_afresh(&mut self) {
        self.generation.governor.start_afresh();
        self.pace = way::Pace::new();
        self.halved_for_screen = false;
        self.cushion = way::Cushion::new();
    }

    /// Whether images are drawn when their frame comes, and handed over at the last moment before a refresh.
    fn holds_images(&self) -> bool {
        self.hold_ns > 0 && !self.scheduled && self.ticking && !self.settings.is_synced()
    }

    /// Whether something waits for `woken`, and not for the next refresh.
    fn is_waiting(&self) -> bool {
        let at_once = !self.ticking || !self.settings.is_synced();
        !self.scheduled && at_once && (self.newest.is_some() || self.redraw)
    }

    /// Draws the picture on the screen again. True if the display thread has to be woken.
    fn redraw(&mut self) -> bool {
        self.redraw = self.shown.is_some();
        self.redraw && !self.refreshing
    }

    fn apply(&mut self, settings: &Settings) -> bool {
        let same = Look::from(settings) == Look::from(&self.settings);
        let kind = |s: &Settings| (s.mode, s.output, s.is_synced());
        if kind(settings) != kind(&self.settings) {
            self.start_afresh();
        }
        self.lead.set_margin_ns(settings.margin.ns());
        if settings.upscale != self.settings.upscale {
            self.enlarge.start_afresh();
        }
        self.settings = settings.clone();
        !same && self.redraw()
    }

    fn show(&mut self, visible: bool) -> Option<Unused> {
        self.visible = visible;
        self.start_afresh();
        (!visible).then(|| self.clear())
    }

    /// Lets go of all frames and forgets how they came.
    fn clear(&mut self) -> Unused {
        self.redraw = false;
        self.wire = Wire::default();
        (self.wanted, self.eases) = (0, false);
        self.generation.pause();
        Unused {
            _newest: self.newest.take(),
            _before: self.before.take(),
            _shown: self.shown.take(),
            _previous: self.previous.take(),
            _enlarged: self.enlarge.stop(),
            _started_over: self.start_over(),
        }
    }
}

impl Pipeline {
    /// Sets the layer up and starts the display thread, which sleeps until frames come. The layer must be in
    /// a window to be shown.
    pub fn new(gpu: Gpu, layer: Retained<CAMetalLayer>) -> Result<Self, MediaError> {
        let renderer = Renderer::new(&gpu)?;
        layer.setDevice(Some(gpu.device()));
        layer.setPixelFormat(Renderer::TARGET);
        // Lets the display read what the GPU wrote without a copy in between.
        layer.setFramebufferOnly(true);
        layer.setOpaque(true);
        layer.setMaximumDrawableCount(way::MAX_ON_THE_WAY);
        // Costs an image at worst. Without it the display thread could wait for ever.
        layer.setAllowsNextDrawableTimeout(true);
        layer.setDisplaySyncEnabled(Settings::default().is_synced());
        // SAFETY: a constant that CoreGraphics defines.
        let srgb = CGColorSpace::with_name(Some(unsafe { kCGColorSpaceSRGB }));
        layer.setColorspace(srgb.as_deref());

        let shared = Arc::new(Shared::new());
        shared.engine().generation.engine = FrameGenEngine::best();
        let generator = Worker::start(gpu.clone(), shared.clone())?;
        let enlarger = enlarge::Worker::start(gpu.clone(), shared.clone())?;
        let mut screen = Screen::new(gpu.clone(), renderer, layer.clone(), shared.clone());
        let display = DisplayLoop::start(Box::new(move |event| screen.handle(event)))?;
        _ = shared.waker.set(display.waker());
        Ok(Pipeline {
            shared,
            layer,
            gpu,
            size: Cell::default(),
            resting: Cell::default(),
            display,
            _generator: generator,
            _enlarger: enlarger,
        })
    }

    /// Connects the display. `make` creates the display link of the view that shows the layer, for this target
    /// and selector: `view.displayLinkWithTarget_selector(target, selector)`. Until then only frames without
    /// delay are shown.
    pub fn follow(&self, make: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>) {
        self.display.follow(make);
    }

    /// The most refreshes per second that the display with the window can do.
    pub fn set_display_hz(&self, hz: u32) {
        let mut engine = self.shared.engine();
        let unused = (engine.display.hz != hz).then(|| engine.set_display_hz(hz));
        let period_ns = engine.clock.period_ns();
        drop(engine);
        drop(unused);
        let mut meter = self.shared.meter();
        if meter.period_ns != period_ns {
            meter.period_ns = period_ns;
            meter.settle(now_ns() + SETTLE_NS);
        }
    }

    /// Takes over all settings, at the next refresh.
    pub fn apply(&self, settings: &Settings) {
        if self.layer.displaySyncEnabled() != settings.is_synced() {
            self.layer.setDisplaySyncEnabled(settings.is_synced());
        }
        let wake = self.shared.engine().apply(settings);
        self.shared.wake(wake);
    }

    /// How images are handed over that do not wait for the display: as soon as they are drawn, or so long before a
    /// refresh, which should keep them whole and costs half a refresh. To find out what macOS makes of it.
    #[cfg(feature = "measure")]
    pub fn hold_until(&self, before_refresh: Duration) {
        self.shared.engine().hold_ns = before_refresh.as_nanos() as u64;
    }

    /// Whether the left half of the window shows what the card sends, for the user to compare.
    pub fn compare(&self, on: bool) {
        self.shared.comparing.store(on, Relaxed);
        self.shared.wake(true);
    }

    /// Where frames go. Use one at a time.
    pub fn sink(&self) -> Box<dyn FrameSink> {
        Box::new(Sink::new(self.shared.clone()))
    }

    /// Calls `listener` when something changes that the user may have to know about, on the capture queue. It must
    /// not wait for anything. The first one stays.
    pub fn listen(&self, listener: impl Fn(Condition) + Send + Sync + 'static) {
        self.shared.listen(listener);
    }

    /// What the sound of these frames goes by. The delay in it follows the screen, without the main thread.
    pub fn sound(&self) -> Arc<Controls> {
        self.shared.meter().sound().clone()
    }

    pub fn stats(&self) -> Stats {
        // The lock is gone when the sorting starts.
        let snapshot = self.shared.meter().snapshot(now_ns());
        let engine = self.shared.engine();
        let (factor, degraded, unavailable) = (
            engine.factor,
            engine.slow(),
            engine.generation.is_unavailable(),
        );
        let upscale_ms = engine.enlarge.waits_ns() as f32 / 1e6;
        let upscale_slow = engine.enlarge.is_too_slow(now_ns());
        let unsynced = !engine.settings.is_synced();
        drop(engine);
        let stats = snapshot.stats();
        let generating = unavailable.then_some(Trouble::Generating);
        Stats {
            degraded,
            factor,
            trouble: stats.trouble.or(generating),
            upscale_ms,
            upscale_slow,
            unsynced,
            ..stats
        }
    }

    /// From the card's stamp on a frame until it is here, in milliseconds. `None` if the card does not say.
    pub fn before_app_ms(&self) -> Option<f32> {
        let usual_ns = self.shared.engine().wire.usual_ns();
        usual_ns.map(|ns| ns as f32 / 1e6)
    }

    pub fn totals(&self) -> Totals {
        let overdue = self.shared.engine().overdue();
        Totals {
            overdue,
            ..self.shared.meter().totals
        }
    }

    /// What this app holds on the way to the screen now.
    #[cfg(feature = "measure")]
    pub fn held(&self) -> crate::Held {
        let size = self.layer.drawableSize();
        crate::Held {
            images: self.shared.meter().line(None, now_ns()).on_the_way as u32,
            metal: self.gpu.device().currentAllocatedSize() as u64,
            size: (size.width as u32, size.height as u32),
            ..crate::Held::now()
        }
    }

    /// Forgets the frames it has. The last picture stays on the screen until another one comes.
    pub fn reset(&self) {
        let unused = self.shared.engine().clear();
        drop(unused);
        self.shared.meter().reset();
    }

    /// Nothing is drawn while the picture is not visible: covered, minimized, or behind a message.
    pub fn set_visible(&self, visible: bool) {
        let mut engine = self.shared.engine();
        if engine.visible == visible {
            return;
        }
        let unused = engine.show(visible);
        drop(engine);
        drop(unused);
        self.shared.meter().visible(visible, now_ns());
    }

    /// The window is changing for about this long. What is lost meanwhile is counted apart.
    pub fn settle(&self, time: Duration) {
        self.shared
            .meter()
            .settle(now_ns() + time.as_nanos() as u64);
    }

    /// Gives back the memory of the images, for as long as there is no picture: with the window closed, or a message
    /// in place of the picture. Call it with `false` before the picture is made visible.
    pub fn rest(&self, rest: bool) {
        if self.resting.replace(rest) == rest {
            return;
        }
        if rest {
            self.layer.setDrawableSize(CGSize::new(16.0, 16.0));
            self.gpu.flush_textures();
        } else {
            let (w, h) = self.size.get();
            self.resize(w, h);
        }
    }

    /// Lets go of what was still in use when [`Pipeline::rest`] began. Call it some seconds later. Without effect if
    /// there is a picture again.
    pub fn still_resting(&self) {
        if !self.resting.get() {
            return;
        }
        // An image that was in flight then stays with the layer until the size changes once more.
        let size = if self.layer.drawableSize().width == 16.0 {
            17.0
        } else {
            16.0
        };
        self.layer.setDrawableSize(CGSize::new(size, size));
        self.gpu.flush_textures();
    }

    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    /// Follows the size of the window, in pixels.
    pub fn resize(&self, w: f64, h: f64) {
        if w < 1.0 || h < 1.0 {
            return;
        }
        self.size.set((w, h));
        if self.resting.get() {
            return;
        }
        self.layer.setDrawableSize(CGSize::new(w, h));
        self.settle(Duration::from_nanos(SETTLE_NS));
        let mut engine = self.shared.engine();
        // Fullscreen or not makes a difference to the compositor.
        engine.start_afresh();
        engine.window = (w as u32, h as u32);
        let wake = engine.redraw();
        drop(engine);
        self.shared.wake(wake);
    }
}

type OnPresented = RcBlock<dyn Fn(NonNull<ProtocolObject<dyn MTLDrawable>>)>;

/// The display thread's part.
struct Screen {
    gpu: Gpu,
    renderer: Renderer,
    layer: Retained<CAMetalLayer>,
    shared: Arc<Shared>,
    /// Used for every image. It finds the times of an image by its drawable, so it holds none of its memory.
    on_presented: OnPresented,
    /// An image that waits for the moment to hand it over.
    held: RefCell<Option<Held>>,
    /// The last frame of the game that was shown, while two halves are compared.
    real: RefCell<Option<Frame>>,
}

/// See [`Pipeline::hold_until`].
struct Held {
    drawable: Retained<ProtocolObject<dyn CAMetalDrawable>>,
    /// The GPU is done with it.
    drawn: Arc<AtomicBool>,
}

// SAFETY: Core Animation lets a rendering thread take drawables of a Metal layer that the main thread has in
// its tree. The block is only used on the display thread, and what it holds is Send and Sync.
unsafe impl Send for Screen {}

/// What to draw.
struct Picture {
    frame: Frame,
    /// What has enlarged it.
    enlarged: Option<UpscaleEngine>,
    /// What has to do it now.
    fast: Option<enlarge::Spec>,
    /// What is counted, if the frame is not on the screen already.
    new: Option<New>,
    /// The last moment to draw for the refresh it is for, 0 if that is not known.
    latch_ns: u64,
    look: Look,
    /// macOS gets it only just before the refresh.
    held: bool,
}

/// The display thread's decisions. They need no screen, so tests can run them.
impl Shared {
    /// The upscaler is done with a frame.
    pub(crate) fn enlarged(&self, number: u64, made: Option<Frame>) {
        self.enlarged_at(number, made, now_ns());
    }

    fn enlarged_at(&self, number: u64, made: Option<Frame>, now_ns: u64) {
        let (wake, unused) = self.engine().enlarged(number, made, now_ns);
        drop(unused);
        self.enlarging.notify_one();
        self.wake(wake);
    }

    fn picture(&self, event: Event, now_ns: u64) -> Option<Picture> {
        let (next, look, latch_ns) = match event {
            Event::Woken => {
                let meter = self.meter();
                let line = meter.line(meter.next_latch(now_ns), now_ns);
                drop(meter);
                let mut engine = self.engine();
                let next = engine.woken(line);
                (next, Look::from(&engine.settings), line.latch_ns)
            }
            Event::Refresh { next_ns } => {
                // Not the time it is now, which jitters.
                let mut meter = self.meter();
                let latch_ns = next_ns.saturating_sub(meter.ahead_ns);
                meter.refresh(latch_ns);
                let line = meter.line(Some(latch_ns), now_ns);
                drop(meter);
                let mut engine = self.engine();
                let (next, skipped) = engine.refresh(latch_ns, line);
                let (look, period_ns) = (Look::from(&engine.settings), engine.clock.period_ns());
                drop(engine);
                let mut meter = self.meter();
                meter.skipped(skipped);
                // The clock follows the display, which may slow down by itself.
                meter.period_ns = period_ns;
                (next, look, line.latch_ns)
            }
        };
        let Next::Draw {
            frame,
            new,
            behind,
            moment,
            generated,
        } = next
        else {
            return None;
        };
        let engine = self.engine();
        let due = match event {
            _ if !engine.settings.is_synced() => Due::Unsynced,
            Event::Woken => Due::AtOnce,
            Event::Refresh { next_ns } => Due::Scheduled { next_ns, behind },
        };
        let new = new.then_some(New {
            arrival_ns: frame.arrival_ns(),
            due,
            moment,
            generated,
        });
        let enlarged = engine.enlarge.made_by(frame.size());
        let fast = engine.enlarge.before_drawing(frame.size(), now_ns);
        let held = engine.holds_images();
        drop(engine);
        Some(Picture {
            enlarged,
            fast,
            frame,
            new,
            latch_ns: latch_ns.unwrap_or(0),
            look,
            held,
        })
    }

    /// Whether the display thread comes back at every refresh. Ask when the picture is drawn.
    fn comes_back(&self, now_ns: u64) -> bool {
        let mut meter = self.meter();
        let (load, way) = (meter.screen(), meter.way);
        drop(meter);
        let mut engine = self.engine();
        if engine.pace.follow(&way, now_ns) {
            engine.generation.governor.another_pace();
        }
        if now_ns.saturating_sub(engine.called_ns) >= engine.clock.period_ns() {
            engine.clock.held_up();
        }
        engine.generation.governor.screen(load, now_ns);
        let tally = std::mem::take(&mut engine.tally);
        let refreshing = engine.wants_refreshes(now_ns);
        let ahead_ns = if engine.holds_images() {
            engine.hold_ns
        } else {
            LATCH_NS + engine.enlarge.ahead_ns(now_ns)
        };
        drop(engine);
        let mut meter = self.meter();
        meter.tally(now_ns, tally);
        meter.ahead_ns = ahead_ns;
        refreshing
    }

    /// The display showed a drawable, or never will if `at_ns` is 0.
    fn presented(&self, drawable: usize, at_ns: u64) {
        self.meter().presented(drawable, at_ns);
        let waiting = self.engine().is_waiting();
        self.wake(waiting);
    }
}

/// Draws on the screen's queue, which is not ordered with the one that fills frames: see [`Gpu::screen_buffer`].
fn draw_to_screen(
    gpu: &Gpu,
    renderer: &Renderer,
    (before, frame): (Option<Frame>, Frame),
    target: &ProtocolObject<dyn MTLTexture>,
    look: &Look,
    present: impl FnOnce(&ProtocolObject<dyn MTLCommandBuffer>),
    done: impl FnOnce(Result<Duration, MediaError>) + Send + 'static,
) -> Result<(), MediaError> {
    let commands = gpu.screen_buffer(&frame)?;
    renderer.draw_beside(&commands, before.as_ref(), &frame, target, look)?;
    present(&commands);
    // Holds the frames until the screen has read them.
    gpu.commit_then(&commands, (before, frame), done);
    Ok(())
}

impl Screen {
    fn new(
        gpu: Gpu,
        renderer: Renderer,
        layer: Retained<CAMetalLayer>,
        shared: Arc<Shared>,
    ) -> Screen {
        let presented = shared.clone();
        let on_presented =
            RcBlock::new(move |drawable: NonNull<ProtocolObject<dyn MTLDrawable>>| {
                guard(|| {
                    // SAFETY: Metal passes the drawable, which is valid during the call.
                    let drawable = unsafe { drawable.as_ref() };
                    let (id, at_ns) = (drawable.drawableID(), ns(drawable.presentedTime()));
                    presented.presented(id, at_ns);
                });
            });
        Screen {
            gpu,
            renderer,
            layer,
            shared,
            on_presented,
            held: RefCell::default(),
            real: RefCell::default(),
        }
    }

    /// Returns whether to come back at every refresh.
    fn handle(&mut self, event: Event) -> bool {
        guard(|| self.show(event)).unwrap_or_else(|| {
            // The image is lost. Come back: if this paused the link, nobody might wake the thread.
            self.shared.meter().undrawn(now_ns());
            true
        })
    }

    fn show(&mut self, event: Event) -> bool {
        if let Event::Refresh { next_ns } = event {
            // A frame that is shown without delay does not wait for that. The sooner it is drawn, the surer it is seen at
            // this refresh.
            let latch_ns = next_ns.saturating_sub(self.shared.meter().ahead_ns);
            display::wait_until(latch_ns, || {
                self.show_next(Event::Woken);
            });
            self.hand_over();
        }
        self.show_next(event);
        self.shared.comes_back(now_ns())
    }

    fn show_next(&self, event: Event) {
        if let Some(picture) = self.shared.picture(event, now_ns())
            && self.draw(picture).is_err()
        {
            self.shared.meter().undrawn(now_ns());
        }
    }

    /// Hands over the image that waits for this moment. One that is not drawn yet would change the picture in the middle
    /// of a refresh, so it waits for the next one.
    fn hand_over(&self) {
        let mut held = self.held.borrow_mut();
        if let Some(image) = held.take_if(|image| image.drawn.load(Relaxed)) {
            let id = image.drawable.drawableID();
            self.shared.meter().handed_over(id, now_ns());
            image.drawable.present();
        }
    }

    /// Keeps an image until the moment to hand it over. If there is one already, that is never seen.
    fn hold(&self, image: Held) {
        if let Some(before) = self.held.replace(Some(image)) {
            self.shared.presented(before.drawable.drawableID(), 0);
        }
    }

    /// What the left half shows, while two halves are compared: the game as the card sends it.
    fn beside(&self, picture: &Picture) -> Option<Frame> {
        if !self.shared.comparing.load(Relaxed) {
            self.real.take();
            return None;
        }
        if picture.new.as_ref().is_some_and(|new| !new.generated) {
            self.real.replace(Some(picture.frame.clone()));
        }
        self.real.borrow().clone()
    }

    fn draw(&self, picture: Picture) -> Result<(), MediaError> {
        let before = self.beside(&picture);
        // First, so that the GPU does it while this waits.
        let Picture {
            frame,
            enlarged,
            new,
            latch_ns,
            look,
            held,
            ..
        } = self.shared.enlarge_now(picture);
        // Waits if all of them are on their way or on the screen, so nothing may be locked here: only this thread
        // stands still. Without one after a second it gives up.
        let asked_ns = now_ns();
        let drawable = self
            .layer
            .nextDrawable()
            .ok_or(MediaError::Create("drawable"))?;
        let blocked_ns = now_ns() - asked_ns;
        let id = drawable.drawableID();
        let texture = drawable.texture();
        let shared = self.shared.clone();
        let drawn = Arc::new(AtomicBool::new(false));
        let is_drawn = drawn.clone();
        draw_to_screen(
            &self.gpu,
            &self.renderer,
            (before, frame),
            &texture,
            &look,
            |commands| {
                let mut meter = self.shared.meter();
                meter.blocked(blocked_ns);
                meter.presenting(id, new, latch_ns, now_ns());
                meter.enlarged(enlarged);
                drop(meter);
                // SAFETY: Metal copies the block, which is Send and Sync.
                unsafe { drawable.addPresentedHandler(RcBlock::as_ptr(&self.on_presented)) };
                if !held {
                    commands.presentDrawable(ProtocolObject::from_ref(&*drawable));
                }
            },
            move |time| {
                match time {
                    Ok(time) => shared.meter().drawn(id, time.as_nanos() as u64, now_ns()),
                    Err(_) => shared.meter().failed(id),
                }
                is_drawn.store(true, Relaxed);
            },
        )?;
        if held {
            self.hold(Held { drawable, drawn });
        }
        Ok(())
    }
}

/// The capture queue's part.
struct Sink {
    shared: Arc<Shared>,
    cadence: Cadence,
    selector: PlanSelector,
    size: (u32, u32),
    signal_hz: u32,
    /// What the listener knows.
    told: Option<Condition>,
    /// Frames since the last one that was passed on, and between that and the one before.
    since: u32,
    last_since: u32,
}

/// Nominal time between new frames at this rate. 0 if it is not known.
fn nominal_ns(rate: ContentRate) -> u64 {
    let fps = match rate {
        ContentRate::Unknown => return 0,
        ContentRate::F30 => 30,
        ContentRate::F40 => 40,
        ContentRate::F60 => 60,
        ContentRate::F120 => 120,
    };
    1_000_000_000 / fps
}

/// Lets go of the engine and wakes the generator and the upscaler if there is something for them.
fn engine_work(shared: &Shared, engine: MutexGuard<'_, Engine>, now_ns: u64) {
    let needed = engine.generation.has_task(now_ns);
    let enlarging = engine.enlarge.has_task(now_ns);
    drop(engine);
    if enlarging {
        shared.enlarging.notify_one();
    }
    if needed {
        shared.work.notify_one();
    }
}

impl Sink {
    /// Nominal time since the frame that was passed on last. Counted in frames of the signal, so that a frame that
    /// the game delivered late is seen as that. If the signal is no multiple of the content, as with 40 fps at 60 Hz,
    /// frames come after 17 and 33 ms in turn although the game runs evenly, so then in frames of the content.
    ///
    /// The second value is false when the frames cannot be of that rate.
    fn interval_ns(&self, rate: ContentRate) -> (u64, bool) {
        let passed_ns = u64::from(self.since) * 1_000_000_000 / u64::from(self.signal_hz);
        let content_ns = nominal_ns(rate);
        if content_ns == 0
            || self
                .signal_hz
                .is_multiple_of((1_000_000_000 / content_ns) as u32)
        {
            return (passed_ns, true);
        }
        // Without repeated frames in between it is another rate, or the repeats are not recognized.
        if self.since == 1 && self.last_since == 1 {
            return (passed_ns, false);
        }
        let intervals = ((passed_ns + content_ns / 2) / content_ns).max(1);
        (intervals * content_ns, true)
    }

    fn new(shared: Arc<Shared>) -> Sink {
        Sink {
            shared,
            cadence: Cadence::new(60, 0),
            selector: PlanSelector::new(),
            size: (0, 0),
            signal_hz: 60,
            told: None,
            since: 0,
            last_since: 0,
        }
    }

    /// Tells the listener if something changed. Called for every frame, so that nobody has to look by a timer.
    fn tell(&mut self) {
        let now = self.shared.condition();
        if self.told != Some(now)
            && let Some(listener) = self.shared.listener.get()
        {
            self.told = Some(now);
            listener(now);
        }
    }
}

/// What the settings ask for with frames of a game that runs at this rate. `able` is what the generator can do with them, and
/// `holds` whether each one waits until it is enlarged. The panel says by this what a setting does.
pub fn plan_input(
    settings: &Settings,
    rate: ContentRate,
    display_hz: u32,
    able: Able,
    holds: bool,
) -> PlanInput {
    // In Direct a reserve would only make frames later, but for those that AI enlarges, which takes now less than a refresh and
    // now more.
    let direct = settings.mode == FrameGenMode::Direct;
    let spare = settings.is_synced() && (!direct || holds);
    PlanInput {
        mode: settings.mode,
        rate,
        // Nor does it leave out half the frames of a game that runs at 120.
        output: if direct {
            OutputFps::F120
        } else {
            settings.output
        },
        display_hz,
        reserve: if spare { settings.reserve } else { 0 },
        stutter_guard: settings.stutter_guard,
        able,
    }
}

/// What enlarges frames of this size, so many a second, in a window with so many pixels, and how large they become. `None` if
/// only the filter of the window does.
pub fn enlarges(
    settings: &Settings,
    source: (u32, u32),
    window: (u32, u32),
    fps: u32,
) -> Option<(UpscaleEngine, (u32, u32))> {
    let every_ns = 1_000_000_000 / u64::from(fps.max(1));
    let spec = enlarge::Spec::new(settings, source, window, every_ns)?;
    Some((spec.engine, spec.target))
}

impl FrameSink for Sink {
    fn frame(&mut self, frame: Frame, change: Change) {
        if frame.size() != self.size {
            self.reset(frame.size(), self.signal_hz);
        }
        let arrival_ns = frame.arrival_ns();
        let reading = self.cadence.read(change);
        {
            let mut meter = self.shared.meter();
            meter.arrived(arrival_ns);
            meter.checked(now_ns().saturating_sub(arrival_ns));
            meter.judged(arrival_ns, change, reading);
        }
        let mut engine = self.shared.engine();
        engine.wire.came(&frame);
        self.cadence.set_override(engine.settings.content);
        let (display_hz, _unused) = engine.display_hz(arrival_ns);
        let settings = &engine.settings;
        let able = engine.generation.able(frame.size());
        let holds = engine.enlarge.holds_frames(arrival_ns);
        let chosen = plan_input(settings, reading.rate, display_hz, able, holds);
        // Of a display with 120, every second one.
        let output = if engine.pace.every_second() {
            OutputFps::F60
        } else {
            chosen.output
        };
        let input = PlanInput { output, ..chosen };
        let auto = settings.auto_degrade;
        let quality = generator::quality(settings, engine.generation.engine);
        let full = self.selector.update(input, arrival_ns);
        // An engine that makes one image per frame has nothing for the refreshes in between anyway.
        engine.halved_for_screen = self.selector.plan(chosen).factor > full.factor;
        engine
            .generation
            .governor
            .follow(quality, auto, full.factor);
        engine.generation.governor.all_or_nothing =
            engine.generation.engine == FrameGenEngine::Apple;
        if engine.generation.governor.has_given_up() {
            engine.generation.pace = Default::default();
            engine.lead.forget();
        }
        let image_ns = engine.generation.pace.first_done(0);
        if engine.generation.governor.tick(image_ns, arrival_ns) {
            engine.generation.pace.try_more();
            engine.lead.forget();
        }
        // The rate that the plan is for, beyond doubt. Otherwise the images would be at the wrong moments.
        let certain = reading.rate != ContentRate::Unknown && reading.rate == self.selector.rate();
        let plan = engine.generation.governor.reduce(full);
        // Already when the rate is seen, a second before the plan is for it: making a generator takes a while.
        let soon = GenPlan::new(input.mode, input.rate, input.output, input.display_hz)
            .within(input.able, display_hz);
        if (soon.factor > 1 || plan.factor > 1 && certain) && engine.visible {
            engine.generation.want(frame.size(), arrival_ns);
        }
        if reading.is_new {
            engine.generation.show(&frame);
        }
        let in_use = engine.generation.is_in_use(full.factor > 1);
        let generating = in_use && !engine.generation.governor.rests();
        let plan = if full.factor > 1 && !generating {
            let direct = PlanInput {
                mode: FrameGenMode::Direct,
                reserve: 0,
                ..input
            };
            self.selector.plan(direct)
        } else {
            plan
        };
        self.since += 1;
        // Without delay duplicates are shown as well: a small change between them, as in a menu, must not be lost.
        // In a schedule they would take the slots of the images between new frames.
        if self.since < plan.keep_every || generating && !reading.is_new {
            engine_work(&self.shared, engine, arrival_ns);
            self.tell();
            return;
        }
        let (interval_ns, plausible) = self.interval_ns(reading.rate);
        (self.last_since, self.since) = (self.since, 0);
        let images = if generating && certain && plausible {
            stretched_images(&plan, interval_ns, nominal_ns(reading.rate))
        } else {
            1
        };
        let period_ns = engine.clock.period_ns();
        let every_ns = u64::from(plan.keep_every) * 1_000_000_000 / u64::from(self.signal_hz);
        let spec = enlarge::Spec::new(&engine.settings, frame.size(), engine.window, every_ns);
        engine.enlarge.want(spec, arrival_ns);
        let (wake, _unused_too) = engine.arrive(
            frame,
            Showing {
                plan,
                interval_ns,
                game_ns: nominal_ns(reading.rate).max(interval_ns),
                images,
                generating,
                // Never to the last bit: a card adds noise to every frame.
                same: !reading.is_new,
            },
        );
        engine_work(&self.shared, engine, arrival_ns);
        self.shared.meter().interval_ns = if images > 1 {
            u64::from(plan.refreshes_per_image) * period_ns
        } else {
            interval_ns
        };
        self.shared.wake(wake);
        self.tell();
    }

    fn reset(&mut self, size: (u32, u32), signal_hz: u32) {
        self.size = size;
        self.signal_hz = signal_hz.max(1);
        self.cadence = Cadence::new(signal_hz, ChangeMeter::grid_points(size.0, size.1));
        self.selector = PlanSelector::new();
        self.since = 0;
        let unused = self.shared.engine().clear();
        drop(unused);
        self.shared.meter().reset();
    }
}

pub(crate) mod enlarge;
#[cfg(test)]
mod screen_tests;
#[cfg(test)]
mod simulation;
pub(crate) mod way;
#[cfg(test)]
mod tests {
    use super::*;
    use b30_core::cadence::ContentRate;

    const MS: u64 = 1_000_000;
    /// A 120 Hz display.
    const REFRESH: u64 = 8_333_333;
    const START: u64 = 1_000 * MS;

    /// So many images are on the way.
    fn way(on_the_way: usize) -> Line {
        Line {
            on_the_way,
            ..Line::default()
        }
    }

    fn frame(arrival_ns: u64) -> Frame {
        Frame::from_nv12(16, 16, &[128; 384], arrival_ns, arrival_ns).unwrap()
    }

    fn plan(output: OutputFps, rate: ContentRate) -> GenPlan {
        GenPlan::new(FrameGenMode::Direct, rate, output, 120)
    }

    fn direct() -> GenPlan {
        plan(OutputFps::F120, ContentRate::F60)
    }

    fn showing(plan: GenPlan, interval_ns: u64) -> Showing {
        Showing {
            plan,
            interval_ns,
            game_ns: interval_ns,
            images: 1,
            generating: false,
            same: false,
        }
    }

    /// Whether the display thread is woken.
    fn arrive(engine: &mut Engine, frame: Frame, showing: Showing) -> bool {
        engine.arrive(frame, showing).0
    }

    /// Arrival of the frame that is drawn anew.
    fn arrival(next: Next) -> Option<u64> {
        match next {
            Next::Draw {
                frame, new: true, ..
            } => Some(frame.arrival_ns()),
            _ => None,
        }
    }

    /// Whatever slot the frame before had. A frame that waits for one of another clock would be the last picture.
    #[test]
    fn a_slot_is_never_much_further_away_than_the_delay() {
        for last in [1_000_000, 0] {
            let mut engine = Engine::new();
            (engine.wanted, engine.apart, engine.eases) = (6, 6, true);
            engine.last_slot = last;
            let mut apart = Vec::new();
            for i in 0..40 {
                let placed = Slot::from(500 + 4 * i);
                let now = START + 4 * i * REFRESH;
                let slot = engine.ease(placed, 3, 4 * REFRESH, now).number();
                engine.last_slot = slot;
                apart.push(slot - placed.number());
            }
            assert!(apart.iter().all(|apart| *apart <= 7), "{apart:?}");
            assert_eq!(apart[39], 3, "{apart:?}");
        }
    }

    #[test]
    fn the_way_from_the_card_is_the_usual_one_of_the_last_second() {
        let mut engine = Engine::new();
        let come = |engine: &mut Engine, took_ns| {
            let frame = Frame::from_nv12(16, 16, &[128; 384], START, START + took_ns).unwrap();
            engine.wire.came(&frame);
            engine.wire.usual_ns()
        };
        for _ in 0..9 {
            assert_eq!(come(&mut engine, 18 * MS), None);
        }
        assert_eq!(come(&mut engine, 18 * MS), Some(18 * MS));
        // Some are held up, and some have no stamp.
        for took_ns in [40 * MS, 90 * MS, 0, 35 * MS, 0, 0] {
            assert_eq!(come(&mut engine, took_ns), Some(18 * MS));
        }
        // Another card, or a hub in between.
        for _ in 0..60 {
            come(&mut engine, 31 * MS);
        }
        assert_eq!(engine.wire.usual_ns(), Some(31 * MS));
        drop(engine.clear());
        assert_eq!(engine.wire.usual_ns(), None);
    }

    #[test]
    fn without_a_picture_the_images_are_small() {
        let layer = CAMetalLayer::new();
        let pipeline = Pipeline::new(Gpu::new().unwrap(), layer.clone()).unwrap();
        let size = || (layer.drawableSize().width, layer.drawableSize().height);
        pipeline.resize(1280.0, 720.0);
        assert_eq!(size(), (1280.0, 720.0));
        pipeline.rest(true);
        pipeline.rest(true);
        assert_eq!(size(), (16.0, 16.0));
        // The window may change meanwhile, for example to come back on another display.
        pipeline.resize(2560.0, 1440.0);
        assert_eq!(size(), (16.0, 16.0));
        pipeline.rest(false);
        assert_eq!(size(), (2560.0, 1440.0));
        pipeline.rest(false);
        pipeline.resize(640.0, 360.0);
        assert_eq!(size(), (640.0, 360.0));
    }

    #[test]
    fn the_layer_waits_for_the_display_unless_direct_is_not_to() {
        let layer = CAMetalLayer::new();
        let pipeline = Pipeline::new(Gpu::new().unwrap(), layer.clone()).unwrap();
        let synced = |mode, screen_sync| {
            pipeline.apply(&Settings {
                mode,
                screen_sync,
                ..Settings::default()
            });
            (layer.displaySyncEnabled(), pipeline.stats().unsynced)
        };
        let (yes, no) = ((true, false), (false, true));
        assert!(layer.displaySyncEnabled());
        assert_eq!(synced(FrameGenMode::Direct, true), yes);
        assert_eq!(synced(FrameGenMode::Direct, false), no);
        assert_eq!(synced(FrameGenMode::Smooth, false), yes);
        assert_eq!(synced(FrameGenMode::Direct, false), no);
        assert_eq!(synced(FrameGenMode::Direct, true), yes);
    }

    #[test]
    fn the_last_image_goes_only_without_a_picture() {
        let layer = CAMetalLayer::new();
        let pipeline = Pipeline::new(Gpu::new().unwrap(), layer.clone()).unwrap();
        let size = || (layer.drawableSize().width, layer.drawableSize().height);
        pipeline.resize(1280.0, 720.0);
        pipeline.rest(true);
        // Another size each time, as the layer does nothing for the same one.
        for other in [17.0, 16.0, 17.0] {
            pipeline.still_resting();
            assert_eq!(size(), (other, other));
        }
        // Opened again before the time was over.
        pipeline.rest(false);
        pipeline.still_resting();
        assert_eq!(size(), (1280.0, 720.0));
        pipeline.rest(true);
        assert_eq!(size(), (16.0, 16.0));
    }

    #[test]
    fn direct_draws_every_frame_at_once() {
        let mut engine = Engine::new();
        // Jitter that a schedule would even out by holding frames back.
        for i in 0..600u64 {
            let at = START + i * 1_001_000_000 / 60 + [0, 3, 1, 5, 2][i as usize % 5] * MS;
            assert!(
                arrive(&mut engine, frame(at), showing(direct(), 16 * MS)),
                "wakes"
            );
            assert_eq!(arrival(engine.woken(way(1))), Some(at));
            // Without the display link macOS lowers the refreshes to the rate of the frames, and all takes twice as long.
            assert!(engine.wants_refreshes(at));
            assert_eq!(arrival(engine.woken(way(0))), None);
        }
    }

    #[test]
    fn direct_shows_only_the_newest_of_several() {
        let mut engine = Engine::new();
        assert!(!engine.is_waiting());
        for ms in 1..=5 {
            arrive(
                &mut engine,
                frame(START + ms * MS),
                showing(direct(), 16 * MS),
            );
            // Another image would come behind these two.
            assert_eq!(arrival(engine.woken(way(2))), None);
            assert!(engine.is_waiting());
        }
        assert_eq!(arrival(engine.woken(way(1))), Some(START + 5 * MS));
        assert!(!engine.is_waiting());
        assert_eq!(arrival(engine.woken(way(0))), None);
    }

    /// Runs `count` refreshes with a frame a millisecond before every second one. The time each frame waits: the
    /// first not at all, because the clock does not run yet.
    fn scheduled(engine: &mut Engine, start: u64, count: u64, plan: GenPlan) -> Vec<u64> {
        let mut waits = Vec::new();
        for i in 0..count {
            let now = start + i * REFRESH;
            if i % 2 == 0 {
                let wake = arrive(engine, frame(now - MS), showing(plan, 2 * REFRESH));
                assert_eq!(wake, i == 0, "only once");
                let at_once = arrival(engine.woken(way(0)));
                assert_eq!(at_once.is_some(), i == 0);
                waits.extend(at_once.map(|_| 0));
            }
            waits.extend(arrival(engine.refresh(now, way(0)).0).map(|at| now - at));
            assert!(engine.wants_refreshes(now));
        }
        waits
    }

    #[test]
    fn a_reserve_delays_by_its_refreshes() {
        let waits = scheduled(&mut Engine::new(), START, 240, direct().with_reserve(2));
        assert!(waits.len() > 115, "{}", waits.len());
        // Each waits for the refresh a millisecond later, and then two more.
        for wait in &waits[1..] {
            assert!(wait.abs_diff(2 * REFRESH + MS) < MS / 2, "{wait}");
        }
    }

    #[test]
    fn a_schedule_sleeps_without_frames_and_wakes_for_the_next() {
        let mut engine = Engine::new();
        let plan = direct().with_reserve(1);
        let mut start = START;
        // Shortly after, and much later.
        for sleep in [300 * MS, 60_000 * MS] {
            let waits = scheduled(&mut engine, start, 60, plan);
            assert!(waits.len() >= 29, "{}", waits.len());
            let last = start + 58 * REFRESH - MS;
            for i in 60.. {
                let now = start + i * REFRESH;
                let (_, skipped) = engine.refresh(now, way(0));
                assert_eq!(skipped, 0);
                if !engine.wants_refreshes(now) {
                    assert!(now - last > 250 * MS && now - last < 260 * MS);
                    break;
                }
            }
            start += sleep + 60 * REFRESH;
        }
    }

    #[test]
    fn skipped_refreshes_are_counted() {
        let mut engine = Engine::new();
        arrive(
            &mut engine,
            frame(START),
            showing(direct().with_reserve(1), 16 * MS),
        );
        for (at, skipped) in [(0, 0), (1, 0), (2, 0), (5, 2), (6, 0), (8, 1)] {
            assert_eq!(
                engine.refresh(START + at * REFRESH, way(0)).1,
                skipped,
                "{at}"
            );
            assert!(engine.wants_refreshes(START + at * REFRESH));
        }
    }

    #[test]
    fn a_stall_is_skipped_refreshes_and_a_sleep_is_not() {
        let mut engine = Engine::new();
        let plan = direct().with_reserve(1);
        scheduled(&mut engine, START, 40, plan);
        // Nobody asked for this pause.
        let stalled = START + 100 * REFRESH;
        arrive(&mut engine, frame(stalled - MS), showing(plan, 2 * REFRESH));
        assert_eq!(engine.refresh(stalled, way(0)).1, 60);
        for i in 1.. {
            let now = stalled + i * REFRESH;
            engine.refresh(now, way(0));
            if !engine.wants_refreshes(now) {
                break;
            }
        }
        // Woken a short time after going to sleep.
        let woken = stalled + 40 * REFRESH;
        arrive(&mut engine, frame(woken - MS), showing(plan, 2 * REFRESH));
        assert_eq!(arrival(engine.woken(way(0))), Some(woken - MS));
        assert!(engine.wants_refreshes(woken - MS));
        assert_eq!(engine.refresh(woken, way(0)).1, 0);
    }

    #[test]
    fn frames_that_are_never_drawn_are_counted() {
        let mut engine = Engine::new();
        for i in 0..4 {
            arrive(
                &mut engine,
                frame(START + i * MS),
                showing(direct(), 16 * MS),
            );
        }
        assert_eq!(engine.tally.replaced, 3);
        assert!(arrival(engine.woken(way(0))).is_some());
        arrive(
            &mut engine,
            frame(START + 16 * MS),
            showing(direct(), 16 * MS),
        );
        assert_eq!(engine.tally.replaced, 3, "that one was drawn");

        // The pacer catches up by leaving frames out.
        let mut engine = Engine::new();
        let plan = direct().with_reserve(1);
        let mut drawn = scheduled(&mut engine, START, 40, plan).len() as u64;
        for i in 0..5 {
            let at = START + (40 + 2 * i) * REFRESH - MS;
            arrive(&mut engine, frame(at), showing(plan, 2 * REFRESH));
        }
        for i in 50..70 {
            let (next, _) = engine.refresh(START + i * REFRESH, way(0));
            drawn += u64::from(arrival(next).is_some());
        }
        assert!(engine.pacer.is_empty());
        assert!(engine.tally.replaced > 0);
        assert_eq!(drawn + engine.tally.replaced, 25);
    }

    #[test]
    fn an_image_knows_how_late_it_is_drawn() {
        let mut engine = Engine::new();
        let plan = direct().with_reserve(1);
        scheduled(&mut engine, START, 40, plan);
        assert_eq!(engine.overdue(), 0);
        // It comes when its slot is over, as after a hiccup on USB.
        let now = START + 44 * REFRESH;
        for i in 40..=44 {
            engine.refresh(START + i * REFRESH, way(0));
        }
        arrive(&mut engine, frame(now), showing(plan, 2 * REFRESH));
        let (next, _) = engine.refresh(now + REFRESH, way(0));
        let Next::Draw { behind, .. } = next else {
            panic!("{next:?}");
        };
        assert!((2..=4).contains(&behind), "{behind}");
        assert_eq!(engine.overdue(), 1);
        drop(engine.clear());
        assert_eq!(engine.overdue(), 1, "it stays in the total");
    }

    #[test]
    fn delay_can_be_switched_on_and_off() {
        let mut engine = Engine::new();
        for round in 0..3 {
            let start = START + round * 1_000 * MS;
            arrive(
                &mut engine,
                frame(start - 20 * MS),
                showing(direct(), 16 * MS),
            );
            assert_eq!(arrival(engine.woken(way(0))), Some(start - 20 * MS));
            assert!(engine.wants_refreshes(start - 20 * MS));
            let waits = scheduled(&mut engine, start, 40, direct().with_reserve(1));
            assert!(waits.len() >= 19, "{}", waits.len());
        }
    }

    #[test]
    fn hidden_means_no_work() {
        for plan in [direct(), direct().with_reserve(1)] {
            let mut engine = Engine::new();
            arrive(&mut engine, frame(START), showing(plan, 16 * MS));
            drop(engine.show(false));
            assert!(matches!(engine.woken(way(0)), Next::Nothing));
            assert!(!engine.wants_refreshes(START));
            assert!(!arrive(
                &mut engine,
                frame(START + 10 * MS),
                showing(plan, 16 * MS)
            ));
            let changed = Settings {
                gamma: 5,
                ..Settings::default()
            };
            assert!(!engine.apply(&changed));
            assert!(engine.shown.is_none() && engine.newest.is_none());
            assert!(engine.pacer.is_empty());
            drop(engine.show(true));
            assert!(arrive(
                &mut engine,
                frame(START + 20 * MS),
                showing(plan, 16 * MS)
            ));
        }
    }

    #[test]
    fn a_new_look_or_size_draws_the_picture_once_more() {
        let mut engine = Engine::new();
        assert!(!engine.redraw(), "there is no picture");
        arrive(&mut engine, frame(START), showing(direct(), 16 * MS));
        assert_eq!(arrival(engine.woken(way(0))), Some(START));

        let mut settings = Settings {
            volume: 3,
            ..Settings::default()
        };
        assert!(!engine.apply(&settings), "sound is not drawn");
        settings.brightness = 10;
        assert!(engine.apply(&settings));
        assert!(matches!(engine.woken(way(2)), Next::Nothing));
        assert!(engine.is_waiting());
        assert!(matches!(
            engine.woken(way(1)),
            Next::Draw { new: false, .. }
        ));
        assert!(matches!(engine.woken(way(0)), Next::Nothing));
        assert!(engine.redraw());
    }

    #[test]
    fn output_60_shows_every_second_frame_of_120() {
        let shared = Arc::new(Shared::new());
        let mut sink = Sink::new(shared.clone());
        sink.reset((16, 16), 120);
        let mut images = Vec::new();
        for i in 0..600u64 {
            if i == 300 {
                shared.engine().settings.output = OutputFps::F60;
            }
            let now = START + i * REFRESH;
            let moving = Change {
                strength: 1e6,
                changed: Some(0.9),
            };
            sink.frame(frame(now), moving);
            images.push(arrival(shared.engine().woken(way(0))).is_some());
        }
        let count = |range: std::ops::Range<usize>| images[range].iter().filter(|s| **s).count();
        assert_eq!((count(100..300), count(310..510)), (200, 100));
        let stats = shared.meter().snapshot(START + 600 * REFRESH).stats();
        assert_eq!(stats.content, ContentRate::F120);
        assert!((stats.in_fps - 120.0).abs() < 0.5, "{}", stats.in_fps);
    }
}
