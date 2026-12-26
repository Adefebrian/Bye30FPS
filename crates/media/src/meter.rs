//! What the pipeline measures about itself.

use std::sync::Arc;

use b30_core::cadence::{Change, ContentRate, Reading};
use b30_core::drift::DelayFollower;

use crate::Controls;
use crate::governor::Slow;
use crate::pipeline::LATCH_NS;
use crate::pipeline::way::{self, Line, MAX_WAY, Way};
use crate::upscale::UpscaleEngine;

/// The past that [`Stats`] describes.
const WINDOW_NS: u64 = 10_000_000_000;
/// More than arrive or are shown in that time.
const REMEMBERED: usize = 1500;
/// Rates are taken from this much of the past, so that they follow quickly.
const RATE_NS: u64 = 1_000_000_000;
/// Images handed over lately. The layer has three drawables, so no more than that are waiting.
const PRESENTS: usize = 8;
/// The images that [`Stats::ready_ms`] is about.
const READY: usize = 128;
/// So many images in a row that could not be drawn are no accident.
const CANNOT_DRAW: u32 = 5;
/// After this long an image no longer counts as on its way. Metal does not always say what became of it.
const LOST_NS: u64 = 100_000_000;
/// Time to wake up and draw, and the jitter of the display's own times.
const SLACK_NS: u64 = 1_000_000;
/// After a longer pause between frames the source paused.
const PAUSE_NS: u64 = 250_000_000;
/// The most refreshes that one gap counts for in [`ScreenLoad`]. A single long one is a hitch, not a slow screen.
const MAX_LOST: u64 = 4;
/// What is lost this soon after the first frame, or after the window appeared, is counted apart.
pub(crate) const SETTLE_NS: u64 = 1_000_000_000;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stats {
    /// Frames per second that arrive, duplicates included.
    pub in_fps: f32,
    pub content: ContentRate,
    /// New pictures of the game that came in the last second, so a game that drops frames has fewer than `content`
    /// says. `None` while the picture stands still, or new ones cannot be told from repeated ones.
    pub game_fps: Option<f32>,
    /// Hardly anything in the picture changes, and not as often as the game has new pictures, as in a pause where only a
    /// flame flickers. How fast the game runs then nobody can tell.
    pub still: bool,
    /// New images per second on the screen.
    pub out_fps: f32,
    /// How many of them were generated.
    pub made_fps: f32,
    /// From the arrival of a frame until the display takes its image: then the top of the picture changes, and the bottom
    /// one refresh later. The delays of the card and of the display itself come on top. If images do not wait for a refresh
    /// (`Settings::is_synced`) it goes by the time that macOS tells, and nobody has checked that one with a camera.
    pub delay_ms_p50: f32,
    pub delay_ms_p95: f32,
    /// [`Totals::missed`] in percent of the refreshes. In a window every image without delay takes one refresh
    /// longer than it has to, because the compositor draws it first, so there it is high even when the picture
    /// is even. That is not so in fullscreen.
    pub missed_pct: f32,
    /// Images that were never shown in percent of those there were to show, because they were not ready in time, a newer one
    /// came first or they could not be drawn. Late ones were shown. Frames that come faster than the display refreshes
    /// do not count.
    pub lost_pct: f32,
    /// GPU time per image.
    pub gpu_ms: f32,
    /// Images do not wait for a refresh of the display. Then the delays are only what macOS tells.
    pub unsynced: bool,
    /// Refreshes from the last moment to draw for a refresh until the image is seen, in the middle. At 120 Hz 1.3 is
    /// usual and enough for 120 images per second. With 2.3 there are not enough drawables for that.
    pub way: f32,
    /// From handing an image over until the GPU has drawn it, for all but one in twenty. The GPU may have other work
    /// first. The display takes an image only when it is drawn.
    pub ready_ms: f32,
    /// Whether quality or the number of images was lowered to keep up.
    pub degraded: Option<Slow>,
    /// Images per real frame now. 1 when none are generated.
    pub factor: u32,
    pub trouble: Option<Trouble>,
    /// What enlarges the picture now. `None` if only the filter of the window does, whatever the setting says.
    pub upscale: Option<UpscaleEngine>,
    /// How long frames wait to be enlarged, on average. 0 if they do not.
    pub upscale_ms: f32,
    /// What the user chose to enlarge with did not keep up, so it is off. It is tried again after a while.
    pub upscale_slow: bool,
}

/// Something that goes on and that the user should know about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trouble {
    /// Images cannot be drawn, so the picture stands still.
    Drawing,
    /// Nothing can be generated, so frames are shown as in Direct. It is tried again every few seconds.
    Generating,
}

/// Counted since the pipeline was made, while frames came and the window was visible.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Totals {
    pub refreshes: u64,
    pub shown: u64,
    /// Refreshes by which images came after the first one they could reach: after their arrival without
    /// delay, or their slot in the schedule.
    pub late: u64,
    /// Frames that were never drawn, because a newer one came first.
    pub replaced: u64,
    /// Images that were drawn and never shown, or could not be drawn.
    pub dropped: u64,
    /// Refreshes without a new image for longer than the frames were apart. The same losses as above seen
    /// from the display, so not added to them.
    pub empty: u64,
    /// Refreshes the display thread was not called for, when it draws by them. What they cost is in `late`.
    pub skipped: u64,
    /// Images that reached the pacer after their slot. Also in `late`, `replaced` or `unready`.
    pub overdue: u64,
    /// Generated images that were shown. Also in `shown`.
    pub generated: u64,
    /// Images to generate: every one is generated, unready, fewer, withheld, or lost to a change of settings.
    pub planned: u64,
    /// Generated images that were not finished in time. The nearest real frame was shown for them.
    pub unready: u64,
    /// Images left out before they were begun because there was no time for all, so that the others are even and in time.
    pub fewer: u64,
    /// Images left out because nothing good can be made of their two frames, as at a scene cut.
    pub withheld: u64,
    /// Late, replaced, dropped and unready while the window opened, changed or started to show frames.
    pub settling: u64,
    /// Times that the source paused or the window was hidden.
    pub pauses: u64,
    /// Images by the refreshes they took from the last moment to draw for a refresh until they were seen: 0, 1, 2, and 3
    /// or more.
    pub ways: [u64; MAX_WAY as usize + 1],
    /// Real frames by the whole refreshes from their arrival to the last moment to draw for the refresh they were handed
    /// over for: 0, 1, 2, and 3 or more. Without delay it should be 0 for nearly all.
    pub handed: [u64; 4],
    /// Images that were handed over once more, because there was no new one for the refresh. Not in `shown`.
    pub repeated: u64,
    /// Frames by the milliseconds from their arrival until they were checked and came to the pipeline: less than 1, 2, 4
    /// and 8, and more.
    pub checked_ms: [u64; 5],
    /// Frames that reached the app more than 12 ms later than usual after the time that the card stamped them with: the card
    /// had them in time, and what comes between it and the app was slow. Such a frame is a hitch whatever the app does. `None`
    /// means that nobody counted: no frame came yet whose time from the card is known.
    pub tardy: Option<u64>,
    /// Images by the milliseconds for which the display thread had to wait for a drawable, in the same way.
    pub blocked_ms: [u64; 5],
    /// Images by the milliseconds from when they were drawn and handed over until they were seen, in the same way.
    pub taken_ms: [u64; 5],
    /// Images by where between two refreshes they were seen, in eighths. The first is at the refresh, up to a sixteenth
    /// before or after it. All are there but for images that do not wait for the display, which tear elsewhere.
    pub seen_at: [u64; 8],
}

/// Which eighth of a refresh `at_ns` is in, see [`Totals::seen_at`]. The display refreshes at `refresh_ns`.
fn eighth(at_ns: u64, refresh_ns: u64, period_ns: u64) -> usize {
    let after = (at_ns + period_ns / 16) as i64 - refresh_ns as i64;
    (after.rem_euclid(period_ns as i64) as u64 * 8 / period_ns) as usize
}

/// Where a time belongs in [`Totals::checked_ms`].
fn by_ms(ns: u64) -> usize {
    [1, 2, 4, 8]
        .iter()
        .filter(|ms| ns >= **ms * 1_000_000)
        .count()
}

impl Totals {
    /// Every image is in here at most once, by the refreshes it was late or as one if it never came.
    pub fn missed(&self) -> u64 {
        self.late + self.replaced + self.dropped + self.unready
    }
}

/// How much later than usual a frame is tardy, see [`Totals::tardy`].
const TARDY_US: u32 = 12_000;
/// What is usual is the middle of so many frames, looked at anew every so many.
const USUAL_OF: usize = 64;
const USUAL_EVERY: usize = 16;
/// So many tardy ones in a row that are all late by about as much are no accident but another signal, or a clock that was
/// set. After a stall the frames come at once instead, each less late than the one before.
const USUAL_NOW: usize = 8;

/// Counts the frames that took longer than usual from the card to the app.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Transports {
    /// The latest ones that were not tardy, in microseconds.
    latest: [u32; USUAL_OF],
    seen: usize,
    usual_us: u32,
    /// The latest tardy ones, and how many of them came one after the other.
    late: [u32; USUAL_NOW],
    in_a_row: usize,
    pub(crate) tardy: u64,
}

impl Transports {
    pub(crate) const fn new() -> Transports {
        Transports {
            latest: [0; USUAL_OF],
            seen: 0,
            usual_us: 0,
            late: [0; USUAL_NOW],
            in_a_row: 0,
            tardy: 0,
        }
    }

    /// Forgets what is usual, but not the count.
    fn begun_anew(&self) -> Transports {
        Transports {
            tardy: self.tardy,
            ..Transports::new()
        }
    }

    pub(crate) fn add(&mut self, transport_ns: u64) {
        let us = u32::try_from(transport_ns / 1000).unwrap_or(u32::MAX);
        if self.seen >= USUAL_EVERY && us > self.usual_us.saturating_add(TARDY_US) {
            self.tardy += 1;
            self.late.rotate_left(1);
            self.late[USUAL_NOW - 1] = us;
            self.in_a_row += 1;
            if self.in_a_row >= USUAL_NOW && self.late[0].abs_diff(us) < TARDY_US {
                self.tardy -= USUAL_NOW as u64;
                *self = self.begun_anew();
            }
            return;
        }
        self.latest[self.seen % USUAL_OF] = us;
        self.seen += 1;
        self.in_a_row = 0;
        if self.seen.is_multiple_of(USUAL_EVERY) {
            let mut sorted = self.latest;
            let sorted = &mut sorted[..self.seen.min(USUAL_OF)];
            let middle = sorted.len() / 2;
            self.usual_us = *sorted.select_nth_unstable(middle).1;
        }
    }
}

/// What an image has to keep to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Due {
    /// The first refresh it can reach.
    AtOnce,
    /// The moment it is drawn. A refresh later is still in time, for macOS may wait for that.
    Unsynced,
    /// It was drawn for the refresh at `next_ns`, `behind` refreshes after its slot.
    Scheduled { next_ns: u64, behind: u64 },
}

/// An image that was not on the screen before.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct New {
    /// Of the real frame, or of the later one of the two it was made from.
    pub(crate) arrival_ns: u64,
    pub(crate) due: Due,
    /// Which moment of the game it shows, counted in real frames.
    pub(crate) moment: f64,
    pub(crate) generated: bool,
}

/// What became of the frames and images that were not shown, since it was asked last.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tally {
    pub(crate) replaced: u64,
    /// Of `replaced`, those for which there is no refresh.
    pub(crate) spare: u64,
    pub(crate) planned: u64,
    pub(crate) withheld: u64,
    pub(crate) unready: u64,
    pub(crate) fewer: u64,
}

/// How the screen kept up with images that have a slot of their own.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ScreenLoad {
    pub(crate) shown: u64,
    /// Refreshes without a new image although the next one had been drawn in time.
    pub(crate) lost: u64,
}

#[derive(Clone, Copy, Default)]
struct Presenting {
    drawable: usize,
    /// 0 for an image that is only drawn again.
    arrival_ns: u64,
    since_ns: u64,
    /// The last moment to draw for the refresh it was drawn for. 0 if that is not known.
    latch_ns: u64,
    /// It may have made the refresh before that one.
    maybe_early: bool,
    /// When the GPU was done with it, and when macOS got it. 0 until then.
    drawn_ns: u64,
    handed_ns: u64,
    /// Shown until then it is in time.
    latest_ns: u64,
    behind: u64,
    #[cfg(feature = "measure")]
    moment: f64,
    generated: bool,
    /// It was drawn for a slot of its own, not as soon as it came.
    enlarged: Option<UpscaleEngine>,
    scheduled: bool,
    unsynced: bool,
    failed: bool,
    done: bool,
}

#[derive(Clone, Copy, Default)]
struct Shown {
    at_ns: u64,
    /// `None` for generated images: the frames they are made from count.
    delay_ns: Option<u64>,
}

#[cfg(feature = "measure")]
/// One image on the screen, for [`Pipeline::record`](crate::Pipeline::record).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Presented {
    /// When the display showed it.
    pub at_ns: u64,
    /// Which moment of the game it shows: 7 is real frame 7, 7.5 is halfway to the next one.
    pub moment: f64,
    pub generated: bool,
}

#[cfg(feature = "measure")]
/// One frame from the card and what was made of it, for [`Pipeline::record`](crate::Pipeline::record).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Captured {
    pub arrival_ns: u64,
    pub change: Change,
    pub reading: Reading,
    /// Whether it counts for [`Stats::game_fps`].
    pub counted: bool,
}

#[derive(Clone, Copy, Default)]
struct Refreshed {
    at_ns: u64,
    count: u32,
    missed: u32,
    /// Images that were never shown.
    lost: u32,
}

/// Fixed in size: nothing here allocates after `new`, except reading the statistics.
pub(crate) struct Meter {
    arrivals: Ring<u64>,
    pictures: Pictures,
    shown: Ring<Shown>,
    /// What has enlarged the picture on the screen.
    enlarged: Option<UpscaleEngine>,
    refreshes: Ring<Refreshed>,
    presenting: Ring<Presenting>,
    /// Nanoseconds from handing over until the GPU was done.
    ready: Ring<u32>,
    /// Between the last moment to draw for a refresh and the image, of the latest images, in thousandths of a refresh.
    ways: Ring<u32>,
    pub(crate) way: Way,
    /// The last moment to draw for the latest refresh that the display thread was called for.
    latch_ns: u64,
    /// The display's time for that refresh.
    refresh_ns: u64,
    /// When any image was seen last, and when a new one was.
    last_shown_ns: u64,
    last_new_ns: u64,
    last_arrival_ns: u64,
    transports: Transports,
    /// Refreshes are counted up to here.
    counted_ns: u64,
    /// Nominal time between images, generated ones included.
    pub(crate) interval_ns: u64,
    /// The gap between the last image and the next is a pause.
    paused: bool,
    settling_until_ns: u64,
    pub(crate) content: ContentRate,
    gpu_ns: f64,
    /// Between two refreshes of the display.
    pub(crate) period_ns: u64,
    /// How long before the display's time for a refresh images are drawn for it.
    pub(crate) ahead_ns: u64,
    pub(crate) totals: Totals,
    /// Images one after the other that could not be drawn.
    undrawn: u32,
    screen: ScreenLoad,
    /// Finds the delay that the sound should have, and where to put it.
    follower: DelayFollower,
    sound: Arc<Controls>,
    /// What was shown, as long as there is room.
    #[cfg(feature = "measure")]
    pub(crate) record: Vec<Presented>,
    /// And what came, in the same way.
    #[cfg(feature = "measure")]
    pub(crate) captured: Vec<Captured>,
}

impl Meter {
    pub(crate) fn new() -> Meter {
        Meter {
            arrivals: Ring::new(REMEMBERED),
            pictures: Pictures::new(),
            shown: Ring::new(REMEMBERED),
            // One entry per tenth of a second, and one that is only partly in the window.
            refreshes: Ring::new(101),
            enlarged: None,
            presenting: Ring::new(PRESENTS),
            ready: Ring::new(READY),
            ways: Ring::new(READY),
            way: Way::new(),
            latch_ns: 0,
            refresh_ns: 0,
            last_shown_ns: 0,
            last_new_ns: 0,
            last_arrival_ns: 0,
            transports: Transports::new(),
            counted_ns: 0,
            interval_ns: 16_666_667,
            paused: true,
            settling_until_ns: 0,
            content: ContentRate::Unknown,
            gpu_ns: 0.0,
            period_ns: 8_333_333,
            ahead_ns: LATCH_NS,
            totals: Totals::default(),
            screen: ScreenLoad::default(),
            undrawn: 0,
            follower: DelayFollower::new(),
            sound: Arc::default(),
            #[cfg(feature = "measure")]
            record: Vec::new(),
            #[cfg(feature = "measure")]
            captured: Vec::new(),
        }
    }

    /// Where the sound learns how late the picture is.
    pub(crate) fn sound(&self) -> &Arc<Controls> {
        &self.sound
    }

    /// Forgets the past, but not the totals, nor what is on its way to the display.
    pub(crate) fn reset(&mut self) {
        let presenting = std::mem::replace(&mut self.presenting, Ring::new(0));
        *self = Meter {
            totals: self.totals,
            period_ns: self.period_ns,
            ahead_ns: self.ahead_ns,
            settling_until_ns: self.settling_until_ns,
            presenting,
            way: self.way,
            latch_ns: self.latch_ns,
            refresh_ns: self.refresh_ns,
            undrawn: self.undrawn,
            follower: std::mem::take(&mut self.follower),
            sound: self.sound.clone(),
            transports: self.transports.begun_anew(),
            #[cfg(feature = "measure")]
            record: std::mem::take(&mut self.record),
            #[cfg(feature = "measure")]
            captured: std::mem::take(&mut self.captured),
            ..Meter::new()
        };
    }

    /// Counts the refreshes up to `now_ns`, whether or not something was shown at them.
    fn elapse(&mut self, now_ns: u64) {
        if self.paused || now_ns < self.settling_until_ns {
            self.counted_ns = self.counted_ns.max(now_ns);
            return;
        }
        let refreshes = nearest(now_ns.saturating_sub(self.counted_ns), self.period_ns);
        self.counted_ns += refreshes * self.period_ns;
        self.totals.refreshes += refreshes;
        self.count(now_ns, refreshes, 0);
    }

    pub(crate) fn arrived(&mut self, ns: u64) {
        self.arrivals.push(ns);
        if self.last_arrival_ns == 0 {
            self.settle(self.settling_until_ns.max(ns + SETTLE_NS));
        } else if ns.saturating_sub(self.last_arrival_ns) > PAUSE_NS {
            self.pause();
        }
        self.elapse(ns);
        self.last_arrival_ns = ns;
    }

    /// The card stamped the frame that arrived at `arrival_ns` with this time. The two are the same if the time is not known.
    pub(crate) fn stamped(&mut self, stamp_ns: u64, arrival_ns: u64) {
        if stamp_ns != arrival_ns {
            self.transports.add(arrival_ns.saturating_sub(stamp_ns));
            self.totals.tardy = Some(self.transports.tardy);
        }
    }

    /// The frame that arrived last came to the pipeline so much later.
    pub(crate) fn checked(&mut self, took_ns: u64) {
        self.totals.checked_ms[by_ms(took_ns)] += 1;
    }

    /// The display thread stood still for so long until there was a drawable.
    pub(crate) fn blocked(&mut self, ns: u64) {
        self.totals.blocked_ms[by_ms(ns)] += 1;
    }

    /// What the cadence says about the frame that arrived last.
    pub(crate) fn judged(&mut self, ns: u64, change: Change, reading: Reading) {
        self.content = reading.rate;
        let _counted = self.pictures.judged(ns, change, reading);
        #[cfg(feature = "measure")]
        if self.captured.len() < self.captured.capacity() {
            self.captured.push(Captured {
                arrival_ns: ns,
                change,
                reading,
                counted: _counted,
            });
        }
    }

    fn pause(&mut self) {
        self.totals.pauses += u64::from(!self.paused);
        self.paused = true;
    }

    /// What is lost until then is not the fault of anything that lasts.
    pub(crate) fn settle(&mut self, until_ns: u64) {
        self.settling_until_ns = until_ns;
    }

    pub(crate) fn visible(&mut self, visible: bool, now_ns: u64) {
        if visible {
            self.settle(now_ns + SETTLE_NS);
        } else {
            self.pause();
            self.settle(u64::MAX);
        }
    }

    /// Something that should have been on the screen by `now_ns` was not, and `never` of it will not be.
    fn lost(&mut self, now_ns: u64, count: u64, never: u64, kind: fn(&mut Totals) -> &mut u64) {
        if now_ns < self.settling_until_ns {
            self.totals.settling += count;
        } else {
            *kind(&mut self.totals) += count;
            self.count(now_ns, 0, count);
            if let Some(newest) = self.refreshes.newest_mut() {
                newest.lost += never as u32;
            }
        }
    }

    pub(crate) fn skipped(&mut self, refreshes: u64) {
        self.totals.skipped += refreshes;
    }

    /// The display thread was called for a refresh. This is the last moment to draw for it.
    pub(crate) fn refresh(&mut self, latch_ns: u64) {
        self.latch_ns = latch_ns;
        self.refresh_ns = latch_ns + self.ahead_ns;
    }

    /// The last moment to draw for the next refresh, if the display thread is called for each.
    pub(crate) fn next_latch(&self, now_ns: u64) -> Option<u64> {
        let known = self.latch_ns > 0 && now_ns.saturating_sub(self.latch_ns) < LOST_NS;
        known.then(|| way::latch_after(self.latch_ns, now_ns, self.period_ns))
    }

    /// What another image for the refresh of `latch_ns` would find.
    pub(crate) fn line(&self, latch_ns: Option<u64>, now_ns: u64) -> Line {
        let waiting = |p: &&Presenting| !p.done && now_ns.saturating_sub(p.since_ns) < LOST_NS;
        let images = || self.presenting.oldest_first().filter(waiting);
        let known = |p: &Presenting| Some(p.latch_ns).filter(|ns| *ns > 0);
        Line {
            on_the_way: images().count(),
            waits: latch_ns.is_some_and(|latch_ns| {
                way::waits(
                    images().filter_map(known),
                    self.last_shown_ns,
                    (latch_ns, now_ns),
                    &self.way,
                    self.period_ns,
                    self.ahead_ns,
                )
            }),
            latch_ns,
        }
    }

    /// Since the last call.
    pub(crate) fn screen(&mut self) -> ScreenLoad {
        std::mem::take(&mut self.screen)
    }

    pub(crate) fn tally(&mut self, now_ns: u64, tally: Tally) {
        self.totals.planned += tally.planned;
        self.totals.withheld += tally.withheld;
        self.totals.fewer += tally.fewer;
        if tally.replaced > 0 {
            let never = tally.replaced - tally.spare;
            self.lost(now_ns, tally.replaced, never, |t| &mut t.replaced);
        }
        if tally.unready > 0 {
            self.lost(now_ns, tally.unready, tally.unready, |t| &mut t.unready);
        }
    }

    /// An image could not be drawn.
    pub(crate) fn undrawn(&mut self, now_ns: u64) {
        self.undrawn = self.undrawn.saturating_add(1);
        self.dropped(now_ns);
    }

    /// The GPU failed to draw this one. The display gets it all the same, with whatever is in it.
    pub(crate) fn failed(&mut self, drawable: usize) {
        self.undrawn = self.undrawn.saturating_add(1);
        let mut presents = self.presenting.values.iter_mut();
        if let Some(present) = presents.find(|p| p.drawable == drawable && !p.done) {
            present.failed = true;
        }
    }

    /// Whether drawing fails again and again.
    pub(crate) fn cannot_draw(&self) -> bool {
        self.undrawn >= CANNOT_DRAW
    }

    /// An image was not shown.
    fn dropped(&mut self, now_ns: u64) {
        self.lost(now_ns, 1, 1, |t| &mut t.dropped);
    }

    /// An image was handed over at `now_ns`. Without `new` it only is drawn again.
    /// `latch_ns` is the last moment to draw for the refresh it is for, 0 if that is not known.
    pub(crate) fn presenting(
        &mut self,
        drawable: usize,
        new: Option<New>,
        latch_ns: u64,
        now_ns: u64,
    ) {
        let (arrival_ns, due) = new.map_or((0, Due::AtOnce), |new| (new.arrival_ns, new.due));
        let latch_ns = way::made(latch_ns, now_ns, self.period_ns, self.ahead_ns);
        match new {
            None => self.totals.repeated += 1,
            Some(new) if !new.generated && latch_ns > 0 => {
                let waited = latch_ns.saturating_sub(new.arrival_ns) / self.period_ns;
                self.totals.handed[waited.min(3) as usize] += 1;
            }
            Some(_) => {}
        }
        let way_ns = u64::from(self.way.refreshes()) * self.period_ns;
        let (latest_ns, behind) = match due {
            // Within a refresh the display takes it.
            Due::AtOnce => (arrival_ns + self.period_ns + way_ns + SLACK_NS, 0),
            // See `drawn`.
            Due::Unsynced => (now_ns + self.period_ns + SLACK_NS, 0),
            // It is seen most of a refresh after the link's time. The next chance is a whole one later.
            Due::Scheduled { next_ns, behind } => (next_ns + way_ns + self.period_ns / 2, behind),
        };
        let forgotten = self.presenting.push(Presenting {
            drawable,
            arrival_ns,
            since_ns: now_ns,
            drawn_ns: 0,
            handed_ns: now_ns,
            latch_ns,
            maybe_early: way::may_be_early(now_ns, latch_ns, self.period_ns, self.ahead_ns),
            latest_ns,
            behind,
            #[cfg(feature = "measure")]
            moment: new.map_or(0.0, |new| new.moment),
            generated: new.is_some_and(|new| new.generated),
            scheduled: matches!(due, Due::Scheduled { .. }),
            unsynced: due == Due::Unsynced,
            enlarged: None,
            failed: false,
            done: false,
        });
        if forgotten.is_some_and(|p| !p.done && p.arrival_ns > 0) {
            self.dropped(now_ns);
        }
    }

    /// An image was drawn earlier, and macOS gets it only now.
    pub(crate) fn handed_over(&mut self, drawable: usize, now_ns: u64) {
        let mut presents = self.presenting.values.iter_mut();
        if let Some(present) = presents.find(|p| p.drawable == drawable && !p.done) {
            present.handed_ns = now_ns;
        }
    }

    /// The image handed over last is one that this has enlarged.
    pub(crate) fn enlarged(&mut self, by: Option<UpscaleEngine>) {
        if let Some(present) = self.presenting.newest_mut() {
            present.enlarged = by;
        }
    }

    /// The display showed a drawable at `at_ns`, or never if that is 0.
    pub(crate) fn presented(&mut self, drawable: usize, at_ns: u64) {
        let mut presents = self.presenting.values.iter_mut();
        let Some(present) = presents.find(|p| p.drawable == drawable && !p.done) else {
            return;
        };
        present.done = true;
        let present = *present;
        // Not before the GPU was done with it, whatever is told.
        let at_ns = if at_ns == 0 {
            0
        } else {
            at_ns.max(present.drawn_ns)
        };
        let repeated = present.arrival_ns == 0;
        // When macOS leaves out an image that was handed over again right after it, the picture is seen all the same.
        if at_ns == 0
            && !repeated
            && !present.failed
            && let Some(again) = presents.next().filter(|p| !p.done && p.arrival_ns == 0)
        {
            *again = Presenting {
                drawable: again.drawable,
                since_ns: again.since_ns,
                drawn_ns: again.drawn_ns,
                handed_ns: again.handed_ns,
                latch_ns: again.latch_ns,
                maybe_early: again.maybe_early,
                failed: again.failed,
                done: false,
                ..present
            };
            return;
        }
        if at_ns == 0 || present.failed {
            // The picture was there already.
            if !repeated {
                self.dropped(present.since_ns);
            }
            return;
        }
        let passed_ns = at_ns.saturating_sub(self.last_shown_ns);
        let taken_ns = at_ns.saturating_sub(present.handed_ns.max(present.drawn_ns));
        self.totals.taken_ms[by_ms(taken_ns)] += 1;
        if self.refresh_ns > 0 {
            self.totals.seen_at[eighth(at_ns, self.refresh_ns, self.period_ns)] += 1;
        }
        self.enlarged = present.enlarged;
        self.last_shown_ns = self.last_shown_ns.max(at_ns);
        if present.latch_ns > 0 && !present.maybe_early {
            let took_ns = at_ns.saturating_sub(present.latch_ns);
            let refreshes = nearest(took_ns, self.period_ns);
            self.way
                .seen(refreshes, nearest(passed_ns, self.period_ns) > 1);
            self.totals.ways[refreshes.min(u64::from(MAX_WAY)) as usize] += 1;
            self.ways
                .push((took_ns * 1000 / self.period_ns).min(99_000) as u32);
        }
        let mut empty = 0;
        if std::mem::take(&mut self.paused) {
            self.counted_ns = at_ns.saturating_sub(self.period_ns);
        } else if at_ns >= self.settling_until_ns && !repeated {
            // One more than fits between two frames that come at any time between two refreshes.
            let usual = nearest(self.interval_ns, self.period_ns) + u64::from(!present.scheduled);
            let passed_ns = at_ns.saturating_sub(self.last_new_ns);
            empty = nearest(passed_ns, self.period_ns).saturating_sub(usual);
            self.totals.empty += empty;
        }
        self.elapse(at_ns);
        if repeated {
            return;
        }
        self.last_new_ns = self.last_new_ns.max(at_ns);
        let late = at_ns
            .saturating_sub(present.latest_ns)
            .div_ceil(self.period_ns);
        if present.scheduled {
            self.screen.shown += 1;
            self.screen.lost += if late > 0 { empty.min(MAX_LOST) } else { 0 };
        }
        if late + present.behind > 0 {
            self.lost(at_ns, late + present.behind, 0, |t| &mut t.late);
        }
        self.totals.shown += 1;
        self.totals.generated += u64::from(present.generated);
        let delay_ns = at_ns.saturating_sub(present.arrival_ns);
        if !present.generated
            && let Some(ms) = self.follower.add(delay_ns as f32 / 1e6, at_ns)
        {
            self.sound.set_delay_ms(ms);
        }
        self.shown.push(Shown {
            at_ns,
            delay_ns: (!present.generated).then_some(delay_ns),
        });
        #[cfg(feature = "measure")]
        if self.record.len() < self.record.capacity() {
            self.record.push(Presented {
                at_ns,
                moment: present.moment,
                generated: present.generated,
            });
        }
    }

    /// The GPU has drawn an image, and spent `gpu_ns` on it.
    pub(crate) fn drawn(&mut self, drawable: usize, gpu_ns: u64, now_ns: u64) {
        self.undrawn = 0;
        // Presented or not, it may be so late.
        let presents = self.presenting.values.iter_mut();
        let of_this = presents.filter(|p| p.drawable == drawable);
        if let Some(present) = of_this.max_by_key(|p| p.since_ns) {
            present.drawn_ns = now_ns;
            if present.unsynced {
                present.latest_ns = now_ns + self.period_ns + SLACK_NS;
            }
            let ready_ns = now_ns.saturating_sub(present.since_ns);
            self.ready.push(ready_ns.min(LOST_NS) as u32);
        }
        let gpu_ns = gpu_ns as f64;
        self.gpu_ns = if self.gpu_ns == 0.0 {
            gpu_ns
        } else {
            self.gpu_ns + (gpu_ns - self.gpu_ns) / 30.0
        };
    }

    fn count(&mut self, now_ns: u64, refreshes: u64, missed: u64) {
        let at_ns = now_ns / 100_000_000 * 100_000_000;
        match self.refreshes.newest_mut() {
            Some(newest) if newest.at_ns >= at_ns => {
                newest.count += refreshes as u32;
                newest.missed += missed as u32;
            }
            _ => {
                self.refreshes.push(Refreshed {
                    at_ns,
                    count: refreshes as u32,
                    missed: missed as u32,
                    lost: 0,
                });
            }
        }
    }

    /// What [`Snapshot::stats`] needs. Short, for others wait meanwhile.
    pub(crate) fn snapshot(&self, now_ns: u64) -> Snapshot {
        let since = now_ns.saturating_sub(WINDOW_NS);
        let shown = self.shown.newest_first().take_while(|s| s.at_ns >= since);
        let (count, missed, lost) = self
            .refreshes
            .newest_first()
            .take_while(|r| r.at_ns >= since)
            .fold((0, 0, 0), |(c, m, l), r| {
                (c + r.count, m + r.missed, l + r.lost)
            });
        let images = shown.clone().count() as f32 + lost as f32;
        let (game_fps, still) = self.pictures.per_second(self.content, now_ns);
        Snapshot {
            delays: shown.filter_map(|s| s.delay_ns).collect(),
            ways: self.ways.values.clone(),
            ready: self.ready.values.clone(),
            stats: Stats {
                in_fps: rate(self.arrivals.newest_first(), now_ns),
                content: self.content,
                game_fps,
                still,
                out_fps: rate(self.shown.newest_first().map(|s| s.at_ns), now_ns),
                made_fps: {
                    let made = self.shown.newest_first().filter(|s| s.delay_ns.is_none());
                    rate(made.map(|s| s.at_ns), now_ns)
                },
                delay_ms_p50: 0.0,
                delay_ms_p95: 0.0,
                unsynced: false,
                // Several images can be late by the same refresh.
                missed_pct: (missed as f32 * 100.0 / count.max(1) as f32).min(100.0),
                lost_pct: lost as f32 * 100.0 / images.max(1.0),
                gpu_ms: (self.gpu_ns / 1e6) as f32,
                way: 0.0,
                ready_ms: 0.0,
                degraded: None,
                factor: 1,
                trouble: self.cannot_draw().then_some(Trouble::Drawing),
                upscale: self.enlarged,
                upscale_ms: 0.0,
                upscale_slow: false,
            },
        }
    }
}

/// How many times the noise of the last duplicates a new picture differs from the frame before it. Of 1.3 to 4 the
/// one with the fewest errors on the recordings in b30-core, with frames of the game taken out at random.
const NEW_PICTURE: f64 = 1.5;
/// As long as no duplicate was seen, a frame of a moving picture that changes a smaller part than this is one.
const REPEATED: f32 = 0.005;
/// With fewer in a second the picture stands still.
const MOVING: usize = 5;
/// It does as well while a smaller part of it changes than this, unless there are nearly as many new pictures as the game makes:
/// also of one in which only a few leaves move there are 30 or 60 in a second. In two minutes of recordings with 30
/// there never were fewer than 26, however little moved.
const STILL: f32 = 0.03;
const STEADY: f32 = 0.8;

/// Counts the new pictures of the game. The cadence is sure of them only while they come at a steady distance, and
/// calls every frame new otherwise, so that none is hidden. But it is when a game drops frames that there is no such
/// distance, and then what is known of the duplicates tells them apart.
struct Pictures {
    new: Ring<u64>,
    /// How much duplicates differ from the frame before them.
    noise: Option<f64>,
    /// Since when all of them can be told apart.
    since_ns: Option<u64>,
    /// When more than a small part of the picture changed for the last time.
    moved_ns: Option<u64>,
}

impl Pictures {
    fn new() -> Pictures {
        Pictures {
            // More than come in a second.
            new: Ring::new(256),
            noise: None,
            since_ns: None,
            moved_ns: None,
        }
    }

    /// Returns whether it counts as a new picture.
    fn judged(&mut self, ns: u64, change: Change, reading: Reading) -> bool {
        if self.moved_ns.is_none() || change.changed.is_none_or(|part| part >= STILL) {
            self.moved_ns = Some(ns);
        }
        if !reading.is_new {
            // It fades, so that one strange duplicate does not count for long.
            let faded = self.noise.unwrap_or_default() * 0.8;
            self.noise = Some(if reading.exact_repeat {
                self.noise.unwrap_or(change.strength)
            } else {
                change.strength.max(faded)
            });
        }
        if self.noise.is_none() && reading.rate == ContentRate::Unknown {
            self.since_ns = None;
            return false;
        }
        self.since_ns.get_or_insert(ns);
        let moved = match self.noise {
            Some(noise) => change.strength > noise * NEW_PICTURE,
            None => change.changed.is_none_or(|part| part >= REPEATED),
        };
        let new = reading.is_new && !reading.exact_repeat && moved;
        if new {
            self.new.push(ns);
        }
        new
    }

    /// How many there were in the last second, as far as that says how fast a game of this rate runs, and whether the picture
    /// stands still.
    fn per_second(&self, rate: ContentRate, now_ns: u64) -> (Option<f32>, bool) {
        let long_enough =
            |since: Option<u64>| since.is_some_and(|since| now_ns.saturating_sub(since) >= RATE_NS);
        let new = self.new.newest_first();
        let count = new
            .take_while(|ns| now_ns.saturating_sub(*ns) < RATE_NS)
            .count();
        let usual = match rate {
            ContentRate::Unknown => f32::INFINITY,
            ContentRate::F30 => 30.0,
            ContentRate::F40 => 40.0,
            ContentRate::F60 => 60.0,
            ContentRate::F120 => 120.0,
        };
        let still = long_enough(self.moved_ns) && (count as f32) < STEADY * usual;
        let counts = long_enough(self.since_ns) && count >= MOVING && !still;
        (counts.then_some(count as f32), still)
    }
}

pub(crate) struct Snapshot {
    delays: Vec<u64>,
    ways: Vec<u32>,
    ready: Vec<u32>,
    /// All but these.
    stats: Stats,
}

impl Snapshot {
    pub(crate) fn stats(self) -> Stats {
        let Snapshot {
            mut delays,
            mut ways,
            mut ready,
            stats,
        } = self;
        delays.sort_unstable();
        Stats {
            delay_ms_p50: percentile(&delays, 50).map_or(0.0, |ns| ns as f32 / 1e6),
            delay_ms_p95: percentile(&delays, 95).map_or(0.0, |ns| ns as f32 / 1e6),
            way: {
                ways.sort_unstable();
                percentile(&ways, 50).map_or(0.0, |way| way as f32 / 1e3)
            },
            ready_ms: {
                ready.sort_unstable();
                percentile(&ready, 95).map_or(0.0, |ns| ns as f32 / 1e6)
            },
            ..stats
        }
    }
}

fn percentile<T: Copy>(sorted: &[T], percent: usize) -> Option<T> {
    let at = (sorted.len() * percent).div_ceil(100).max(1) - 1;
    sorted.get(at).copied()
}

/// How often `period_ns` goes into `ns`.
pub(crate) fn nearest(ns: u64, period_ns: u64) -> u64 {
    (ns + period_ns / 2) / period_ns
}

/// Events per second over the last second, from their newest times first.
fn rate(times: impl Iterator<Item = u64>, now_ns: u64) -> f32 {
    let mut recent = times.take_while(|ns| now_ns.saturating_sub(*ns) <= RATE_NS);
    let Some(newest) = recent.next() else {
        return 0.0;
    };
    match recent.fold((0, newest), |(n, _), ns| (n + 1, ns)) {
        (0, _) => 0.0,
        (intervals, oldest) => {
            // Metal may report two images in the wrong order.
            intervals as f32 * 1e9 / newest.saturating_sub(oldest).max(1) as f32
        }
    }
}

/// The last values pushed.
struct Ring<T> {
    values: Vec<T>,
    capacity: usize,
    next: usize,
}

impl<T: Copy> Ring<T> {
    fn new(capacity: usize) -> Self {
        Self {
            values: Vec::with_capacity(capacity),
            capacity,
            next: 0,
        }
    }

    /// Returns the value that had to go for it.
    fn push(&mut self, value: T) -> Option<T> {
        let oldest = if self.values.len() < self.capacity {
            self.values.push(value);
            None
        } else {
            Some(std::mem::replace(&mut self.values[self.next], value))
        };
        self.next = (self.next + 1) % self.capacity;
        oldest
    }

    fn newest_first(&self) -> impl Iterator<Item = T> + Clone {
        let (after, before) = self.values.split_at(self.next.min(self.values.len()));
        after.iter().rev().chain(before.iter().rev()).copied()
    }

    fn oldest_first(&self) -> impl Iterator<Item = &T> {
        let (after, before) = self.values.split_at(self.next.min(self.values.len()));
        before.iter().chain(after)
    }

    fn newest_mut(&mut self) -> Option<&mut T> {
        let last = self.next.checked_sub(1).unwrap_or(self.capacity - 1);
        self.values.get_mut(last)
    }
}

#[cfg(test)]
mod tests {
    use b30_core::cadence::Cadence;

    use super::*;

    const MS: u64 = 1_000_000;
    const START: u64 = 5_000 * MS;

    fn at_once(arrival_ns: u64) -> Option<New> {
        Some(New {
            arrival_ns,
            due: Due::AtOnce,
            moment: 1.0,
            generated: false,
        })
    }

    fn replaced(replaced: u64) -> Tally {
        Tally {
            replaced,
            ..Tally::default()
        }
    }

    #[test]
    fn ring_keeps_the_newest() {
        let mut ring = Ring::new(3);
        assert!(ring.newest_mut().is_none());
        for i in 1..=5 {
            ring.push(i);
            assert_eq!(ring.newest_mut(), Some(&mut i.clone()));
            let got: Vec<i32> = ring.newest_first().collect();
            let want: Vec<i32> = (1..=i).rev().take(3).collect();
            assert_eq!(got, want);
        }
    }

    #[test]
    fn frames_that_take_longer_than_usual_from_the_card_are_counted() {
        let mut meter = Meter::new();
        // As in the recordings at 2K60 MJPEG: 26 ms, a little more or less, and two of 18 took 44.
        let mut frame = 0;
        let mut come = |meter: &mut Meter, transport_us: u64| {
            frame += 1;
            let stamp = START + frame * 1000 * MS / 60;
            meter.stamped(stamp, stamp + transport_us * 1000);
        };
        for i in 0..600 {
            come(
                &mut meter,
                if i % 100 == 99 {
                    44_100
                } else {
                    26_000 + i % 7 * 100
                },
            );
        }
        assert_eq!(meter.totals.tardy, Some(6));
        // Not yet 12 ms more, and one whose time is not known.
        come(&mut meter, 38_000);
        meter.stamped(START, START);
        assert_eq!(meter.totals.tardy, Some(6));
        // Another signal of the same size takes longer. The first ones are not hitches, but one after that is.
        for _ in 0..100 {
            come(&mut meter, 45_000);
        }
        assert_eq!(meter.totals.tardy, Some(6));
        come(&mut meter, 62_000);
        assert_eq!(meter.totals.tardy, Some(7));
        // The card is opened again in a mode of another size.
        meter.reset();
        for _ in 0..100 {
            come(&mut meter, 62_000);
        }
        assert_eq!(meter.totals.tardy, Some(7));
    }

    #[test]
    fn frames_without_a_time_from_the_card_are_not_said_to_be_in_time() {
        let mut meter = Meter::new();
        assert_eq!(meter.totals.tardy, None);
        meter.stamped(START, START);
        assert_eq!(meter.totals.tardy, None);
        meter.stamped(START, START + 26 * MS);
        assert_eq!(meter.totals.tardy, Some(0));
    }

    /// How many frames over 12 ms late there were, and how many of them were counted, when the frames of `stalls` stalls of
    /// this length come all at once at its end.
    fn stalls(hz: u64, stalls: u64, length_us: u64) -> (u64, u64) {
        let mut transports = Transports::new();
        let mut late = 0;
        for i in 0..600 * (stalls + 1) {
            let stamp_us = i * 1_000_000 / hz;
            let began_us = (i / 600 * 600 * 1_000_000).div_ceil(hz);
            let held_us = (began_us + length_us).saturating_sub(stamp_us);
            let held_us = if i < 600 { 0 } else { held_us };
            late += u64::from(held_us > 12_000);
            transports.add((26_000 + i % 7 * 100).max(26_000 + held_us) * 1000);
        }
        (late, transports.tardy)
    }

    #[test]
    fn the_frames_of_a_long_stall_are_counted() {
        for hz in [60, 120] {
            for length_ms in [50, 100, 134, 150, 200, 400, 1000, 3000] {
                let (late, counted) = stalls(hz, 5, length_ms * 1000);
                assert!(late >= 5 * length_ms * hz / 1000 - 10, "{late}");
                assert!(
                    counted.abs_diff(late) <= 5,
                    "{hz} Hz, {length_ms} ms: {counted} of {late}"
                );
            }
        }
    }

    #[test]
    fn another_signal_is_no_stall_although_it_is_uneven() {
        for more_us in [13_000, 20_000, 60_000] {
            let mut transports = Transports::new();
            let mut tardy_early = 0;
            for i in 0..2000_u64 {
                let uneven = i * 7919 % 13 * 500;
                let level = if i < 1000 { 26_000 } else { 26_000 + more_us };
                transports.add((level + uneven) * 1000);
                if i == 1200 {
                    tardy_early = transports.tardy;
                }
            }
            // One that is only just late enough is learned within three seconds instead of at once.
            assert_eq!(transports.tardy, tardy_early, "{more_us}");
            assert!(more_us == 13_000 || tardy_early == 0, "{more_us}");
        }
    }

    #[test]
    fn delay_is_from_arrival_to_the_screen() {
        let mut meter = Meter::new();
        // 100 frames, 1 to 100 ms late.
        for i in 1..=100u64 {
            let at = START + i * 10 * MS;
            meter.presenting(i as usize, at_once(at - i * MS), 0, at);
            meter.presented(i as usize, at);
        }
        let stats = meter.snapshot(START + 1000 * MS).stats();
        assert_eq!((stats.delay_ms_p50, stats.delay_ms_p95), (50.0, 95.0));
        // Later only the newest are left, and then none.
        let stats = meter.snapshot(START + 10_910 * MS).stats();
        assert_eq!(stats.delay_ms_p50, 95.0);
        let stats = meter.snapshot(START + 20_000 * MS).stats();
        assert_eq!((stats.delay_ms_p95, stats.out_fps), (0.0, 0.0));
    }

    #[test]
    fn sound_follows_real_frames_and_nothing_else() {
        let mut meter = Meter::new();
        let sound = meter.sound().clone();
        let mut show = |from: u64, delay_ms: u64, generated: bool| {
            for i in 0..60 {
                let at = START + (from + i) * 16 * MS;
                let new = New {
                    generated,
                    ..at_once(at - delay_ms * MS).unwrap()
                };
                meter.presenting(1, Some(new), 0, at);
                meter.presented(1, at);
            }
            // As when the card is opened again.
            meter.reset();
            sound.wanted_ms()
        };
        assert_eq!(show(0, 25, true), 0.0);
        assert_eq!(show(60, 13, false), 13.0);
        assert_eq!(show(120, 25, true), 13.0);
        assert_eq!(show(180, 38, false), 38.0);
        // A little more is not worth a change.
        assert_eq!(show(240, 42, false), 38.0);
    }

    #[test]
    fn an_image_drawn_again_is_not_a_new_one() {
        let mut meter = Meter::new();
        meter.presenting(1, None, 0, START);
        meter.presented(1, START + 10 * MS);
        assert_eq!(meter.totals.shown, 0);
        assert_eq!(meter.snapshot(START).stats().delay_ms_p95, 0.0);
    }

    #[test]
    fn rates_follow_within_a_second() {
        let mut meter = Meter::new();
        for i in 0..240 {
            meter.arrived(START + i * 1000 * MS / 60);
        }
        for i in 1..=60 {
            meter.arrived(START + 3983 * MS + i * 1000 * MS / 30);
        }
        let stats = meter.snapshot(START + 5990 * MS).stats();
        assert!((stats.in_fps - 30.0).abs() < 0.1, "{}", stats.in_fps);
    }

    /// The grid that the recordings were made with.
    const GRID: usize = 32_400;

    /// Lets a game run in a 60 Hz signal. For each of its pictures `held` says for how many refreshes it stays, and
    /// `duplicate` how much a repeated one differs. Returns what is counted after each second.
    fn counted(
        cadence: &mut Cadence,
        meter: &mut Meter,
        start: u64,
        held: impl IntoIterator<Item = usize>,
        mut duplicate: impl FnMut(usize) -> f64,
    ) -> Vec<Option<f32>> {
        let mut counts = Vec::new();
        let mut frames = 0;
        for held in held {
            for i in 0..held {
                let change = Change {
                    strength: if i == 0 { 79_524.0 } else { duplicate(frames) },
                    changed: Some(if i == 0 { 0.1 } else { 0.001 }),
                };
                let ns = start + frames as u64 * 1_000 * MS / 60;
                meter.arrived(ns);
                meter.judged(ns, change, cadence.read(change));
                frames += 1;
                if frames % 60 == 0 {
                    counts.push(meter.snapshot(ns + MS).stats().game_fps);
                }
            }
        }
        counts
    }

    fn near(count: Option<f32>, want: f32) -> bool {
        count.is_some_and(|count| (count - want).abs() <= 1.0)
    }

    #[test]
    fn a_game_that_drops_frames_is_counted() {
        for noise in [0.0, 20_000.0] {
            let duplicate = |frame: usize| noise * (1.0 + 0.1 * (frame % 3) as f64);
            let (mut cadence, mut meter) = (Cadence::new(60, GRID), Meter::new());
            let mut run = |second: u64, held: &[usize]| {
                let start = START + second * 1_000 * MS;
                let held = held.iter().copied().cycle().take(600);
                let mut counts = counted(&mut cadence, &mut meter, start, held, duplicate);
                counts.truncate(10);
                counts
            };
            let steady = run(0, &[2]);
            assert!(steady[1..].iter().all(|c| near(*c, 30.0)), "{steady:?}");
            // 24 and 20 in no steady distance, for which there is no rate at all.
            let slow = run(20, &[2, 3]);
            assert!(slow[1..].iter().all(|c| near(*c, 24.0)), "{slow:?}");
            let slower = run(40, &[2, 5, 3, 2, 3]);
            assert!(slower[1..].iter().all(|c| near(*c, 20.0)), "{slower:?}");
            let steady = run(60, &[2]);
            assert!(steady[1..].iter().all(|c| near(*c, 30.0)), "{steady:?}");
        }
    }

    #[test]
    fn a_drop_at_60_is_counted_without_ever_a_rhythm() {
        let (mut cadence, mut meter) = (Cadence::new(60, GRID), Meter::new());
        let held = [1; 9].into_iter().chain([2]).cycle().take(600);
        let counts = counted(&mut cadence, &mut meter, START, held, |_| 20_000.0);
        assert!(counts[2..].iter().all(|c| near(*c, 55.0)), "{counts:?}");
    }

    #[test]
    fn what_cannot_be_counted_is_left_out() {
        // A still picture, before anything and after a game.
        let (mut cadence, mut meter) = (Cadence::new(60, GRID), Meter::new());
        let still = |cadence: &mut Cadence, meter: &mut Meter, start| {
            counted(cadence, meter, start, [300], |_| 20_000.0)
        };
        let counts = still(&mut cadence, &mut meter, START);
        assert_eq!(counts, [None; 5]);
        let start = START + 10_000 * MS;
        let game = counted(&mut cadence, &mut meter, start, [2; 150], |_| 20_000.0);
        // Not before a whole second was seen.
        assert_eq!(game[0], None);
        assert!(near(game[4], 30.0), "{game:?}");
        let counts = still(&mut cadence, &mut meter, START + 20_000 * MS);
        assert_eq!(counts, [None; 5]);
        // Another signal starts anew.
        meter.reset();
        assert_eq!(meter.snapshot(START + 25_001 * MS).stats().game_fps, None);
    }

    #[test]
    fn a_pause_in_which_only_a_flame_flickers_has_no_rate() {
        let (mut cadence, mut meter) = (Cadence::new(60, GRID), Meter::new());
        let mut frames = 0;
        // In one of so many frames a part of the picture changes. What is told at the end of these seconds?
        let mut run = |seconds: u64, part: f32, every: u64| {
            let mut told = (None, false);
            for _ in 0..60 * seconds {
                let part = if frames % every == 0 { part } else { 0.0 };
                let change = Change {
                    strength: 100.0 + 1e6 * f64::from(part),
                    changed: Some(part),
                };
                let ns = START + frames * 1_000 * MS / 60;
                meter.arrived(ns);
                meter.judged(ns, change, cadence.read(change));
                let stats = meter.snapshot(ns + MS).stats();
                told = (stats.game_fps, stats.still);
                frames += 1;
            }
            told
        };
        let is = |(count, still): (Option<f32>, bool), want| near(count, want) && !still;
        assert!(is(run(5, 0.2, 2), 30.0));
        // The game goes on, and all that moves are a few leaves.
        assert!(is(run(5, 0.01, 2), 30.0));
        assert_eq!(run(3, 0.01, 4), (None, true));
        assert!(is(run(5, 0.2, 2), 30.0));
        // It has trouble: then much more of the picture changes.
        assert!(is(run(3, 0.2, 4), 15.0));
        // A menu without any motion, of which nothing is known at first.
        assert_eq!(run(3, 0.0, 60), (None, true));
        meter.reset();
        assert!(!meter.snapshot(START).stats().still);
    }

    const P: u64 = 8 * MS;

    /// A meter past its start, on a display that refreshes every 8 ms.
    fn settled() -> Meter {
        let mut meter = Meter::new();
        meter.period_ns = P;
        meter.interval_ns = 2 * P;
        meter.arrived(START - 2 * P);
        meter.settle(0);
        meter
    }

    /// Frames 16 ms apart from number `first` on, each on the screen after its delay.
    fn show(meter: &mut Meter, first: u64, delays_ms: &[u64]) {
        for (i, ms) in (first..).zip(delays_ms) {
            let at = START + i * 2 * P;
            meter.arrived(at);
            meter.presenting(i as usize, at_once(at), 0, at);
            meter.presented(i as usize, at + ms * MS);
        }
    }

    #[test]
    fn an_image_in_the_first_refresh_it_can_reach_is_in_time() {
        let mut meter = settled();
        // The next refresh is up to 8 ms away, and shows it 8 ms later.
        show(&mut meter, 0, &[8, 9, 12, 15, 16, 17, 8]);
        assert_eq!((meter.totals.missed(), meter.totals.shown), (0, 7));
        show(&mut meter, 7, &[18, 25, 26, 34]);
        assert_eq!(meter.totals.late, 1 + 1 + 2 + 3);
    }

    #[test]
    fn a_lasting_slowdown_never_becomes_normal() {
        // One refresh too late from the very first image on, for longer than anything is remembered.
        let mut meter = Meter::new();
        meter.period_ns = P;
        meter.interval_ns = 2 * P;
        show(&mut meter, 0, &[20; 3000]);
        let start = SETTLE_NS / (2 * P);
        assert!(
            meter.totals.settling.abs_diff(start) <= 2,
            "{:?}",
            meter.totals
        );
        assert_eq!(meter.totals.late + meter.totals.settling, 3000);
        let stats = meter.snapshot(START + 3000 * 2 * P).stats();
        assert!(
            (stats.missed_pct - 50.0).abs() < 1.0,
            "{}",
            stats.missed_pct
        );
    }

    /// Images for one refresh after the other from `first` on, each shown so many refreshes after its slot.
    fn schedule(meter: &mut Meter, first: u64, late: impl Iterator<Item = u64>) {
        for (i, late) in (first..).zip(late) {
            let next_ns = START + i * P;
            let due = Due::Scheduled { next_ns, behind: 0 };
            let image = Some(New {
                due,
                ..at_once(next_ns - P).unwrap()
            });
            meter.presenting(i as usize, image, 0, next_ns);
            meter.presented(i as usize, next_ns + (1 + late) * P);
        }
    }

    #[test]
    fn refreshes_are_lost_to_the_screen_only_if_the_image_was_drawn_in_time() {
        let mut meter = settled();
        meter.interval_ns = P;
        let show = |meter: &mut Meter, slots: &[(u64, u64)]| {
            for &(slot, late) in slots {
                schedule(meter, slot, std::iter::once(late));
            }
            meter.screen()
        };
        let load = |shown, lost| ScreenLoad { shown, lost };
        show(&mut meter, &[(0, 0)]);
        assert_eq!(show(&mut meter, &[(1, 0), (2, 0), (3, 0)]), load(3, 0));
        // Nobody drew an image for 4 and 5.
        assert_eq!(show(&mut meter, &[(6, 0), (7, 0)]), load(2, 0));
        // The one for 8 appears at 10, and the next has to wait for it.
        assert_eq!(show(&mut meter, &[(8, 2), (9, 2), (10, 2)]), load(3, 2));
        // A gap of 300 ms is a hitch, and one hitch does not make a slow screen.
        assert_eq!(show(&mut meter, &[(11, 36)]), load(1, 4));
    }

    #[test]
    fn waiting_before_it_is_drawn_makes_an_image_late() {
        let mut meter = settled();
        meter.presenting(1, at_once(START), 0, START + 20 * MS);
        meter.presented(1, START + 32 * MS);
        assert_eq!(meter.totals.late, 2);
    }

    #[test]
    fn a_scheduled_image_is_measured_by_its_slot() {
        // The image drawn for the refresh at `next_ns` is seen about one refresh later.
        let mut shown = Vec::new();
        for (behind, after_ms) in [(0, 7), (0, 9), (0, 15), (2, 7), (1, 23)] {
            let mut meter = settled();
            let due = Due::Scheduled {
                next_ns: START + 40 * MS,
                behind,
            };
            meter.presenting(
                1,
                Some(New {
                    due,
                    ..at_once(START).unwrap()
                }),
                0,
                START + 37 * MS,
            );
            meter.presented(1, START + (40 + after_ms) * MS);
            shown.push(meter.totals.late);
        }
        assert_eq!(shown, [0, 0, 1, 2, 3]);
    }

    #[test]
    fn replaced_frames_are_missed() {
        let mut meter = settled();
        meter.tally(START, Tally::default());
        meter.tally(START, replaced(2));
        assert_eq!((meter.totals.replaced, meter.totals.missed()), (2, 2));
    }

    #[test]
    fn a_stall_while_frames_come_counts_every_refresh() {
        let mut meter = settled();
        show(&mut meter, 0, &[10; 10]);
        assert_eq!((meter.totals.refreshes, meter.totals.empty), (19, 0));
        // 30 frames come and none is shown.
        for i in 10..40 {
            meter.arrived(START + i * 2 * P);
        }
        show(&mut meter, 40, &[10; 10]);
        let totals = meter.totals;
        assert_eq!((totals.refreshes, totals.pauses), (99, 0));
        assert_eq!(totals.empty, 62 - 3);
    }

    #[test]
    fn a_pause_of_the_source_is_not_missed() {
        let mut meter = settled();
        show(&mut meter, 0, &[10; 10]);
        show(&mut meter, 1000, &[10; 10]);
        let totals = meter.totals;
        assert_eq!((totals.missed(), totals.empty, totals.pauses), (0, 0, 1));
        assert_eq!(totals.refreshes, 38);
    }

    #[test]
    fn a_hidden_window_misses_nothing() {
        let mut meter = settled();
        show(&mut meter, 0, &[10; 10]);
        let hidden = START + 10 * 2 * P;
        meter.visible(false, hidden);
        meter.visible(false, hidden);
        meter.presenting(99, at_once(hidden), 0, hidden);
        meter.presented(99, 0);
        for i in 10..100 {
            meter.arrived(START + i * 2 * P);
        }
        meter.visible(true, START + 100 * 2 * P);
        show(&mut meter, 100, &[10; 100]);
        let totals = meter.totals;
        assert_eq!((totals.missed(), totals.empty, totals.pauses), (0, 0, 1));
        assert_eq!(totals.settling, 1);
    }

    #[test]
    fn an_animation_is_counted_apart() {
        let mut meter = settled();
        meter.settle(START + 100 * 2 * P);
        show(&mut meter, 0, &[30; 50]);
        meter.tally(START + 50 * 2 * P, replaced(3));
        meter.undrawn(START + 50 * 2 * P);
        let totals = meter.totals;
        assert_eq!((totals.missed(), totals.refreshes), (0, 0));
        assert_eq!(totals.settling, 50 * 2 + 3 + 1);
        show(&mut meter, 100, &[30; 10]);
        assert_eq!(meter.totals.late, 20);
    }

    #[test]
    fn images_that_are_not_shown_are_missed() {
        let mut meter = settled();
        let new = at_once(START);
        meter.presenting(1, new, 0, START);
        meter.presented(1, 0);
        meter.undrawn(START);
        assert_eq!((meter.totals.dropped, meter.totals.shown), (2, 0));
        // Metal says nothing about these. They count when they are forgotten.
        for id in 2..=12 {
            meter.presenting(id, new, 0, START);
        }
        assert_eq!(meter.totals.dropped, 2 + 3);
    }

    #[test]
    fn a_reset_keeps_what_is_on_its_way() {
        let mut meter = settled();
        meter.presenting(1, at_once(START), 0, START);
        meter.reset();
        assert_eq!(meter.line(None, START + MS).on_the_way, 1);
        meter.presented(1, START + 10 * MS);
        assert_eq!(meter.line(None, START + 11 * MS).on_the_way, 0);
    }

    #[test]
    fn in_flight_until_shown_or_lost() {
        let mut meter = Meter::new();
        for id in 1..=3 {
            meter.presenting(id, None, 0, START + id as u64 * MS);
        }
        assert_eq!(meter.line(None, START + 10 * MS).on_the_way, 3);
        meter.presented(2, START + 9 * MS);
        meter.presented(2, START + 9 * MS);
        meter.presented(7, START + 9 * MS);
        meter.presented(3, 0);
        assert_eq!(meter.line(None, START + 10 * MS).on_the_way, 1);
        assert_eq!(meter.line(None, START + 102 * MS).on_the_way, 0);
    }

    #[test]
    fn only_images_that_never_came_are_lost() {
        let mut meter = settled();
        for i in 0..90u64 {
            let next_ns = START + i * P;
            let due = Due::Scheduled { next_ns, behind: 0 };
            let new = Some(New {
                due,
                ..at_once(next_ns - 30 * MS).unwrap()
            });
            meter.presenting(i as usize, new, 0, next_ns);
            // Two refreshes late.
            meter.presented(i as usize, next_ns + P * 7 / 2);
        }
        let now = START + 100 * P;
        let stats = meter.snapshot(now).stats();
        assert!(stats.missed_pct > 90.0, "{stats:?}");
        assert_eq!(stats.lost_pct, 0.0);
        meter.tally(
            now,
            Tally {
                replaced: 7,
                spare: 2,
                unready: 4,
                planned: 60,
                ..Tally::default()
            },
        );
        meter.undrawn(now);
        assert_eq!(meter.snapshot(now).stats().lost_pct, 10.0);
        assert_eq!(meter.snapshot(now + 20_000 * MS).stats().lost_pct, 0.0);
    }

    #[test]
    fn generated_images_count_but_have_no_delay() {
        let mut meter = settled();
        for i in 0..200u64 {
            let next_ns = START + i * P;
            let due = Due::Scheduled { next_ns, behind: 0 };
            let new = New {
                due,
                generated: i % 2 == 0,
                ..at_once(next_ns - 30 * MS).unwrap()
            };
            let arrival_ns = if new.generated { START } else { new.arrival_ns };
            meter.arrived(next_ns);
            meter.presenting(i as usize, Some(New { arrival_ns, ..new }), 0, next_ns);
            meter.presented(i as usize, next_ns + 7 * MS);
        }
        assert_eq!((meter.totals.shown, meter.totals.generated), (200, 100));
        let stats = meter.snapshot(START + 200 * P).stats();
        assert_eq!((stats.delay_ms_p50, stats.delay_ms_p95), (37.0, 37.0));
        assert!((stats.out_fps - 125.0).abs() < 1.0, "{}", stats.out_fps);
        assert!((stats.made_fps - 62.5).abs() < 1.0, "{}", stats.made_fps);
    }

    #[test]
    fn images_that_were_not_ready_are_missed_and_those_left_out_are_not() {
        let mut meter = settled();
        let tally = Tally {
            planned: 9,
            withheld: 3,
            unready: 2,
            fewer: 4,
            replaced: 0,
            spare: 0,
        };
        meter.tally(START, tally);
        let totals = meter.totals;
        assert_eq!((totals.planned, totals.withheld, totals.unready), (9, 3, 2));
        assert_eq!(totals.fewer, 4);
        assert_eq!(totals.missed(), 2);
    }

    #[test]
    fn no_more_than_every_refresh_is_missed() {
        let mut meter = settled();
        show(&mut meter, 0, &[10; 60]);
        // Then every frame is lost: nothing is shown that could count the refreshes.
        for i in 60..700 {
            let at = START + i * 2 * P;
            meter.arrived(at);
            meter.tally(at, replaced(1));
        }
        let end = START + 700 * 2 * P;
        let stats = meter.snapshot(end).stats();
        assert!(
            (stats.missed_pct - 50.0).abs() < 1.0,
            "{}",
            stats.missed_pct
        );
        let refreshes = meter.totals.refreshes;
        assert!(refreshes.abs_diff(700 * 2) <= 3, "{refreshes}");
        for i in 700..1400 {
            let at = START + i * 2 * P;
            meter.arrived(at);
            meter.tally(at, replaced(5));
        }
        let stats = meter.snapshot(end + 700 * 2 * P).stats();
        assert_eq!(stats.missed_pct, 100.0);
    }

    #[test]
    fn an_even_source_leaves_no_refresh_empty() {
        // 59.94 and 29.97 frames per second on a display a little slower than its name.
        for frames in [1, 2] {
            let mut meter = settled();
            meter.period_ns = 8_341_700;
            meter.interval_ns = frames * 16_666_667;
            let step = frames * 16_683_333;
            for i in 0..600u64 {
                let at = START + i * step + [0, 3, 1, 5, 2][i as usize % 5] * MS;
                meter.arrived(at);
                meter.presenting(i as usize, at_once(at), 0, at);
                // Shown at refreshes, so the distance now and then is one more.
                let shown = (at + 10 * MS).div_ceil(meter.period_ns) * meter.period_ns;
                meter.presented(i as usize, shown);
            }
            assert_eq!(meter.totals.empty, 0, "{frames}");
        }
    }

    #[test]
    fn in_a_schedule_every_missing_image_leaves_a_refresh_empty() {
        let mut meter = settled();
        meter.interval_ns = P;
        for i in (0..10u64).chain(12..20) {
            let next_ns = START + i * P;
            let due = Due::Scheduled { next_ns, behind: 0 };
            let new = New {
                due,
                ..at_once(next_ns).unwrap()
            };
            meter.arrived(next_ns);
            meter.presenting(i as usize, Some(new), 0, next_ns);
            meter.presented(i as usize, next_ns + 7 * MS);
        }
        assert_eq!(meter.totals.empty, 2);
    }

    #[test]
    fn an_image_the_gpu_failed_to_draw_was_not_shown() {
        let mut meter = settled();
        meter.presenting(1, at_once(START), 0, START);
        meter.failed(1);
        assert_eq!(
            meter.line(None, START + MS).on_the_way,
            1,
            "the display still gets it"
        );
        meter.presented(1, START + 10 * MS);
        assert_eq!((meter.totals.shown, meter.totals.dropped), (0, 1));
        assert_eq!(meter.line(None, START + 11 * MS).on_the_way, 0);
    }

    #[test]
    fn only_lasting_failures_to_draw_are_trouble() {
        let mut meter = settled();
        for _ in 0..3 {
            for i in 0..4 {
                meter.undrawn(START + i);
                assert!(!meter.cannot_draw());
            }
            meter.drawn(1, 1, START);
        }
        for i in 0..10 {
            meter.failed(i);
        }
        meter.reset();
        assert!(meter.cannot_draw());
        meter.drawn(1, 1, START);
        assert!(!meter.cannot_draw());
    }

    #[cfg(feature = "measure")]
    #[test]
    fn a_record_ends_when_it_is_full() {
        let mut meter = settled();
        show(&mut meter, 0, &[10; 3]);
        assert!(meter.record.is_empty(), "nobody asked");
        meter.record = Vec::with_capacity(4);
        show(&mut meter, 3, &[10; 9]);
        assert_eq!(meter.record.len(), 4);
        let first = Presented {
            at_ns: START + 6 * P + 10 * MS,
            moment: 1.0,
            generated: false,
        };
        assert_eq!(meter.record[0], first);
    }

    #[cfg(feature = "measure")]
    #[test]
    fn what_came_is_recorded_through_a_change_of_size() {
        let (mut cadence, mut meter) = (Cadence::new(60, GRID), Meter::new());
        counted(&mut cadence, &mut meter, START, [2; 60], |_| 20_000.0);
        assert!(meter.captured.is_empty(), "nobody asked");
        meter.captured = Vec::with_capacity(150);
        let start = START + 2_000 * MS;
        counted(&mut cadence, &mut meter, start, [2; 60], |_| 20_000.0);
        meter.reset();
        assert_eq!(meter.captured.len(), 120);
        assert_eq!(meter.captured[0].arrival_ns, start);
        let new = meter.captured.iter().map(|c| c.counted);
        assert!(new.eq([true, false].into_iter().cycle().take(120)));
        counted(&mut cadence, &mut meter, start, [2; 60], |_| 20_000.0);
        assert_eq!(meter.captured.len(), 150);
    }
}
