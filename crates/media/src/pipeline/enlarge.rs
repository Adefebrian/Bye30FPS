//! Enlarging frames for the screen, in Direct. While it is on, all pictures on the screen come from the same way of enlarging:
//! plain and enlarged ones in turn would be seen as flicker. If it does not keep up it goes off as a whole.
//!
//! `Neural` takes longer than a refresh, so every frame waits for it. `Fast` takes the GPU a millisecond or two, so the
//! display thread has a picture enlarged right before it draws it, and draws that much sooner.
//!
//! What is done and when is decided by [`Enlarge`], which knows neither the GPU nor real time, so tests can run it.

use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::Duration;

use b30_core::settings::{Aspect, FrameGenMode, Settings, Upscale};
use objc2_core_foundation::Type;

use super::{Picture, Shared, Showing};
use crate::capture::now_ns;
use crate::display::raise_priority;
use crate::governor::Backoff;
use crate::{Frame, Gpu, MediaError, Started, UpscaleEngine, Upscaler, guard};

/// Without frames for this long the upscaler goes, with its memory.
const RELEASE_NS: u64 = 3_000_000_000;
/// While the window changes its size, the pictures of the last one are good enough until it has rested for this long.
const SETTLED_NS: u64 = 500_000_000;
/// After it could not be made or used, it is tried again after this long, and twice as long after each failure.
const RETRY_NS: u64 = 5_000_000_000;
const MAX_RETRY_NS: u64 = 300_000_000_000;
/// The same after it did not keep up.
const REST_NS: u64 = 4_000_000_000;
const MAX_REST_NS: u64 = 256_000_000_000;
/// If it kept up for this long, the next time that it does not is another matter.
const PROVEN_NS: u64 = 60_000_000_000;
/// It does not keep up if more than `FEW` of the last `JUDGED` pictures were left out because of it, or took longer than until
/// the game had another one, or longer than `LONGEST_NS`, however slow the game is.
const FEW: u32 = 6;
const JUDGED: u32 = 60;
const LONGEST_NS: u64 = 25_000_000;
/// The same for `Fast`, on the GPU. On an M4 Pro it takes 1.1 to 1.7 ms.
const LONGEST_FAST_NS: u64 = 4_000_000;
/// Until it has enlarged something it is taken to need this long.
const FIRST_FAST_NS: u64 = 2_000_000;
/// `Neural` takes 10 ms for a frame of 1080p and 15 for one of 2K, so it is not even tried if they come sooner one after the
/// other than this. It would go off after a few frames, and be tried again for ever.
const NEURAL_EVERY_NS: u64 = 12_000_000;

/// What an upscaler is made for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Spec {
    pub(crate) engine: UpscaleEngine,
    pub(crate) source: (u32, u32),
    pub(crate) target: (u32, u32),
}

impl Spec {
    /// What the user has chosen, for frames of this size that come one after the other in this time, in a window with so many
    /// pixels. In Smooth generated images would have to be enlarged the same way as real ones, which nothing does yet.
    pub(crate) fn new(
        settings: &Settings,
        source: (u32, u32),
        window: (u32, u32),
        every_ns: u64,
    ) -> Option<Spec> {
        if settings.mode == FrameGenMode::Smooth {
            return None;
        }
        let engine = match settings.upscale {
            Upscale::Off => return None,
            Upscale::Cepat => UpscaleEngine::Fast,
            // The sharpness is how much of the picture is the model's. With none every frame would wait for nothing.
            Upscale::Neural if settings.sharpness == 0 || every_ns < NEURAL_EVERY_NS => {
                return None;
            }
            Upscale::Neural => UpscaleEngine::Neural,
        };
        let window = match settings.aspect {
            Aspect::Fit => window,
            // The picture is larger than the window, and cut off.
            Aspect::Fill => {
                let across = f64::from(window.0) / f64::from(source.0.max(1));
                let down = f64::from(window.1) / f64::from(source.1.max(1));
                let side = |side: u32| (f64::from(side) * across.max(down)).round() as u32;
                (side(source.0), side(source.1))
            }
            Aspect::Pixel => return None,
        };
        let target = Upscaler::size_for(source, window)?;
        Some(Spec {
            engine,
            source,
            target,
        })
    }
}

#[derive(Debug)]
pub(crate) enum Task {
    /// Make an upscaler, after letting go of the one there is.
    Prepare(Spec),
    /// The frame with this number.
    Enlarge(u64, Frame),
    Release,
    /// Nothing, until woken or this time.
    Wait(Option<u64>),
}

/// A frame on its way to the engine, and how to show it.
pub(super) struct Coming {
    pub(super) frame: Frame,
    pub(super) showing: Showing,
    /// When it came, or was enlarged.
    pub(super) ready_ns: u64,
}

/// What is to be done with a frame.
#[derive(Default)]
pub(super) struct Offered {
    /// To be shown now, enlarged or as it came.
    pub(super) show: Option<Coming>,
    /// Not needed any more. Drop it without holding a lock.
    pub(super) unused: Option<Frame>,
    /// Whether that one should have been shown.
    pub(super) left_out: bool,
}

pub(crate) struct Enlarge {
    wanted: Option<Spec>,
    wanted_ns: u64,
    /// When there last was a frame.
    used_ns: u64,
    ready: Option<Spec>,
    /// The one before that. Its last picture may still be on the screen.
    before: Option<Spec>,
    preparing: bool,
    retry_ns: u64,
    retry: Backoff,
    /// The latest frame, until the one before it is done.
    job: Option<Coming>,
    /// The frame that is being enlarged, as long as somebody waits for it, and its number.
    making: Option<(u64, Coming)>,
    count: u64,
    busy: bool,
    /// The last picture. Frames that only repeat the one before need no other.
    last: Option<Frame>,
    rest_until_ns: u64,
    rest: Backoff,
    /// When it was last switched on.
    began_ns: u64,
    /// One bit for each of the last frames, set if it did not keep up with that one.
    recent: u64,
    /// How long they wait on average.
    waits_ns: f64,
}

impl Enlarge {
    pub(crate) fn new() -> Enlarge {
        Enlarge {
            wanted: None,
            wanted_ns: 0,
            used_ns: 0,
            ready: None,
            before: None,
            preparing: false,
            retry_ns: 0,
            retry: Backoff::new(RETRY_NS, MAX_RETRY_NS),
            job: None,
            making: None,
            count: 0,
            busy: false,
            last: None,
            rest_until_ns: 0,
            rest: Backoff::new(REST_NS, MAX_REST_NS),
            began_ns: 0,
            recent: 0,
            waits_ns: 0.0,
        }
    }

    /// Call it for every frame with what it takes to enlarge that one.
    pub(crate) fn want(&mut self, spec: Option<Spec>, now_ns: u64) {
        self.used_ns = now_ns;
        if spec == self.wanted {
            return;
        }
        let kind = |spec: Option<Spec>| spec.map(|s| (s.engine, s.source));
        if kind(spec) != kind(self.wanted) {
            // What went wrong with the other one says nothing about this.
            self.start_afresh();
            self.stop();
            self.retry_ns = 0;
            self.retry.reset();
        }
        (self.wanted, self.wanted_ns) = (spec, now_ns);
    }

    /// The user or the window has changed something, so it is worth another try.
    pub(crate) fn start_afresh(&mut self) {
        self.rest_until_ns = 0;
        self.rest.reset();
        self.recent = 0;
    }

    /// Lets go of all frames. Nobody waits for them any more.
    pub(crate) fn stop(&mut self) -> [Option<Frame>; 3] {
        (self.began_ns, self.recent, self.waits_ns) = (0, 0, 0.0);
        let job = self.job.take().map(|coming| coming.frame);
        let making = self.making.take().map(|(_, coming)| coming.frame);
        [job, making, self.last.take()]
    }

    /// Whether every frame is to be enlarged now. One made for another size of the window will do until there is one for it.
    pub(crate) fn is_on(&self, now_ns: u64) -> bool {
        let fits = |ready: Spec, wanted: Spec| {
            (ready.engine, ready.source) == (wanted.engine, wanted.source)
        };
        !self.is_too_slow(now_ns)
            && self
                .ready
                .zip(self.wanted)
                .is_some_and(|(ready, wanted)| fits(ready, wanted))
    }

    /// Whether it is off for a while because it did not keep up.
    pub(crate) fn is_too_slow(&self, now_ns: u64) -> bool {
        self.wanted.is_some() && now_ns < self.rest_until_ns
    }

    /// How much later a frame is seen because of it, on average. 0 if none is.
    pub(crate) fn waits_ns(&self) -> u64 {
        self.waits_ns as u64
    }

    fn has_waited(&mut self, ns: u64) {
        self.waits_ns += if self.waits_ns == 0.0 {
            ns as f64
        } else {
            (ns as f64 - self.waits_ns) / 32.0
        };
    }

    /// Whether every frame waits until it is enlarged.
    pub(crate) fn holds_frames(&self, now_ns: u64) -> bool {
        self.is_on(now_ns) && self.fast(now_ns).is_none()
    }

    /// What is there for the display thread to enlarge pictures with.
    fn fast(&self, now_ns: u64) -> Option<Spec> {
        let fast = |ready: &Spec| ready.engine == UpscaleEngine::Fast;
        self.ready.filter(fast).filter(|_| self.is_on(now_ns))
    }

    /// The same for a picture of this size.
    pub(crate) fn before_drawing(&self, size: (u32, u32), now_ns: u64) -> Option<Spec> {
        self.fast(now_ns).filter(|ready| ready.source == size)
    }

    /// So much sooner the display thread has to draw because of that.
    pub(crate) fn ahead_ns(&self, now_ns: u64) -> u64 {
        match self.fast(now_ns) {
            None => 0,
            Some(_) if self.waits_ns == 0.0 => FIRST_FAST_NS,
            Some(_) => self.waits_ns().min(LONGEST_FAST_NS),
        }
    }

    /// A picture is enlarged for the display thread and has taken so long, or could not be.
    pub(crate) fn drew(&mut self, took_ns: Option<u64>, now_ns: u64) {
        if self.fast(now_ns).is_none() {
            return;
        }
        let Some(took_ns) = took_ns else {
            self.failed(now_ns);
            return;
        };
        self.retry.reset();
        if self.began_ns == 0 {
            self.began_ns = now_ns;
        }
        self.has_waited(took_ns);
        self.misses(took_ns > LONGEST_FAST_NS, now_ns);
    }

    /// What has enlarged a picture of this size, if anything did.
    pub(crate) fn made_by(&self, size: (u32, u32)) -> Option<UpscaleEngine> {
        let made = |spec: &&Spec| spec.target == size && spec.source != size;
        let specs = [&self.ready, &self.before].into_iter().flatten();
        specs.into_iter().find(made).map(|spec| spec.engine)
    }

    /// A frame came. If `Neural` is on, nothing of it is seen before it is enlarged.
    pub(super) fn offer(&mut self, coming: Coming, now_ns: u64) -> Offered {
        if !self.holds_frames(now_ns) {
            return Offered {
                show: Some(coming),
                ..Offered::default()
            };
        }
        if coming.showing.same {
            if self.job.is_some() || self.making.is_some() {
                // The frame that it repeats is on its way.
                return Offered {
                    unused: Some(coming.frame),
                    ..Offered::default()
                };
            }
            let last = self.last.as_ref();
            if let Some(frame) = last.and_then(|last| copy(last, &coming.frame)) {
                return Offered {
                    show: Some(Coming { frame, ..coming }),
                    unused: Some(coming.frame),
                    left_out: false,
                };
            }
        }
        let before = self.job.replace(coming);
        let left_out = before.is_some();
        // The last frame before it goes off is shown as it came.
        let job = self.job.take();
        let show = if left_out && self.misses(true, now_ns) {
            job
        } else {
            self.job = job;
            None
        };
        Offered {
            show,
            unused: before.map(|coming| coming.frame),
            left_out,
        }
    }

    /// Whether the thread has to be woken.
    pub(crate) fn has_task(&self, now_ns: u64) -> bool {
        self.job.is_some() && !self.busy
            || self.has_to_prepare(now_ns)
            || self.wanted.is_none() && self.ready.is_some()
    }

    fn has_to_prepare(&self, now_ns: u64) -> bool {
        let settled = now_ns.saturating_sub(self.wanted_ns) >= SETTLED_NS;
        self.wanted.is_some()
            && self.wanted != self.ready
            && !self.preparing
            && !self.busy
            && (settled || self.ready.is_none())
            && now_ns >= self.retry_ns
            && now_ns.saturating_sub(self.used_ns) < RELEASE_NS
    }

    pub(crate) fn next(&mut self, now_ns: u64) -> Task {
        // First, because it waits to be seen.
        if !self.busy
            && self.is_on(now_ns)
            && let Some(coming) = self.job.take()
        {
            self.busy = true;
            if self.began_ns == 0 {
                self.began_ns = now_ns;
            }
            self.count += 1;
            let frame = coming.frame.clone();
            self.making = Some((self.count, coming));
            return Task::Enlarge(self.count, frame);
        }
        let unused = now_ns.saturating_sub(self.used_ns) >= RELEASE_NS || self.wanted.is_none();
        if unused && self.ready.is_some() && !self.busy {
            (self.before, self.last) = (self.ready.take(), None);
            return Task::Release;
        }
        if let Some(wanted) = self.wanted.filter(|_| self.has_to_prepare(now_ns)) {
            self.preparing = true;
            // The display thread keeps the one there is until there is another.
            if wanted.engine != UpscaleEngine::Fast || self.fast(now_ns).is_none() {
                (self.before, self.last) = (self.ready.take(), None);
            }
            return Task::Prepare(wanted);
        }
        Task::Wait(self.ready.map(|_| self.used_ns + RELEASE_NS))
    }

    pub(crate) fn prepared(&mut self, spec: Spec, made: bool, now_ns: u64) {
        self.preparing = false;
        if made {
            self.ready = Some(spec);
        } else {
            self.failed(now_ns);
        }
    }

    /// The frame with this number is enlarged, or could not be.
    pub(super) fn finished(&mut self, number: u64, made: Option<Frame>, now_ns: u64) -> Offered {
        self.busy = false;
        let making = self.making.take().filter(|(n, _)| *n == number);
        let making = making.map(|(_, coming)| coming);
        let Some(frame) = made else {
            // It goes off, and the last frame is shown as it came.
            let show = self.job.take().or(making);
            self.failed(now_ns);
            return Offered {
                show,
                ..Offered::default()
            };
        };
        self.retry.reset();
        let Some(Coming {
            frame: plain,
            showing,
            ready_ns: came_ns,
        }) = making
        else {
            // It went off meanwhile.
            return Offered {
                unused: Some(frame),
                ..Offered::default()
            };
        };
        let took_ns = now_ns.saturating_sub(came_ns);
        // Those that take longer than others come a refresh later. Letting all of them wait for that made hardly more of them
        // even in the simulation. A reserve does.
        self.has_waited(took_ns);
        self.last = Some(frame.clone());
        let enlarged = Coming {
            frame,
            showing,
            ready_ns: now_ns,
        };
        let job = self.job.take();
        let show = if self.misses(took_ns > showing.game_ns.min(LONGEST_NS), now_ns) {
            job.or(Some(enlarged))
        } else {
            self.job = job;
            Some(enlarged)
        };
        Offered {
            show,
            unused: Some(plain),
            left_out: false,
        }
    }

    /// Whether it did not keep up with a frame. True if that is too much, and it goes off.
    fn misses(&mut self, late: bool, now_ns: u64) -> bool {
        self.recent = (self.recent << 1 | u64::from(late)) & ((1 << JUDGED) - 1);
        if self.recent.count_ones() <= FEW {
            return false;
        }
        if now_ns.saturating_sub(self.began_ns) >= PROVEN_NS {
            self.rest.reset();
        }
        self.rest_until_ns = now_ns + self.rest.wait_ns;
        self.rest.failed();
        // The last frame is in the hands of who asks.
        self.stop();
        true
    }

    /// It could not be made, or broke.
    pub(crate) fn failed(&mut self, now_ns: u64) {
        self.before = self.ready.take();
        self.stop();
        (self.busy, self.preparing) = (false, false);
        self.retry_ns = now_ns + self.retry.wait_ns;
        self.retry.failed();
    }
}

/// The same picture with the times of `at`.
fn copy(picture: &Frame, at: &Frame) -> Option<Frame> {
    let buffer = picture.pixel_buffer().retain();
    let copy = Frame::from_pixel_buffer(buffer, at.pts_ns(), at.arrival_ns()).ok()?;
    copy.set_filled(picture.filled());
    Some(copy)
}

/// The thread. Dropping it ends it.
pub(crate) struct Worker {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl Worker {
    pub(crate) fn start(gpu: Gpu, shared: Arc<Shared>) -> Result<Worker, MediaError> {
        let of_thread = shared.clone();
        let thread = std::thread::Builder::new()
            .name("bye30fps.enlarge".to_owned())
            .spawn(move || {
                raise_priority();
                run(&gpu, &of_thread);
            })
            .map_err(|_| MediaError::Create("upscaler thread"))?;
        Ok(Worker {
            shared,
            thread: Some(thread),
        })
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        {
            // Under the lock, or it could go to sleep just after this.
            let _engine = self.shared.engine();
            self.shared.stop.store(true, Relaxed);
        }
        self.shared.enlarging.notify_all();
        if let Some(thread) = self.thread.take() {
            _ = thread.join();
        }
    }
}

fn run(gpu: &Gpu, shared: &Arc<Shared>) {
    let mut upscaler = None;
    while let Some(task) = wait_for_task(shared) {
        if guard(|| carry_out(task, &mut upscaler, gpu, shared)).is_none() {
            shared.engine().enlarge.failed(now_ns());
        }
    }
}

fn wait_for_task(shared: &Shared) -> Option<Task> {
    let mut engine = shared.engine();
    loop {
        if shared.stop.load(Relaxed) {
            return None;
        }
        let now = now_ns();
        let until = match engine.enlarge.next(now) {
            Task::Wait(until) => until,
            task => return Some(task),
        };
        engine = match until {
            None => shared
                .enlarging
                .wait(engine)
                .unwrap_or_else(PoisonError::into_inner),
            Some(ns) => {
                let time = Duration::from_nanos(ns.saturating_sub(now));
                let woken = shared.enlarging.wait_timeout(engine, time);
                woken.unwrap_or_else(PoisonError::into_inner).0
            }
        };
    }
}

/// What the display thread enlarges pictures with.
pub(crate) struct Fast {
    spec: Spec,
    upscaler: Upscaler,
    /// The last picture as it came, how sharp it is, and enlarged. It is often drawn more than once.
    last: Option<(Frame, u8, Frame)>,
    /// How long the display thread was busy with the last one, which makes images later as well.
    call_ns: u64,
}

impl Shared {
    fn fast(&self) -> MutexGuard<'_, Option<Fast>> {
        self.fast.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Has the GPU enlarge a picture that is about to be drawn, if that is wanted. What comes out may be drawn at once.
    pub(super) fn enlarge_now(self: &Arc<Self>, mut picture: Picture) -> Picture {
        if let Some(spec) = picture.fast.take()
            && let Some(made) = self.enlarge(&picture.frame, spec, picture.look.sharpness)
        {
            (picture.frame, picture.enlarged) = (made, Some(spec.engine));
        }
        picture
    }

    fn enlarge(self: &Arc<Self>, frame: &Frame, spec: Spec, sharpness: u8) -> Option<Frame> {
        let mut fast = self.fast();
        let fast = fast.as_mut().filter(|fast| fast.spec == spec)?;
        if let Some((of, sharp, made)) = &fast.last
            && of.is_same(frame)
            && *sharp == sharpness
        {
            return Some(made.clone());
        }
        let (shared, call_ns) = (self.clone(), fast.call_ns);
        let called_ns = now_ns();
        let started = fast.upscaler.upscale(frame, sharpness, move |result| {
            let took_ns = result.ok().map(|made| made.gpu.as_nanos() as u64 + call_ns);
            shared.engine().enlarge.drew(took_ns, now_ns());
        });
        fast.call_ns = now_ns() - called_ns;
        let Started::Filling(made) = started else {
            return None;
        };
        fast.last = Some((frame.clone(), sharpness, made.clone()));
        Some(made)
    }
}

fn carry_out(task: Task, upscaler: &mut Option<Upscaler>, gpu: &Gpu, shared: &Arc<Shared>) {
    match task {
        Task::Prepare(spec) if spec.engine == UpscaleEngine::Fast => {
            *upscaler = None;
            // A panic must not leave it waiting for this for ever.
            let make = || Upscaler::new(gpu, spec.engine, spec.source, spec.target).ok();
            let fast = guard(make).flatten().map(|upscaler| Fast {
                spec,
                upscaler,
                last: None,
                call_ns: 0,
            });
            let made = fast.is_some();
            let before = std::mem::replace(&mut *shared.fast(), fast);
            shared.engine().enlarge.prepared(spec, made, now_ns());
            drop(before);
        }
        Task::Prepare(spec) => {
            // First, for its memory.
            *upscaler = None;
            drop(shared.fast().take());
            let Spec {
                engine,
                source,
                target,
            } = spec;
            // A panic must not leave it waiting for this for ever.
            let make = || Upscaler::new(gpu, engine, source, target).ok();
            *upscaler = Upscaler::is_supported(gpu, engine)
                .then(|| guard(make).flatten())
                .flatten();
            let mut engine = shared.engine();
            engine.enlarge.prepared(spec, upscaler.is_some(), now_ns());
        }
        Task::Enlarge(number, frame) => {
            let sharpness = shared.engine().settings.sharpness;
            let done = shared.clone();
            let started = upscaler.as_mut().is_some_and(|upscaler| {
                let started = upscaler.upscale(&frame, sharpness, move |result| {
                    done.enlarged(number, result.ok().map(|made| made.frame));
                });
                // Then nobody calls `done`.
                !matches!(started, Started::Busy)
            });
            if !started {
                shared.enlarged(number, None);
            }
        }
        Task::Release => {
            *upscaler = None;
            drop(shared.fast().take());
            gpu.flush_textures();
        }
        Task::Wait(_) => {}
    }
}

#[cfg(test)]
mod tests {
    use b30_core::cadence::ContentRate;
    use b30_core::plan::GenPlan;
    use b30_core::settings::OutputFps;

    use super::*;

    const S: u64 = 1_000_000_000;
    const MS: u64 = 1_000_000;
    const SOURCE: (u32, u32) = (1920, 1080);
    const EVERY_NS: u64 = S / 60;

    fn settings(upscale: Upscale, aspect: Aspect) -> Settings {
        Settings {
            mode: FrameGenMode::Direct,
            upscale,
            aspect,
            ..Settings::default()
        }
    }

    fn neural(window: (u32, u32)) -> Option<Spec> {
        let settings = settings(Upscale::Neural, Aspect::Fit);
        Spec::new(&settings, SOURCE, window, EVERY_NS)
    }

    /// A frame that comes at this time, 16 ms after the one before.
    fn coming(now_ns: u64, same: bool) -> Coming {
        let plan = GenPlan::new(FrameGenMode::Direct, ContentRate::F60, OutputFps::F120, 120);
        Coming {
            frame: Frame::from_nv12(16, 16, &[128; 384], now_ns, now_ns).unwrap(),
            showing: Showing {
                plan,
                interval_ns: 16 * MS,
                game_ns: 16 * MS,
                images: 1,
                generating: false,
                same,
            },
            ready_ns: now_ns,
        }
    }

    fn large() -> Option<Frame> {
        Frame::from_nv12(32, 32, &[128; 1536], 0, 0).ok()
    }

    /// One that is ready for frames.
    fn ready(now: u64) -> Enlarge {
        let mut enlarge = Enlarge::new();
        enlarge.want(neural((3600, 2338)), now);
        enlarge.prepared(neural((3600, 2338)).unwrap(), true, now);
        enlarge
    }

    /// Size and arrival of what is to be shown.
    fn shown(offered: &Offered) -> Option<(u32, u64)> {
        let show = offered.show.as_ref();
        show.map(|c| (c.frame.size().0, c.frame.arrival_ns()))
    }

    /// The number of the frame that it has to do.
    fn begin(enlarge: &mut Enlarge, now: u64) -> u64 {
        match enlarge.next(now) {
            Task::Enlarge(number, _) => number,
            task => panic!("{task:?}"),
        }
    }

    #[test]
    fn only_what_the_user_chose_by_hand_enlarges() {
        let window = (3600, 2338);
        let spec = |upscale, aspect, source| {
            Spec::new(&settings(upscale, aspect), source, window, EVERY_NS)
        };
        assert_eq!(spec(Upscale::Off, Aspect::Fit, SOURCE), None);
        let fast = spec(Upscale::Cepat, Aspect::Fit, SOURCE).unwrap();
        assert_eq!(
            (fast.engine, fast.target),
            (UpscaleEngine::Fast, (3600, 2026))
        );
        let neural = spec(Upscale::Neural, Aspect::Fill, SOURCE).unwrap();
        assert_eq!(neural.engine, UpscaleEngine::Neural);
        assert!(neural.target.0 > 4100 && neural.target.1.abs_diff(2338) <= 2);
        assert_eq!(spec(Upscale::Neural, Aspect::Pixel, SOURCE), None);
        assert_eq!(spec(Upscale::Neural, Aspect::Fit, (3840, 2160)), None);
        for upscale in Upscale::ALL {
            let mut smooth = settings(*upscale, Aspect::Fit);
            smooth.mode = FrameGenMode::Smooth;
            assert_eq!(Spec::new(&smooth, SOURCE, window, EVERY_NS), None);
        }
    }

    /// At sharpness 0 every frame waited for a picture that nothing of the model was in, and 120 a second are more than it
    /// can do.
    #[test]
    fn neural_is_not_made_for_nothing() {
        let runs = |upscale, sharpness, hz: u64| {
            let settings = Settings {
                sharpness,
                ..settings(upscale, Aspect::Fit)
            };
            Spec::new(&settings, SOURCE, (3600, 2338), S / hz).is_some()
        };
        for (sharpness, hz, neural) in [
            (100, 60, true),
            (1, 60, true),
            (0, 60, false),
            (100, 30, true),
            (100, 50, true),
            (100, 100, false),
            (100, 120, false),
        ] {
            assert_eq!(
                runs(Upscale::Neural, sharpness, hz),
                neural,
                "{sharpness} {hz}"
            );
            assert!(runs(Upscale::Cepat, sharpness, hz));
        }
    }

    #[test]
    fn it_is_made_when_the_window_rests_and_goes_when_nobody_wants_it() {
        let mut enlarge = Enlarge::new();
        let now = 100 * S;
        enlarge.want(neural((3600, 2338)), now);
        let Task::Prepare(spec) = enlarge.next(now) else {
            panic!()
        };
        assert!(matches!(enlarge.next(now), Task::Wait(_)));
        // Until then frames pass as they are.
        assert_eq!(
            shown(&enlarge.offer(coming(now, false), now)),
            Some((16, now))
        );
        enlarge.prepared(spec, true, now);
        assert_eq!(enlarge.made_by(SOURCE), None);
        assert_eq!(enlarge.made_by(spec.target), Some(UpscaleEngine::Neural));
        // Another size of the window. The one there is will do until that has settled, and frames in it are not lost.
        enlarge.want(neural((3000, 2000)), now + S);
        assert!(enlarge.is_on(now + S));
        assert!(matches!(enlarge.next(now + S), Task::Wait(_)));
        let later = now + S * 8 / 5;
        enlarge.offer(coming(later, false), later);
        let number = begin(&mut enlarge, later);
        assert!(shown(&enlarge.finished(number, large(), later)).is_some());
        assert!(matches!(enlarge.next(later), Task::Prepare(_)));
        enlarge.prepared(neural((3000, 2000)).unwrap(), true, later);
        enlarge.want(None, later);
        assert!(!enlarge.is_on(later) && enlarge.has_task(later));
        assert!(matches!(enlarge.next(later), Task::Release));
        assert!(!enlarge.has_task(later));
    }

    #[test]
    fn frames_are_shown_when_they_are_enlarged_and_not_before() {
        let now = 100 * S;
        let mut enlarge = ready(now);
        let first = enlarge.offer(coming(now, false), now);
        assert!(first.show.is_none() && !first.left_out && enlarge.has_task(now));
        let number = begin(&mut enlarge, now);
        // The next one waits for its turn.
        let next = now + 9 * MS;
        assert!(enlarge.offer(coming(next, false), next).show.is_none());
        assert!(!enlarge.has_task(next));
        let done = enlarge.finished(number, large(), now + 10 * MS);
        assert_eq!(done.show.as_ref().unwrap().frame.size(), (32, 32));
        assert_eq!(enlarge.waits_ns(), 10 * MS);
        let number = begin(&mut enlarge, now + 10 * MS);
        enlarge.finished(number, large(), now + 20 * MS);
        // The same picture again is there at once, with the time of its own frame.
        let again = now + 25 * MS;
        let same = enlarge.offer(coming(again, true), again);
        assert_eq!(shown(&same), Some((32, again)));
        assert!(matches!(enlarge.next(again), Task::Wait(_)));
        // While the frame that it repeats is being made, or waits for that, there is nothing to do for it, and nothing lost.
        let new = again + 16 * MS;
        enlarge.offer(coming(new, false), new);
        let repeat = |enlarge: &mut Enlarge, at| {
            let same = enlarge.offer(coming(at, true), at);
            assert!(same.show.is_none() && same.unused.is_some() && !same.left_out);
        };
        repeat(&mut enlarge, new + MS);
        let number = begin(&mut enlarge, new + 2 * MS);
        repeat(&mut enlarge, new + 3 * MS);
        assert!(!enlarge.has_task(new + 3 * MS));
        let done = enlarge.finished(number, large(), new + 12 * MS);
        assert_eq!(done.show.as_ref().unwrap().frame.size(), (32, 32));
        assert!(matches!(enlarge.next(new + 12 * MS), Task::Wait(_)));
    }

    /// Offers frames every 16 ms that take this long. When it goes off, and what is shown then.
    fn until_it_goes_off(enlarge: &mut Enlarge, now: &mut u64, takes_ns: u64) -> (u32, u32) {
        for i in 1..1000 {
            *now += 16 * MS;
            enlarge.want(neural((3600, 2338)), *now);
            enlarge.offer(coming(*now, false), *now);
            let number = begin(enlarge, *now);
            let done = enlarge.finished(number, large(), *now + takes_ns);
            if !enlarge.is_on(*now + takes_ns) {
                return (i, shown(&done).unwrap().0);
            }
        }
        (1000, 0)
    }

    #[test]
    fn it_goes_off_if_it_is_late_too_often_and_comes_back_ever_later() {
        let mut now = 100 * S;
        let mut enlarge = ready(now);
        assert_eq!(until_it_goes_off(&mut enlarge, &mut now, 15 * MS).0, 1000);
        let mut waits = Vec::new();
        for _ in 0..4 {
            let (frames, _) = until_it_goes_off(&mut enlarge, &mut now, 17 * MS);
            assert_eq!(frames, FEW + 1);
            assert!(enlarge.is_too_slow(now + 17 * MS) && enlarge.waits_ns() == 0);
            let wait = (0..400).find(|s| enlarge.is_on(now + s * S)).unwrap();
            waits.push(wait);
            now += wait * S;
        }
        assert_eq!(waits, [4, 8, 16, 32].map(|s| s + 1));
        // A few are no reason, and what is long ago does not count.
        for _ in 0..5 {
            for i in 0..100 {
                now += 16 * MS;
                enlarge.want(neural((3600, 2338)), now);
                enlarge.offer(coming(now, false), now);
                let number = begin(&mut enlarge, now);
                let takes = if i < FEW { 17 * MS } else { 10 * MS };
                enlarge.finished(number, large(), now + takes);
            }
        }
        assert!(enlarge.is_on(now));
        // Something else that the user chooses is tried at once.
        until_it_goes_off(&mut enlarge, &mut now, 17 * MS);
        enlarge.want(None, now);
        assert!(!enlarge.is_too_slow(now));
    }

    #[test]
    fn the_fast_one_holds_no_frame_and_says_how_much_sooner_to_draw() {
        let settings = settings(Upscale::Cepat, Aspect::Fit);
        let fast = |window| Spec::new(&settings, SOURCE, window, EVERY_NS);
        let (large, small) = (fast((3600, 2338)), fast((3000, 2000)));
        let now = 100 * S;
        let mut enlarge = Enlarge::new();
        enlarge.want(large, now);
        assert!(matches!(enlarge.next(now), Task::Prepare(_)));
        assert_eq!(enlarge.before_drawing(SOURCE, now), None);
        assert_eq!(enlarge.ahead_ns(now), 0);
        enlarge.prepared(large.unwrap(), true, now);
        let offered = enlarge.offer(coming(now, false), now);
        assert_eq!(shown(&offered), Some((16, now)));
        assert!(!enlarge.has_task(now));
        assert_eq!(enlarge.before_drawing(SOURCE, now), large);
        assert_eq!(enlarge.before_drawing((1280, 720), now), None);
        assert_eq!(enlarge.ahead_ns(now), FIRST_FAST_NS);
        for _ in 0..200 {
            enlarge.drew(Some(MS * 3 / 2), now);
        }
        assert_eq!(enlarge.ahead_ns(now), MS * 3 / 2);
        // While one is made for another size of the window, the one there is goes on.
        enlarge.want(small, now + S);
        let settled = now + S * 8 / 5;
        assert!(matches!(enlarge.next(settled), Task::Prepare(_)));
        assert_eq!(enlarge.before_drawing(SOURCE, settled), large);
        enlarge.prepared(small.unwrap(), true, settled);
        assert_eq!(enlarge.before_drawing(SOURCE, settled), small);
        // Too slow too often, and it goes off as a whole.
        for i in 1..=FEW + 1 {
            assert_eq!(enlarge.before_drawing(SOURCE, settled), small, "{i}");
            enlarge.drew(Some(5 * MS), settled);
        }
        assert!(enlarge.is_too_slow(settled));
        assert_eq!(enlarge.before_drawing(SOURCE, settled), None);
        assert_eq!(enlarge.ahead_ns(settled), 0);
        let later = settled + REST_NS;
        assert_eq!(enlarge.before_drawing(SOURCE, later), small);
        // Broken.
        enlarge.drew(None, later);
        assert_eq!(enlarge.before_drawing(SOURCE, later), None);
        enlarge.want(small, later + RETRY_NS);
        assert!(matches!(enlarge.next(later + RETRY_NS), Task::Prepare(_)));
    }

    #[test]
    fn if_it_stands_still_or_breaks_the_last_frame_is_shown_as_it_came() {
        let start = 100 * S;
        let mut enlarge = ready(start);
        enlarge.offer(coming(start, false), start);
        let number = begin(&mut enlarge, start);
        let mut left_out = 0;
        for i in 1.. {
            let now = start + i * 16 * MS;
            let offered = enlarge.offer(coming(now, false), now);
            left_out += u32::from(offered.left_out);
            if offered.show.is_some() {
                assert_eq!(shown(&offered), Some((16, now)));
                break;
            }
            assert!(enlarge.is_on(now));
        }
        assert_eq!(left_out, FEW + 1);
        // What comes of it after all is not shown, for that is over.
        let late = enlarge.finished(number, large(), start + S);
        assert!(late.show.is_none() && late.unused.is_some());
        let mut enlarge = ready(start);
        enlarge.offer(coming(start, false), start);
        let number = begin(&mut enlarge, start);
        let broken = enlarge.finished(number, None, start + MS);
        assert_eq!(shown(&broken), Some((16, start)));
        assert!(!enlarge.is_on(start + MS) && !enlarge.has_task(start + 4 * S));
        enlarge.want(neural((3600, 2338)), start + 6 * S);
        assert!(enlarge.has_task(start + 6 * S));
    }
}
