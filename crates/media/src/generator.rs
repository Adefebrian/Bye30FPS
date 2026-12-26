//! Makes the images between real frames, on a thread of its own: finding motion blocks. What it does and when is
//! decided by [`Generation`], which knows neither the GPU nor real time, so tests can run it.

use objc2::rc::autoreleasepool;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;
use std::thread::JoinHandle;
use std::time::Duration;

use b30_core::pacer::Slot;
use b30_core::plan::Able;
use b30_core::settings::{HudProtection, MotionQuality, Settings};

use crate::capture::now_ns;
use crate::display::raise_priority;
use crate::governor::{self, Backoff, Gate, Governor, Judgement};
use crate::pipeline::enlarge::Large;
use crate::pipeline::{Both, Shared};
use crate::{Frame, FrameGen, FrameGenEngine, FrameGenParams, Gpu, MediaError, Pair, guard};

/// Without work for this long the generator goes, with its sessions and textures.
pub(crate) const RELEASE_NS: u64 = 3_000_000_000;
/// Apple's engine takes up to 9 s to load, so it stays while a game shows a menu or a film.
const KEEP_NS: u64 = 30_000_000_000;
/// After it could not be made, or failed again and again, it is tried again after this long. After failures it is twice as long
/// each time until one has worked for `PROVEN_NS`: every such try delays all frames for a moment.
pub(crate) const RETRY_NS: u64 = 5_000_000_000;
const MAX_RETRY_NS: u64 = 300_000_000_000;
const PROVEN_NS: u64 = 10_000_000_000;
/// So many pairs in a row that failed are no accident, whether no motion was found or an image could not be drawn.
const BROKEN: u32 = 3;
/// Pairs waiting for the generator. More would only be late.
const MAX_WAITING: usize = 2;
/// A pair that is begun this long after it came had to wait for the one before it.
const WAITED_NS: u64 = 2_000_000;
/// More images than any plan has for one real frame.
const MAX_IMAGES: usize = 8;

/// What a generator is made for. Everything else may change from pair to pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Spec {
    pub(crate) size: (u32, u32),
    pub(crate) quality: MotionQuality,
}

/// An image to make.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Planned {
    pub(crate) slot: Slot,
    /// The last refresh before the next image, which one that is late can still have. [`Job::add`] looks after it.
    pub(crate) until: u64,
    pub(crate) phase: f32,
    /// How much more time it has than an image for the first slot there is.
    pub(crate) spare_ns: u64,
    pub(crate) room: Room,
}

/// The time that an image has by its place in the row, which is what the lead goes by. If some are left out it is that of
/// the image which would have been made at this point, or the lead would not learn what all of them need.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Room {
    /// As [`Planned::spare_ns`].
    pub(crate) spare_ns: u64,
    /// The same without what is left over by choice, as for a reserve: how long after the first image of its pair.
    pub(crate) after_first_ns: u64,
}

/// Two real frames and the images between them.
#[derive(Clone, Debug)]
pub(crate) struct Job {
    /// Slots of another epoch mean nothing any more.
    pub(crate) epoch: u64,
    pub(crate) a: Frame,
    pub(crate) b: Frame,
    /// Both at the size of the window, if the images are to be as sharp as those. They may still be on their way.
    pub(crate) large: Option<[Large; 2]>,
    /// Number of `a`. An image shows this moment plus its phase.
    pub(crate) moment: f64,
    /// When `b` was expected.
    pub(crate) beat_ns: u64,
    /// The slots of `a` and `b`.
    pub(crate) last: u64,
    pub(crate) real: u64,
    /// Those that are still to be made, in order.
    images: [Option<Planned>; MAX_IMAGES],
    /// Images begun so far, and when the latest was.
    begun: u32,
    begun_ns: u64,
    /// The generator was not free when it came.
    waited: bool,
    /// It would be too late, whatever is done.
    pub(crate) hopeless: bool,
}

impl Job {
    pub(crate) fn new(epoch: u64, a: Frame, b: Frame, moment: f64) -> Job {
        Job {
            beat_ns: b.arrival_ns(),
            epoch,
            a,
            b,
            large: None,
            moment,
            last: 0,
            real: 0,
            images: [None; MAX_IMAGES],
            begun: 0,
            begun_ns: 0,
            waited: false,
            hopeless: false,
        }
    }

    /// Adds the last image so far. It stays until the real frame, and the one before it until this one.
    pub(crate) fn add(&mut self, image: Planned) {
        let Some(at) = self.images.iter().position(Option::is_none) else {
            return;
        };
        let before = |next: u64, image: &Planned| next.saturating_sub(1).max(image.slot.number());
        if let Some(last) = self.images[..at].last_mut().and_then(Option::as_mut) {
            last.until = before(image.slot.number(), last);
        }
        self.images[at] = Some(Planned {
            until: before(self.real, &image),
            ..image
        });
    }

    pub(crate) fn images(&self) -> impl Iterator<Item = Planned> {
        self.images.into_iter().flatten()
    }

    /// Of its images.
    pub(crate) fn size(&self) -> (u32, u32) {
        let large = self.large.as_ref().map(|[_, b]| b.size());
        large.unwrap_or(self.b.size())
    }

    pub(crate) fn is_done(&self) -> bool {
        self.images[0].is_none()
    }

    /// Whether no image was begun yet.
    pub(crate) fn is_new(&self) -> bool {
        self.begun == 0
    }

    pub(crate) fn has_waited(&self) -> bool {
        self.waited
    }

    /// From one real frame to the other, on a display with this much time between refreshes.
    pub(crate) fn interval_ns(&self, period_ns: u64) -> u64 {
        (self.real - self.last) * period_ns
    }

    /// Whether the generator was not free when the pair came, if it is begun at `now_ns`.
    pub(crate) fn has_waited_at(&self, now_ns: u64) -> bool {
        now_ns.saturating_sub(self.b.arrival_ns()) > WAITED_NS
    }

    /// The images that are left if every second one goes, which leaves them evenly spaced. `None` if they cannot be halved.
    pub(crate) fn halved(&self) -> Option<Job> {
        let count = self.images().count();
        (count > 1 && count % 2 == 1).then(|| self.with(self.images().skip(1).step_by(2)))
    }

    /// The images that are left without the first one.
    pub(crate) fn without_first(&self) -> Option<Job> {
        (self.images().count() > 1).then(|| self.with(self.images().skip(1)))
    }

    /// Each image takes the turn, and so the room, of the one that would have been made then.
    fn with(&self, images: impl Iterator<Item = Planned>) -> Job {
        let mut job = Job {
            images: [None; MAX_IMAGES],
            ..self.clone()
        };
        for (image, turn) in images.zip(self.images()) {
            job.add(Planned {
                room: turn.room,
                ..image
            });
        }
        job
    }

    /// Takes the next image to make.
    pub(crate) fn begin(&mut self, now_ns: u64) -> Option<Planned> {
        let image = self.leave_out()?;
        self.begun += 1;
        self.begun_ns = now_ns;
        Some(image)
    }

    /// Takes the next image, not to make it.
    pub(crate) fn leave_out(&mut self) -> Option<Planned> {
        let image = self.images[0].take()?;
        self.images.rotate_left(1);
        Some(image)
    }
}

/// What is to be known of a [`Job`] when an image is finished, without its frames.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Making {
    pub(crate) epoch: u64,
    pub(crate) moment: f64,
    pub(crate) beat_ns: u64,
    pub(crate) begun_ns: u64,
    /// Whether it is the first one made of its pair.
    pub(crate) first: bool,
}

impl From<&Job> for Making {
    fn from(job: &Job) -> Making {
        Making {
            epoch: job.epoch,
            moment: job.moment,
            beat_ns: job.beat_ns,
            begun_ns: job.begun_ns,
            first: job.begun <= 1,
        }
    }
}

/// The largest frames that Smooth generates images between, in pixels. Larger ones are shown as they are, without delay, and
/// the app says so. With 0 that is all of them. This is the one place that decides.
///
/// Above 1080p Apple's engine gets copies of that size, because at 2560x1440 one image of it takes 38 ms, longer than there is
/// between two frames of a game at 30 fps, and about 1 GB of memory. The detail comes from the real frames, see `hybrid.rs`.
/// So a pair of 4K takes no longer than one of 1080p.
pub const SMOOTH_PIXELS: u64 = 3840 * 2160;

/// Whether Smooth generates images between frames of this size, if the largest have so many pixels.
pub const fn generates((w, h): (u32, u32), most_pixels: u64) -> bool {
    w as u64 * h as u64 <= most_pixels
}

/// What this engine can do in time with frames that it is used for: its p95 at 1080p, 1440p and 4K, measured in December 2026.
/// The lead makes up for a refresh more or less.
///
/// A pair has time for one image of Apple's, so there are never two, not even after a late frame. In the middle both frames
/// are equally near. In 225 s of play 15 of 6467 of them were late, without a reserve and without the stutter guard.
pub const fn able(engine: FrameGenEngine) -> Able {
    match engine {
        FrameGenEngine::Own => Able::ALL,
        FrameGenEngine::Apple => Able {
            first_ns: 33_000_000,
            pair_ns: 31_000_000,
            factor: 2,
            only_middle: true,
            punctual: true,
        },
    }
}

/// How well this engine looks for motion. Apple's has one way only, so there is none to choose or to lower.
pub fn quality(settings: &Settings, engine: FrameGenEngine) -> MotionQuality {
    match engine {
        FrameGenEngine::Own => settings.quality,
        FrameGenEngine::Apple => MotionQuality::Hemat,
    }
}

/// What this engine is told of the settings. What is always the same here does nothing, and the panel says so by this.
/// Apple's keeps text that stands still by itself. Images are all image: one mixed with the frame before shows everything that
/// moves twice.
pub fn params(settings: &Settings, engine: FrameGenEngine) -> FrameGenParams {
    FrameGenParams {
        strength: 1.0,
        hud: match engine {
            FrameGenEngine::Own => settings.hud,
            FrameGenEngine::Apple => HudProtection::Normal,
        },
        limit: settings.limit,
    }
}

/// The latest of a kind of times. What to expect next is the one in the middle, which a single slow one does not move.
#[derive(Clone, Copy, Debug, Default)]
struct Recent {
    ns: [u64; 5],
    count: usize,
}

impl Recent {
    fn add(&mut self, ns: u64) {
        self.ns[self.count % self.ns.len()] = ns;
        self.count += 1;
    }

    /// 0 while nothing is known, so that it is tried.
    fn usual(&self) -> u64 {
        let known = self.count.min(self.ns.len());
        let mut sorted = self.ns;
        sorted[..known].sort_unstable();
        sorted[..known].get(known / 2).copied().unwrap_or(0)
    }
}

/// How long the generator takes at the moment, to know before an image is begun whether it can be ready.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Pace {
    /// From the start of a pair until its motion is known,
    finding: Recent,
    /// from then on until its first image is finished,
    first: Recent,
    /// and for each one after that.
    next: Recent,
    begun_ns: u64,
}

impl Pace {
    fn begin(&mut self, now_ns: u64) {
        self.begun_ns = now_ns;
    }

    pub(crate) fn found(&mut self, now_ns: u64) {
        self.finding.add(now_ns.saturating_sub(self.begun_ns));
    }

    pub(crate) fn made(&mut self, image: &Making, now_ns: u64) {
        let times = if image.first {
            &mut self.first
        } else {
            &mut self.next
        };
        times.add(now_ns.saturating_sub(image.begun_ns));
    }

    /// Forgets how long images after the first one take. That is not measured while there is only one per pair.
    pub(crate) fn try_more(&mut self) {
        self.next = Recent::default();
    }

    /// How long all of a pair takes that has the images of `job`, and the most that one of them takes beyond the time it
    /// has by its place in the row: what plan and lead have to make up for.
    pub(crate) fn takes(&self, job: &Job) -> (u64, u64) {
        let begun = self.finding.usual();
        let late = |(image, done): (Planned, u64)| done.saturating_sub(image.room.spare_ns);
        let all = self.done(job, begun).map(|(_, done)| done).last();
        (
            all.unwrap_or(begun),
            self.done(job, begun).map(late).max().unwrap_or(0),
        )
    }

    /// When a pair that is begun at `now_ns` would have its first image.
    pub(crate) fn first_done(&self, now_ns: u64) -> u64 {
        now_ns + self.finding.usual() + self.first_ns()
    }

    /// How long the first image of a pair takes from when its motion is known, and everything else that it needs.
    pub(crate) fn first_ns(&self) -> u64 {
        self.first.usual()
    }

    /// When the images of `job` will be finished if the next one is begun at `now_ns`.
    pub(crate) fn done<'a>(
        &self,
        job: &'a Job,
        now_ns: u64,
    ) -> impl Iterator<Item = (Planned, u64)> + 'a {
        let (first, next) = (self.first.usual(), self.next.usual());
        let first = if job.is_new() { first } else { next };
        let done = move |(i, image)| (image, now_ns + first + next * i as u64);
        job.images().enumerate().map(done)
    }
}

/// What the generator's thread does next.
#[derive(Debug)]
pub(crate) enum Task {
    /// Make a generator, after letting go of the one there is.
    Prepare(Spec),
    /// Show this frame to a generator whose engine is still loading, which is how that goes on.
    Load(Frame),
    Generate(Job, FrameGenParams),
    /// Too late to begin with. Drop it without holding the lock.
    Skip(Job),
    Release,
    /// Nothing, until woken or this time.
    Wait(Option<u64>),
}

/// The generator's side of the engine.
pub(crate) struct Generation {
    pub(crate) engine: FrameGenEngine,
    /// There is a generator, but its engine is still loading. Until then frames pass as if there were none.
    loading: bool,
    /// The latest frame, for that.
    look: Option<Frame>,
    wanted: Option<Spec>,
    /// What the generator there is was made for.
    ready: Option<Spec>,
    preparing: bool,
    release: bool,
    /// See [`SMOOTH_PIXELS`]. The tests do not depend on what is decided there.
    pub(crate) most_pixels: u64,
    /// When images were last asked for.
    used_ns: u64,
    retry_ns: u64,
    retry: Backoff,
    /// When the generator there is was made, and when it last made an image.
    made_ns: u64,
    worked_ns: u64,
    /// Pairs one after the other without a result.
    failed_pairs: u32,
    /// Pairs since the last finished image of which one could not be drawn, and the latest of them.
    failed_images: u32,
    failed_moment: f64,
    unavailable: bool,
    in_use: bool,
    jobs: VecDeque<Job>,
    pub(crate) governor: Governor,
    pub(crate) gate: Gate,
    pub(crate) pace: Pace,
}

impl Generation {
    pub(crate) fn new() -> Generation {
        Generation {
            engine: FrameGenEngine::Own,
            loading: false,
            look: None,
            wanted: None,
            ready: None,
            preparing: false,
            release: false,
            most_pixels: if cfg!(test) {
                1920 * 1088
            } else {
                SMOOTH_PIXELS
            },
            used_ns: 0,
            retry_ns: 0,
            retry: Backoff::new(RETRY_NS, MAX_RETRY_NS),
            made_ns: 0,
            worked_ns: 0,
            failed_pairs: 0,
            failed_images: 0,
            failed_moment: 0.0,
            unavailable: false,
            in_use: false,
            jobs: VecDeque::with_capacity(MAX_WAITING),
            governor: Governor::new(),
            gate: Gate::default(),
            pace: Pace::default(),
        }
    }

    /// What can be generated in time between frames of this size.
    pub(crate) fn able(&self, size: (u32, u32)) -> Able {
        if generates(size, self.most_pixels) {
            able(self.engine)
        } else {
            Able::NOTHING
        }
    }

    /// Whether to delay frames for the images of a plan that has some. Not before there is a generator, so that
    /// nothing is delayed in vain; but once there was one, the delay stays while another is made.
    pub(crate) fn is_in_use(&mut self, wanted: bool) -> bool {
        self.in_use = wanted && !self.loading && (self.in_use || self.is_ready());
        self.in_use
    }

    /// A frame came. A generator that is loading needs some to go on.
    pub(crate) fn show(&mut self, frame: &Frame) {
        if self.loading && self.is_ready() {
            self.look = Some(frame.clone());
        }
    }

    /// Whether the engine was still loading when the generator last looked at a frame.
    pub(crate) fn loading(&mut self, loading: bool) {
        if self.loading && !loading {
            self.look = None;
            self.warm_up();
        }
        self.loading = loading;
    }

    fn warm_up(&mut self) {
        self.governor.warm_up(match self.engine {
            FrameGenEngine::Own => governor::WARM_UP,
            FrameGenEngine::Apple => governor::WARM_UP_APPLE,
        });
        self.pace = Pace::default();
    }

    /// Frames stop coming. The next ones are shown without delay until it is clear that there is a generator.
    pub(crate) fn pause(&mut self) {
        self.in_use = false;
    }

    /// Images are needed for frames of this size.
    pub(crate) fn want(&mut self, size: (u32, u32), now_ns: u64) {
        // Apple's engine has only one, and loading it again would take seconds.
        let quality = match self.engine {
            FrameGenEngine::Own => self.governor.quality(),
            FrameGenEngine::Apple => MotionQuality::Seimbang,
        };
        let wanted = Some(Spec { size, quality });
        if wanted != self.wanted {
            // What failed for the one before may work for this.
            self.retry_ns = 0;
            self.retry.reset();
        }
        (self.wanted, self.used_ns) = (wanted, now_ns);
    }

    /// Whether [`Generation::push`] makes sense: otherwise frames pass as they are.
    pub(crate) fn is_ready(&self) -> bool {
        self.ready.is_some() && self.ready == self.wanted
    }

    pub(crate) fn is_unavailable(&self) -> bool {
        self.unavailable
    }

    /// False if too many are waiting.
    pub(crate) fn push(&mut self, job: Job) -> bool {
        let room = self.jobs.len() < MAX_WAITING;
        if room {
            self.jobs.push_back(job);
        }
        room
    }

    /// The pair that is next.
    pub(crate) fn waiting(&mut self) -> Option<&mut Job> {
        self.jobs.front_mut()
    }

    pub(crate) fn forget_jobs(&mut self) -> VecDeque<Job> {
        std::mem::take(&mut self.jobs)
    }

    /// Whether the thread has to be woken.
    pub(crate) fn has_task(&self, now_ns: u64) -> bool {
        !self.jobs.is_empty() || self.look.is_some() || self.release || self.has_to_prepare(now_ns)
    }

    fn has_to_prepare(&self, now_ns: u64) -> bool {
        !self.preparing
            && self.wanted.is_some()
            && self.wanted != self.ready
            && now_ns >= self.retry_ns
            && now_ns.saturating_sub(self.used_ns) < self.keep_ns()
    }

    fn keep_ns(&self) -> u64 {
        match self.engine {
            FrameGenEngine::Own => RELEASE_NS,
            FrameGenEngine::Apple => KEEP_NS,
        }
    }

    /// `slot` is the latest refresh.
    pub(crate) fn next(&mut self, now_ns: u64, slot: u64, settings: &Settings) -> Task {
        let unused = now_ns.saturating_sub(self.used_ns) >= self.keep_ns();
        if self.release || unused && self.ready.is_some() {
            self.release = false;
            self.ready = None;
            self.look = None;
            return Task::Release;
        }
        let prepare = self.has_to_prepare(now_ns);
        if let Some(mut job) = self.jobs.pop_front() {
            let late = job.images().all(|image| image.until <= slot);
            if prepare || late || job.hopeless {
                return Task::Skip(job);
            }
            job.waited = job.has_waited_at(now_ns);
            self.pace.begin(now_ns);
            return Task::Generate(job, params(settings, self.engine));
        }
        if let Some(wanted) = self.wanted.filter(|_| prepare) {
            self.preparing = true;
            self.ready = None;
            self.look = None;
            return Task::Prepare(wanted);
        }
        if let Some(frame) = self.look.take() {
            return Task::Load(frame);
        }
        Task::Wait(self.ready.map(|_| self.used_ns + self.keep_ns()))
    }

    /// The generator for this was made, or could not be.
    pub(crate) fn prepared(&mut self, spec: Spec, made: bool, now_ns: u64) {
        self.preparing = false;
        if made {
            self.ready = Some(spec);
            (self.made_ns, self.worked_ns) = (now_ns, now_ns);
            self.loading = self.engine == FrameGenEngine::Apple;
            self.warm_up();
            self.gate = Gate::default();
        } else {
            self.give_up(RETRY_NS, now_ns);
        }
    }

    fn give_up(&mut self, wait_ns: u64, now_ns: u64) {
        self.unavailable = true;
        self.ready = None;
        self.in_use = false;
        (self.failed_pairs, self.failed_images) = (0, 0);
        self.retry_ns = now_ns + wait_ns;
    }

    /// Something went wrong with a pair before it had images.
    pub(crate) fn pair_failed(&mut self, now_ns: u64) {
        self.failed_pairs += 1;
        self.check(now_ns);
    }

    /// A pair is understood, whether or not it gets images. That says nothing about drawing them.
    pub(crate) fn pair_worked(&mut self) {
        self.failed_pairs = 0;
    }

    /// An image of the pair at `moment` could not be drawn.
    pub(crate) fn image_failed(&mut self, moment: f64, now_ns: u64) {
        if self.failed_images == 0 || self.failed_moment != moment {
            self.failed_images += 1;
            self.failed_moment = moment;
        }
        self.check(now_ns);
    }

    pub(crate) fn image_worked(&mut self, now_ns: u64) {
        self.worked_ns = now_ns;
        self.failed_images = 0;
        self.unavailable = false;
    }

    fn check(&mut self, now_ns: u64) {
        if self.failed_pairs.max(self.failed_images) >= BROKEN {
            if self.worked_ns.saturating_sub(self.made_ns) >= PROVEN_NS {
                self.retry.reset();
            }
            self.release = true;
            self.give_up(self.retry.wait_ns, now_ns);
            self.retry.failed();
        }
    }
}

impl Judgement {
    fn of(pair: &Pair) -> Judgement {
        Judgement {
            verdict: pair.verdict().clone(),
            confidence: pair.confidence(),
            brightness_change: pair.brightness_change(),
            detail_change: pair.detail_change(),
            speed: pair.speed(),
        }
    }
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
            .name("bye30fps.generator".to_owned())
            .spawn(move || {
                raise_priority();
                run(&gpu, &of_thread);
            })
            .map_err(|_| MediaError::Create("generator thread"))?;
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
        self.shared.work.notify_all();
        if let Some(thread) = self.thread.take() {
            _ = thread.join();
        }
    }
}

/// A generator, and the size of the images that it makes now.
struct Made {
    generator: FrameGen,
    size: (u32, u32),
}

fn run(gpu: &Gpu, shared: &Arc<Shared>) {
    let mut generator = None;
    while let Some(task) = wait_for_task(shared) {
        if guard(|| autoreleasepool(|_| carry_out(task, &mut generator, gpu, shared))).is_none() {
            shared.engine().generation_failed(now_ns());
        }
    }
}

/// Sleeps while there is nothing to do. `None` when the thread has to end.
fn wait_for_task(shared: &Shared) -> Option<Task> {
    let mut engine = shared.engine();
    loop {
        if shared.stop.load(Relaxed) {
            return None;
        }
        let now = now_ns();
        engine = match engine.next_task(now) {
            Task::Wait(until) => shared.wait_for_work(engine, until.map(|ns| ns - now.min(ns))),
            task => return Some(task),
        };
    }
}

fn carry_out(task: Task, generator: &mut Option<Made>, gpu: &Gpu, shared: &Arc<Shared>) {
    match task {
        Task::Prepare(spec) => {
            // First, because a Mac allows only so many motion sessions at a time.
            *generator = None;
            let (w, h) = spec.size;
            let engine = shared.engine().generation.engine;
            // A panic must not leave it waiting for this for ever.
            let made =
                guard(|| FrameGen::with_engine(gpu, w, h, spec.quality, engine).ok()).flatten();
            let ready = made.is_some();
            *generator = made.map(|generator| Made {
                generator,
                size: spec.size,
            });
            shared.engine().generation.prepared(spec, ready, now_ns());
        }
        Task::Load(frame) => {
            if let Some(Made { generator, .. }) = generator {
                // It is there as soon as it says anything else, whatever it thinks of the same frame twice.
                let pair = generator.begin_pair(&frame, &frame, &FrameGenParams::default());
                let found = Judgement::of(&pair);
                shared.engine().looked(&found, now_ns());
            }
        }
        Task::Generate(job, params) => {
            if let Some(generator) = generator {
                generate(generator, job, &params, shared);
            }
        }
        Task::Release => {
            *generator = None;
            gpu.flush_textures();
        }
        Task::Skip(_) | Task::Wait(_) => {}
    }
}

fn generate(made: &mut Made, mut job: Job, params: &FrameGenParams, shared: &Arc<Shared>) {
    let Made { generator, size } = made;
    if *size != job.size() {
        if generator.enlarge_to(job.size()).is_err() {
            shared.engine().generation.pair_failed(now_ns());
            return;
        }
        *size = job.size();
    }
    let mut pair = generator.begin_pair(&job.a, &job.b, params);
    #[cfg(feature = "measure")]
    shared.keep.keep_real(&job.b);
    if !shared
        .engine()
        .judged(&job, &Judgement::of(&pair), now_ns())
    {
        return;
    }
    if job.large.is_some() {
        match shared.wait_for_both(&job, *size) {
            Some(frames) => pair.enlarge(frames),
            None => return,
        }
    }
    loop {
        // Not in the condition of the loop, where the lock would be held until the end of it.
        let next = shared.engine().next_image(&mut job, now_ns());
        let Some(image) = next else {
            return;
        };
        let making = Making::from(&job);
        shared.drawing.store(true, Relaxed);
        let done = shared.clone();
        // It returns the frame before the GPU has drawn it. Only what `done` gets is complete.
        let started = generator.render_then(&pair, image.phase, move |frame, result| {
            let now_ns = now_ns();
            let made = result.is_ok().then_some(frame);
            #[cfg(feature = "measure")]
            let kept = made.clone();
            let mut engine = done.engine();
            let unused = engine.generated(&making, &image, made, now_ns);
            done.drawing.store(false, Relaxed);
            drop(engine);
            done.work.notify_one();
            drop(unused);
            #[cfg(feature = "measure")]
            if let Some(frame) = kept {
                done.keep
                    .keep(making.moment + f64::from(image.phase), &frame);
            }
        });
        if started.is_none() {
            shared.drawing.store(false, Relaxed);
            let unused = shared.engine().generated(&making, &image, None, now_ns());
            drop(unused);
        } else if !job.is_done() {
            // The GPU would draw them all at the same time, and so finish the first, which is in a hurry, last.
            shared.wait_until_drawn();
        }
    }
}

impl Shared {
    /// Until both frames of a pair are there at this size. `None` if its images would come too late then.
    fn wait_for_both(&self, job: &Job, size: (u32, u32)) -> Option<[Frame; 2]> {
        let found_ns = now_ns();
        let mut engine = self.engine();
        loop {
            let now = now_ns();
            engine = match engine.both(job, size, found_ns, now) {
                Both::There(frames) => return Some(frames),
                Both::Never => return None,
                Both::Until(ns) => self.wait_for_work(engine, Some(ns.saturating_sub(now))),
            };
        }
    }

    fn wait_until_drawn(&self) {
        let engine = self.engine();
        let drawing = |_: &mut _| self.drawing.load(Relaxed);
        // Longer than any image takes. After that one lost message is no reason to wait for ever.
        let time = Duration::from_millis(50);
        drop(self.work.wait_timeout_while(engine, time, drawing));
    }

    fn wait_for_work<'a>(
        &self,
        engine: std::sync::MutexGuard<'a, crate::pipeline::Engine>,
        ns: Option<u64>,
    ) -> std::sync::MutexGuard<'a, crate::pipeline::Engine> {
        use std::sync::PoisonError;
        match ns {
            None => self
                .work
                .wait(engine)
                .unwrap_or_else(PoisonError::into_inner),
            Some(ns) => {
                let time = Duration::from_nanos(ns);
                let woken = self.work.wait_timeout(engine, time);
                woken.unwrap_or_else(PoisonError::into_inner).0
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Verdict;

    const S: u64 = 1_000_000_000;
    const SIZE: (u32, u32) = (16, 16);

    #[test]
    fn frames_that_are_too_large_are_left_alone() {
        use b30_core::cadence::ContentRate;
        use b30_core::plan::GenPlan;
        use b30_core::settings::{FrameGenMode, OutputFps};

        let plan = GenPlan::new(FrameGenMode::Smooth, ContentRate::F30, OutputFps::F60, 120);
        let sizes = [(1920, 1080), (1920, 1088), (2560, 1440), (3840, 2160)];
        // None at all, up to 1080p as in the tests, up to 2K, and everything.
        for (most, up_to) in [(0, 0), (1920 * 1088, 2), (2560 * 1440, 3), (u64::MAX, 4)] {
            for engine in [FrameGenEngine::Own, FrameGenEngine::Apple] {
                let mut g = Generation::new();
                (g.engine, g.most_pixels) = (engine, most);
                for (i, size) in sizes.into_iter().enumerate() {
                    let now = plan.within(g.able(size), 120);
                    let what = format!("{engine:?} {size:?} with {most}");
                    if i < up_to {
                        assert_eq!(now.factor, 2, "{what}");
                    } else {
                        assert_eq!((now.factor, now.delay_refreshes), (1, 0), "{what}");
                    }
                }
            }
        }
    }

    fn frame() -> Frame {
        Frame::from_nv12(16, 16, &[128; 384], 0, 0).unwrap()
    }

    fn job(slot: u64) -> Job {
        let mut job = Job::new(0, frame(), frame(), 1.0);
        job.add(Planned {
            slot: slot.into(),
            until: slot,
            phase: 0.5,
            spare_ns: 0,
            room: Room::default(),
        });
        job
    }

    /// Wants images at `now`. What the thread is told to do.
    fn ask(g: &mut Generation, now: u64) -> Task {
        g.want(SIZE, now);
        g.next(now, 0, &Settings::default())
    }

    fn ready(now: u64) -> Generation {
        let mut g = Generation::new();
        let Task::Prepare(spec) = ask(&mut g, now) else {
            panic!("no generator is made");
        };
        g.prepared(spec, true, now);
        g
    }

    #[test]
    fn nothing_is_made_until_it_is_wanted() {
        let mut g = Generation::new();
        assert!(!g.has_task(S));
        let next = g.next(S, 0, &Settings::default());
        assert!(matches!(next, Task::Wait(None)), "{next:?}");
        assert!(!g.is_in_use(true), "there is no generator");
        assert!(matches!(ask(&mut g, S), Task::Prepare(_)));
        assert!(!g.has_task(S), "it is on its way");
        assert!(!g.is_ready());
    }

    #[test]
    fn an_unused_generator_goes() {
        let mut g = ready(S);
        assert!(g.is_ready() && g.is_in_use(true));
        let next = g.next(S + RELEASE_NS - 1, 0, &Settings::default());
        assert!(
            matches!(next, Task::Wait(Some(at)) if at == S + RELEASE_NS),
            "{next:?}"
        );
        let next = g.next(S + RELEASE_NS, 0, &Settings::default());
        assert!(matches!(next, Task::Release), "{next:?}");
        let next = g.next(S + RELEASE_NS, 0, &Settings::default());
        assert!(matches!(next, Task::Wait(None)), "{next:?}");
        assert!(matches!(ask(&mut g, 9 * S), Task::Prepare(_)));
    }

    #[test]
    fn a_failed_session_is_tried_again_later() {
        let mut g = Generation::new();
        let Task::Prepare(spec) = ask(&mut g, S) else {
            panic!("no generator is made");
        };
        g.prepared(spec, false, S);
        assert!(g.is_unavailable() && !g.is_in_use(true));
        assert!(matches!(ask(&mut g, S + RETRY_NS - 1), Task::Wait(None)));
        assert!(matches!(ask(&mut g, S + RETRY_NS), Task::Prepare(_)));
        g.prepared(spec, true, S + RETRY_NS);
        assert!(g.is_in_use(true));
        g.pair_worked();
        assert!(g.is_unavailable(), "until there is an image");
        g.image_worked(S + RETRY_NS);
        assert!(!g.is_unavailable());
    }

    #[test]
    fn what_fails_again_and_again_is_tried_ever_less_often() {
        let mut g = Generation::new();
        let mut now = S;
        let make = |g: &mut Generation, size, now, made| {
            g.want(size, now);
            let Task::Prepare(spec) = g.next(now, 0, &Settings::default()) else {
                return false;
            };
            g.prepared(spec, made, now);
            true
        };
        let wait = |g: &mut Generation, now, made| {
            (1..1000).find(|s| make(g, (16, 16), now + s * S, made))
        };
        // Frames do not wait for one that cannot even be made.
        assert!(make(&mut g, (16, 16), now, false));
        for made in [false, false, true] {
            assert_eq!(wait(&mut g, now, made), Some(5));
            now += 5 * S;
        }
        let fail = |g: &mut Generation, now| {
            // An image or two do not prove that it works.
            g.image_worked(now);
            (0..3).for_each(|_| g.pair_failed(now));
            let next = g.next(now, 0, &Settings::default());
            assert!(matches!(next, Task::Release), "{next:?}");
        };
        for expected in [5, 10, 20, 40] {
            now += S;
            fail(&mut g, now);
            assert_eq!(wait(&mut g, now, true), Some(expected));
            now += expected * S;
        }
        fail(&mut g, now);
        assert!(
            make(&mut g, (32, 16), now, true),
            "another size is tried at once"
        );
        fail(&mut g, now);
        assert_eq!(wait(&mut g, now, true), Some(1), "so is the first one");
        for expected in [5, 10] {
            now += S;
            fail(&mut g, now);
            assert_eq!(wait(&mut g, now, true), Some(expected));
            now += expected * S;
        }
        // It has worked for long after that, so this is the first failure again.
        now += 60 * S;
        fail(&mut g, now);
        assert_eq!(wait(&mut g, now, true), Some(5));
    }

    #[test]
    fn a_generator_that_keeps_failing_is_replaced_later() {
        let mut g = ready(S);
        for i in 0..10 {
            g.pair_failed(S);
            g.pair_failed(S);
            g.pair_worked();
            // All images of one pair count once.
            for _ in 0..3 {
                g.image_failed(f64::from(i), S);
            }
            g.image_worked(S);
        }
        assert!(!g.is_unavailable() && !g.has_task(S));
        for _ in 0..3 {
            g.pair_failed(S);
        }
        assert!(g.is_unavailable() && !g.is_in_use(true));
        assert!(matches!(ask(&mut g, S), Task::Release));
        assert!(matches!(ask(&mut g, S), Task::Wait(None)));
        assert!(matches!(ask(&mut g, S + RETRY_NS), Task::Prepare(_)));
    }

    #[test]
    fn images_that_cannot_be_drawn_add_up_although_motion_is_found() {
        let mut g = ready(S);
        for moment in 0..3 {
            assert!(!g.is_unavailable());
            g.pair_worked();
            g.image_failed(f64::from(moment), S);
        }
        assert!(g.is_unavailable());
    }

    #[test]
    fn two_pairs_wait_and_late_ones_are_skipped() {
        let mut g = ready(S);
        assert!(g.push(job(5)) && g.push(job(7)));
        assert!(!g.push(job(9)), "there is no room");
        assert!(matches!(g.next(S, 5, &Settings::default()), Task::Skip(_)));
        let next = g.next(S, 6, &Settings::default());
        assert!(matches!(next, Task::Generate(..)), "{next:?}");
    }

    #[test]
    fn another_size_or_quality_needs_another_generator() {
        let mut g = ready(S);
        g.is_in_use(true);
        g.want((32, 16), S);
        assert!(g.has_task(S) && !g.is_ready());
        assert!(g.is_in_use(true), "the delay stays meanwhile");
        assert!(g.push(job(5)));
        // Its frames have the wrong size.
        let next = g.next(S, 0, &Settings::default());
        assert!(matches!(next, Task::Skip(_)), "{next:?}");
        let next = g.next(S, 0, &Settings::default());
        assert!(
            matches!(next, Task::Prepare(spec) if spec.size == (32, 16)),
            "{next:?}"
        );
    }

    #[test]
    fn a_failed_pair_is_not_an_event() {
        let mut gate = Gate::default();
        let failed = Judgement {
            verdict: Verdict::Failed(MediaError::Timeout("motion estimation")),
            confidence: 0.0,
            brightness_change: 0.0,
            detail_change: 0.0,
            speed: 0.0,
        };
        assert!(!gate.allows(&failed));
        let ready = Judgement {
            verdict: Verdict::Ready,
            confidence: 0.56,
            ..failed
        };
        assert!(gate.allows(&ready));
    }
}
