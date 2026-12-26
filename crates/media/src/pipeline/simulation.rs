//! The whole pipeline but the screen and the GPU, with a clock that the tests turn. Pictures of a synthetic scene
//! go through the real sink, detector, plan and schedule; the generator only takes the time it is told to.

use std::collections::VecDeque;

use b30_core::settings::{
    ContentOverride, HudProtection, Margin, MotionLimit, OutputFps, Response, ScreenSync, Upscale,
};
use objc2_core_foundation::{CFRetained, Type};
use objc2_core_video::CVPixelBuffer;

use super::*;
use crate::demo::{JITTER_US, picture};
use crate::generator::{RELEASE_NS, RETRY_NS, Spec};
use crate::{SyntheticScene, Upscaler, Verdict};

const MS: u64 = 1_000_000;
const S: u64 = 1_000 * MS;
const START: u64 = 100 * S;
/// Refreshes of a 120 Hz display.
const HZ: u64 = 120;
/// How long finding the motion takes.
const MOTION: u64 = 5_500_000;

/// When an image is done, in milliseconds: the first of a pair after it was begun, and each one after that.
type Cost = (f64, f64);
const USUAL: Cost = (7.5, 1.5);
const SLOW: Cost = (14.0, 14.0);

/// It takes this long until the display thread runs when it is woken, without delay for every frame.
const WAKE: u64 = 240_000;
/// Drawing takes the display thread this long, and macOS takes images until this long before a refresh.
const DRAW: u64 = 200_000;
const CUT_OFF: u64 = 1_700_000;
/// The GPU draws an image in this time. With the 0.2 ms before it that is the 2.3 ms of `Stats::ready_ms` in Direct on the
/// card at 4K.
const GPU: u64 = 2_100_000;

/// An image on the screen.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Shown {
    /// The one that the display took it at. It is seen later, see `Compositor::way`.
    refresh: u64,
    moment: f64,
    generated: bool,
    /// Of the real frame, or the later one of the two.
    arrival_ns: u64,
    seen_ns: u64,
    /// It did not wait for a refresh, so there can be another one before the next.
    at_once: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Did {
    Prepare(Spec),
    Generate,
    Release,
}

impl Shown {
    fn delay_ns(&self) -> u64 {
        self.seen_ns - self.arrival_ns
    }
}

/// An image that holds a drawable: on its way to the display, on the screen, or just before the next is seen.
struct Drawn {
    drawable: usize,
    handed_ns: u64,
    /// The refresh at which it is seen, when the display took it.
    seen: Option<u64>,
    /// It does not wait for the display, and is done then.
    at_once: Option<u64>,
    /// When the picture changes, if it was handed over. That is only known for these.
    changes: Option<u64>,
    /// `None` if it was only drawn again.
    new: Option<New>,
    enlarged: bool,
    pushed: bool,
}

/// A compositor and the three drawables of the layer. It takes one image at each refresh, in their order, and what is
/// not taken waits for the next.
struct Compositor {
    hz: u64,
    /// The refresh and the time from which on it has another rate, and which.
    later: Vec<(u64, u64, u64)>,
    drawn: VecDeque<Drawn>,
    count: usize,
    refreshes: u64,
    /// How many refreshes after it was taken at this one an image is seen.
    way: Box<dyn Fn(u64) -> u64>,
    /// As measured on a MacBook Pro: the way is a refresh longer until there was a new image at so many refreshes in a
    /// row, and again after one without. When it gets shorter, an image is left out.
    settles: Option<u32>,
    steady: u32,
    /// Whether a drawable is free when the display took the next one, or only when that is seen. The measurements fit
    /// the first, but do not prove it.
    frees_early: bool,
    last_seen: u64,
    /// Without waiting for a refresh: how long after an image is done and handed over the picture changes. Nobody knows
    /// what macOS does, see `Totals::taken_ms`.
    takes_ns: u64,
    /// Whether it only does that at a refresh all the same.
    at_refreshes: bool,
}

impl Compositor {
    fn at(&self, refresh: u64) -> u64 {
        let later = self.later.iter().rev().find(|(from, ..)| *from <= refresh);
        let (from, ns, hz) = later.copied().unwrap_or((0, START, self.hz));
        ns + (refresh - from) * S / hz + LATCH_NS
    }

    fn now(&self) -> u64 {
        self.at(self.refreshes)
    }

    fn is_full(&self) -> bool {
        let taken = self.drawn.iter().rposition(|d| d.seen.is_some());
        let free = taken.filter(|_| self.frees_early).unwrap_or(0);
        self.drawn.len() - free >= way::MAX_ON_THE_WAY
    }

    /// When the picture changes for an image that is handed over at `now`, without waiting for a refresh.
    fn changes_at(&self, now: u64) -> u64 {
        let at = now + self.takes_ns;
        if !self.at_refreshes {
            return at;
        }
        let mut coming = (self.refreshes..).map(|refresh| self.at(refresh));
        coming.find(|refresh| *refresh >= at).unwrap()
    }

    /// When the next image is seen that does not wait for a refresh.
    fn next_change(&self) -> Option<u64> {
        let waiting = self.drawn.iter().filter(|d| d.seen.is_none());
        waiting.filter_map(|d| d.changes).min()
    }
}

enum Busy {
    No,
    Preparing(Spec, u64),
    Finding(Job, u64),
    /// Its frames are still being enlarged: until then an image of it makes sense. Then when it was found and begun, and what
    /// it costs.
    Waiting(Job, u64, (u64, u64), Cost),
    /// An image that is done then. How long it takes is known for the whole pair when it is begun.
    Drawing(Job, Planned, Making, u64, Cost),
}

/// How much repeats of the card differ from the frame before, from the weakest to the strongest of 1882 in a
/// recording at 4K, which has 32,400 points.
const GRAIN: [(f64, f32); 2] = [(15_276.0, 8e-6), (44_829.0, 8.6e-4)];

/// The same with fewer `points`, for a frame that came `at` so many seconds. It depends on the scene: from the one end to the other and back in ten
/// seconds here. Those near each other are alike, there within 0.4 s the strongest was at most 1.33 times the weakest.
fn grain(points: usize, at: f64, frame: u64) -> (f64, f32) {
    const NEAR: [f64; 5] = [1.0, 1.04, 1.2, 1.01, 1.14];
    let up = 1.0 - (at / 5.0 % 2.0 - 1.0).abs();
    let [(weak, few), (strong, many)] = GRAIN;
    let strength = weak * (strong / 1.2 / weak).powf(up) * NEAR[frame as usize % NEAR.len()];
    let part = points as f64 / 32_400.0;
    (strength * part, few + (many - few) * up as f32)
}

/// A real frame that is enlarged, and its number.
type ToEnlarge = (u64, Frame);

struct Simulation {
    shared: Arc<Shared>,
    sink: Sink,
    pictures: Vec<CFRetained<CVPixelBuffer>>,
    changes: ChangeMeter,
    /// Whether repeats differ a little, as the card's do. Those of the pictures here are exact.
    grain: bool,
    /// Which picture of the game signal frame `i` shows.
    game: Box<dyn Fn(u64) -> u64>,
    /// Whether the display comes for this refresh.
    calls: Box<dyn Fn(u64) -> bool>,
    /// Whether the compositor takes an image at this refresh.
    takes: Box<dyn Fn(u64) -> bool>,
    /// Between frames of the signal.
    signal_ns: f64,
    jitter: bool,
    /// Whether the card stamps its frames, and whether it loses this one of the signal.
    stamps: bool,
    loses: Box<dyn Fn(u64) -> bool>,
    /// How much longer than usual this one takes to the Mac. They stay in order.
    held_ns: Box<dyn Fn(u64) -> u64>,
    came_ns: u64,
    /// When each frame came, and which picture of the game it has.
    came: Vec<(u64, u64)>,
    /// How long after a refresh the first frame comes, of a refresh.
    offset: f64,
    cost: Box<dyn Fn(u64) -> Cost>,
    /// The part of it until the motion is known.
    motion_ns: u64,
    prepare_ns: u64,
    can_prepare: bool,
    /// When Apple's engine is there.
    loaded_ns: u64,
    verdict: Box<dyn Fn(f64) -> Verdict>,

    frames: u64,
    refreshes: u64,
    link: bool,
    screen: Compositor,
    /// What the display thread draws as soon as a drawable is free. Meanwhile it hears nothing.
    blocked: Option<Picture>,
    woken: bool,
    wakes_ns: Option<u64>,
    busy: Busy,
    timer: Option<u64>,
    /// What the upscaler does until then: a frame, or if there is none it is being made.
    enlarging: Option<(u64, enlarge::Spec, Option<ToEnlarge>)>,
    enlarging_for: Option<enlarge::Spec>,
    large: Option<Frame>,
    upscalers: usize,
    /// How long it takes to enlarge a frame.
    neural: Box<dyn Fn(u64) -> u64>,
    /// How long the GPU takes to enlarge a picture that is about to be drawn, and the last one of those.
    fast_ns: u64,
    last_fast: Option<Frame>,
    enlarged: u64,
    now: u64,
    /// When each picture is seen, and whether it is enlarged.
    seen: Vec<(u64, bool)>,
    shown: Vec<Shown>,
    /// When each picture is seen, and whether it is pushed.
    pushes: Vec<(u64, bool)>,
    /// What each picture tells the panel at a place that stands still in the game, and that every generated image has wrong:
    /// `STILL` in all real frames and `DAMAGED` in those.
    told: Vec<f32>,
    level: f32,
    did: Vec<(u64, Did)>,
    /// When the frames came that each picture shows, on the left half if two are compared, and whether it is a new one of the game.
    halves: Vec<(Option<u64>, u64, bool)>,
}

fn judgement(verdict: Verdict) -> Judgement {
    Judgement {
        verdict,
        confidence: 0.9,
        brightness_change: 0.0,
        detail_change: 0.0,
        speed: 0.1,
    }
}

impl Simulation {
    fn new(fps: u32, change: impl FnOnce(&mut Settings)) -> Simulation {
        let scene = SyntheticScene::new(640, 360, 7);
        let pictures = (0..fps / 2)
            .map(|i| {
                let frame = scene.frame(f64::from(i) / f64::from(fps)).unwrap();
                frame.pixel_buffer().retain()
            })
            .collect();
        let shared = Arc::new(Shared::new());
        let mut sink = Sink::new(shared.clone());
        sink.reset((640, 360), 60);
        // Auto has tests of its own.
        let mut settings = Settings {
            screen_sync: ScreenSync::Hidup,
            ..Settings::default()
        };
        change(&mut settings);
        shared.engine().apply(&settings);
        Simulation {
            shared,
            sink,
            pictures,
            changes: ChangeMeter::new(60),
            grain: false,
            game: Box::new(move |i| i * u64::from(fps) / 60),
            calls: Box::new(|_| true),
            takes: Box::new(|_| true),
            signal_ns: 1e9 / 60.0,
            jitter: true,
            stamps: true,
            loses: Box::new(|_| false),
            held_ns: Box::new(|_| 0),
            came_ns: 0,
            came: Vec::new(),
            offset: 0.3,
            cost: Box::new(|_| USUAL),
            motion_ns: MOTION,
            prepare_ns: 60 * MS,
            can_prepare: true,
            loaded_ns: START,
            verdict: Box::new(|_| Verdict::Ready),
            frames: 0,
            refreshes: 0,
            link: false,
            screen: Compositor {
                hz: HZ,
                later: Vec::new(),
                drawn: VecDeque::new(),
                count: 0,
                refreshes: 0,
                way: Box::new(|_| 1),
                settles: None,
                steady: 0,
                frees_early: false,
                last_seen: 0,
                takes_ns: 100_000,
                at_refreshes: false,
            },
            blocked: None,
            woken: false,
            wakes_ns: None,
            busy: Busy::No,
            timer: None,
            enlarging: None,
            enlarging_for: None,
            large: None,
            upscalers: 0,
            neural: Box::new(|_| 10 * MS),
            fast_ns: 1_500_000,
            last_fast: None,
            enlarged: 0,
            now: START,
            seen: Vec::new(),
            shown: Vec::new(),
            pushes: Vec::new(),
            told: Vec::new(),
            level: STILL,
            did: Vec::new(),
            halves: Vec::new(),
        }
    }

    fn set(&mut self, change: impl FnOnce(&mut Settings)) {
        let mut settings = self.shared.engine().settings.clone();
        change(&mut settings);
        self.shared.engine().apply(&settings);
    }

    /// What the card says of the next frame. It is as even as the signal.
    fn stamp(&self) -> u64 {
        let offset = self.offset * 1e9 / self.screen.hz as f64;
        START + (self.frames as f64 * self.signal_ns + offset) as u64
    }

    fn arrival(&self) -> u64 {
        let jitter = if self.jitter {
            JITTER_US[self.frames as usize % JITTER_US.len()] * 1000
        } else {
            0
        };
        let arrival = self.stamp() + jitter + (self.held_ns)(self.frames);
        arrival.max(self.came_ns + MS / 10)
    }

    /// Runs until `seconds` after the start.
    fn run(&mut self, seconds: f64) {
        let end = START + (seconds * 1e9) as u64;
        loop {
            let ahead_ns = self.shared.meter().ahead_ns;
            let refresh = (self.screen.at(self.refreshes) - ahead_ns).max(self.now);
            let worker = match &self.busy {
                Busy::No => self.timer.unwrap_or(u64::MAX),
                Busy::Preparing(_, at) | Busy::Finding(_, at) => *at,
                Busy::Waiting(_, at, ..) => *at,
                Busy::Drawing(.., at, _) => *at,
            };
            let screen = self.screen.now();
            let woken = self.wakes_ns.unwrap_or(u64::MAX);
            let enlarged = self.enlarging.as_ref().map_or(u64::MAX, |(at, ..)| *at);
            let changes = self.screen.next_change().unwrap_or(u64::MAX);
            let now = self
                .arrival()
                .min(refresh)
                .min(worker)
                .min(screen)
                .min(woken)
                .min(enlarged)
                .min(changes);
            if now >= end {
                return;
            }
            self.now = now;
            if now == changes {
                self.changes(now);
            } else if now == screen {
                self.composite(now);
            } else if now == worker {
                self.work(now);
            } else if now == enlarged {
                self.enlarged(now);
            } else if now == woken {
                self.wakes_ns = None;
                self.woken(now);
            } else if now == refresh {
                self.refreshes += 1;
                if self.link && self.blocked.is_none() && (self.calls)(self.refreshes - 1) {
                    let next_ns = self.screen.at(self.refreshes - 1);
                    self.hand_over(now);
                    self.show(Event::Refresh { next_ns }, now);
                }
            } else {
                self.capture(now);
            }
            if matches!(self.busy, Busy::No) {
                self.begin(now);
            }
            if self.enlarging.is_none() {
                self.enlarge(now);
            }
        }
    }

    /// What the upscaler's thread does.
    fn enlarge(&mut self, now: u64) {
        let task = self.shared.engine().enlarge.next(now);
        match task {
            enlarge::Task::Prepare(spec) => {
                let (w, h) = spec.target;
                let grey = vec![128; (w * h * 3 / 2) as usize];
                self.large = Some(Frame::from_nv12(w, h, &grey, 0, 0).unwrap());
                self.enlarging = Some((now + 20 * MS, spec, None));
                self.upscalers += 1;
            }
            enlarge::Task::Enlarge(number, frame) => {
                let spec = self.enlarging_for.unwrap();
                let took = (self.neural)(now);
                self.enlarging = Some((now + took, spec, Some((number, frame))));
            }
            enlarge::Task::Release => self.enlarging_for = None,
            enlarge::Task::Wait(_) => {}
        }
    }

    fn enlarged(&mut self, now: u64) {
        let (_, spec, job) = self.enlarging.take().unwrap();
        let Some((number, frame)) = job else {
            self.enlarging_for = Some(spec);
            self.shared.engine().enlarge.prepared(spec, true, now);
            return;
        };
        let made = self.as_large(&frame);
        self.enlarged += 1;
        self.shared.enlarged_at(number, Some(made), now);
        // The waker does this in the app.
        self.wake(now);
        // And a condition variable this.
        if matches!(self.busy, Busy::Waiting(..)) {
            self.work(now);
        }
    }

    /// A picture of the size of the window with the times of this one.
    fn as_large(&self, frame: &Frame) -> Frame {
        let large = self.large.as_ref().unwrap().pixel_buffer().retain();
        Frame::from_pixel_buffer(large, frame.pts_ns(), frame.arrival_ns()).unwrap()
    }

    /// The part of the refreshes from one second to another that show an enlarged picture.
    fn enlarged_part(&self, from: f64, to: f64) -> f64 {
        let refresh = |s: f64| (s * self.screen.hz as f64).round() as u64;
        let (mut large, mut now, mut seen) = (0, false, self.seen.iter().peekable());
        for at in 0..refresh(to) {
            while let Some((_, by)) = seen.next_if(|(seen, _)| *seen <= at) {
                now = *by;
            }
            large += u64::from(now && at >= refresh(from));
        }
        large as f64 / (refresh(to) - refresh(from)) as f64
    }

    fn capture(&mut self, now: u64) {
        let count = self.pictures.len();
        let game = (self.game)(self.frames);
        // As the demo does, with one frame of the game for each of the signal.
        let buffer = self.pictures[picture(game, 60, count)].clone();
        // The way from the card is left out, as nothing depends on it.
        let stamp = if self.stamps { self.stamp() } else { now };
        let lost = (self.loses)(self.frames);
        self.frames += 1;
        if lost {
            return;
        }
        self.came_ns = now;
        self.came.push((now, game));
        let frame = Frame::from_pixel_buffer(buffer, stamp, now).unwrap();
        let mut change = self.changes.measure(&frame).unwrap().change;
        if self.grain && change.strength == 0.0 {
            let points = ChangeMeter::grid_points(frame.size().0, frame.size().1);
            let at = (now - START) as f64 / 1e9;
            let (strength, changed) = grain(points, at, self.frames);
            (change.strength, change.changed) = (strength, Some(changed));
        }
        self.sink.frame(frame, change);
        self.wake(now);
    }

    /// The display thread runs a little later.
    fn wake(&mut self, now: u64) {
        self.wakes_ns.get_or_insert(now + WAKE);
    }

    fn woken(&mut self, now: u64) {
        self.woken = true;
        if self.blocked.is_none() {
            self.woken = false;
            self.show(Event::Woken, now);
        }
    }

    /// What `Screen::show` does.
    fn show(&mut self, event: Event, now: u64) {
        self.blocked = self.shared.picture(event, now);
        self.draw(now);
    }

    fn draw(&mut self, now: u64) {
        if self.blocked.is_some() && self.screen.is_full() {
            return;
        }
        if let Some(picture) = self.blocked.take() {
            let drawable = self.screen.count;
            self.screen.count += 1;
            self.tell_panel(&picture);
            self.halves.push((
                picture.before.as_ref().map(Frame::arrival_ns),
                picture.frame.arrival_ns(),
                picture.new.as_ref().is_some_and(|new| !new.generated),
            ));
            let mut meter = self.shared.meter();
            meter.presenting(drawable, picture.new, picture.latch_ns, now);
            let enlarged = picture.enlarged.or(picture.fast.map(|spec| spec.engine));
            meter.enlarged(enlarged);
            drop(meter);
            // What `enlarge_now` does.
            let is_last = |last: &Frame| last.is_same(&picture.frame);
            let enlarges = picture.fast.is_some() && !self.last_fast.as_ref().is_some_and(is_last);
            let took = if enlarges {
                assert_eq!(picture.fast, self.enlarging_for);
                self.last_fast = Some(picture.frame);
                self.enlarged += 1;
                let took = self.fast_ns;
                self.shared.engine().enlarge.drew(Some(took), now + took);
                took
            } else {
                0
            };
            let synced = picture.synced;
            let handed_ns = now + DRAW + took;
            let done_ns = handed_ns + if synced { 400_000 } else { GPU };
            self.shared.meter().drawn(drawable, 600_000, done_ns);
            if picture.held {
                let waits = |d: &Drawn| d.at_once.is_some() && d.changes.is_none();
                if let Some(before) = self.screen.drawn.iter().position(waits) {
                    let before = self.screen.drawn.remove(before).unwrap();
                    self.shared.presented(before.drawable, 0);
                }
            }
            self.screen.drawn.push_back(Drawn {
                drawable,
                handed_ns,
                at_once: (!synced).then_some(done_ns),
                changes: (!synced && !picture.held).then(|| self.screen.changes_at(done_ns)),
                seen: None,
                new: picture.new,
                enlarged: enlarged.is_some(),
                pushed: picture.push.is_some(),
            });
        }
        self.link = self.shared.comes_back(now);
    }

    /// What `Screen::hand_over` does.
    fn hand_over(&mut self, now: u64) {
        let at = self.screen.changes_at(now);
        let done = |d: &&mut Drawn| d.changes.is_none() && d.at_once.is_some_and(|ns| ns <= now);
        if let Some(held) = self.screen.drawn.iter_mut().find(done) {
            held.changes = Some(at);
            self.shared.meter().handed_over(held.drawable, now);
        }
    }

    /// An image is seen without waiting for a refresh.
    fn changes(&mut self, now: u64) {
        let this = |d: &Drawn| d.seen.is_none() && d.changes == Some(now);
        let at = self.screen.drawn.iter().position(this).unwrap();
        let refresh = self.screen.refreshes;
        let before: Vec<_> = self.screen.drawn.drain(..at).collect();
        // Those that still wait for a refresh are never seen: nobody knows what macOS does then, but it is not to go back.
        for passed in before {
            if passed.seen.is_some_and(|seen| seen < refresh) {
                continue;
            }
            if passed.seen.is_some() {
                self.seen.pop();
                self.shown
                    .truncate(self.shown.len() - usize::from(passed.new.is_some()));
            }
            self.shared.presented(passed.drawable, 0);
        }
        let image = &mut self.screen.drawn[0];
        image.seen = Some(refresh);
        let (drawable, enlarged, new) = (image.drawable, image.enlarged, image.new);
        self.pushes.push((now, image.pushed));
        self.screen.last_seen = refresh;
        self.seen.push((refresh, enlarged));
        if let Some(new) = new {
            self.shown.push(Shown {
                refresh,
                moment: new.moment,
                generated: new.generated,
                arrival_ns: new.arrival_ns,
                seen_ns: now,
                at_once: true,
            });
        }
        self.shared.presented(drawable, now);
        if self.shared.engine().is_waiting() {
            self.wake(now);
        }
        if self.blocked.is_some() && !self.screen.is_full() {
            self.draw(now);
        }
    }

    fn composite(&mut self, now: u64) {
        let refresh = self.screen.refreshes;
        self.screen.refreshes += 1;
        self.see(refresh, now);
        self.take(refresh, now);
        // If there is no way at all.
        self.see(refresh, now);
    }

    fn see(&mut self, refresh: u64, now: u64) {
        // It is seen from now on, and the one before it is free.
        let seen = |d: &Drawn| d.seen == Some(refresh);
        if let Some(at) = self.screen.drawn.iter().position(seen) {
            self.screen.drawn.drain(..at);
            self.shared.presented(self.screen.drawn[0].drawable, now);
            if self.shared.engine().is_waiting() {
                self.wake(now);
            }
        }
        if self.blocked.is_some() && !self.screen.is_full() {
            self.draw(now);
            if self.woken {
                self.woken(now);
            }
        }
    }

    fn take(&mut self, refresh: u64, now: u64) {
        let ready = |d: &Drawn| d.handed_ns + CUT_OFF <= now;
        let waits = |d: &Drawn| d.seen.is_none() && d.at_once.is_none();
        let waiting = |s: &Compositor| s.drawn.iter().position(waits);
        let next = waiting(&self.screen).filter(|&i| ready(&self.screen.drawn[i]));
        let Some(mut next) = next.filter(|_| (self.takes)(refresh)) else {
            self.screen.steady = 0;
            return;
        };
        let settled = self.screen.settles.is_none_or(|n| self.screen.steady >= n);
        self.screen.steady += 1;
        let mut seen = refresh + (self.screen.way)(refresh) + u64::from(!settled);
        let before = |d: &Drawn| d.seen == Some(seen);
        if self.screen.settles.is_some()
            && let Some(before) = self.screen.drawn.iter().position(before)
        {
            let left_out = self.screen.drawn.remove(before).unwrap();
            self.shared.presented(left_out.drawable, 0);
            next -= 1;
            if left_out.new.is_some() {
                self.shown.pop();
                // The same picture once more takes its place.
                let next = &mut self.screen.drawn[next];
                next.new = next.new.or(left_out.new);
            }
        } else {
            seen = seen.max(self.screen.last_seen + 1);
        }
        let seen_ns = self.screen.at(seen);
        self.screen.last_seen = seen;
        let next = &mut self.screen.drawn[next];
        next.seen = Some(seen);
        self.seen.push((seen, next.enlarged));
        self.pushes.push((seen_ns, next.pushed));
        if let Some(new) = next.new {
            self.shown.push(Shown {
                refresh,
                moment: new.moment,
                generated: new.generated,
                arrival_ns: new.arrival_ns,
                seen_ns,
                at_once: false,
            });
        }
    }

    /// What `wait_for_task` and `carry_out` do.
    fn begin(&mut self, now: u64) {
        self.timer = None;
        loop {
            let task = self.shared.engine().next_task(now);
            match task {
                Task::Skip(_) => {}
                Task::Release => self.did.push((now, Did::Release)),
                Task::Wait(until) => {
                    self.timer = until;
                    return;
                }
                Task::Prepare(spec) => {
                    self.did.push((now, Did::Prepare(spec)));
                    self.busy = Busy::Preparing(spec, now + self.prepare_ns);
                    return;
                }
                Task::Load(_) => {
                    let loading = now < self.loaded_ns;
                    let found = judgement(if loading {
                        Verdict::Loading
                    } else {
                        Verdict::Ready
                    });
                    self.shared.engine().looked(&found, now);
                }
                Task::Generate(job, _) => {
                    self.did.push((now, Did::Generate));
                    self.busy = Busy::Finding(job, now + self.motion_ns);
                    return;
                }
            }
        }
    }

    fn work(&mut self, now: u64) {
        let mut engine = self.shared.engine();
        match std::mem::replace(&mut self.busy, Busy::No) {
            Busy::No => {}
            Busy::Preparing(spec, _) => engine.generation.prepared(spec, self.can_prepare, now),
            Busy::Finding(job, _) => {
                let found = judgement((self.verdict)(job.moment));
                if !engine.judged(&job, &found, now) {
                    return;
                }
                drop(engine);
                let begun = now - self.motion_ns;
                let cost = (self.cost)(begun);
                self.with_large(job, (now, begun), now, cost);
            }
            Busy::Waiting(job, _, found, cost) => {
                drop(engine);
                self.with_large(job, found, now, cost);
            }
            Busy::Drawing(job, image, making, _, cost) => {
                // Which picture it is does not matter here, but its size does.
                let made = match &job.large {
                    Some(_) => self.as_large(&job.b),
                    None => job.b.clone(),
                };
                drop(engine.generated(&making, &image, Some(made), now));
                drop(engine);
                self.next_image(job, now + (cost.1 * 1e6) as u64, now, cost);
            }
        }
    }

    /// What `generate` does before its first image. The pair was found and begun then.
    fn with_large(&mut self, job: Job, (found, begun): (u64, u64), now: u64, cost: Cost) {
        let both = job
            .large
            .is_some()
            .then(|| self.shared.engine().both(&job, job.size(), found, now));
        // Nothing of the image is made while its frames are missing, not even what does not need them.
        let first = now + (begun + (cost.0 * 1e6) as u64).saturating_sub(found).max(1);
        match both {
            None | Some(Both::There(_)) => {}
            Some(Both::Until(at)) => {
                self.busy = Busy::Waiting(job, at.max(now + 1), (found, begun), cost);
                return;
            }
            Some(Both::Never) => return,
        }
        self.next_image(job, first, now, (first as f64, cost.1));
    }

    /// What the loop in `generate` does.
    fn next_image(&mut self, mut job: Job, done: u64, now: u64, cost: Cost) {
        let next = self.shared.engine().next_image(&mut job, now);
        if let Some(image) = next {
            let making = Making::from(&job);
            self.busy = Busy::Drawing(job, image, making, done, cost);
        }
    }

    /// What was shown from one second to another.
    fn between(&self, from: f64, to: f64) -> &[Shown] {
        let refresh = |s: f64| (s * self.screen.hz as f64).round() as u64;
        let start = self.shown.partition_point(|s| s.refresh < refresh(from));
        let end = self.shown.partition_point(|s| s.refresh < refresh(to));
        &self.shown[start..end]
    }

    /// Times from one image to the next that are not `refreshes`, or not `1 / factor` of a frame further.
    fn uneven(&self, from: f64, to: f64, refreshes: u64, factor: u32) -> usize {
        let step = 1.0 / f64::from(factor);
        self.between(from, to)
            .windows(2)
            .filter(|w| {
                w[1].refresh - w[0].refresh != refreshes
                    || (w[1].moment - w[0].moment - step).abs() > 0.01
            })
            .count()
    }

    fn longest_gap(&self, from: f64, to: f64) -> u64 {
        let shown = self.between(from, to);
        let gaps = shown.windows(2).map(|w| w[1].refresh - w[0].refresh);
        gaps.max().unwrap_or(u64::MAX)
    }

    /// p50 and p95 of the delay of real frames, in milliseconds.
    fn delay(&self, from: f64, to: f64) -> (f64, f64) {
        let real = self.between(from, to).iter().filter(|s| !s.generated);
        let mut delays: Vec<u64> = real.map(Shown::delay_ns).collect();
        delays.sort_unstable();
        let percentile = |p: usize| delays[(delays.len() * p).div_ceil(100) - 1] as f64 / 1e6;
        (percentile(50), percentile(95))
    }

    /// The part of the shown images that was generated.
    fn generated(&self, from: f64, to: f64) -> f64 {
        let shown = self.between(from, to);
        shown.iter().filter(|s| s.generated).count() as f64 / shown.len() as f64
    }

    /// For how many seconds frames came late for images of which there were none anywhere near.
    fn in_vain(&self, from: f64, to: f64) -> f64 {
        let shown = self.between(from, to);
        let images = shown.iter().filter(|s| s.generated).map(|s| s.seen_ns);
        let images: Vec<u64> = images.collect();
        let near = |at: u64| {
            let after = images.partition_point(|image| *image < at);
            let mut both = images[after.saturating_sub(1)..].iter().take(2);
            both.any(|image| image.abs_diff(at) < S / 4)
        };
        let real: Vec<_> = shown.iter().filter(|s| !s.generated).collect();
        let late = real.windows(2).filter(|w| w[0].delay_ns() > 40 * MS);
        let vain = late.filter(|w| !near(w[0].seen_ns));
        vain.map(|w| w[1].seen_ns - w[0].seen_ns).sum::<u64>() as f64 / 1e9
    }

    fn assert_in_order(&self) {
        for w in self.shown.windows(2) {
            assert!(
                w[1].moment > w[0].moment
                    && w[1].seen_ns > w[0].seen_ns
                    && (w[1].refresh > w[0].refresh || w[1].at_once),
                "{:?} after {:?}",
                w[1],
                w[0]
            );
        }
    }

    fn degraded(&self) -> bool {
        self.shared.engine().slow().is_some()
    }

    fn factor(&self) -> u32 {
        self.shared.engine().factor
    }

    /// Generators made, in order.
    fn prepared(&self) -> Vec<Spec> {
        let specs = self.did.iter().filter_map(|(_, did)| match did {
            Did::Prepare(spec) => Some(*spec),
            _ => None,
        });
        specs.collect()
    }

    fn pairs(&self, from: f64, to: f64) -> usize {
        let at = |s: f64| START + (s * 1e9) as u64;
        let generate =
            |(ns, did): &&(u64, Did)| *did == Did::Generate && (at(from)..at(to)).contains(ns);
        self.did.iter().filter(generate).count()
    }
}

/// The real thread and GPU, in real time, with nothing said about how fast they are.
#[test]
fn the_generator_makes_images_and_lets_go_of_them() {
    let gpu = Gpu::new().unwrap();
    let mut sim = Simulation::new(60, |s| s.auto_degrade = false);
    let worker = Worker::start(gpu.clone(), sim.shared.clone()).unwrap();
    let start = now_ns();
    let mut release = None;
    for i in 0.. {
        let due = start + i * S / 60;
        std::thread::sleep(Duration::from_nanos(due.saturating_sub(now_ns())));
        let now = now_ns();
        let picture = sim.pictures[picture(i, 60, sim.pictures.len())].clone();
        let frame = Frame::from_pixel_buffer(picture, now, now).unwrap();
        let change = sim.changes.measure(&frame).unwrap().change;
        sim.sink.frame(frame, change);
        // The display takes them two refreshes later at the latest.
        drop(sim.shared.engine().woken(Line::default()));
        for refresh in [0, S / HZ] {
            std::thread::sleep(Duration::from_nanos(
                (now + refresh).saturating_sub(now_ns()),
            ));
            let mut engine = sim.shared.engine();
            let Next::Draw {
                frame,
                new: true,
                generated: true,
                moment,
                ..
            } = engine.refresh(now + refresh, Line::default()).0
            else {
                continue;
            };
            assert_eq!((frame.size(), moment.fract()), ((640, 360), 0.5));
            release.get_or_insert(i + 30);
        }
        let mut engine = sim.shared.engine();
        if release == Some(i) {
            // In Direct nothing more is to be done.
            let mut settings = engine.settings.clone();
            settings.mode = FrameGenMode::Direct;
            engine.apply(&settings);
        }
        let generation = &engine.generation;
        if release.is_some_and(|at| i > at) && !generation.is_ready() {
            assert!(now - start > RELEASE_NS);
            break;
        }
        assert!(i < 60 * 20, "{:?}", engine.tally);
    }
    let busy = gpu.busy();
    assert!(!busy.is_zero());
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(gpu.busy(), busy);
    let before = now_ns();
    drop(worker);
    assert!(now_ns() - before < S, "it ends when it is told to");
}

/// The real thread, GPU and Neural Engine. How fast they are is not judged.
#[test]
fn the_upscaler_enlarges_and_lets_go() {
    let gpu = Gpu::new().unwrap();
    for (upscale, by) in [
        (Upscale::Cepat, UpscaleEngine::Fast),
        (Upscale::Neural, UpscaleEngine::Neural),
    ] {
        if !Upscaler::is_supported(&gpu, by) {
            println!("{by:?} does not run on this Mac, so it is not tested");
            continue;
        }
        let mut sim = Simulation::new(60, |s| s.mode = FrameGenMode::Direct);
        sim.set(|s| s.upscale = upscale);
        sim.shared.engine().window = (1280, 720);
        let worker = enlarge::Worker::start(gpu.clone(), sim.shared.clone()).unwrap();
        let start = now_ns();
        let (mut made, mut off) = (0, None);
        for i in 0.. {
            let due = start + i * S / 60;
            std::thread::sleep(Duration::from_nanos(due.saturating_sub(now_ns())));
            let now = now_ns();
            let picture = sim.pictures[picture(i, 60, sim.pictures.len())].clone();
            let frame = Frame::from_pixel_buffer(picture, now, now).unwrap();
            let change = sim.changes.measure(&frame).unwrap().change;
            sim.sink.frame(frame, change);
            for wait in [0, 13 * MS] {
                std::thread::sleep(Duration::from_nanos((now + wait).saturating_sub(now_ns())));
                // As the display thread does.
                let Some(picture) = sim.shared.picture(Event::Woken, now_ns()) else {
                    continue;
                };
                let Picture {
                    frame, enlarged, ..
                } = sim.shared.enlarge_now(picture);
                assert_eq!(enlarged.is_some(), frame.size() == (1280, 720));
                // From the first one on all of them are, until it is switched off.
                if enlarged.is_some() {
                    assert_eq!((enlarged, off), (Some(by), None));
                    made += 1;
                } else {
                    assert!(
                        made == 0 || off.is_some(),
                        "{by:?}: a plain one after {made}"
                    );
                }
            }
            if off.is_none() && made >= 30 {
                sim.set(|s| s.upscale = Upscale::Off);
                off = Some(i);
            }
            if off.is_some_and(|at| i > at + 10) {
                break;
            }
            assert!(i < 60 * 20, "{by:?} made {made}");
        }
        println!(
            "{by:?}: {made} seen, off after {:.1} s",
            (now_ns() - start) as f64 / 1e9
        );
        assert!(!sim.shared.engine().enlarge.is_on(now_ns()));
        let before = now_ns();
        drop(worker);
        assert!(now_ns() - before < S, "it ends when it is told to");
    }
}

/// Where in a refresh frames can come.
const OFFSETS: [f64; 8] = [0.02, 0.14, 0.27, 0.39, 0.52, 0.64, 0.77, 0.89];
/// Images start 1.2 s after the first frame, because a rate has to prove itself for a second, and the detector
/// needs 0.2 s before.
const WARM: f64 = 1.5;

fn assert_count(got: usize, want: usize, what: &str) {
    // One may fall on either side of an edge.
    let allowed = (want / 200).max(1);
    assert!(got.abs_diff(want) <= allowed, "{what}: {got} of {want}");
}

#[test]
fn smooth_60_to_120() {
    for offset in OFFSETS {
        let mut sim = Simulation::new(60, |_| ());
        sim.offset = offset;
        sim.run(WARM + 10.0);
        let shown = sim.between(WARM, WARM + 10.0);
        assert_count(shown.len(), 1200, "images");
        assert_count(
            shown.iter().filter(|s| s.generated).count(),
            600,
            "generated",
        );
        let uneven = sim.uneven(WARM, WARM + 10.0, 1, 2);
        assert!(uneven <= 6, "{offset}: {uneven} uneven");
        sim.assert_in_order();
        assert!(!sim.degraded());
    }
}

#[test]
fn smooth_5994_to_120_repeats_one_refresh_in_eight_seconds() {
    let mut sim = Simulation::new(60, |_| ());
    sim.signal_ns = 1e9 * 1001.0 / 60_000.0;
    sim.run(61.0);
    let shown = sim.between(11.0, 61.0);
    // Six repeats in 50 s cannot be avoided.
    assert!((5985..=5995).contains(&shown.len()), "{}", shown.len());
    assert!(sim.uneven(11.0, 61.0, 1, 2) <= 12);
    assert!(sim.longest_gap(11.0, 61.0) <= 2);
}

/// While two halves are compared every image is seen exactly when it is seen without that, and beside each one is the last frame
/// of the game that was seen, never a generated one.
#[test]
fn to_compare_costs_no_time() {
    let run = |mode, on: bool| {
        let mut sim = Simulation::new(30, |s| (s.mode, s.output) = (mode, OutputFps::F60));
        if on {
            sim.shared.engine().beside.switch(true);
        }
        sim.run(WARM + 4.0);
        sim
    };
    for mode in [FrameGenMode::Smooth, FrameGenMode::Direct] {
        let (alone, two) = (run(mode, false), run(mode, true));
        assert_eq!(alone.shown, two.shown);
        assert!(alone.halves.iter().all(|(left, ..)| left.is_none()));
        let mut last = None;
        for (left, right, real) in &two.halves {
            if *real {
                last = Some(*right);
            }
            assert_eq!(*left, last);
        }
        let generated = two.halves.iter().filter(|(.., real)| !real).count();
        assert_eq!(generated > 100, mode == FrameGenMode::Smooth, "{generated}");
    }
}

/// Whoever wants to compare in peace pauses the game first.
#[test]
fn a_game_that_stands_still_can_be_compared() {
    for mode in [FrameGenMode::Smooth, FrameGenMode::Direct] {
        let mut sim = Simulation::new(30, |s| (s.mode, s.output) = (mode, OutputFps::F60));
        sim.game = Box::new(|i| i.min(240) / 2);
        for pressed in [4.5, 9.0] {
            sim.run(pressed);
            sim.shared.engine().beside.switch(true);
            let before = sim.halves.len();
            sim.run(pressed + 0.1);
            let since = &sim.halves[before..];
            assert!(since.iter().any(|(left, ..)| left.is_some()), "{mode:?}");
            assert!(sim.halves.last().unwrap().0.is_some());
            sim.shared.engine().beside.switch(false);
        }
    }
}

#[test]
fn smooth_30_in_60hz_to_120_and_60() {
    for (output, images, refreshes, factor) in
        [(OutputFps::F120, 1200, 1, 4), (OutputFps::F60, 600, 2, 2)]
    {
        for offset in OFFSETS {
            let mut sim = Simulation::new(30, |s| s.output = output);
            sim.offset = offset;
            sim.run(WARM + 10.0);
            assert_count(sim.between(WARM, WARM + 10.0).len(), images, "images");
            let uneven = sim.uneven(WARM, WARM + 10.0, refreshes, factor);
            assert!(uneven <= 6, "{output:?} {offset}: {uneven} uneven");
            sim.assert_in_order();
            // Duplicates are neither shown nor looked at.
            assert!(sim.pairs(WARM, WARM + 10.0).abs_diff(300) <= 1);
        }
    }
}

#[test]
fn smooth_40_in_60hz_to_120() {
    for offset in OFFSETS {
        let mut sim = Simulation::new(40, |s| s.content = ContentOverride::F40);
        sim.offset = offset;
        sim.run(WARM + 11.0);
        // Its frames come after 17 and 33 ms in turn, so the lead has to be found first.
        assert_count(sim.between(WARM + 1.0, WARM + 11.0).len(), 1200, "images");
        let uneven = sim.uneven(WARM + 1.0, WARM + 11.0, 1, 3);
        assert!(uneven <= 6, "{offset}: {uneven} uneven");
        sim.assert_in_order();
    }
}

#[test]
fn switch_output_live() {
    for fps in [30, 60] {
        for offset in OFFSETS {
            let mut sim = Simulation::new(fps, |_| ());
            sim.offset = offset;
            sim.run(4.0);
            sim.set(|s| s.output = OutputFps::F60);
            sim.run(7.0);
            sim.set(|s| s.output = OutputFps::F120);
            sim.run(10.0);
            sim.assert_in_order();
            // Never more than two refreshes in a row without a new image.
            let gap = sim.longest_gap(3.0, 10.0);
            assert!(
                gap <= 3,
                "{fps} fps, {offset}: an image {gap} refreshes after another"
            );
            let factor = 120 / fps;
            assert!(sim.uneven(3.0, 4.0, 1, factor) <= 1);
            assert_count(sim.between(5.0, 7.0).len(), 120, "at 60");
            assert_count(sim.between(8.0, 10.0).len(), 240, "back at 120");
            assert!(sim.uneven(8.0, 10.0, 1, factor) <= 1, "{fps} fps, {offset}");
        }
    }
}

#[test]
fn switch_mode_live() {
    for fps in [30, 60] {
        for offset in OFFSETS {
            let mut sim = Simulation::new(fps, |s| s.mode = FrameGenMode::Direct);
            sim.offset = offset;
            sim.run(4.0);
            assert!(
                sim.did.is_empty(),
                "Direct needs no generator: {:?}",
                sim.did
            );
            sim.set(|s| s.mode = FrameGenMode::Smooth);
            sim.run(7.0);
            sim.set(|s| s.mode = FrameGenMode::Direct);
            sim.run(9.0);
            sim.assert_in_order();
            let gap = sim.longest_gap(3.0, 9.0);
            // In Direct, 30 fps in a 60 Hz signal is shown with its duplicates. Going to Smooth, the first image
            // that is made comes one refresh to work after the next new frame.
            let most = if fps == 30 { 5 } else { 3 };
            assert!(
                gap <= most,
                "{fps} fps, {offset}: an image {gap} refreshes after another"
            );
            assert!(
                sim.uneven(5.0, 7.0, 1, 120 / fps) <= 1,
                "{fps} fps, {offset}"
            );
            assert_count(sim.between(5.0, 7.0).len(), 240, "Smooth");
            assert_count(sim.between(8.0, 9.0).len(), 60, "Direct");
            assert!(sim.between(8.0, 9.0).iter().all(|s| !s.generated));
        }
    }
}

#[test]
fn slow_gpu_degrades_and_recovers() {
    for fps in [30, 60] {
        let mut sim = Simulation::new(fps, |_| ());
        sim.cost = Box::new(|at| {
            let slow = (START + 4 * S..START + 7 * S).contains(&at);
            if slow { SLOW } else { USUAL }
        });
        sim.run(4.0);
        assert_eq!((sim.factor(), sim.degraded()), (120 / fps, false));
        sim.run(7.0);
        assert!(sim.degraded(), "{fps} fps");
        assert!(sim.factor() < 120 / fps, "{fps} fps: {}", sim.factor());
        // Lower quality comes before fewer images.
        assert_eq!(
            sim.prepared().last().unwrap().quality,
            b30_core::settings::MotionQuality::Hemat
        );
        sim.run(13.5);
        assert_eq!(
            (sim.factor(), sim.degraded()),
            (120 / fps, false),
            "{fps} fps"
        );
        assert_eq!(sim.uneven(14.5, 15.0, 1, 120 / fps), 0);
        sim.run(16.0);
        assert!(sim.uneven(14.5, 16.0, 1, 120 / fps) <= 1);
        sim.assert_in_order();
    }
}

#[test]
fn a_display_that_was_slow_for_a_moment_is_not_slow_for_ever() {
    let mut sim = Simulation::new(60, |_| ());
    // Half of the refreshes are lost for a quarter of a second, and later for two seconds.
    sim.calls = Box::new(|i| i % 2 == 0 || !(480..510).contains(&i) && !(960..1200).contains(&i));
    sim.run(6.0);
    assert_eq!(sim.factor(), 2);
    assert!(sim.uneven(5.0, 6.0, 1, 2) <= 1);
    sim.run(20.0);
    assert_eq!(sim.factor(), 2);
    assert!(sim.uneven(18.0, 20.0, 1, 2) <= 1);
    sim.assert_in_order();
}

#[test]
fn a_panel_that_runs_at_60_and_says_120_is_not_measured_anew_while_it_runs() {
    let mut sim = like_a_card(30, OutputFps::F120, |_| ());
    sim.calls = Box::new(|i| i % 2 == 0);
    sim.takes = Box::new(|i| i % 2 == 0);
    sim.run(60.0);
    assert_eq!(sim.factor(), 2);
    // One that is repeated now and then cannot be avoided.
    let gap = sim.longest_gap(5.0, 60.0);
    assert!(gap <= 4, "{gap}");
}

#[test]
fn a_display_that_stays_slow_gets_no_more_images_than_it_can_show() {
    let mut sim = Simulation::new(60, |_| ());
    sim.calls = Box::new(|i| i % 2 == 0 || i < 480);
    sim.run(60.0);
    // It is looked at again now and then, ever more rarely.
    let direct = sim.between(10.0, 60.0).iter().filter(|s| !s.generated);
    assert!(direct.count() > 2900);
    assert!(sim.pairs(10.0, 60.0) < 300, "{}", sim.pairs(10.0, 60.0));
}

/// How long images took on the Mac this was measured on: p50 7.9, p95 8.8, p99 9.3 ms
/// for one image per pair, and 7.6, 9.0, 9.4 for the first of three.
fn measured(images: u32) -> Box<dyn Fn(u64) -> Cost> {
    let (low, middle, p95, p99) = if images == 1 {
        (7.0, 7.9, 8.8, 9.3)
    } else {
        (6.9, 7.6, 9.0, 9.4)
    };
    let count = std::cell::Cell::new(0u64);
    Box::new(move |_| {
        let i = count.replace(count.get() + 1);
        let at = (i * 37 % 100) as f64;
        let ms = match at {
            at if at < 50.0 => low + (middle - low) * at / 50.0,
            at if at < 95.0 => middle + (p95 - middle) * (at - 50.0) / 45.0,
            at if at < 99.0 => p95 + (p99 - p95) * (at - 95.0) / 4.0,
            _ => p99,
        };
        (ms, 1.5)
    })
}

/// Content, output, factor, refreshes from one image to the next, and the most that Smooth may add to the delay.
const CASES: [(u32, OutputFps, u32, u64, f64); 3] = [
    (60, OutputFps::F120, 2, 1, 18.0),
    (30, OutputFps::F60, 2, 2, 27.0),
    (30, OutputFps::F120, 4, 1, 36.0),
];

/// As a card delivers it, for a display of exactly 120 Hz: every phase between the two comes up in 8.3 s.
fn like_a_card(fps: u32, output: OutputFps, change: impl FnOnce(&mut Settings)) -> Simulation {
    let mut sim = Simulation::new(fps, |s| {
        s.output = output;
        change(s);
    });
    sim.signal_ns = 1e9 * 1001.0 / 60_000.0;
    let images = if output == OutputFps::F60 {
        2
    } else {
        120 / fps
    };
    sim.cost = measured(images - 1);
    sim
}

#[test]
fn smooth_adds_no_more_delay_than_allowed() {
    for (fps, output, factor, refreshes, limit) in CASES {
        let mut direct = like_a_card(fps, output, |s| s.mode = FrameGenMode::Direct);
        let mut smooth = like_a_card(fps, output, |_| ());
        // Six times through every distance between the two. In three times it is by chance up to 0.15 ms more or less, by
        // where the first frame falls.
        direct.run(55.0);
        smooth.run(55.0);
        // Direct shows the duplicates of 30 fps as well, which are no newer. Only new frames count for both.
        let (direct, delay) = (direct.delay(5.0, 55.0), smooth.delay(5.0, 55.0));
        let added = (delay.0 - direct.0, delay.1 - direct.1);
        let totals = smooth.shared.meter().totals;
        println!(
            "{fps} to {output:?}: Direct {direct:.1?}, Smooth {delay:.1?}, added {added:.1?} ms, {} of {} too late, \
             {} uneven",
            totals.unready,
            totals.planned,
            smooth.uneven(5.0, 55.0, refreshes, factor)
        );
        assert!(
            added.0 <= limit && added.1 <= limit,
            "{fps} {output:?}: {added:?}"
        );
        assert!(totals.unready * 100 <= totals.planned, "{totals:?}");
        smooth.assert_in_order();
    }
}

#[test]
fn a_reserve_is_not_eaten_up_by_the_lead() {
    let delay = |reserve, guard| {
        let mut sim = like_a_card(60, OutputFps::F120, |s| {
            s.reserve = reserve;
            s.stutter_guard = guard;
        });
        sim.run(20.0);
        sim.delay(5.0, 20.0).0
    };
    let without = delay(0, false);
    for (reserve, guard, refreshes) in [(1, false, 1.0), (2, false, 2.0), (0, true, 1.0)] {
        let more = delay(reserve, guard) - without;
        let wanted = refreshes * 1e3 / HZ as f64;
        assert!(
            (more - wanted).abs() < 1.0,
            "{reserve} {guard}: {more:.1} ms"
        );
    }
}

#[test]
fn a_larger_margin_adds_its_own_delay_and_no_more() {
    let run = |margin| {
        let mut sim = like_a_card(60, OutputFps::F120, |s| s.margin = margin);
        sim.run(20.0);
        let lead_ns = sim.shared.engine().lead.lead_ns();
        (lead_ns as f64 / 1e6, sim.delay(5.0, 20.0).0)
    };
    let least = run(Margin::Us100);
    for (margin, ms) in [(Margin::Us500, 0.4), (Margin::Us1000, 0.9)] {
        let (lead, delay) = run(margin);
        let (lead, delay) = (lead - least.0, delay - least.1);
        // The lead moves in steps of 0.25 ms.
        assert!((lead - ms).abs() <= 0.25, "{margin:?}: {lead:.2} ms");
        // Images are shown at refreshes, so less of it may be seen.
        assert!(
            delay > 0.0 && delay <= ms + 0.25,
            "{margin:?}: {delay:.2} ms"
        );
    }
}

/// A slider that is dragged must not build the sessions anew, nor stall the picture.
#[test]
fn tuning_while_playing_makes_no_other_generator() {
    let mut sim = like_a_card(60, OutputFps::F120, |_| ());
    sim.run(4.0);
    for i in 0..400_u32 {
        let at = (i % 100) as u8;
        sim.set(|s| {
            s.brightness = at as i8;
            s.contrast = -(at as i8);
            s.saturation = at as i8;
            s.gamma = at as i8;
            s.volume = at;
            s.audio_offset_ms = at.into();
            s.controls_hide_s = 1 + at / 12;
            s.hud = HudProtection::ALL[i as usize / 40 % 3];
            s.limit = MotionLimit::ALL[i as usize / 40 % 4];
        });
        sim.run(4.0 + f64::from(i + 1) / 100.0);
    }
    assert_eq!(sim.prepared().len(), 1);
    assert!(sim.longest_gap(4.0, 8.0) <= 2);
    assert!(sim.generated(4.0, 8.0) > 0.45);
}

#[test]
fn what_is_wrong_is_told_once_when_it_changes() {
    let mut sim = like_a_card(60, OutputFps::F120, |_| ());
    let told = Arc::<Mutex<Vec<Condition>>>::default();
    let seen = told.clone();
    sim.shared.listen(move |now| seen.lock().unwrap().push(now));
    sim.run(4.0);
    sim.cost = Box::new(|_| (40.0, 10.0));
    sim.run(12.0);
    let slow: Vec<_> = std::mem::take(&mut told.lock().unwrap());
    assert!(slow.windows(2).all(|w| w[0] != w[1]), "{slow:?}");
    assert_eq!(slow.first(), Some(&Condition::default()));
    let is_slow = |c: &Condition| c.degraded == Some(Slow::Gpu) && c.trouble.is_none();
    assert!(
        slow.len() < 12 && slow.last().is_some_and(is_slow),
        "{slow:?}"
    );
    // Nothing can be drawn, and then it can.
    let undrawn = |sim: &Simulation| (0..100).for_each(|_| sim.shared.meter().undrawn(START));
    undrawn(&sim);
    sim.capture(START + 12 * S);
    let last = told.lock().unwrap().last().copied().unwrap();
    assert_eq!(last.trouble, Some(Trouble::Drawing));
}

/// Refreshes of 300 ms at `second` that the compositor loses.
fn hitch(i: u64, second: u64) -> bool {
    (second * HZ..second * HZ + 36).contains(&i)
}

#[test]
fn a_hitch_is_over_when_it_is_over() {
    for auto in [true, false] {
        for (fps, output, factor, refreshes, _) in CASES {
            let mut sim = like_a_card(fps, output, |s| s.auto_degrade = auto);
            sim.takes = Box::new(|i| !hitch(i, 12));
            sim.run(12.0);
            let mut without = like_a_card(fps, output, |_| ());
            without.run(17.0);
            while sim.screen.refreshes < 14 * HZ {
                sim.run(sim.screen.refreshes as f64 / HZ as f64 + 0.1);
                assert_eq!(
                    (sim.factor(), sim.degraded()),
                    (factor, false),
                    "{fps} {output:?}"
                );
            }
            sim.run(22.0);
            let uneven = sim.uneven(12.6, 14.0, refreshes, factor);
            assert!(uneven <= 4, "{fps} {output:?}: {uneven} uneven");
            // One second later it is as if nothing had been.
            let (after, before) = (sim.delay(13.0, 16.0), without.delay(13.0, 16.0));
            assert!(
                after.1 <= before.1 + 1.0,
                "{fps} {output:?}: {before:?} {after:?}"
            );
            sim.assert_in_order();
        }
    }
}

#[test]
fn a_hitch_every_11_seconds_costs_only_itself() {
    let mut sim = like_a_card(60, OutputFps::F120, |_| ());
    sim.takes = Box::new(|i| (1..6).all(|n| !hitch(i, n * 11)));
    let mut degraded = 0;
    for tenth in 50..600 {
        sim.run(f64::from(tenth) / 10.0);
        degraded += usize::from(sim.degraded());
    }
    assert_eq!(degraded, 0);
    let images = sim.between(5.0, 60.0).len();
    assert!(images > 55 * 120 * 96 / 100, "{images}");
}

#[test]
fn one_refresh_lost_costs_one_generated_image() {
    for (fps, output, ..) in CASES {
        let mut sim = like_a_card(fps, output, |_| ());
        sim.takes = Box::new(|i| i % 400 != 0);
        sim.run(20.0);
        let real = sim.between(5.0, 20.0).iter().filter(|s| !s.generated);
        let real: Vec<_> = real.map(|s| s.moment).collect();
        let lost = real.windows(2).filter(|w| w[1] - w[0] > 1.0).count();
        assert_eq!(lost, 0, "{fps} {output:?}");
        // No queue stays behind.
        let behind = sim.shared.meter().totals.late;
        assert!(behind <= 5 * 4, "{fps} {output:?}: {behind}");
    }
}

/// Takes 5 images in 8 refreshes.
fn loses_3_of_8(i: u64) -> bool {
    !matches!(i % 8, 1 | 4 | 6)
}

#[test]
fn a_screen_that_loses_3_of_8_refreshes() {
    let mut direct = like_a_card(60, OutputFps::F120, |s| s.mode = FrameGenMode::Direct);
    direct.takes = Box::new(loses_3_of_8);
    direct.run(30.0);
    let direct = direct.delay(5.0, 30.0);

    let mut sim = like_a_card(60, OutputFps::F120, |_| ());
    sim.takes = Box::new(|i| i < 6 * HZ || loses_3_of_8(i));
    sim.run(6.0);
    let before = sim.delay(3.0, 6.0);
    sim.run(8.0);
    assert_eq!((sim.factor(), sim.degraded()), (1, true));
    sim.run(11.0);
    // At first the delay stays, so that nothing jumps.
    let first = sim.delay(8.0, 11.0);
    assert!((first.0 - before.0).abs() < 6.0, "{before:?} {first:?}");
    // Trying again did not help, so from then on it is as in Direct, but for the next tries.
    sim.run(100.0);
    let later = sim.delay(20.0, 100.0);
    println!(
        "3 of 8 lost: Direct {direct:.1?}, Smooth before {before:.1?}, first {first:.1?}, later {later:.1?}"
    );
    assert!((later.0 - direct.0).abs() < 1.0, "{direct:?} {later:?}");
    assert!(sim.generated(20.0, 100.0) < 0.1);
    let gap = sim.longest_gap(14.0, 100.0);
    assert!(gap <= 5, "{gap}");
    sim.assert_in_order();

    // Without permission it stays Smooth, and shows every real frame.
    let mut sim = like_a_card(60, OutputFps::F120, |s| s.auto_degrade = false);
    sim.takes = Box::new(|i| i < 6 * HZ || loses_3_of_8(i));
    sim.run(40.0);
    assert_eq!((sim.factor(), sim.degraded()), (2, false));
    let real = sim
        .between(8.0, 40.0)
        .iter()
        .filter(|s| !s.generated)
        .count();
    let after = sim.delay(8.0, 40.0);
    println!("without permission: {real} of 1918 real frames, {after:.1?}");
    assert!(real >= 1900, "{real}");
    assert!(after.1 <= before.1 + 17.0, "{before:?} {after:?}");
    sim.assert_in_order();
}

#[test]
fn another_output_starts_afresh() {
    let mut sim = like_a_card(60, OutputFps::F120, |_| ());
    // Slow for so long that it is tried again only now and then.
    sim.takes = Box::new(|i| !(5 * HZ..=40 * HZ).contains(&i) || loses_3_of_8(i));
    sim.run(41.0);
    assert_eq!(sim.factor(), 1);
    sim.set(|s| s.output = OutputFps::F60);
    sim.run(42.0);
    assert!(!sim.degraded(), "nothing is missing at 60");
    sim.set(|s| s.output = OutputFps::F120);
    sim.run(43.0);
    assert_eq!((sim.factor(), sim.degraded()), (2, false));
    assert!(sim.uneven(42.5, 43.0, 1, 2) <= 1);
    let gap = sim.longest_gap(41.0, 43.0);
    assert!(gap <= 3, "{gap}");
}

#[test]
fn a_slow_gpu_costs_delay_only_until_trying_again_fails() {
    let mut sim = like_a_card(60, OutputFps::F120, |_| ());
    sim.run(5.0);
    let before = sim.delay(3.0, 5.0);
    sim.cost = Box::new(|at| if at > START + 30 * S { USUAL } else { SLOW });
    sim.run(30.0);
    let later = sim.delay(20.0, 30.0);
    assert!(later.0 < before.0 - 14.0, "{before:?} {later:?}");
    assert!(
        sim.longest_gap(5.0, 30.0) <= 3,
        "{}",
        sim.longest_gap(5.0, 30.0)
    );
    // It returns when the GPU does.
    sim.run(60.0);
    assert_eq!((sim.factor(), sim.degraded()), (2, false));
    assert!(sim.uneven(58.0, 60.0, 1, 2) <= 1);
    sim.assert_in_order();
}

#[test]
fn a_screen_that_shows_only_every_second_refresh_is_not_flooded() {
    let mut sim = Simulation::new(60, |_| ());
    sim.takes = Box::new(|i| i % 2 == 0 || !(480..1440).contains(&i));
    sim.run(6.0);
    assert_eq!((sim.factor(), sim.degraded()), (1, true));
    assert_eq!(sim.uneven(5.5, 6.0, 2, 1), 0);
    sim.run(40.0);
    assert_eq!((sim.factor(), sim.degraded()), (2, false));
    assert!(sim.uneven(38.0, 40.0, 1, 2) <= 1);
    sim.assert_in_order();
}

#[test]
fn without_permission_there_are_fewer_images_of_the_same_quality() {
    let mut sim = Simulation::new(60, |s| s.auto_degrade = false);
    // Nothing can be ready. Between seconds 6 and 10 it can.
    sim.cost = Box::new(|at| match (at - START) / S {
        6..10 => USUAL,
        _ => (18.0, 18.0),
    });
    sim.run(6.0);
    assert_eq!((sim.factor(), sim.degraded()), (1, true));
    // Whatever is late, the real frames keep coming.
    let real = |sim: &Simulation, from, to| {
        let shown = sim.between(from, to).iter();
        shown.filter(|s| !s.generated).count()
    };
    assert_count(real(&sim, WARM, 6.0), 270, "real frames");
    sim.run(10.0);
    assert_eq!((sim.factor(), sim.degraded()), (2, false));
    assert!(sim.uneven(9.5, 10.0, 1, 2) <= 1);
    sim.run(30.0);
    assert_count(real(&sim, WARM, 30.0), 1710, "real frames");
    let quality = b30_core::settings::MotionQuality::Seimbang;
    assert!(sim.prepared().iter().all(|s| s.quality == quality));
    assert_eq!(sim.prepared().len(), 1);
    sim.assert_in_order();
}

#[test]
fn a_late_image_never_moves_a_real_frame() {
    // 60 fps: the only image between two frames is just as near to both, so nothing takes its place.
    let real = |cost: Cost| {
        let mut sim = Simulation::new(60, |s| s.auto_degrade = false);
        sim.jitter = false;
        // Every other half second, which is not long enough to make fewer images.
        sim.cost = Box::new(move |at| if at / (S / 2) % 2 == 1 { cost } else { USUAL });
        sim.run(8.0);
        assert_eq!((sim.factor(), sim.degraded()), (2, false));
        let shown = sim.between(WARM, 8.0);
        let generated = shown.iter().filter(|s| s.generated).count();
        assert!(generated > 150, "{generated}");
        let real = shown.iter().filter(|s| !s.generated);
        (generated, real.map(|s| s.refresh).collect::<Vec<_>>())
    };
    let (all, usual) = real(USUAL);
    assert!(usual.windows(2).all(|w| w[1] - w[0] == 2));
    // Later than any lead can make up for.
    let (some, late) = real((26.0, 1.0));
    assert!(some < all * 2 / 3, "{some} of {all}");
    assert_eq!(late, usual);
}

#[test]
fn the_nearest_real_frame_takes_the_place_of_a_missing_image() {
    // 30 fps, and nothing between frames 200 and 210 can be shown.
    let mut sim = Simulation::new(30, |_| ());
    sim.verdict = Box::new(|moment| {
        if (100.0..110.0).contains(&moment) {
            Verdict::SceneCut
        } else {
            Verdict::Ready
        }
    });
    sim.run(6.0);
    let shown: Vec<_> = sim
        .shown
        .iter()
        .filter(|s| (100.0..=111.0).contains(&s.moment))
        .collect();
    assert_eq!(
        shown.len(),
        12 + 3,
        "real frames, and the images before the last"
    );
    // The first comes in its slot; each of the others takes the place of the image at three quarters.
    let gaps: Vec<_> = shown[..11]
        .windows(2)
        .map(|w| w[1].refresh - w[0].refresh)
        .collect();
    assert_eq!(gaps, [3, 4, 4, 4, 4, 4, 4, 4, 4, 4]);
    assert_eq!(
        shown[11].refresh - shown[10].refresh,
        2,
        "from then on as before"
    );
    let totals = sim.shared.meter().totals;
    assert_eq!((totals.withheld, totals.unready), (30, 0), "{totals:?}");
}

#[test]
fn real_frames_never_reordered() {
    let modes = [FrameGenMode::Smooth, FrameGenMode::Direct];
    for (seed, fps) in [(1u64, 30), (2, 40), (3, 60), (4, 30), (5, 60)] {
        let mut random = seed * 0x9E37_79B9;
        let mut next = move |below: u64| {
            random = random
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (random >> 33) % below
        };
        let mut sim = Simulation::new(fps, |s| {
            s.auto_degrade = false;
            if fps == 40 {
                s.content = ContentOverride::F40;
            }
        });
        // From 5.5 to 25 ms, all in one run.
        sim.cost = Box::new(|at| {
            (
                5.5 + (at / 1000 % 79) as f64 / 4.0,
                1.0 + (at / 1000 % 13) as f64,
            )
        });
        for step in 1..60 {
            sim.run(f64::from(step) * 0.37);
            sim.set(|s| match next(5) {
                0 => s.mode = modes[next(2) as usize],
                1 => s.output = [OutputFps::F60, OutputFps::F120][next(2) as usize],
                2 => s.reserve = next(3) as u8,
                3 => s.stutter_guard = next(2) == 0,
                _ => s.mode = FrameGenMode::Smooth,
            });
        }
        sim.assert_in_order();
        let made = sim.shown.iter().filter(|s| s.generated).count();
        assert!(made > 100, "{fps} fps: {made}");
    }
}

#[test]
fn warmup_does_not_degrade() {
    let mut sim = Simulation::new(60, |_| ());
    let pairs = std::cell::Cell::new(0);
    sim.cost = Box::new(move |_| {
        pairs.set(pairs.get() + 1);
        if pairs.get() <= 30 {
            (15.5, 1.0)
        } else {
            USUAL
        }
    });
    sim.run(6.0);
    assert!(!sim.degraded());
    assert_eq!(sim.prepared().len(), 1);
    // Nor do they add delay for what comes after them.
    assert!(sim.shared.engine().lead.lead_ns() < 250_000);
    let mut slow = Simulation::new(60, |_| ());
    slow.cost = Box::new(|_| (15.5, 1.0));
    slow.run(6.0);
    assert!(slow.degraded(), "if it goes on it is no warm-up");
}

/// A 30 fps game that delivers one frame 17 ms late, every second.
fn stuttering(guard: bool) -> Simulation {
    let mut sim = Simulation::new(30, |s| s.stutter_guard = guard);
    sim.game = Box::new(|i| {
        // The late frame is shown for one signal frame, so the game is back on its beat after it.
        let frame = i / 2;
        if i > 120 && i % 60 == 0 {
            frame - 1
        } else {
            frame
        }
    });
    sim
}

#[test]
fn stutter_guard_fills_50ms_gap() {
    let repeats = |sim: &Simulation| {
        let shown = sim.between(3.0, 12.0);
        shown
            .windows(2)
            .filter(|w| w[1].refresh - w[0].refresh > 1)
            .count()
    };
    let mut without = stuttering(false);
    without.run(12.0);
    assert!(repeats(&without) >= 8, "{}", repeats(&without));
    let mut with = stuttering(true);
    with.run(12.0);
    assert_eq!(repeats(&with), 0);
    with.assert_in_order();
}

#[test]
fn settings_change_keeps_sessions() {
    use b30_core::settings::{HudProtection, MotionLimit, MotionQuality};
    let mut sim = Simulation::new(60, |_| ());
    sim.run(3.0);
    let changes: [fn(&mut Settings); 8] = [
        |s| s.sharpness = 40,
        |s| s.hud = HudProtection::Kuat,
        |s| s.limit = MotionLimit::Rendah,
        |s| s.output = OutputFps::F60,
        |s| s.output = OutputFps::F120,
        |s| s.mode = FrameGenMode::Direct,
        |s| s.mode = FrameGenMode::Smooth,
        |s| s.stutter_guard = true,
    ];
    for (i, change) in changes.into_iter().enumerate() {
        sim.set(change);
        sim.run(4.0 + i as f64);
    }
    assert_eq!(sim.prepared().len(), 1, "{:?}", sim.prepared());
    assert!(!sim.did.iter().any(|(_, did)| *did == Did::Release));
    // Quality is part of the sessions.
    sim.set(|s| s.quality = MotionQuality::Hemat);
    sim.run(12.0);
    assert_eq!(sim.prepared().len(), 2);
}

#[test]
fn without_use_the_generator_does_nothing_and_goes() {
    type Stop = fn(&mut Simulation);
    let stops: [Stop; 3] = [
        |sim| sim.set(|s| s.mode = FrameGenMode::Direct),
        |sim| drop(sim.shared.engine().show(false)),
        // No signal: the last frame was the last.
        |sim| sim.frames += 60_000,
    ];
    for (i, stop) in stops.into_iter().enumerate() {
        let mut sim = Simulation::new(60, |_| ());
        sim.run(4.0);
        assert!(sim.pairs(3.0, 4.0) > 50);
        stop(&mut sim);
        sim.run(20.0);
        // One may just have been waiting.
        assert!(sim.pairs(4.0, 20.0) <= 1, "{i}");
        let released: Vec<_> = sim
            .did
            .iter()
            .filter(|(_, did)| *did == Did::Release)
            .collect();
        assert_eq!(released.len(), 1, "{i}");
        let after = released[0].0 - (START + 4 * S);
        assert!(after <= RELEASE_NS, "{i}: after {} ms", after / MS);
        assert_eq!(sim.timer, None, "{i}: it does not even wake up");
        assert_eq!(sim.prepared().len(), 1, "{i}");
        let engine = sim.shared.engine();
        assert!(
            engine.previous.is_none() || i == 2,
            "{i}: a frame is still held"
        );
    }
}

#[test]
fn an_unknown_rate_generates_nothing_and_keeps_the_delay() {
    let mut sim = Simulation::new(60, |_| ());
    // The game shows a menu that stands still for two seconds.
    sim.game = Box::new(|i| if (240..360).contains(&i) { 240 } else { i });
    sim.run(4.3);
    let delay = |sim: &Simulation, from, to| {
        let real: Vec<_> = sim
            .between(from, to)
            .iter()
            .filter(|s| !s.generated)
            .copied()
            .collect();
        assert!(!real.is_empty());
        let after = real.iter().map(|s| s.delay_ns() as f64 / 1e6);
        after.sum::<f64>() / real.len() as f64
    };
    let before = delay(&sim, 3.0, 4.0);
    sim.run(9.0);
    assert_eq!(sim.pairs(4.8, 5.9), 0);
    let still = delay(&sim, 4.8, 5.9);
    assert!((still - before).abs() < 2.0, "{before} and {still} ms");
    assert!(sim.uneven(7.0, 9.0, 1, 2) <= 1, "and back");
    sim.assert_in_order();
}

#[test]
fn without_sessions_it_is_direct_until_there_are_some() {
    let mut sim = Simulation::new(60, |_| ());
    sim.can_prepare = false;
    sim.run(8.0);
    assert!(sim.shared.engine().generation.is_unavailable());
    let shown = sim.between(3.0, 8.0);
    assert_count(shown.len(), 300, "as in Direct");
    for s in shown {
        let delay = s.delay_ns();
        assert!(delay <= 2 * S / HZ + WAKE + DRAW + CUT_OFF, "{delay}");
    }
    let tries: Vec<_> = sim.did.iter().map(|(at, _)| *at).collect();
    assert_eq!(tries.len(), 2, "{tries:?}");
    assert!(tries[1] - tries[0] >= RETRY_NS);
    sim.can_prepare = true;
    sim.run(16.0);
    assert!(!sim.shared.engine().generation.is_unavailable());
    assert!(sim.uneven(13.5, 16.0, 1, 2) <= 1);
    sim.assert_in_order();
}

#[test]
fn a_new_size_makes_a_new_generator_while_frames_go_on() {
    let mut sim = Simulation::new(60, |_| ());
    sim.run(4.0);
    let scene = SyntheticScene::new(320, 180, 7);
    sim.pictures = (0..30)
        .map(|i| {
            scene
                .frame(f64::from(i) / 60.0)
                .unwrap()
                .pixel_buffer()
                .retain()
        })
        .collect();
    sim.changes = ChangeMeter::new(60);
    sim.prepare_ns = 400 * MS;
    sim.run(9.0);
    let sizes: Vec<_> = sim.prepared().iter().map(|s| s.size).collect();
    assert_eq!(sizes, [(640, 360), (320, 180)]);
    // It is begun as soon as the rate is seen, not only when the plan needs it.
    let begun = sim
        .did
        .iter()
        .filter(|(_, did)| matches!(did, Did::Prepare(_)))
        .map(|(at, _)| *at);
    let begun = begun.max().unwrap() - (START + 4 * S);
    assert!(begun < 300 * MS, "after {} ms", begun / MS);
    assert!(
        sim.longest_gap(4.0, 9.0) <= 3,
        "{}",
        sim.longest_gap(4.0, 9.0)
    );
    assert!(sim.uneven(7.0, 9.0, 1, 2) <= 1);
    sim.assert_in_order();
}

/// How long images take at 3840x2160 with four per frame, when the GPU has nothing else to do.
const UHD: Cost = (9.6, 4.2);
/// The same with a GPU that the game's picture, the compositor and heat keep busy: 40 ms for a pair, as measured in play
/// while more than a third of the images were lost.
const UHD_BUSY: Cost = (18.0, 11.0);

/// GTA VI on the PS5, as it was played on 23 December: 30 fps in 4K at 60 Hz, four images per frame, nothing lowered by
/// itself, missing frames filled.
fn like_in_play(
    cost: impl Fn(f64) -> Cost + 'static,
    change: impl FnOnce(&mut Settings),
) -> Simulation {
    let mut sim = like_a_card(30, OutputFps::F120, |s| {
        s.auto_degrade = false;
        s.stutter_guard = true;
        change(s);
    });
    sim.cost = Box::new(move |at| cost((at - START) as f64 / 1e9));
    sim
}

impl Simulation {
    /// Images per second, how often the time between two images changes in a second, and images planned and not made.
    fn smoothness(&self, from: f64, to: f64) -> (f64, f64) {
        let gaps: Vec<_> = self
            .between(from, to)
            .windows(2)
            .map(|w| w[1].refresh - w[0].refresh)
            .collect();
        let changes = gaps.windows(2).filter(|w| w[0] != w[1]).count();
        let seconds = to - from;
        (gaps.len() as f64 / seconds, changes as f64 / seconds)
    }
}

/// As `UHD`, with the spread that was measured with it: p50 9.6, p95 12.0 and p99 13.1 ms for the first image.
fn uhd_measured() -> impl Fn(f64) -> Cost {
    let count = std::cell::Cell::new(0u64);
    move |_| {
        let i = count.replace(count.get() + 1);
        match i * 37 % 100 {
            at if at < 50 => (8.4 + at as f64 * 0.024, 3.8),
            at if at < 95 => (9.6 + (at - 50) as f64 * 0.053, 4.6),
            at if at < 99 => (12.4, 5.6),
            _ => (13.1, 6.4),
        }
    }
}

#[test]
fn in_4k_all_images_are_shown_while_there_is_time() {
    for guard in [true, false] {
        let mut sim = like_in_play(uhd_measured(), |s| s.stutter_guard = guard);
        sim.run(40.0);
        let (images, changes) = sim.smoothness(5.0, 40.0);
        let totals = sim.shared.meter().totals;
        println!("4K, guard {guard}: {images:.1} per s, {changes:.1} changes, {totals:?}");
        assert!(images > 118.5 && changes < 2.0, "{images} {changes}");
        assert!(
            (totals.unready + totals.fewer) * 100 < totals.planned,
            "{totals:?}"
        );
        assert!(!sim.degraded());
        sim.assert_in_order();
    }
}

#[test]
fn a_gpu_without_time_for_four_images_gets_two_and_none_is_late() {
    for guard in [true, false] {
        let mut free = like_in_play(|_| UHD, |s| s.stutter_guard = guard);
        free.run(20.0);
        for cost in [UHD_BUSY, (16.0, 10.5), (20.0, 14.0)] {
            let mut sim = like_in_play(move |_| cost, |s| s.stutter_guard = guard);
            sim.run(40.0);
            let (images, changes) = sim.smoothness(5.0, 40.0);
            let totals = sim.shared.meter().totals;
            let (delay, usual) = (sim.delay(5.0, 40.0), free.delay(5.0, 20.0));
            println!(
                "{cost:?}, guard {guard}: {images:.1} per s, {changes:.1} changes, {delay:.1?} ms ({usual:.1?}), {} late \
                 and {} left out of {}",
                totals.unready, totals.fewer, totals.planned
            );
            assert!(images > 59.0 && changes < 2.0, "{images} {changes}");
            assert!(totals.unready * 50 < totals.planned, "{totals:?}");
            // An image that takes so long needs a longer lead.
            let lead = if cost.0 < 20.0 { 2.0 } else { 3.0 };
            assert!(delay.0 < usual.0 + lead, "{delay:?} {usual:?}");
            assert_eq!(sim.prepared().len(), 1, "the quality stays");
            assert_eq!((sim.factor(), sim.degraded()), (2, true));
            sim.assert_in_order();
        }
    }
}

#[test]
fn four_images_are_back_soon_after_the_gpu_is() {
    for guard in [true, false] {
        let turns = |s| if s % 10.0 < 5.0 { UHD } else { UHD_BUSY };
        let mut sim = like_in_play(turns, |s| s.stutter_guard = guard);
        sim.run(60.0);
        let totals = sim.shared.meter().totals;
        let (images, changes) = sim.smoothness(5.0, 60.0);
        println!("guard {guard}: {images:.1} per s, {changes:.1} changes, {totals:?}");
        // 90 if it always knew.
        assert!(images > 84.0 && changes < 2.0, "{images} {changes}");
        assert!(totals.unready * 50 < totals.planned, "{totals:?}");
        for turn in 1..6 {
            let from = f64::from(turn) * 10.0;
            assert!(
                sim.smoothness(from + 2.0, from + 5.0).0 > 115.0,
                "turn {turn}"
            );
        }
        sim.assert_in_order();
    }
}

/// Direct on a display of `hz`, with a signal of so many frames per second and pictures that all differ.
fn direct(hz: u64, signal_fps: f64) -> Simulation {
    let mut sim = Simulation::new(60, |s| s.mode = FrameGenMode::Direct);
    let signal_hz = if signal_fps > 90.0 { 120 } else { 60 };
    sim.sink.reset((640, 360), signal_hz);
    sim.changes = ChangeMeter::new(signal_hz);
    sim.signal_ns = 1e9 / signal_fps;
    sim.screen.hz = hz;
    let unused = sim.shared.engine().set_display_hz(hz as u32);
    drop(unused);
    sim.shared.meter().period_ns = S / hz;
    sim
}

impl Simulation {
    /// Refreshes by which images came later than at the first one they could reach: in the middle and at most for 95 of
    /// 100. Then the delay in refreshes in the same way.
    fn waited(&self, from: f64, to: f64) -> (u64, u64, f64, f64) {
        let period = S as f64 / self.screen.hz as f64;
        let shown = self.between(from, to);
        let mut late: Vec<u64> = shown
            .iter()
            .map(|s| {
                let ready = s.arrival_ns + WAKE + DRAW + CUT_OFF;
                let first = (0..=s.refresh)
                    .rev()
                    .take_while(|r| self.screen.at(*r) >= ready);
                (first.count() as u64).saturating_sub(1)
            })
            .collect();
        let mut delays: Vec<u64> = shown.iter().map(Shown::delay_ns).collect();
        late.sort_unstable();
        delays.sort_unstable();
        let at = |p: usize| (shown.len() * p).div_ceil(100) - 1;
        let refreshes = |p: usize| delays[at(p)] as f64 / period;
        (late[at(50)], late[at(95)], refreshes(50), refreshes(95))
    }
}

impl Simulation {
    /// The display has another rate from now on, after it stood still for so long.
    fn change_display(&mut self, seconds: f64, hz: u64, pause_ns: u64) {
        let now = START + (seconds * 1e9) as u64;
        let next = self.screen.refreshes;
        self.screen.later.push((next, now + pause_ns, hz));
    }

    /// What `Pipeline::set_display_hz` does when the app hears of it.
    fn tell_display(&mut self, seconds: f64, hz: u64) {
        let now = START + (seconds * 1e9) as u64;
        let unused = self.shared.engine().set_display_hz(hz as u32);
        drop(unused);
        let mut meter = self.shared.meter();
        meter.period_ns = S / hz;
        meter.settle(now + SETTLE_NS);
    }

    /// The longest time without another picture, in milliseconds, whatever the display did.
    fn longest_ms(&self, from: f64, to: f64) -> f64 {
        let ns = |s: f64| START + (s * 1e9) as u64;
        let mut times = vec![ns(from)];
        let seen = self.shown.iter().map(|s| s.seen_ns);
        times.extend(seen.filter(|at| (ns(from)..ns(to)).contains(at)));
        times.push(ns(to));
        let gaps = times.windows(2).map(|w| w[1] - w[0]);
        gaps.max().unwrap() as f64 / 1e6
    }
}

/// A Mac on battery goes to 60 Hz, or the window to another screen, and back. Refreshes are counted anew then, from about half as
/// many, so a slot that goes by the ones before would come after minutes, or never.
#[test]
fn the_picture_goes_on_when_the_display_changes() {
    type Make = fn() -> Simulation;
    let smooth: Make = || {
        let saved = |s: &mut Settings| (s.reserve, s.stutter_guard) = (2, true);
        let mut sim = with_apple(30, OutputFps::F120, saved);
        sim.loaded_ns = START;
        sim
    };
    let own: Make = || like_a_card(30, OutputFps::F120, |s| s.reserve = 2);
    let own_60: Make = || like_a_card(60, OutputFps::F120, |_| ());
    let direct: Make = || like_a_card(30, OutputFps::F120, |s| s.mode = FrameGenMode::Direct);
    let ai: Make = || direct_with(120, 30, Upscale::Neural, |s| s.reserve = 2);
    let ai_60: Make = || direct_with(120, 60, Upscale::Neural, |_| ());
    for (name, make, phases) in [
        ("smooth", smooth, 9),
        ("own", own, 9),
        ("own 60", own_60, 9),
        ("direct", direct, 9),
        ("ai", ai, 9),
        ("ai 60", ai_60, 9),
    ] {
        let (mut stood, mut other) = (0.0_f64, 0.0_f64);
        for phase in 0..phases {
            let mut sim = make();
            let pause_ms = [0, 20, 40][phase % 3];
            // The app hears of it a little before or after.
            let heard = [-0.05, 0.0, 0.05][phase / 3 % 3];
            let at = 2.5 + phase as f64 / phases as f64 / 30.0;
            for (at, hz) in [(at, 60), (at + 2.0, 120)] {
                if heard < 0.0 {
                    sim.run(at + heard);
                    sim.tell_display(at + heard, hz);
                }
                sim.run(at);
                sim.change_display(at, hz, pause_ms * MS);
                if heard >= 0.0 {
                    sim.run(at + heard);
                    sim.tell_display(at + heard, hz);
                }
            }
            sim.run(9.0);
            sim.assert_in_order();
            stood = stood.max(sim.longest_ms(1.5, 9.0) - pause_ms as f64);
            // Images, real frames and their delay in a second, before and after.
            let second = |from: f64| {
                let ns = |s: f64| START + (s * 1e9) as u64;
                let shown = sim.shown.iter();
                let these = shown.filter(|s| (ns(from)..ns(from + 1.0)).contains(&s.seen_ns));
                let (images, real): (Vec<&Shown>, Vec<&Shown>) = these.partition(|s| s.generated);
                let mut delays: Vec<_> = real.iter().map(|s| s.delay_ns()).collect();
                delays.sort_unstable();
                let delay_ms = delays[delays.len() / 2] as f64 / 1e6;
                (images.len(), real.len(), delay_ms)
            };
            let (before, after) = (second(1.5), second(7.5));
            other = other.max((after.2 - before.2).abs());
            let as_many = after.0 + 2 >= before.0 && after.1 + 2 >= before.1;
            assert!(as_many, "{name}, {phase}: {before:?} {after:?}");
        }
        println!(
            "probe display {name}: stands {stood:.0} ms, delay {other:.1} ms other than before"
        );
        assert!(stood < 170.0, "{name}: {stood:.0} ms");
        // The refreshes come at other moments than before.
        assert!(other < 9.0, "{name}: {other:.1} ms");
    }
}

/// The display takes no image at one refresh in 2.6 s at 120 Hz.
fn hiccups(refresh: u64) -> bool {
    refresh % 311 != 7
}

#[test]
fn without_delay_no_image_waits_behind_another() {
    // Refreshes and frames per second. As many frames as refreshes is the case in which one that waits does so for good.
    let cases = [
        (60, 60.0),
        (60, 59.94),
        (60, 60.06),
        (60, 55.0),
        (60, 119.88),
        (120, 60.0),
        (120, 59.94),
        (120, 55.0),
        (120, 119.88),
        (120, 120.12),
    ];
    for (hz, fps) in cases {
        for way in [0, 1] {
            if way == 0 && (fps == hz as f64 || fps > 1.1 * hz as f64) {
                // With something new for every refresh nothing shows that the display is faster than usual.
                continue;
            }
            for offset in [0.1, 0.4, 0.9] {
                if hz as f64 % fps != 0.0 && offset != 0.4 {
                    // They drift through all of them.
                    continue;
                }
                let mut sim = direct(hz, fps);
                if fps > 90.0 {
                    // The game has no more than 60.
                    sim.game = Box::new(|i| i / 2);
                }
                sim.offset = offset;
                sim.screen.way = Box::new(move |_| way);
                sim.takes = Box::new(hiccups);
                sim.run(32.0);
                let what = format!("{fps} on {hz} Hz, way {way}, {offset}");
                let (p50, p95, middle, most) = sim.waited(2.0, 32.0);
                assert!(p50 == 0 && p95 <= 1, "{what}: {p50} {p95}");
                // The display takes an image within a refresh, plus what drawing takes. Most take less, unless all frames
                // come at the same bad moment between two refreshes.
                let way = way as f64;
                let drawing = (WAKE + DRAW + CUT_OFF) as f64 * hz as f64 / S as f64;
                let moves = hz as f64 % fps != 0.0;
                let within = if moves { 1.0 } else { 1.0 + drawing };
                assert!(middle < way + within, "{what}: {middle}");
                assert!(most < way + 1.5, "{what}: {most}");
                let most_refreshes = most;
                sim.assert_in_order();
                // Two for each hiccup: the one at which nothing new is seen, and the one that makes up for the delay. And
                // some when frames begin to come after another refresh than before.
                let hiccups = 30 * hz / 311 + 1;
                let most = fps.min(hz as f64) * 30.0;
                let shown = sim.between(2.0, 32.0).len() as f64;
                let lost = most - shown;
                println!("{what}: {middle:.2} and {most_refreshes:.2} refreshes, {lost:.0} lost");
                assert!(lost <= 2.0 * hiccups as f64 + 6.0, "{what}: {lost} lost");
            }
        }
    }
}

#[test]
fn without_delay_what_waited_is_made_up_for() {
    let mut sim = direct(60, 60.0);
    sim.offset = 0.6;
    // The compositor needs a refresh more for a second, and is late once.
    sim.screen.way = Box::new(|i| if (600..660).contains(&i) { 2 } else { 1 });
    sim.takes = Box::new(|i| i != 1_200);
    sim.run(30.0);
    for (from, to) in [(2.0, 10.0), (11.5, 20.0), (20.5, 30.0)] {
        let (_, _, middle, most) = sim.waited(from, to);
        assert!(most < 1.6, "{from} to {to}: {middle} {most}");
        let shown = sim.between(from, to).len();
        assert_count(shown, ((to - from) * 60.0) as usize, "frames");
    }
}

/// Refreshes from one image to the next, counted.
fn gaps(shown: &[Shown]) -> [usize; 5] {
    let mut gaps = [0; 5];
    for w in shown.windows(2) {
        gaps[(w[1].refresh - w[0].refresh).min(4) as usize] += 1;
    }
    gaps
}

/// While macOS and the display thread find their pace at the start, the governor leaves the number of images alone. It took
/// them away for five seconds, or not, depending on where the first frame fell.
#[test]
fn a_screen_that_is_slow_at_first_costs_no_images_later() {
    // The way is a refresh longer. The answer to that is an image at every second refresh.
    for offset in [0.1, 0.3, 0.5, 0.7, 0.9] {
        let mut sim = like_a_card(30, OutputFps::F120, |_| ());
        sim.offset = offset;
        sim.screen.way = Box::new(|_| 2);
        sim.run(5.9);
        let (shown, gap) = (sim.between(2.9, 5.9).len(), sim.longest_gap(2.9, 5.9));
        println!("probe longer way from the start, {offset}: {shown} images, longest gap {gap}");
        assert_count(shown, 180, "images");
        assert!(gap <= 4, "{offset}: {gap}");
        let slow = sim.shared.engine().generation.governor.slow();
        assert_eq!(slow, None, "{offset}");
    }
    // The compositor takes three images in five refreshes, for 2.5 s.
    for (fps, output) in [(60, OutputFps::F120), (30, OutputFps::F60)] {
        let mut sim = like_a_card(fps, output, |_| ());
        sim.takes = Box::new(|i| i >= 300 || i % 5 > 1);
        sim.run(8.0);
        let images = [(3.0, 5.0), (5.0, 8.0)].map(|(from, to)| sim.generated(from, to));
        println!("probe slow for 2.5 s, {fps} to {output:?}: generated {images:.2?}");
        assert!(images.iter().all(|share| *share > 0.45), "{images:?}");
        sim.assert_in_order();
    }
}

/// An image at every second refresh is all that Apple's engine makes of 30 fps, and all there is of 60 fps as they are.
#[test]
fn a_screen_is_only_called_slow_when_that_costs_images() {
    let mut sims = [
        (like_a_card(30, OutputFps::F120, |_| ()), true),
        (with_apple(30, OutputFps::F120, |_| ()), false),
        (with_apple(60, OutputFps::F120, |_| ()), false),
    ];
    for (i, (sim, slow)) in sims.iter_mut().enumerate() {
        sim.loaded_ns = START;
        sim.screen.way = Box::new(|_| 2);
        sim.run(5.0);
        assert_eq!(sim.degraded(), *slow, "{i}");
    }
}

#[test]
fn with_a_longer_way_to_the_screen_images_are_fewer_and_even() {
    for (fps, output, offset) in [
        (30, OutputFps::F120, 0.3),
        (30, OutputFps::F120, 0.9),
        (30, OutputFps::F60, 0.3),
        (60, OutputFps::F120, 0.3),
    ] {
        for ways in [[1, 2, 1], [2, 1, 2]] {
            if ways[0] == 2 && (fps, offset) != (30, 0.3) {
                continue;
            }
            let mut sim = like_a_card(fps, output, |_| ());
            sim.offset = offset;
            sim.screen.way = Box::new(move |i| ways[(i / 2400).min(2) as usize]);
            sim.run(60.0);
            sim.assert_in_order();
            for (part, way) in ways.into_iter().enumerate() {
                let from = part as f64 * 20.0;
                let shown = sim.between(from + 5.0, from + 20.0);
                let what = format!(
                    "{fps} to {output:?}, {offset}, {ways:?}, {part}: {} {:?}",
                    shown.len(),
                    gaps(shown)
                );
                println!("probe longer way: {what}");
                if way == 1 && output == OutputFps::F120 {
                    assert_count(shown.len(), 1800, &what);
                    assert!(gaps(shown)[1] >= 1780, "{what}");
                    continue;
                }
                // Three images on the way are tried again twice meanwhile, with 80 per second for less than a second.
                assert!((897..=935).contains(&shown.len()), "{what}");
                // At 60 fps they are the frames themselves, without delay, which come unevenly.
                let even = if fps == 30 { 860 } else { 730 };
                assert!(gaps(shown)[2] >= even, "{what}");
                assert_eq!(sim.shared.meter().totals.ways[0], 0);
            }
            // And changes within a second of the display.
            for change in [20.0, 40.0] {
                let gap = sim.longest_gap(change - 0.5, change + 3.0);
                assert!(gap <= 4, "{fps} to {output:?}, {ways:?}: {gap}");
            }
        }
    }
}

/// The display as it was measured in December 2026, with a hiccup every few seconds.
#[test]
fn three_images_on_the_way_keep_up_with_the_display() {
    for fps in [30, 60] {
        let run = |settles: Option<u32>, frees_early: bool| {
            let mut sim = like_a_card(fps, OutputFps::F120, |_| ());
            sim.screen.settles = settles;
            sim.screen.frees_early = frees_early;
            sim.takes = Box::new(hiccups);
            sim.run(35.0);
            sim.assert_in_order();
            sim
        };
        let mut calm = like_a_card(fps, OutputFps::F120, |_| ());
        calm.run(20.0);
        let calm = calm.delay(5.0, 20.0);
        // A hiccup leaves an image waiting behind another one, but not for long.
        let usual = run(None, false);
        let delay = usual.delay(5.0, 35.0);
        assert!(delay.0 < calm.0 + 2.0, "{fps}: {delay:?}, calm {calm:?}");
        for settles in [4, 8, 30] {
            let sim = run(Some(settles), true);
            let (shown, delay) = (sim.between(5.0, 35.0), sim.delay(5.0, 35.0));
            let rate = shown.len() as f64 / 30.0;
            let what = format!(
                "{fps}, {settles}: {rate:.1}, {:?}, {delay:.1?}",
                gaps(shown)
            );
            println!("{what}, calm {calm:.1?}");
            assert!(rate > 118.0, "{what}");
            assert!(delay.0 < calm.0 + 2.0, "{what}, calm {calm:?}");
        }
        // If a drawable is free only when the next image is seen, three are too few for the longer way, and an even 60
        // is all there is. That is found out in the first half minute, and tried again ever less often.
        let mut sim = run(Some(8), false);
        sim.run(60.0);
        let (shown, delay) = (sim.between(5.0, 60.0), sim.delay(5.0, 60.0));
        let what = format!("{fps}: {:?}, {delay:.1?}, calm {calm:.1?}", gaps(shown));
        assert!(gaps(shown)[2] as f64 > 0.84 * shown.len() as f64, "{what}");
        assert!(delay.0 < calm.0 + 2.0, "{what}");
    }
}

/// Apple's engine at 1080p, as measured from the later frame of a pair to the finished image between them: p50
/// 27 to 31 ms, p95 31 to 33.
fn apple() -> impl Fn(u64) -> Cost {
    const MS: [f64; 16] = [
        28.1, 29.3, 27.4, 30.2, 28.8, 27.9, 31.4, 29.0, 28.3, 30.8, 27.1, 29.6, 28.5, 32.6, 29.9,
        28.0,
    ];
    move |begun| (MS[(begun / 7_000_003 % 16) as usize], 4.0)
}

fn with_apple(fps: u32, output: OutputFps, change: impl FnOnce(&mut Settings)) -> Simulation {
    let mut sim = like_a_card(fps, output, change);
    sim.shared.engine().generation.engine = FrameGenEngine::Apple;
    sim.cost = Box::new(apple());
    sim.loaded_ns = START + 4 * S;
    sim
}

/// As it was with the card: an image takes a little longer than there is from one pair to the next. Every second one is ready, and
/// all frames are delayed for that.
#[test]
fn a_generator_that_never_keeps_up_is_given_up_within_a_second() {
    // Between the tries it is as in Direct.
    let direct = [0, 1].map(|reserve| {
        let mut sim = like_a_card(30, OutputFps::F120, |s| {
            (s.mode, s.reserve) = (FrameGenMode::Direct, reserve);
        });
        sim.run(33.0);
        sim.delay(20.0, 33.0)
    });
    for (auto, guard, reserve) in [
        (false, true, 1),
        (false, false, 0),
        (true, true, 1),
        (true, false, 0),
    ] {
        for ms in [36, 38, 40] {
            if ms != 38 && (auto, guard) != (true, true) {
                continue;
            }
            let mut sim = with_apple(30, OutputFps::F120, |s| {
                s.auto_degrade = auto;
                s.stutter_guard = guard;
                s.reserve = reserve;
            });
            sim.cost = Box::new(move |_| (f64::from(ms), 4.0));
            // From when to when frames are delayed for images.
            let mut delayed: Vec<(f64, f64)> = Vec::new();
            let mut told = 0;
            for tick in 0..40 * 20 {
                let now = f64::from(tick) / 20.0;
                sim.run(now);
                let engine = sim.shared.engine();
                let waits = engine.scheduled && engine.factor > 1;
                drop(engine);
                match delayed.last_mut() {
                    Some((_, end)) if waits && now - *end < 0.06 => *end = now,
                    _ if waits => delayed.push((now, now)),
                    _ => told += u32::from(sim.shared.condition().degraded == Some(Slow::Gpu)),
                }
            }
            sim.assert_in_order();
            let totals = sim.shared.meter().totals;
            let gap = sim.longest_gap(5.0, 40.0);
            let what = format!(
                "{ms} ms, auto {auto}, guard {guard}, reserve {reserve}: delayed at {delayed:.2?}, {} planned and {} unready, longest gap {gap}, told for {:.1} s",
                totals.planned,
                totals.unready,
                f64::from(told) / 20.0
            );
            println!("probe never keeps up {what}");
            assert!(delayed.iter().all(|(from, to)| to - from <= 1.0), "{what}");
            // At second 4, 9, 17, 34.
            assert!(delayed.len() <= 5, "{what}");
            assert!(told >= 30 * 20, "{what}");
            let (calm, usual) = (sim.delay(20.0, 33.0), direct[usize::from(reserve)]);
            println!("probe never keeps up, between: {calm:.1?} and {usual:.1?}");
            assert!(
                calm.0 < usual.0 + 1.0 && calm.1 < usual.1 + 1.0,
                "{calm:?} and {usual:?}, {what}"
            );
        }
    }
}

/// For a moment the display takes only one refresh in four, as when another app goes to fullscreen. Apple's engine has no fewer
/// images to make, and without any of them there is no reason to be late.
#[test]
fn a_screen_that_is_slow_for_a_moment_costs_no_delay_without_images() {
    for slow_s in [1.5, 4.0] {
        let mut sim = with_apple(30, OutputFps::F120, |_| ());
        sim.loaded_ns = START;
        let slow = move |refresh: u64| {
            refresh >= 5 * HZ && ((refresh % (20 * HZ)) as f64) < slow_s * HZ as f64
        };
        sim.takes = Box::new(move |refresh| !slow(refresh) || refresh.is_multiple_of(4));
        let mut told = Vec::new();
        for tick in 0..56 * 20 {
            sim.run(f64::from(tick) / 20.0);
            told.extend(sim.shared.condition().degraded);
        }
        sim.assert_in_order();
        for event in 1..3 {
            let begins = 20.0 * f64::from(event);
            // While it is slow it takes up to two seconds to find that out.
            let (over, late) = (begins + slow_s, (begins + 2.5).max(begins + slow_s));
            let vain = sim.in_vain(late, begins + 15.0);
            let images = sim.generated(over + 6.0, begins + 15.0);
            println!(
                "probe slow for {slow_s} s at {begins}: {vain:.2} s in vain, generated {images:.2}"
            );
            // Four steps, one in four frames of the game.
            assert!(vain < 0.6, "{slow_s}, {begins}: {vain:.2}");
            assert!(
                (images - 0.5).abs() < 0.02,
                "{slow_s}, {begins}: {images:.2}"
            );
        }
        assert!(
            told.iter().all(|slow| *slow == Slow::Screen),
            "the Mac is not busy"
        );
        assert_eq!(
            told.is_empty(),
            slow_s < 2.0,
            "nothing is told of what is over"
        );
    }
}

/// Something is wrong for good, and each new session begins well. Every try delays all frames for a moment.
#[test]
fn an_engine_that_fails_again_and_again_is_tried_ever_less_often() {
    let mut sim = with_apple(30, OutputFps::F120, |_| ());
    sim.loaded_ns = START;
    sim.run(3.0);
    let from = sim.shared.engine().count as f64;
    // Every third pair works, which is not enough.
    sim.verdict = Box::new(move |moment| {
        if moment < from || moment as u64 % 90 < 2 {
            Verdict::Ready
        } else {
            Verdict::Failed(crate::MediaError::Timeout("test"))
        }
    });
    sim.run(35.0);
    sim.assert_in_order();
    let tries = |sim: &Simulation| {
        let prepared = |(_, did): &&(u64, Did)| matches!(did, Did::Prepare(_));
        let tries = sim.did.iter().filter(prepared);
        tries.map(|(at, _)| (at - START) / MS).collect::<Vec<_>>()
    };
    let (made, vain) = (tries(&sim), sim.in_vain(3.0, 35.0));
    println!("probe fails for good: tried at {made:?} ms, {vain:.2} s in vain");
    // After 5 s and after ten more. If it never took longer there were seven.
    assert_eq!(made.len(), 3, "{made:?}");
    // As soon as it works again it is used.
    sim.verdict = Box::new(|_| Verdict::Ready);
    sim.run(60.0);
    let made = tries(&sim);
    assert!(made.len() == 4 && made[3] - made[2] > 20_000, "{made:?}");
    assert!(sim.generated(50.0, 60.0) > 0.45);
}

/// 30 fps become 60, each image for two refreshes of a 120 Hz display.
#[test]
fn apple_makes_an_even_60_of_30() {
    for output in [OutputFps::F120, OutputFps::F60] {
        // Two refreshes for the image, four to make it, half a one until the next refresh, and one and a quarter
        // until it is seen. Room for stutter is two more.
        for (guard, refreshes) in [(false, 7.75), (true, 9.75)] {
            let mut sim = with_apple(30, output, |s| s.stutter_guard = guard);
            sim.run(4.0);
            // It loads meanwhile: frames pass without delay, and nothing is said to be wrong.
            let loading = sim.delay(1.5, 4.0);
            assert!(loading.1 < 25.0, "{loading:?}");
            assert_eq!(sim.shared.condition(), Condition::default());
            assert_eq!(sim.generated(0.0, 4.0), 0.0);
            sim.run(36.0);
            sim.assert_in_order();
            let shown = sim.between(6.0, 36.0);
            let (gaps, delay) = (gaps(shown), sim.delay(6.0, 36.0));
            let totals = sim.shared.meter().totals;
            let what = format!("to {output:?}, guard {guard}: {gaps:?}, delay {delay:.1?}");
            println!(
                "probe apple {what}, unready {} of {}",
                totals.unready, totals.planned
            );
            assert_count(shown.len(), 30 * 60, &what);
            assert!(gaps[2] * 100 >= shown.len() * 99, "{what}");
            assert!(totals.unready * 100 <= totals.planned, "{what}");
            let usual_ms = refreshes * 1000.0 / 120.0;
            assert!(
                delay.0 < usual_ms + 1.5 && delay.1 < usual_ms + 5.0,
                "{what}"
            );
            assert!((0.45..0.55).contains(&sim.generated(6.0, 36.0)), "{what}");
            assert_eq!(sim.prepared().len(), 1);
        }
    }
}

/// A pair of a game with 60 fps has 16.7 ms, and an image takes 28. So there are only its frames, evenly and without
/// delay, and no generator that takes time and memory.
#[test]
fn a_game_too_fast_for_apple_is_shown_as_it_is() {
    for fps in [40, 60] {
        let mut direct = like_a_card(fps, OutputFps::F120, |s| s.mode = FrameGenMode::Direct);
        direct.run(20.0);
        let mut sim = with_apple(fps, OutputFps::F120, |_| ());
        sim.run(20.0);
        let (delay, direct) = (sim.delay(5.0, 20.0), direct.delay(5.0, 20.0));
        assert!(
            (delay.0 - direct.0).abs() < 0.5,
            "{fps}: {delay:?}, Direct {direct:?}"
        );
        assert!(
            (delay.1 - direct.1).abs() < 0.5,
            "{fps}: {delay:?}, Direct {direct:?}"
        );
        assert_eq!(sim.generated(0.0, 20.0), 0.0);
        assert!(sim.prepared().is_empty());
        assert_eq!(sim.shared.condition(), Condition::default());
    }
}

/// Whatever the generator does, real frames come when they should.
#[test]
fn a_late_apple_never_holds_up_a_real_frame() {
    // Now and then it takes three times as long, and from second 20 on it never keeps up, as it is in 4K or while
    // something else needs the Neural Engine.
    for auto in [true, false] {
        let mut sim = with_apple(30, OutputFps::F120, |s| {
            s.auto_degrade = auto;
            s.stutter_guard = false;
        });
        let usual = apple();
        sim.cost = Box::new(move |ns| {
            let (first, next) = usual(ns);
            let hitch = (ns / (S / 30)).is_multiple_of(50);
            let slow = ns > START + 20 * S;
            (
                first
                    * if slow {
                        1.7
                    } else if hitch {
                        3.0
                    } else {
                        1.0
                    },
                next,
            )
        });
        sim.run(60.0);
        sim.assert_in_order();
        for (from, to) in [(6.0, 20.0), (20.0, 60.0)] {
            let real: Vec<_> = sim
                .between(from, to)
                .iter()
                .filter(|s| !s.generated)
                .collect();
            let gaps = gaps(&real.iter().map(|s| **s).collect::<Vec<_>>());
            let steady = real
                .windows(2)
                .filter(|w| w[1].refresh - w[0].refresh == 4)
                .count();
            let what = format!(
                "{auto}, {from}: {} real, {steady} steady, {gaps:?}, delay {:.1?}",
                real.len(),
                sim.delay(from, to)
            );
            println!(
                "probe apple late {what}, generated {:.2}",
                sim.generated(from, to)
            );
            if from < 20.0 {
                assert_count(real.len(), 420, &what);
                assert!(steady * 100 >= real.len() * 97, "{what}");
            } else {
                // Without delay repeated frames are shown as well.
                assert!(real.len() >= 1199, "{what}");
                let gap = sim.longest_gap(from, to);
                assert!(gap <= 8, "{what}: {gap}");
            }
        }
        // Without images there is nothing to wait for.
        let end = sim.delay(45.0, 60.0);
        assert!(end.0 < 25.0, "{auto}: {end:?}");
    }
}

/// Another margin of the picture means another engine.
#[test]
fn while_apple_loads_again_frames_go_on_without_delay() {
    let mut sim = with_apple(30, OutputFps::F120, |_| ());
    sim.verdict = Box::new(|moment| {
        if (400.0..401.0).contains(&moment) {
            Verdict::Loading
        } else {
            Verdict::Ready
        }
    });
    sim.run(9.0);
    sim.loaded_ns = START + 14 * S;
    sim.run(30.0);
    sim.assert_in_order();
    assert!(sim.generated(6.0, 9.0) > 0.45);
    assert!(sim.delay(9.0, 9.1).0 > 60.0);
    let loading = sim.delay(11.0, 14.0);
    assert!(loading.1 < 25.0, "{loading:?}");
    assert!((0.45..0.55).contains(&sim.generated(15.0, 30.0)));
    assert_eq!(sim.prepared().len(), 1);
    let gap = sim.longest_gap(8.0, 30.0);
    assert!(gap <= 10, "{gap}");
}

/// In ten minutes of play without delay it crept from 31.6 to 40 ms. The display ran at 60 Hz then, for nothing
/// kept it at 120. What makes it creep is what the display does not take, so there is ten times as much of that here.
#[test]
fn without_delay_nothing_creeps() {
    for hz in [120, 60] {
        let mut sim = direct(hz, 60_000.0 / 1001.0);
        sim.takes = Box::new(|refresh| refresh % 31 != 7);
        sim.run(60.0);
        // The 59.94 frames per second drift past the refreshes, and after so long they are where they were.
        let (from, to) = DRIFT;
        let parts = [0.0, 1.0, 2.0].map(|part| {
            let later = part * (to - from);
            sim.delay(from + later, to + later)
        });
        println!("probe creeping at {hz} Hz {parts:.1?}");
        let (first, last) = (parts[0], parts[2]);
        assert!((first.0 - last.0).abs() < 0.5, "{parts:?}");
        assert!((first.1 - last.1).abs() < 0.5, "{parts:?}");
    }
}

/// Neural from 1080p to 3600x2026 as measured: p50 10.4 ms, p95 15.1.
fn neural(now: u64) -> u64 {
    const MS: [u64; 10] = [104, 96, 101, 118, 99, 151, 108, 103, 97, 126];
    MS[(now / 1_000_003 % 10) as usize] * 100_000
}

fn with_neural(mut sim: Simulation, upscale: Upscale) -> Simulation {
    sim.set(|s| s.upscale = upscale);
    sim.shared.engine().window = (1280, 720);
    sim.neural = Box::new(neural);
    sim
}

/// Direct with a 59.94 Hz signal and a hiccup of the compositor every few seconds.
fn direct_with(hz: u64, fps: u64, upscale: Upscale, change: impl Fn(&mut Settings)) -> Simulation {
    let mut sim = direct(hz, 60_000.0 / 1001.0);
    sim.game = Box::new(move |i| i * fps / 60);
    sim.takes = Box::new(hiccups);
    sim.set(change);
    with_neural(sim, upscale)
}

/// Where in a refresh frames of 59.94 come goes round once in 8.3 s, and with it how long they wait for theirs. So delays can be
/// compared over whole rounds only: the same steady game has 65.8 ms from second 5 to 10 and 63.1 from 43 to 50.
const ROUND: f64 = 1.0 / 0.12;

impl Simulation {
    /// When the screen changes between plain and enlarged pictures, in seconds. That is what is seen as flicker.
    fn changes_of_sharpness(&self) -> Vec<f64> {
        let changes = self.seen.windows(2).filter(|w| w[0].1 != w[1].1);
        changes
            .map(|w| w[1].0 as f64 / self.screen.hz as f64)
            .collect()
    }

    /// Runs on until `seconds`. Whatever the panel says at the end of each second is what the screen shows then.
    fn run_and_ask(&mut self, from: u32, seconds: u32) {
        for second in from + 1..=seconds {
            self.run(second.into());
            let stats = self.stats_at(second.into());
            // What was handed over is seen up to three refreshes later.
            let on_screen = START + u64::from(second) * S;
            let seen = self.seen.iter().rev();
            let last = seen
                .clone()
                .find(|(at, _)| self.screen.at(*at) <= on_screen);
            assert_eq!(
                stats.upscale.is_some(),
                last.is_some_and(|(_, enlarged)| *enlarged),
                "second {second}"
            );
        }
    }

    fn stats_at(&self, seconds: f64) -> Stats {
        let now = START + (seconds * 1e9) as u64;
        self.shared.meter().snapshot(now).stats()
    }
}

/// Every frame waits for it, so that all pictures are equally sharp.
#[test]
fn with_neural_every_picture_is_enlarged() {
    for (hz, fps, reserve) in [
        (120, 60, 0),
        (120, 30, 0),
        (60, 60, 0),
        (60, 30, 0),
        (120, 60, 1),
    ] {
        let (from, to) = DRIFT;
        let run = |upscale| {
            let mut sim = direct_with(hz, fps, upscale, |s| s.reserve = reserve);
            sim.run_and_ask(0, 22);
            sim.assert_in_order();
            sim
        };
        let (without, sim) = (run(Upscale::Off), run(Upscale::Neural));
        let (before, after) = (without.delay(from, to), sim.delay(from, to));
        let gaps = |sim: &Simulation| gaps(sim.between(from, to));
        let lost = |sim: &Simulation| sim.stats_at(22.0).lost_pct;
        let changes = sim.changes_of_sharpness();
        let what = format!(
            "{fps} on {hz}, reserve {reserve}: delay {before:.1?} to {after:.1?}, gaps {:?} to {:?}, lost {:.2} to {:.2} %, sharpness changes at {changes:.2?}, waits {:.1} ms, {:.0} enlarged a second",
            gaps(&without),
            gaps(&sim),
            lost(&without),
            lost(&sim),
            sim.shared.engine().enlarge.waits_ns() as f64 / 1e6,
            sim.enlarged as f64 / 22.0
        );
        println!("probe neural {what}");
        // Once, when it is ready.
        assert!(changes.len() == 1 && changes[0] < 1.0, "{what}");
        assert_eq!(sim.enlarged_part(1.0, 22.0), 1.0, "{what}");
        assert!(without.changes_of_sharpness().is_empty(), "{what}");
    }
}

/// On the card no repeat is the same to the last bit. AI enlarged every one of them again, which it has no time for at 2K.
#[test]
fn a_repeat_with_grain_is_not_enlarged_again() {
    // 2K as measured: p50 15.3 ms, p95 17.
    let at_2k = |now: u64| {
        if (now / 1_000_003).is_multiple_of(20) {
            17 * MS
        } else {
            15 * MS
        }
    };
    type Takes = fn(u64) -> u64;
    for (size, takes) in [("1080p", neural as Takes), ("2K", at_2k)] {
        let run = |upscale| {
            let mut sim = direct_with(120, 30, upscale, |_| ());
            sim.grain = true;
            sim.neural = Box::new(takes);
            sim.run_and_ask(0, 5);
            let before = sim.enlarged;
            sim.run_and_ask(5, 30);
            sim.assert_in_order();
            let a_second = (sim.enlarged - before) as f64 / 25.0;
            (sim, a_second)
        };
        let ((without, _), (sim, a_second)) = (run(Upscale::Off), run(Upscale::Neural));
        let changes = sim.changes_of_sharpness();
        let waits_ms = sim.shared.engine().enlarge.waits_ns() as f64 / 1e6;
        println!(
            "probe grain {size}: {a_second:.1} enlarged a second, sharpness changes at {changes:.2?}, waits {waits_ms:.1} ms, delay {:.1?} to {:.1?}",
            without.delay(5.0, 30.0),
            sim.delay(5.0, 30.0)
        );
        assert_eq!(sim.stats_at(30.0).content, ContentRate::F30);
        assert!(a_second < 31.0, "{size}: {a_second}");
        assert_eq!(changes.len(), 1, "{size}: {changes:.2?}");
        assert_eq!(sim.enlarged_part(1.0, 30.0), 1.0, "{size}");
    }
}

/// If it does not keep up it goes off as a whole, and is tried again ever less often.
#[test]
fn neural_that_does_not_keep_up_goes_off_as_a_whole() {
    let plain = [120, 60].map(|hz| {
        let mut sim = direct_with(hz, 60, Upscale::Off, |_| ());
        sim.run(60.0);
        sim
    });
    for (hz, takes_ms) in [(120, 17), (60, 17), (120, 25), (120, 60), (120, 100_000)] {
        let without = &plain[usize::from(hz == 60)];
        let mut sim = direct_with(hz, 60, Upscale::Neural, |_| ());
        sim.neural = Box::new(move |_| takes_ms * MS);
        sim.run_and_ask(0, 60);
        sim.assert_in_order();
        let changes = sim.changes_of_sharpness();
        let gap = sim.longest_gap(1.0, 60.0);
        let (before, after) = (without.delay(5.0, 60.0), sim.delay(5.0, 60.0));
        let slow = sim
            .shared
            .engine()
            .enlarge
            .is_beyond_this_mac(START + 60 * S);
        let what = format!(
            "{takes_ms} ms on {hz}: sharpness changes at {changes:.2?}, longest gap {gap} (without {}), delay {before:.1?} to {after:.1?}, replaced {} to {}",
            without.longest_gap(1.0, 60.0),
            without.shared.meter().totals.replaced,
            sim.shared.meter().totals.replaced
        );
        println!("probe neural too slow {what}");
        // On and off again at the start, after 4 s, 8, 16 and 32 at most.
        assert!(changes.len() <= 10, "{what}");
        assert!(sim.enlarged_part(0.0, 60.0) < 0.05, "{what}");
        assert!(after.0 < before.0 + 0.5, "{what}");
        assert!(slow, "the panel has to say why, {what}");
    }
}

/// A moment without it is no reason to change how the picture looks.
#[test]
fn neural_stays_on_through_a_hitch() {
    let mut sim = direct_with(120, 60, Upscale::Neural, |_| ());
    // Every 5 s it takes 50 ms once.
    sim.neural = Box::new(|now| {
        let hitch = (now - START) / (17 * MS) % 294 == 293;
        if hitch { 50 * MS } else { neural(now) }
    });
    sim.run_and_ask(0, 60);
    let changes = sim.changes_of_sharpness();
    let gap = sim.longest_gap(2.0, 60.0);
    println!("probe neural hitch: sharpness changes at {changes:.2?}, longest gap {gap}");
    assert_eq!(changes.len(), 1);
    assert!(gap <= 10, "{gap}");
}

#[test]
fn off_lets_go_of_what_enlarges() {
    let mut sim = direct_with(120, 60, Upscale::Off, |_| ());
    sim.run_and_ask(0, 3);
    assert_eq!(sim.upscalers, 0);
    sim.set(|s| s.upscale = Upscale::Neural);
    sim.run_and_ask(3, 6);
    assert_eq!((sim.upscalers, sim.enlarging_for.is_some()), (1, true));
    assert_eq!(sim.enlarged_part(4.0, 6.0), 1.0);
    sim.set(|s| s.upscale = Upscale::Off);
    sim.run_and_ask(6, 8);
    assert!(sim.enlarging_for.is_none());
    assert_eq!(sim.enlarged_part(6.5, 8.0), 0.0);
    assert_eq!(sim.changes_of_sharpness().len(), 2);
}

/// Smooth with Apple's engine, which is there from the start, and frames that are enlarged in so many milliseconds. The motion
/// is known after 11 ms, as measured with frames of 1440p.
fn smooth_with(output: OutputFps, upscale: Upscale, takes_ms: u64) -> Simulation {
    let mut sim = with_neural(with_apple(30, output, |_| ()), upscale);
    (sim.loaded_ns, sim.motion_ns) = (START, 11 * MS);
    sim.neural = Box::new(move |_| takes_ms * MS);
    sim
}

/// Each real frame is enlarged once, while it waits for its turn, and the image between two of them is as large as they are. So
/// all pictures are equally sharp, and nothing comes later for it as long as that takes less time than the search for the motion.
#[test]
fn in_smooth_every_picture_is_enlarged_and_none_waits_for_it() {
    for (upscale, takes_ms) in [
        (Upscale::Cepat, 2),
        (Upscale::Neural, 4),
        (Upscale::Neural, 10),
    ] {
        for output in [OutputFps::F60, OutputFps::F120] {
            let run = |upscale| {
                let mut sim = smooth_with(output, upscale, takes_ms);
                sim.run_and_ask(0, 30);
                sim.assert_in_order();
                sim
            };
            let (without, sim) = (run(Upscale::Off), run(upscale));
            let (before, after) = (without.delay(5.0, 30.0), sim.delay(5.0, 30.0));
            let made = [&without, &sim].map(|sim| sim.generated(5.0, 30.0));
            let changes = sim.changes_of_sharpness();
            let what = format!(
                "{upscale:?}, {takes_ms} ms, {output:?}: delay {before:.1?} to {after:.1?}, generated {made:.3?}, gaps {} to {}, sharpness changes at {changes:.2?}, {} enlarged, waits {:.1} ms",
                without.longest_gap(2.0, 30.0),
                sim.longest_gap(2.0, 30.0),
                sim.enlarged,
                sim.shared.engine().enlarge.waits_ns() as f64 / 1e6,
            );
            println!("probe large {what}");
            assert!(changes.len() == 1 && changes[0] < 1.0, "{what}");
            assert_eq!(sim.enlarged_part(1.0, 30.0), 1.0, "{what}");
            assert!(
                (after.0 - before.0).abs() < 0.5 && after.1 < before.1 + 0.5,
                "{what}"
            );
            assert!((made[1] - made[0]).abs() < 0.005, "{what}");
            // 29.97 a second, and those before there are images once for each time that the signal shows them at most.
            let first = sim.shown.iter().find(|s| s.generated).unwrap();
            let plain = (first.seen_ns - START) as f64 / 1e9;
            let most = 30.0 * (30.0 - plain) + 60.0 * plain;
            assert!(sim.enlarged as f64 <= most, "{what}, at most {most:.1}");
            // They are drawn as they are, so nothing has to be begun sooner.
            assert_eq!(sim.shared.meter().ahead_ns, LATCH_NS, "{what}");
        }
    }
}

/// Nothing of an image is made before its frames are large. If that takes longer than the search for the motion beside it, all
/// images come that much later, and the delay is that much longer. But none is missing for it, wherever in a refresh the frames
/// come, which goes round once in 8.3 s, and also not if the user switches it on while playing.
#[test]
fn images_that_wait_for_their_frames_come_that_much_later_and_none_is_missing() {
    let run = |motion_ms: u64, takes_ms, from_s: u32| {
        let mut sim = smooth_with(OutputFps::F60, Upscale::Neural, takes_ms);
        sim.motion_ns = motion_ms * MS;
        if from_s > 0 {
            sim.set(|s| s.upscale = Upscale::Off);
            sim.run_and_ask(0, from_s);
            sim.set(|s| s.upscale = Upscale::Neural);
        }
        sim.run_and_ask(from_s, 36);
        sim.assert_in_order();
        sim
    };
    // It is not switched on before the end.
    let before = run(11, 13, 36).delay(11.0, 36.0).0;
    for (motion_ms, takes_ms, from_s) in [
        (11, 13, 10),
        (11, 15, 10),
        (11, 20, 10),
        (14, 13, 10),
        (14, 15, 10),
        (14, 20, 10),
        (11, 20, 0),
        (14, 20, 0),
    ] {
        let sim = run(motion_ms, takes_ms, from_s);
        // The first round after it was switched on, in which the time that it needs is learned, and those after that.
        let rounds: Vec<f64> = (0..3)
            .map(|i| 11.0 + f64::from(i) * ROUND)
            .map(|from| sim.generated(from, from + ROUND))
            .collect();
        let worst = (13..36).map(|s| sim.generated(s.into(), f64::from(s) + 1.0));
        let worst = worst.fold(1.0, f64::min);
        let delay = sim.delay(20.0, 36.0).0;
        let waits_ms = takes_ms.saturating_sub(motion_ms) as f64;
        let changes = sim.changes_of_sharpness();
        let gap = sim.longest_gap(2.0, 36.0);
        let what = format!(
            "motion {motion_ms} ms, enlarged in {takes_ms} ms from second {from_s} on: generated in each round {rounds:.3?}, in the worst second {worst:.3}, delay {before:.1} to {delay:.1}, longest gap {gap}, sharpness changes at {changes:.2?}"
        );
        println!("probe large, waits, {what}");
        assert!(
            rounds[0] > 0.47 && rounds[1..].iter().all(|r| *r > 0.495),
            "{what}"
        );
        assert!(worst > 0.45, "{what}");
        assert!((delay - before - waits_ms).abs() < 1.5, "{what}");
        assert!(changes.len() == 1 && gap <= 5, "{what}");
    }
}

/// The large frames come too late for every image, but soon enough for the enlarging itself to be called in time. Then frames must
/// not wait for images that never come.
#[test]
fn frames_do_not_wait_for_images_whose_frames_come_too_late() {
    let mut sim = smooth_with(OutputFps::F60, Upscale::Off, 24);
    // With so much for an image there is not enough time left for it, whatever the lead is.
    sim.cost = Box::new(|_| (33.0, 4.0));
    sim.run_and_ask(0, 10);
    sim.set(|s| s.upscale = Upscale::Neural);
    sim.run_and_ask(10, 40);
    sim.assert_in_order();
    let what = format!(
        "in vain for {:.1} s, generated {:.3}, delay {:.1?}, sharpness changes at {:.2?}",
        sim.in_vain(10.0, 40.0),
        sim.generated(10.0, 40.0),
        sim.delay(11.0, 40.0),
        sim.changes_of_sharpness()
    );
    println!("probe large, too late, {what}");
    assert!(sim.in_vain(10.0, 40.0) < 12.0, "{what}");
    assert!(sim.in_vain(10.0, 15.0) < 4.0, "{what}");
}

/// Whatever the game, the user or the window does, there is no plain picture between large ones, and nothing stands still for it.
#[test]
fn in_smooth_the_pictures_stay_large_through_every_change() {
    // The game runs at 60 for a while, or stands still, and there are no images then.
    for (upscale, takes_ms) in [
        (Upscale::Cepat, 2),
        (Upscale::Neural, 4),
        (Upscale::Neural, 8),
    ] {
        for still in [false, true] {
            let mut sim = smooth_with(OutputFps::F60, upscale, takes_ms);
            sim.game = Box::new(move |i| match i / 600 % 2 {
                1 if still => i / 600 * 600 / 2,
                1 => i / 600 * 600 / 2 + i % 600,
                _ => i / 2,
            });
            sim.run_and_ask(0, 60);
            sim.assert_in_order();
            let changes = sim.changes_of_sharpness();
            let gap = if still { 0 } else { sim.longest_gap(1.0, 60.0) };
            let what = format!(
                "{upscale:?} {takes_ms} ms, still {still}: sharpness changes at {changes:.2?}, longest gap {gap}, {} enlarged",
                sim.enlarged
            );
            println!("probe large, other games, {what}");
            assert_eq!(changes.len(), 1, "{what}");
            assert!(gap <= 6, "{what}");
        }
    }
    // The user switches it off and on again. One pair may lose its image each time.
    for (upscale, takes_ms) in [
        (Upscale::Cepat, 2),
        (Upscale::Neural, 4),
        (Upscale::Neural, 20),
    ] {
        let mut sim = smooth_with(OutputFps::F60, upscale, takes_ms);
        for turn in 1..=10 {
            sim.run_and_ask(turn * 3 - 3, turn * 3);
            let now = if turn % 2 == 0 { upscale } else { Upscale::Off };
            sim.set(|s| s.upscale = now);
        }
        sim.assert_in_order();
        let (changes, gap) = (sim.changes_of_sharpness(), sim.longest_gap(2.0, 30.0));
        let what = format!(
            "{upscale:?} {takes_ms} ms: sharpness changes at {changes:.2?}, longest gap {gap}"
        );
        println!("probe large, switched, {what}");
        assert_eq!(changes.len(), 10, "{what}");
        assert!(gap <= 4, "{what}");
    }
    // The window gets another size.
    let mut sim = smooth_with(OutputFps::F60, Upscale::Cepat, 2);
    for (until, window) in [
        (5, (1280, 720)),
        (10, (1600, 900)),
        (15, (1000, 700)),
        (20, (1600, 900)),
    ] {
        sim.shared.engine().window = window;
        sim.run_and_ask(until - 5, until);
    }
    sim.assert_in_order();
    let (changes, gap) = (sim.changes_of_sharpness(), sim.longest_gap(2.0, 20.0));
    println!(
        "probe large, window: sharpness changes at {changes:.2?}, longest gap {gap}, {} upscalers",
        sim.upscalers
    );
    assert_eq!((changes.len(), sim.upscalers), (1, 4));
    assert!(gap <= 4, "{gap}");
}

/// It goes off as a whole, and no real frame waits for it.
#[test]
fn in_smooth_what_does_not_keep_up_goes_off_as_a_whole() {
    for takes_ms in [30, 45, 60] {
        let mut without = smooth_with(OutputFps::F60, Upscale::Off, 4);
        without.run(60.0);
        let mut sim = smooth_with(OutputFps::F60, Upscale::Neural, takes_ms);
        sim.run_and_ask(0, 60);
        sim.assert_in_order();
        let (changes, gap) = (sim.changes_of_sharpness(), sim.longest_gap(2.0, 60.0));
        let (before, after) = (without.delay(5.0, 60.0), sim.delay(5.0, 60.0));
        let what = format!(
            "{takes_ms} ms: sharpness changes at {changes:.2?}, longest gap {gap}, delay {before:.1?} to {after:.1?}, generated {:.3}",
            sim.generated(5.0, 60.0)
        );
        println!("probe large, too slow, {what}");
        assert!(changes.len() <= 10, "{what}");
        assert!(sim.enlarged_part(0.0, 60.0) < 0.05, "{what}");
        assert!(gap <= 4 && after.0 < before.0 + 0.5, "{what}");
        let engine = sim.shared.engine();
        assert!(engine.enlarge.is_beyond_this_mac(START + 60 * S), "{what}");
    }
    // It stands still in the middle of the game.
    let mut sim = smooth_with(OutputFps::F60, Upscale::Neural, 4);
    sim.neural = Box::new(|now| {
        if now > START + 10 * S {
            1000 * S
        } else {
            4 * MS
        }
    });
    sim.run_and_ask(0, 30);
    sim.assert_in_order();
    let (changes, gap) = (sim.changes_of_sharpness(), sim.longest_gap(2.0, 30.0));
    println!("probe large, stands still: sharpness changes at {changes:.2?}, longest gap {gap}");
    assert!(changes.len() == 2 && gap <= 4, "{changes:?} {gap}");
    assert!((9.9..10.2).contains(&changes[1]), "{changes:?}");
}

/// Images of our own engine are as large as the frames, so what enlarges real frames beside them would be seen in turn with those.
/// Right before they are drawn all of them can be.
#[test]
fn with_our_own_engine_all_pictures_are_enlarged_before_they_are_drawn() {
    for (upscale, part) in [(Upscale::Cepat, 1.0), (Upscale::Neural, 0.0)] {
        let mut sim = with_neural(like_a_card(30, OutputFps::F120, |_| ()), upscale);
        sim.run_and_ask(0, 10);
        assert!(sim.generated(3.0, 10.0) > 0.7);
        assert_eq!(sim.enlarged_part(3.0, 10.0), part, "{upscale:?}");
        assert!(sim.changes_of_sharpness().len() <= 2);
    }
}

/// It is drawn sooner by what the GPU takes, so that no image misses its refresh because of it.
#[test]
fn the_fast_way_costs_its_own_time_and_no_refresh() {
    // Frames come at another moment of a refresh each time. After so long it is the same one again, on both displays.
    let (from, to) = DRIFT;
    for (hz, fps, reserve, fast_ns) in [
        (120, 60, 0, 1_500_000),
        (120, 60, 0, 1_100_000),
        (120, 30, 0, 1_500_000),
        (60, 60, 0, 1_700_000),
        (60, 30, 0, 1_700_000),
        (120, 60, 1, 1_500_000),
    ] {
        let run = |upscale| {
            let mut sim = direct_with(hz, fps, upscale, |s| s.reserve = reserve);
            sim.fast_ns = fast_ns;
            sim.run_and_ask(0, 22);
            sim.assert_in_order();
            sim
        };
        let (without, sim) = (run(Upscale::Off), run(Upscale::Cepat));
        let (before, after) = (without.delay(from, to), sim.delay(from, to));
        let uneven = |sim: &Simulation| {
            let gaps = gaps(sim.between(from, to));
            // A picture that the game shows twice is a frame of its own here.
            gaps.iter().sum::<usize>() - gaps[(hz / 60) as usize]
        };
        let lost = |sim: &Simulation| sim.stats_at(22.0).lost_pct;
        let changes = sim.changes_of_sharpness();
        let shown = sim.between(0.0, 22.0).len() as u64;
        let what = format!(
            "{fps} on {hz}, reserve {reserve}, {} ms: delay {before:.1?} to {after:.1?}, uneven {} to {} of {}, lost {:.2} to {:.2} %, sharpness changes at {changes:.2?}, {} enlarged for {shown} shown",
            fast_ns as f64 / 1e6,
            uneven(&without),
            uneven(&sim),
            sim.between(from, to).len(),
            lost(&without),
            lost(&sim),
            sim.enlarged,
        );
        println!("probe fast {what}");
        assert!(changes.len() == 1 && changes[0] < 1.0, "{what}");
        assert_eq!(sim.enlarged_part(1.0, 22.0), 1.0, "{what}");
        let costs = after.0 - before.0;
        assert!(costs < fast_ns as f64 / 1e6 + 0.5, "{what}");
        assert!(uneven(&sim) <= uneven(&without) + 15, "{what}");
        assert!(sim.enlarged <= shown, "once each, {what}");
        assert_eq!(sim.stats_at(22.0).upscale, Some(UpscaleEngine::Fast));
    }
}

/// On a slower GPU it would be what makes images late.
#[test]
fn the_fast_way_goes_off_as_a_whole_if_it_is_slow() {
    let mut sim = direct_with(120, 60, Upscale::Cepat, |_| ());
    sim.fast_ns = 5 * MS;
    sim.run_and_ask(0, 60);
    let changes = sim.changes_of_sharpness();
    println!("probe fast too slow: sharpness changes at {changes:.2?}");
    assert!(changes.len() <= 10, "{changes:.2?}");
    assert!(sim.enlarged_part(0.0, 60.0) < 0.05);
    assert!(
        sim.shared
            .engine()
            .enlarge
            .is_beyond_this_mac(START + 60 * S)
    );
}

/// The pictures of the size before are good enough until there is one for the new size.
#[test]
fn another_size_of_the_window_shows_no_plain_picture() {
    let mut sim = direct_with(120, 60, Upscale::Cepat, |_| ());
    sim.run_and_ask(0, 3);
    sim.shared.engine().window = (1920, 1080);
    sim.run_and_ask(3, 6);
    assert_eq!(sim.enlarging_for.unwrap().target, (1920, 1080));
    assert_eq!((sim.upscalers, sim.changes_of_sharpness().len()), (2, 1));
}

/// Direct on the card that does not wait for the display. With `hold_ns` images are handed over so long before a refresh.
fn without_sync(fps: u64, hold_ns: u64, change: impl Fn(&mut Settings)) -> Simulation {
    let sim = direct_with(120, fps, Upscale::Off, |s| {
        s.screen_sync = ScreenSync::Mati;
        change(s);
    });
    sim.shared.engine().hold_ns = hold_ns;
    sim
}

/// The whole range of moments at which frames come between two refreshes.
const DRIFT: (f64, f64) = (5.0, 5.0 + 1.0 / 0.06);

impl Simulation {
    /// Where between two refreshes the picture changed, in the part of the images for which that was in the middle of the
    /// picture and not within a sixteenth of the refresh.
    fn torn(&self, from: f64, to: f64) -> f64 {
        let shown = self.between(from, to);
        let period = S as f64 / self.screen.hz as f64;
        let torn = shown.iter().filter(|s| {
            let at = (s.seen_ns - self.screen.at(0)) as f64 / period % 1.0;
            (1.0 / 16.0..15.0 / 16.0).contains(&at)
        });
        torn.count() as f64 / shown.len() as f64
    }
}

/// Every frame is handed over when it comes, and nothing else is: no reserve, no image twice, never one more than there
/// are drawables for.
#[test]
fn without_sync_a_frame_waits_for_nothing() {
    let (from, to) = DRIFT;
    for (fps, reserve, at_refreshes) in [
        (60, 0, false),
        (60, 2, false),
        (30, 0, false),
        (60, 0, true),
    ] {
        let mut synced = direct_with(120, fps, Upscale::Off, |_| ());
        synced.run(to);
        let mut sim = without_sync(fps, 0, |s| s.reserve = reserve);
        sim.screen.at_refreshes = at_refreshes;
        sim.run_and_ask(0, 22);
        sim.assert_in_order();
        let (before, after) = (synced.delay(from, to), sim.delay(from, to));
        let (stats, totals) = (sim.stats_at(22.0), sim.shared.meter().totals);
        let what = format!(
            "{fps}, reserve {reserve}, at refreshes {at_refreshes}: delay {before:.1?} to {after:.1?}, torn {:.2}, way {}, lost {:.2} %, {totals:?}",
            sim.torn(from, to),
            stats.way,
            stats.lost_pct
        );
        println!("probe no sync {what}");
        // Waking up, drawing and the GPU take 2.6 ms. If macOS only does it at a refresh, half of one more, or a whole one.
        let refresh = if at_refreshes { 1000.0 / 120.0 } else { 0.0 };
        assert!(
            after.0 < 3.0 + refresh / 2.0 && after.1 < 3.5 + refresh,
            "{what}"
        );
        assert!(after.0 < before.0 - 5.0, "{what}");
        assert_eq!(
            (totals.repeated, totals.dropped, totals.replaced),
            (0, 0, 0),
            "{what}"
        );
        assert_eq!(totals.late, 0, "{what}");
        assert_eq!(sim.torn(from, to) == 0.0, at_refreshes, "{what}");
        let seen: u64 = totals.seen_at.iter().sum();
        // The first one comes before the display thread was called for a refresh.
        assert!(seen + 1 >= totals.shown, "{what}");
        assert_eq!(totals.seen_at[0] == seen, at_refreshes, "{what}");
        // It says how long macOS took, which is what has to be found out.
        assert_eq!(totals.taken_ms[0] == totals.shown, !at_refreshes, "{what}");
    }
}

/// Handed over just before a refresh the picture is whole, for less than a refresh.
#[test]
fn held_until_a_refresh_no_image_is_torn() {
    let (from, to) = DRIFT;
    let mut at_once = without_sync(60, 0, |_| ());
    at_once.run(to);
    for takes_ns in [100_000, 600_000] {
        let mut sim = without_sync(60, takes_ns, |_| ());
        sim.screen.takes_ns = takes_ns;
        sim.run_and_ask(0, 22);
        sim.assert_in_order();
        let (before, after) = (at_once.delay(from, to), sim.delay(from, to));
        let totals = sim.shared.meter().totals;
        let what = format!(
            "{takes_ns} ns: delay {before:.1?} to {after:.1?}, torn {:.2} to {:.2}, {totals:?}",
            at_once.torn(from, to),
            sim.torn(from, to)
        );
        println!("probe held {what}");
        assert!(
            at_once.torn(from, to) > 0.8 && sim.torn(1.0, 22.0) == 0.0,
            "{what}"
        );
        assert!(
            after.0 < before.0 + 5.5 && after.1 < before.1 + 9.5,
            "{what}"
        );
        assert_eq!(
            (totals.repeated, totals.dropped, totals.replaced),
            (0, 0, 0),
            "{what}"
        );
    }
}

/// As with the control bar on the screen: images are seen long after they were handed over. Never are there
/// so many on the way that the display thread has to wait for a drawable.
#[test]
fn without_sync_a_slow_screen_never_holds_up_the_display_thread() {
    for takes_ms in [15, 25, 40] {
        let mut sim = without_sync(60, 0, |_| ());
        sim.screen.takes_ns = takes_ms * MS;
        let mut most = 0;
        for tick in 0..2_000 {
            sim.run(f64::from(tick) / 100.0);
            assert!(sim.blocked.is_none());
            let now = sim.now;
            most = most.max(sim.shared.meter().line(None, now).on_the_way);
        }
        sim.assert_in_order();
        let totals = sim.shared.meter().totals;
        let delay = sim.delay(5.0, 19.0);
        println!("probe no sync, {takes_ms} ms: {most} on the way, delay {delay:.1?}, {totals:?}");
        assert!(most <= way::FEWER_ON_THE_WAY);
        // With two on the way there is room for all 60 up to 33 ms, less what drawing takes.
        assert!(takes_ms > 25 || totals.replaced == 0, "{totals:?}");
        // Then a frame waits for nothing else. Without room for all, the newest waits until one of the two is seen, which is
        // any time before the next frame comes, and not for the refresh after that.
        let waits_ms = if takes_ms > 25 { 1001.0 / 60.0 } else { 0.0 };
        let least_ms = takes_ms as f64 + (WAKE + DRAW + GPU) as f64 / 1e6;
        assert!(
            delay.0 < least_ms + 0.5 * waits_ms + 1.0 && delay.1 < least_ms + 0.95 * waits_ms + 1.0,
            "{takes_ms} ms: {delay:?}"
        );
    }
}

/// While it runs, and only in Direct.
#[test]
fn sync_is_turned_off_and_on_while_frames_come() {
    let run = |in_smooth: ScreenSync| {
        let mut sim = direct_with(120, 60, Upscale::Off, |_| ());
        sim.run(4.0);
        let mut delays = Vec::new();
        for (second, mode, sync) in [
            (4, FrameGenMode::Direct, ScreenSync::Mati),
            (8, FrameGenMode::Direct, ScreenSync::Hidup),
            (12, FrameGenMode::Smooth, in_smooth),
            (16, FrameGenMode::Direct, ScreenSync::Mati),
        ] {
            sim.set(|s| (s.mode, s.screen_sync) = (mode, sync));
            let second = f64::from(second);
            sim.run(second + 4.0);
            assert!(sim.longest_gap(second, second + 4.0) <= 12, "{second}");
            delays.push(sim.delay(second + 2.0, second + 4.0));
        }
        sim.assert_in_order();
        assert!(sim.shared.condition() == Condition::default());
        delays
    };
    let delays = run(ScreenSync::Mati);
    println!("probe sync live: {delays:.1?}");
    assert!(delays[0].1 < 3.5 && delays[3].1 < 3.5, "{delays:?}");
    assert!(delays[1].0 > 8.0, "{delays:?}");
    // Whatever the setting says, in Smooth it is the same.
    assert_eq!(delays, run(ScreenSync::Hidup));
    assert_eq!(delays, run(ScreenSync::Auto));
}

/// Direct on the card. macOS puts the picture `together` with something else, as in a window or with the control bar over it,
/// or images go straight to the display, as in fullscreen. Those that wait for the display took a refresh longer
/// than elsewhere in every run.
fn direct_on(together: bool, fps: u64, screen_sync: ScreenSync) -> Simulation {
    let mut sim = direct_with(120, fps, Upscale::Off, |s| s.screen_sync = screen_sync);
    sim.screen.way = Box::new(|_| 2);
    sim.puts_together(together);
    sim
}

impl Simulation {
    fn puts_together(&mut self, together: bool) {
        self.screen.at_refreshes = together;
        self.screen.takes_ns = if together { 6 * MS } else { 1_500_000 };
    }

    fn waits_for_the_screen(&self) -> bool {
        self.shared.engine().is_synced()
    }

    /// Images that changed the picture in the middle of a refresh.
    fn torn_images(&self, from: f64, to: f64) -> usize {
        (self.torn(from, to) * self.between(from, to).len() as f64).round() as usize
    }
}

/// While they are whole all the same.
#[test]
fn auto_does_not_wait_for_the_screen_while_images_are_whole() {
    let (from, to) = DRIFT;
    for fps in [30, 60] {
        let run = |sync| {
            let mut sim = direct_on(true, fps, sync);
            for second in 0..=22 {
                sim.run(f64::from(second));
                assert_eq!(sim.waits_for_the_screen(), sync == ScreenSync::Hidup);
            }
            sim.assert_in_order();
            assert_eq!(sim.torn_images(0.0, 22.0), 0);
            sim.delay(from, to)
        };
        let [auto, off, on] = [ScreenSync::Auto, ScreenSync::Mati, ScreenSync::Hidup].map(run);
        println!("probe auto {fps}, whole: {auto:.1?}, never waiting {off:.1?}, always {on:.1?}");
        assert_eq!(auto, off, "{fps}");
        // That is what the card had: 13 to 15 ms against 23.
        assert!(auto.0 < on.0 - 8.0, "{fps}: {auto:?} against {on:?}");
    }
}

/// Where images go straight to the display it waits after the first few, and is not back every minute.
#[test]
fn auto_waits_for_the_screen_once_images_are_torn() {
    for fps in [30, 60] {
        let mut sim = direct_on(false, fps, ScreenSync::Auto);
        // Tried again after one minute, and after that ever less often, see `Backoff`.
        let tries = [0.0, 60.0];
        sim.run(62.0);
        sim.assert_in_order();
        let mut always = direct_on(false, fps, ScreenSync::Hidup);
        let (from, to) = DRIFT;
        always.run(to);
        let (delay, on) = (sim.delay(from, to), always.delay(from, to));
        let torn = sim.torn_images(0.0, 62.0);
        let what = format!(
            "{fps}: {torn} torn, delay {delay:.1?}, always waiting {on:.1?}, longest gap {}",
            sim.longest_gap(0.0, 62.0)
        );
        println!("probe auto {what}");
        assert!(sim.waits_for_the_screen(), "{what}");
        // Three, and one or two more that were on their way.
        let most = tries.map(|s| sim.torn_images(s, s + 1.5));
        assert!(most.iter().all(|n| (3..=5).contains(n)), "{what}: {most:?}");
        assert_eq!(most.iter().sum::<usize>(), torn, "{what}: {most:?}");
        assert!(
            (delay.0 - on.0).abs() < 0.3 && (delay.1 - on.1).abs() < 0.3,
            "{what}"
        );
        // A frame every two or four refreshes, and once two more when it begins to wait.
        let every = 120 / fps;
        assert!(sim.longest_gap(0.0, 62.0) <= every + 2, "{what}");
    }
}

/// The control bar goes and comes back, then the window leaves fullscreen.
#[test]
fn auto_follows_what_lies_over_the_picture() {
    let mut sim = direct_on(true, 60, ScreenSync::Auto);
    sim.run(10.0);
    assert!(!sim.waits_for_the_screen());
    sim.puts_together(false);
    sim.run(11.0);
    assert!(sim.waits_for_the_screen());
    // It is not worth a try each time that the bar is there for a moment.
    sim.puts_together(true);
    sim.run(20.0);
    assert!(sim.waits_for_the_screen());
    // But another size of the window is another matter.
    sim.shared.engine().start_afresh();
    sim.run(40.0);
    assert!(!sim.waits_for_the_screen());
    sim.assert_in_order();
    let torn = (
        sim.torn_images(0.0, 10.0),
        sim.torn_images(10.0, 11.0),
        sim.torn_images(11.0, 40.0),
    );
    println!("probe auto, bar: torn {torn:?}");
    assert!(torn.0 == 0 && torn.1 <= 5 && torn.2 == 0, "{torn:?}");
}

/// With AI and a reserve images have a slot. They would come at another moment than that if they did not wait for the display.
#[test]
fn auto_waits_for_the_screen_with_a_reserve() {
    for (reserve, waits) in [(0, false), (1, true), (2, true)] {
        let mut sim = direct_with(120, 60, Upscale::Off, |s| {
            (s.reserve, s.screen_sync) = (reserve, ScreenSync::Auto);
        });
        sim.puts_together(true);
        let mut sim = with_neural(sim, Upscale::Neural);
        sim.run(10.0);
        assert_eq!(sim.waits_for_the_screen(), waits, "{reserve}");
        sim.assert_in_order();
    }
}

/// An enlarged frame does not wait for a refresh either, and the reserve is not used.
#[test]
fn without_sync_an_enlarged_frame_is_shown_when_it_is_done() {
    let (from, to) = DRIFT;
    for reserve in [0, 1] {
        let sim = without_sync(60, 0, |s| s.reserve = reserve);
        let mut sim = with_neural(sim, Upscale::Neural);
        sim.run_and_ask(0, 22);
        sim.assert_in_order();
        let delay = sim.delay(from, to);
        let what = format!(
            "reserve {reserve}: {delay:.1?}, longest gap {}",
            sim.longest_gap(from, to)
        );
        println!("probe no sync, neural, {what}");
        // It takes 10 to 15 ms.
        assert!(delay.0 < 14.5 && delay.1 < 19.0, "{what}");
        assert_eq!(sim.changes_of_sharpness().len(), 1, "{what}");
        assert_eq!(sim.enlarged_part(1.0, 22.0), 1.0, "{what}");
    }
}

impl Simulation {
    /// The largest change of the delay from one real frame on the screen to the next, in refreshes: so much of the game is
    /// left out, or so much longer than usual a picture stays. If a repeat is shown in place of the frame that it repeats, nothing
    /// is left out, and it counts from when that one came.
    fn jolt(&self, from: f64, to: f64) -> f64 {
        let real = |s: &&Shown| !s.generated;
        let came = |s: &Shown| self.came.partition_point(|(ns, _)| *ns < s.arrival_ns);
        let game = |at: usize| self.came[at].1;
        let mut before = self.between(0.0, from).iter().rfind(real).map(came);
        let mut delays = Vec::new();
        for shown in self.between(from, to).iter().filter(real) {
            let at = came(shown);
            let is_new = before
                .replace(at)
                .is_none_or(|before| game(before) != game(at));
            let repeats = (0..=at).rev().take_while(|i| game(*i) == game(at));
            let first = if is_new { repeats.last().unwrap() } else { at };
            delays.push(shown.seen_ns.saturating_sub(self.came[first].0) as f64);
        }
        let changes = delays.windows(2).map(|w| (w[1] - w[0]).abs());
        changes.fold(0.0, f64::max) * self.screen.hz as f64 / 1e9
    }
}

/// From the delay that AI and a reserve have in Direct to that of images, also a refresh at a time.
#[test]
fn from_direct_with_a_reserve_to_smooth_goes_in_steps() {
    let mut sim = with_apple(30, OutputFps::F120, |s| {
        (s.mode, s.reserve) = (FrameGenMode::Direct, 2);
        s.stutter_guard = true;
    });
    sim.loaded_ns = START;
    let mut sim = with_neural(sim, Upscale::Neural);
    let mut found = Vec::new();
    for i in 0..8 {
        let at = 5.0 + 3.0 * f64::from(i) + f64::from(i) * 0.013;
        sim.run(at);
        let smooth = i % 2 == 0;
        sim.set(|s| {
            s.mode = if smooth {
                FrameGenMode::Smooth
            } else {
                FrameGenMode::Direct
            }
        });
        sim.run(at + 2.9);
        if smooth {
            found.push((sim.longest_gap(at, at + 2.9), sim.jolt(at, at + 2.9)));
        }
    }
    sim.assert_in_order();
    println!("probe direct with a reserve to smooth: {found:.1?}");
    for (gap, jolt) in &found {
        assert!(*gap <= 5 && *jolt <= 1.5, "{found:.1?}");
    }
}

/// The delay for images, with a reserve and the stutter guard on top, comes and goes a refresh at a time.
#[test]
fn the_delay_for_images_comes_and_goes_in_steps() {
    for (reserve, guard) in [(0, false), (2, true)] {
        let change = |s: &mut Settings| (s.reserve, s.stutter_guard) = (reserve, guard);
        // 30 fps, then 60, then 30, then a menu where something moves now and then.
        let game = |i| match i {
            0..600 => i / 2,
            600..1200 => i - 300,
            1200..1800 => i / 2 + 300,
            _ => 1200 + (i - 1800) / 13,
        };
        let mut sim = with_apple(30, OutputFps::F60, change);
        sim.loaded_ns = START;
        sim.game = Box::new(game);
        sim.run(45.0);
        sim.assert_in_order();
        let mut direct = like_a_card(30, OutputFps::F60, |s| s.mode = FrameGenMode::Direct);
        direct.game = Box::new(game);
        direct.run(45.0);
        for (what, from, to, images) in [
            ("begins", 0.5, 4.0, None),
            ("30 fps", 6.0, 9.0, Some(0.5)),
            ("to 60", 9.9, 13.0, None),
            ("60 fps", 14.0, 19.0, Some(0.0)),
            ("to 30", 19.9, 23.0, None),
            ("30 fps again", 24.0, 29.0, Some(0.5)),
            ("to the menu", 29.9, 36.0, None),
            ("menu", 37.0, 45.0, Some(0.0)),
        ] {
            let (jolt, gap) = (sim.jolt(from, to), sim.longest_gap(from, to));
            let (delay, least) = (sim.delay(from, to), direct.delay(from, to));
            let got = sim.generated(from, to);
            println!(
                "reserve {reserve}, guard {guard}, {what}: jolt {jolt:.2}, gap {gap}, delay {delay:.1?}, Direct {least:.1?}, \
                 generated {got:.2}"
            );
            assert!(jolt < 1.5, "{what}: {jolt:.2} refreshes at once");
            // A picture of 30 fps takes four refreshes, and one more is a step. The menu moves every 26.
            let longest = if what.contains("menu") { 28 } else { 5 };
            assert!(gap <= longest, "{what}: {gap}");
            if let Some(images) = images {
                assert!((got - images).abs() < 0.05, "{what}: {got:.2}");
            }
            if images == Some(0.0) {
                let more = (delay.0 - least.0, delay.1 - least.1);
                assert!(more.0 < 0.1 && more.1 < 0.1, "{what}: {more:?}");
            }
        }
    }
}

/// Frames as they are never wait for a reserve, whatever the reason is that nothing is generated.
#[test]
fn a_reserve_in_smooth_is_only_for_images() {
    let sims = |fps, output, change: fn(&mut Simulation)| {
        let delay = |mode, reserve| {
            let mut sim = with_apple(fps, output, |s| (s.mode, s.reserve) = (mode, reserve));
            change(&mut sim);
            sim.run(20.0);
            sim.assert_in_order();
            let generated = sim.shown.iter().any(|s| s.generated);
            assert!(!generated, "{fps} {output:?}");
            sim.delay(3.0, 20.0)
        };
        let direct = delay(FrameGenMode::Direct, 0);
        for reserve in [0, 2] {
            let smooth = delay(FrameGenMode::Smooth, reserve);
            println!("{fps} {output:?}, reserve {reserve}: {smooth:.1?}, Direct {direct:.1?}");
            let more = (smooth.0 - direct.0, smooth.1 - direct.1);
            assert!(more.0 < 0.1 && more.1 < 0.1, "{fps} {output:?}: {more:?}");
        }
    };
    // As many frames as there are to be images, more than Apple's engine can follow, none there, and still loading.
    sims(60, OutputFps::F60, |_| ());
    sims(60, OutputFps::F120, |_| ());
    sims(30, OutputFps::F60, |sim| sim.can_prepare = false);
    sims(30, OutputFps::F60, |sim| sim.loaded_ns = START + 60 * S);
}

/// What was saved on a Mac in December 2026: 120 by hand as the rate of the game, in a signal of 60 Hz, two spare frames,
/// and AI. Smooth showed plain frames then, two refreshes later than Direct.
#[test]
fn saved_settings_that_cannot_work_cost_no_delay() {
    let saved = [
        ("mode", "smooth"),
        ("signal_smooth", "2k60"),
        ("output", "120"),
        ("content", "120"),
        ("reserve", "2"),
        ("upscale", "neural"),
    ];
    let run = |fps, mode, most_pixels| {
        let mut sim = with_apple(fps, OutputFps::F120, |s| {
            *s = Settings::from_pairs(saved.into_iter());
            s.mode = mode;
            // Direct as it is without all that.
            if mode == FrameGenMode::Direct {
                (s.content, s.upscale) = (ContentOverride::Auto, Upscale::Off);
            }
        });
        // The pictures stand for 2K, or for 1080p.
        sim.shared.engine().generation.most_pixels = most_pixels;
        sim.loaded_ns = START;
        sim.run(30.0);
        sim.assert_in_order();
        sim
    };
    let (too_large, fits) = (640 * 360 - 1, 640 * 360);
    for fps in [30, 60] {
        let direct = run(fps, FrameGenMode::Direct, fits).delay(5.0, 30.0);
        for (what, most) in [("2K", too_large), ("1080p", fits)] {
            let sim = run(fps, FrameGenMode::Smooth, most);
            let (delay, stats) = (sim.delay(5.0, 30.0), sim.stats_at(30.0));
            let (more, images) = (delay.0 - direct.0, sim.generated(5.0, 30.0));
            let factor = sim.shared.engine().factor;
            println!(
                "{fps} fps at {what}: Direct {direct:.1?}, Smooth {delay:.1?}, generated {images:.2}, {:?} x{factor}",
                stats.content
            );
            let rate = if fps == 30 {
                ContentRate::F30
            } else {
                ContentRate::F60
            };
            assert_eq!(stats.content, rate);
            assert_eq!(stats.upscale, None);
            if fps == 30 && most == fits {
                assert_eq!(factor, 2);
                assert!((images - 0.5).abs() < 0.02, "{images}");
                // Six refreshes, for a game frame and a half. The two spare ones do not count.
                assert!(more < 51.0, "{more}");
            } else {
                assert_eq!((factor, images), (1, 0.0));
                assert!(more < 0.1 && delay.1 - direct.1 < 0.1, "{delay:?}");
            }
        }
    }
}

/// A game at 30 fps with "60" chosen as its rate, by someone who wants 60 images on the screen. Before, nothing was generated.
#[test]
fn a_wrong_rate_by_hand_does_not_switch_smooth_off() {
    let run = |change: &dyn Fn(&mut Simulation, u32)| {
        let mut sim = with_apple(30, OutputFps::F120, |_| ());
        sim.loaded_ns = START;
        let mut plain = 0;
        for tick in 0..20 * 20 {
            change(&mut sim, tick);
            sim.run(f64::from(tick) / 20.0);
            plain += u32::from(tick > 80 && sim.factor() == 1);
        }
        sim.assert_in_order();
        (sim, plain)
    };
    let (auto, _) = run(&|_, _| ());
    for at in [0, 200] {
        let (sim, plain) = run(&|sim, tick| {
            if tick == at {
                sim.set(|s| s.content = ContentOverride::F60);
            }
        });
        // The choice is given up after 2.4 s, the plan takes one more, and then the delay comes in steps.
        let (from, to) = (8.0, 19.0);
        let (images, delay) = (sim.generated(from, to), sim.delay(from, to));
        let gap = sim.longest_gap(from, to);
        println!(
            "probe chosen at {}: generated {images:.2}, delay {delay:.1?}, gap {gap} and {}",
            at / 20,
            auto.longest_gap(from, to)
        );
        assert_eq!(plain, 0, "{at}");
        assert_eq!(sim.stats_at(19.0).content, ContentRate::F30);
        let (images_auto, delay_auto) = (auto.generated(from, to), auto.delay(from, to));
        assert!((images - images_auto).abs() < 0.01, "{images}");
        assert!((delay.0 - delay_auto.0).abs() < 0.1, "{delay:?}");
        assert!(gap <= auto.longest_gap(from, to), "{gap}");
    }
}

/// Someone chose 30 for the game. A menu runs at 60, so there is nothing to generate and nothing to be late for, and that the
/// engine does not keep up with it says nothing about the game.
#[test]
fn a_rate_by_hand_does_not_delay_a_menu_that_is_faster() {
    for still in [false, true] {
        // 30 fps, then the menu, then 30 fps.
        let game = move |i| match i {
            0..600 => i / 2,
            600..2400 if still => 300 + (i - 600) / 47,
            600..2400 => i - 300,
            _ if still => i / 2 - 861,
            _ => i / 2 + 900,
        };
        for by_hand in [ContentOverride::Auto, ContentOverride::F30] {
            let mut sim = with_apple(30, OutputFps::F120, |s| s.content = by_hand);
            sim.loaded_ns = START;
            sim.game = Box::new(game);
            sim.run(50.0);
            sim.assert_in_order();
            let (before, menu, after) = (
                sim.delay(10.0 - ROUND, 10.0),
                sim.delay(16.0, 40.0),
                sim.delay(50.0 - ROUND, 50.0),
            );
            let images = (sim.generated(16.0, 40.0), sim.generated(43.0, 50.0));
            let vain = sim.in_vain(10.0, 42.0);
            let what = format!(
                "{by_hand:?}, still {still}: {before:.1?}, menu {menu:.1?}, then {after:.1?}, generated {images:.2?}, {vain:.1} s in vain"
            );
            println!("probe by hand {what}");
            assert!(menu.1 < 25.0 && images.0 == 0.0, "{what}");
            assert!(
                (after.0 - before.0).abs() < 2.0 && (images.1 - 0.5).abs() < 0.02,
                "{what}"
            );
            // Until it is sure of the rate or that there is none, and for the delay to go.
            assert!(vain < 5.5, "{what}");
        }
    }
}

/// In a bench Apple's engine took 3.2 s for each of 50 images in a row while another program used it, and once it stood
/// still for 5 s until the GPU gave up its work.
#[test]
fn a_generator_that_hangs_is_given_up_at_once_and_tried_again() {
    for auto in [true, false] {
        for (reserve, guard) in [(0, false), (2, true)] {
            let mut sim = with_apple(30, OutputFps::F60, |s| {
                (s.auto_degrade, s.reserve, s.stutter_guard) = (auto, reserve, guard);
            });
            sim.loaded_ns = START;
            let usual = apple();
            let hangs = START + 10 * S..START + 30 * S;
            sim.cost = Box::new(move |begun| {
                if hangs.contains(&begun) {
                    (3_200.0, 4.0)
                } else {
                    usual(begun)
                }
            });
            let mut given_up = None;
            for tick in 200..1_200 {
                sim.run(f64::from(tick) / 20.0);
                if sim.shared.engine().generation.governor.rests() {
                    given_up.get_or_insert(f64::from(tick) / 20.0);
                }
            }
            sim.assert_in_order();
            let mut direct = like_a_card(30, OutputFps::F60, |s| s.mode = FrameGenMode::Direct);
            direct.run(16.0);
            let what = format!("auto {auto}, reserve {reserve}, guard {guard}");
            // It worked for ten seconds, so it is tried again after one, and after that not for four.
            let calm = (sim.delay(13.0, 15.5), direct.delay(13.0, 15.5));
            let (gap, jolt) = (sim.longest_gap(9.5, 60.0), sim.jolt(9.5, 60.0));
            let images = [(5.0, 9.5), (13.0, 15.5), (45.0, 60.0)].map(|(a, b)| sim.generated(a, b));
            println!(
                "{what}: given up at {given_up:?}, gap {gap}, jolt {jolt:.2}, generated {images:.2?}, delay {calm:.1?}"
            );
            assert!(given_up.is_some_and(|at| at <= 10.8), "{what}");
            // No real frame waits for it: 4 refreshes for a frame at 30 fps, and one more for a step.
            assert!(gap <= 5 && jolt < 1.5, "{what}: {gap}, {jolt:.2}");
            assert!((calm.0.0 - calm.1.0).abs() < 0.1, "{what}: {calm:.1?}");
            assert!(
                images[0] > 0.45 && images[1] == 0.0 && images[2] > 0.45,
                "{what}: {images:?}"
            );
        }
    }
}

/// One frame in 127 that the card loses, or that is held up on its way. Before and after it all is as if nothing had been.
#[test]
fn a_frame_that_is_lost_or_late_costs_only_itself() {
    type Make = fn() -> Simulation;
    fn direct(settings: &mut Settings) {
        settings.mode = FrameGenMode::Direct;
    }
    let all: [(&str, Make); 5] = [
        ("apple 30", || with_apple(30, OutputFps::F120, |_| ())),
        ("own 30", || like_a_card(30, OutputFps::F120, |_| ())),
        ("own 60", || like_a_card(60, OutputFps::F120, |_| ())),
        ("direct 30", || like_a_card(30, OutputFps::F120, direct)),
        ("direct 60", || like_a_card(60, OutputFps::F120, direct)),
    ];
    for (name, make) in all {
        let run = |lost: bool, held_ms: u64| {
            let hit = |i: u64| i > 300 && i.is_multiple_of(127);
            let mut sim = make();
            sim.loaded_ns = START;
            sim.loses = Box::new(move |i| lost && hit(i));
            sim.held_ns = Box::new(move |i| if hit(i) { held_ms * MS } else { 0 });
            let mut seen = Vec::new();
            for tenth in 50..=160 {
                let at = f64::from(tenth) / 10.0;
                sim.run(at);
                let now = (sim.stats_at(at).content, sim.factor());
                if !seen.contains(&now) {
                    seen.push(now);
                }
            }
            sim.assert_in_order();
            let gap = sim.longest_gap(5.0, 15.5);
            let missed = sim.shared.engine().wire.lost > 0.0;
            let images = sim.between(5.0, 15.5).len();
            (seen, missed, images, gap, sim.delay(5.0, 15.5).0)
        };
        let whole = run(false, 0);
        assert!(!whole.1 && whole.0.len() == 1, "{name}: {whole:?}");
        for (what, lost, held_ms) in [
            ("lost", true, 0),
            ("10 ms", false, 10),
            ("18 ms", false, 18),
        ] {
            let now = run(lost, held_ms);
            println!("probe {name}, {what}: {now:?}, whole {whole:?}");
            // Never another rate or fewer images per pair, and only what is really missing is counted.
            assert_eq!((&now.0, now.1), (&whole.0, lost), "{name}, {what}");
            // Five of them, with the images on both sides.
            assert!(
                now.2 + 5 * 3 >= whole.2,
                "{name}, {what}: {now:?}, {whole:?}"
            );
            // The image that is missed makes frames wait half a millisecond longer for some seconds, as every miss does, and there
            // may be one on each side: 0.7 ms of 64 with Apple's engine.
            assert!(
                (now.4 - whole.4).abs() < 1.0,
                "{name}, {what}: {now:?}, {whole:?}"
            );
            assert!(
                now.3 <= if name.starts_with("direct") { 5 } else { 4 },
                "{name}, {what}: {now:?}"
            );
        }
    }
}

/// The app can say what helps for as long as it goes on, and not each time.
#[test]
fn a_card_that_loses_pictures_is_told_once() {
    let mut sim = like_a_card(60, OutputFps::F120, |s| s.mode = FrameGenMode::Direct);
    let told = Arc::<Mutex<Vec<bool>>>::default();
    let seen = told.clone();
    let listener = move |now: Condition| {
        let mut seen = seen.lock().unwrap();
        if seen.last() != Some(&now.loses) {
            seen.push(now.loses);
        }
    };
    sim.shared.listen(listener);
    sim.loses = Box::new(|i| (300..1500).contains(&i) && i.is_multiple_of(30));
    for (seconds, want) in [(5.0, 1), (25.0, 2), (45.0, 3)] {
        sim.run(seconds);
        let told = told.lock().unwrap().clone();
        assert_eq!(told, [false, true, false][..want], "after {seconds} s");
    }
}

/// Which picture of a game each frame of a signal shows, if a picture stays for as many frames as `held` says, in turn.
fn pictures_held(held: impl IntoIterator<Item = usize>) -> impl Fn(u64) -> u64 {
    let of_frame: Vec<u64> = (0..)
        .zip(held)
        .flat_map(|(picture, frames)| std::iter::repeat_n(picture, frames))
        .collect();
    move |i| of_frame[(i as usize).min(of_frame.len() - 1)]
}

/// The card at 1080p120, as the user has it since December 24: a picture of a game at 30 stays for four frames, and now and then
/// for three or five, when the console was a little early or late.
#[test]
fn a_game_of_30_in_a_signal_of_120_gets_all_its_images() {
    let run = |hz: u32, output, held: &dyn Fn(usize) -> usize, grain| {
        let mut sim = with_apple(30, output, |_| ());
        sim.loaded_ns = START;
        sim.sink.reset((640, 360), hz);
        sim.changes = ChangeMeter::new(hz);
        sim.signal_ns = 1e9 * 1001.0 / f64::from(hz * 1000);
        let usual = hz as usize / 30;
        let pictures: Vec<usize> = (0..31 * 30).map(|i| held(i) * usual / 4).collect();
        sim.game = Box::new(pictures_held(pictures));
        sim.grain = grain;
        let mut rates = Vec::new();
        for second in 1..=30 {
            sim.run(second.into());
            rates.push(sim.stats_at(second.into()).content);
        }
        sim.assert_in_order();
        (sim, rates)
    };
    for output in [OutputFps::F60, OutputFps::F120] {
        let (at_60, _) = run(60, output, &|_| 4, false);
        for (name, odd) in [("even", usize::MAX), ("one in 20", 20), ("one in 7", 7)] {
            // Three frames once, and five the next time.
            let held = move |i: usize| match i % odd == odd / 2 {
                true if (i / odd).is_multiple_of(2) => 3,
                true => 5,
                false => 4,
            };
            for grain in [false, true] {
                let (sim, rates) = run(120, output, &held, grain);
                let totals = sim.shared.meter().totals;
                let shown = sim.between(5.0, 30.0);
                let made = shown.iter().filter(|s| s.generated).count();
                let real = shown.len() - made;
                let what = format!(
                    "{output:?}, {name}, grain {grain}: {real} real and {made} generated in 25 s, {} of {} not ready, delay {:.1?} (at 60 Hz {:.1?}), longest gap {}, gaps {:?}",
                    totals.unready,
                    totals.planned,
                    sim.delay(5.0, 30.0),
                    at_60.delay(5.0, 30.0),
                    sim.longest_gap(5.0, 30.0),
                    gaps(shown)
                );
                println!("probe signal of 120, {what}");
                assert!(
                    rates[2..].iter().all(|rate| *rate == ContentRate::F30),
                    "{rates:?} {what}"
                );
                // Every picture of the game once, and an image between each two.
                assert!((746..=753).contains(&real), "{what}");
                assert!(made * 100 >= real * 97, "{what}");
                let (delay, usual) = (sim.delay(5.0, 30.0), at_60.delay(5.0, 30.0));
                assert!(delay.0 < usual.0 + 4.2, "{what}");
            }
        }
    }
}

/// Numbers that look like chance and are the same every time.
fn chance(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed;
    move || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) as f64 / u64::MAX as f64
    }
}

/// Apple's engine while someone plays: it varies more than on a free GPU, and now and then it is slower by `step`, because the
/// GPU goes to its lowest clock: for 1.0 to 2.3 s, every 24 s or so, as measured in play.
fn apple_in_play(base: f64, spread: f64, step: f64, seed: u64) -> impl Fn(u64) -> Cost {
    let state = std::cell::RefCell::new((chance(seed), 0.0f64, true));
    move |begun| {
        let (chance, until, slow) = &mut *state.borrow_mut();
        let now = begun as f64 / 1e9;
        if now >= *until {
            *slow = !*slow;
            *until = now
                + if *slow {
                    1.0 + 1.3 * chance()
                } else {
                    19.0 + 6.0 * chance()
                };
        }
        let x = chance();
        let mut ms = base + spread * (x * x + chance() * 0.4) + if *slow { step } else { 0.0 };
        if chance() < 0.01 {
            ms += 8.0;
        }
        (ms, 4.0)
    }
}

/// Smooth as it is played on this Mac, with an engine that takes so long.
fn in_play(output: OutputFps, cost: impl Fn(u64) -> Cost + 'static) -> Simulation {
    let mut sim = with_apple(30, output, |s| {
        s.stutter_guard = true;
        s.reserve = 2;
    });
    sim.loaded_ns = START;
    sim.cost = Box::new(cost);
    sim
}

impl Simulation {
    /// Runs on until then. Whether the generator was ever given up meanwhile.
    fn gives_up_until(&mut self, seconds: u32) -> bool {
        let mut given_up = false;
        for tick in 1..=seconds * 20 {
            self.run(f64::from(tick) / 20.0);
            given_up |= self.shared.engine().generation.governor.rests();
        }
        given_up
    }

    /// Generated images that were there for a single refresh, because they came late.
    fn cut_short(&self, from: f64, to: f64) -> usize {
        let shown = self.between(from, to).windows(2);
        let short = |w: &&[Shown]| w[0].generated && w[1].refresh - w[0].refresh < 2;
        shown.filter(short).count()
    }
}

/// How steady Smooth is while someone plays, in some minutes: to compare one way of keeping time with another.
#[test]
#[ignore = "a yardstick, which proves nothing by itself"]
fn yardstick() {
    // How long pairs take, how much longer when the clock is at its lowest, and how long one in 25 takes.
    for (base, spread, step, late) in [
        (16.0, 2.5, 0.0, 0.0),
        (16.0, 2.5, 20.0, 0.0),
        (23.0, 4.0, 0.0, 0.0),
        (23.0, 4.0, 8.0, 0.0),
        (23.0, 4.0, 16.0, 0.0),
        (26.0, 5.0, 0.0, 0.0),
        (26.0, 5.0, 9.0, 0.0),
        (28.0, 5.0, 10.0, 0.0),
        (16.0, 2.5, 0.0, 30.0),
        (16.0, 2.5, 0.0, 40.0),
        (23.0, 4.0, 0.0, 34.0),
        (23.0, 4.0, 0.0, 38.0),
        (23.0, 4.0, 0.0, 45.0),
        (23.0, 4.0, 0.0, 60.0),
        (26.0, 5.0, 0.0, 45.0),
    ] {
        for seed in 0..4 {
            let usual = apple_in_play(base, spread, step, seed);
            let mut sim = in_play(OutputFps::F120, move |begun| {
                let (first, next) = usual(begun);
                let is_late = (begun - START) * 30 / S % 25 == 11;
                (if is_late { first.max(late) } else { first }, next)
            });
            let given_up = sim.gives_up_until(60);
            sim.assert_in_order();
            let (delay, totals) = (sim.delay(5.0, 60.0), sim.shared.meter().totals);
            println!(
                "{base} + {spread}, step {step}, late {late}, {seed}: {} of {} without an image, {} cut short, given up {given_up}, delay {delay:.1?}, gap {}, jolt {:.1}, generated {:.3}",
                totals.unready,
                totals.planned,
                sim.cut_short(5.0, 60.0),
                sim.longest_gap(5.0, 60.0),
                sim.jolt(5.0, 60.0),
                sim.generated(5.0, 60.0)
            );
        }
    }
}

/// While someone plays the GPU goes to its lowest clock every 24 s or so, for up to 2.3 s. That costs some
/// images, but it goes on with them, and within two seconds the delay is what it is without that.
#[test]
fn a_gpu_at_its_lowest_clock_costs_only_that_moment() {
    // How much longer an image takes then, and the least share of images that are there meanwhile.
    for (base, spread, step, least) in [
        (23.0, 4.0, 8.0, 0.45),
        (23.0, 4.0, 16.0, 0.2),
        (26.0, 5.0, 13.0, 0.2),
        (16.0, 2.5, 20.0, 0.2),
    ] {
        for output in [OutputFps::F60, OutputFps::F120] {
            let run = |step: f64| {
                let usual = apple_in_play(base, spread, 0.0, 7);
                let slow = START + 20 * S..START + 22_300 * MS;
                let mut sim = in_play(output, move |begun| {
                    let (first, next) = usual(begun);
                    let more = if slow.contains(&begun) { step } else { 0.0 };
                    (first + more, next)
                });
                let given_up = sim.gives_up_until(45);
                sim.assert_in_order();
                (sim, given_up)
            };
            let ((usual, _), (sim, given_up)) = (run(0.0), run(step));
            let after = [24.0, 24.0 + ROUND].map(|from| {
                let delay = |sim: &Simulation| sim.delay(from, from + ROUND).0;
                (delay(&sim), delay(&usual))
            });
            let images = [(8.0, 20.0), (20.0, 22.3), (24.0, 45.0)];
            let images = images.map(|(from, to)| sim.generated(from, to));
            let (gap, jolt) = (sim.longest_gap(8.0, 45.0), sim.jolt(8.0, 45.0));
            let what = format!(
                "{base} + {spread}, then {step} more, to {output:?}: delay afterwards and without it {after:.1?}, generated {images:.3?}, gap {gap}, jolt {jolt:.2}"
            );
            println!("probe lowest clock {what}");
            assert!(!given_up, "{what}");
            assert!(images[0] > 0.49 && images[2] > 0.49, "{what}");
            assert!(images[1] > least, "{what}");
            assert!(
                after.iter().all(|(with, without)| *with < without + 1.0),
                "{what}"
            );
            // Without an image the frame before it stays: four refreshes, and one more for a step.
            assert!(gap <= 5 && jolt < 1.5, "{what}");
        }
    }
}

/// An image that misses its refresh gets the one after it, and then the next real frame comes when it should.
#[test]
fn a_late_image_is_seen_for_half_of_its_time() {
    // Frames wait as long as nearly all images need, which is 23 ms. One pair a second takes most of a refresh longer.
    let pair = |begun: u64| (begun - START) * 30 / S;
    let mut sim = in_play(OutputFps::F120, move |begun| {
        (if pair(begun) % 30 == 7 { 30.0 } else { 23.0 }, 4.0)
    });
    sim.run(5.0);
    let late = sim.shared.meter().totals.late;
    assert!(!sim.gives_up_until(35));
    sim.assert_in_order();
    let (short, totals) = (sim.cut_short(5.0, 35.0), sim.shared.meter().totals);
    let late = (totals.late - late) as usize;
    let shown = sim.between(5.0, 35.0);
    let real: Vec<_> = shown.iter().filter(|s| !s.generated).collect();
    let steady = real.windows(2).filter(|w| w[1].refresh - w[0].refresh == 4);
    let (steady, real) = (steady.count(), real.len());
    println!(
        "probe late image: {short} of {late} cut short, {steady} of {real} steady, {totals:?}"
    );
    // The others of these 30 were in time, as their refresh was still far away, or as frames wait a little longer after the first.
    assert!((8..=30).contains(&late) && short == late, "{short}, {late}");
    assert_eq!(totals.unready, 0);
    // One in 8.3 s comes a refresh later, where frames begin to come after another one.
    assert!(steady + 6 >= real, "{steady} of {real}");
}

/// If a core of the GPU is kept awake a pair is ready after 16 to 18 ms instead of 23 to 27, and what that saves is delay.
#[test]
fn quicker_images_take_delay_away_while_playing() {
    for output in [OutputFps::F60, OutputFps::F120] {
        let (usual, quick) = (
            apple_in_play(23.0, 4.0, 0.0, 7),
            apple_in_play(15.5, 2.5, 0.0, 7),
        );
        let mut sim = in_play(output, move |begun| match (begun - START) / S {
            15..35 => quick(begun),
            _ => usual(begun),
        });
        assert!(!sim.gives_up_until(55));
        sim.assert_in_order();
        let delays = [(6.0, 15.0), (25.0, 35.0), (40.0, 55.0)].map(|(a, b)| sim.delay(a, b));
        let (gap, jolt) = (sim.longest_gap(6.0, 55.0), sim.jolt(6.0, 55.0));
        let what = format!(
            "to {output:?}: delay {delays:.1?}, generated {:.3}, gap {gap}, jolt {jolt:.2}",
            sim.generated(6.0, 55.0)
        );
        println!("probe quicker {what}");
        let [before, quick, after] = delays.map(|(p50, _)| p50);
        // Most of a refresh, 8.3 ms.
        assert!(quick < before - 7.0, "{what}");
        assert!((after - before).abs() < 1.0, "{what}");
        assert!(sim.generated(6.0, 55.0) > 0.49, "{what}");
        assert!(gap <= 5 && jolt < 1.5, "{what}");
    }
}

/// Four pairs in a hundred may take as long as they like, and the first ones after a pause. If frames that wait longer let their
/// images still be seen, and those of the pairs that had to wait for them, they do. In four minutes at 45 ms then 4 of 7,000
/// images were missing, and 136 when they did not wait longer: every two seconds a picture that stays for 33 ms in place of 17,
/// which is worse than the delay.
#[test]
fn late_pairs_now_and_then_never_end_generation() {
    let run = |late_ms: f64| {
        let usual = apple_in_play(23.0, 4.0, 0.0, 7);
        let mut sim = in_play(OutputFps::F120, move |begun| {
            let (first, next) = usual(begun);
            let since_pause = begun.saturating_sub(START + 20 * S);
            let is_late = (begun - START) * 30 / S % 25 == 11 || (1..S / 5).contains(&since_pause);
            (if is_late { first.max(late_ms) } else { first }, next)
        });
        // From second 17 to 20 the picture stands still.
        sim.game = Box::new(|i| match i {
            1020..1200 => 510,
            _ => i / 2,
        });
        let given_up = sim.gives_up_until(45);
        sim.assert_in_order();
        (sim, given_up)
    };
    let (calm, _) = run(0.0);
    for late_ms in [45.0, 60.0] {
        let (sim, given_up) = run(late_ms);
        let parts = [(6.0, 16.0), (23.0, 45.0)];
        let delays = parts.map(|(a, b)| (sim.delay(a, b), calm.delay(a, b)));
        let images = parts.map(|(a, b)| (sim.generated(a, b), calm.generated(a, b)));
        let totals = sim.shared.meter().totals;
        // The most lead there is, a refresh, and what is taken from the delay of the plan without such pairs.
        let most = {
            let engine = calm.shared.engine();
            (engine.clock.period_ns() as i64 - engine.lead.lead_ns()) as f64 / 1e6
        };
        let what = format!(
            "{late_ms} ms: delay with and without {delays:.1?}, at most {most:.1} more, generated {images:.3?}, {} of {} not ready, gap {}",
            totals.unready,
            totals.planned,
            sim.longest_gap(23.0, 45.0)
        );
        println!("probe now and then {what}");
        assert!(!given_up, "{what}");
        assert!(
            images.iter().all(|(with, without)| *with > without - 0.05),
            "{what}"
        );
        assert!(
            delays
                .iter()
                .all(|(with, without)| with.0 < without.0 + most + 1.0),
            "{what}"
        );
        // Those that are three refreshes late are missing in any case, and nothing waits for them.
        if late_ms < 50.0 {
            assert!(totals.unready * 200 < totals.planned, "{what}");
        } else {
            let more = |(with, without): &((f64, f64), (f64, f64))| with.0 - without.0;
            assert!(delays.iter().all(|delay| more(delay) < 1.0), "{what}");
        }
    }
}

impl Simulation {
    /// How long the pictures stayed pushed that were seen from one second to another, the longest first.
    fn pushed_ns(&self, from: f64, to: f64) -> Vec<u64> {
        let at = |s: f64| START + (s * 1e9) as u64;
        let end = (self.now, false);
        let after = self.pushes.iter().skip(1).chain([&end]);
        let stays = self
            .pushes
            .iter()
            .zip(after)
            .filter(|((ns, pushed), _)| *pushed && (at(from)..at(to)).contains(ns));
        let mut stays: Vec<u64> = stays.map(|((from, _), (to, _))| to - from).collect();
        stays.sort_unstable_by(|a, b| b.cmp(a));
        stays
    }
}

/// Steps of a place as text has them, see `Simulation::told`.
const STILL: f32 = 100.0 / 255.0;
const DAMAGED: f32 = 140.0 / 255.0;

impl Simulation {
    fn tell_panel(&mut self, picture: &Picture) {
        let is_made = |new: &New| if new.generated { DAMAGED } else { STILL };
        // One that is only drawn again is not looked at: a push has ended then, or the window has changed.
        let Some(level) = picture.new.as_ref().map(is_made) else {
            return;
        };
        let before = self.level;
        self.level = level;
        self.told.push(match &picture.push {
            Some(push) => {
                let (gain, cap) = (push.strength.gain(push.held_ns), push.strength.cap);
                response::pushed(before, level, gain, cap)
            }
            None => level,
        });
    }

    /// How far that place swings from one picture to the next, on average and at most.
    fn swing(&self) -> (f32, f32) {
        let steps = || self.told.windows(2).map(|two| (two[1] - two[0]).abs());
        let most = steps().fold(0.0, f32::max);
        (steps().sum::<f32>() / self.told.len() as f32, most)
    }
}

/// The way to the screen as it was measured or may be, see `Compositor`.
#[derive(Clone, Copy, Debug)]
struct Road {
    way: u64,
    settles: Option<u32>,
    frees_early: bool,
    offset: f64,
}

impl Road {
    fn all() -> impl Iterator<Item = Road> {
        let kinds = [
            (1, None, false),
            (2, None, true),
            (2, None, false),
            (1, Some(8), true),
            (2, Some(8), true),
        ];
        kinds.into_iter().flat_map(|(way, settles, frees_early)| {
            [0.05, 0.55].map(|offset| Road {
                way,
                settles,
                frees_early,
                offset,
            })
        })
    }

    fn lay(self, sim: &mut Simulation) {
        sim.screen.way = Box::new(move |_| self.way);
        (sim.screen.settles, sim.screen.frees_early) = (self.settles, self.frees_early);
        sim.offset = self.offset;
    }
}

type Case = (&'static str, Box<dyn Fn() -> Simulation>);
/// Nothing is pushed here, because there is no refresh to end it at.
const SLOW_SIGNAL: &str = "direct 30 on 60 Hz";

/// Every way to the screen, with a game that moves.
fn ways() -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    let mut add = |name, make: Box<dyn Fn() -> Simulation>| cases.push((name, make));
    add("direct 60 on 120 Hz", Box::new(|| direct(120, 59.94)));
    add("direct 120 on 120 Hz", Box::new(|| direct(120, 119.88)));
    add("direct 60 on 60 Hz", Box::new(|| direct(60, 59.94)));
    // A signal of 30, which the card then says.
    for hz in [60, 120] {
        let name = if hz == 60 {
            SLOW_SIGNAL
        } else {
            "direct 30 on 120 Hz"
        };
        add(
            name,
            Box::new(move || {
                let mut sim = direct(hz, 30.0);
                sim.sink.reset((640, 360), 30);
                sim.changes = ChangeMeter::new(30);
                sim
            }),
        );
    }
    add(
        "direct, a game of 30",
        Box::new(|| {
            let mut sim = direct(120, 59.94);
            sim.game = Box::new(|i| i / 2 * 2);
            sim
        }),
    );
    add(
        "direct without waiting",
        Box::new(|| {
            let mut sim = direct(120, 59.94);
            sim.set(|s| s.screen_sync = ScreenSync::Mati);
            sim
        }),
    );
    add(
        "30 to 60",
        Box::new(|| like_a_card(30, OutputFps::F60, |_| ())),
    );
    add(
        "30 to 120",
        Box::new(|| like_a_card(30, OutputFps::F120, |_| ())),
    );
    add(
        "60 to 120",
        Box::new(|| like_a_card(60, OutputFps::F120, |_| ())),
    );
    add(
        "60 to 120 with a reserve",
        Box::new(|| like_a_card(60, OutputFps::F120, |s| s.reserve = 1)),
    );
    cases
}

#[test]
fn a_push_costs_no_image_and_no_time() {
    for (name, make) in ways() {
        let mut most = 0;
        for road in Road::all() {
            let [plain, pushed] = [Response::Off, Response::Kuat].map(|response| {
                let mut sim = make();
                road.lay(&mut sim);
                sim.set(|s| s.response = response);
                sim.run(9.0);
                sim
            });
            let what = format!("{name}, {road:?}");
            assert!(plain.pushes.iter().all(|(_, pushed)| !pushed), "{what}");
            assert_eq!(plain.shown.len(), pushed.shown.len(), "{what}");
            for (a, b) in plain.shown.iter().zip(&pushed.shown) {
                assert_eq!(a, b, "{what}");
            }
            let stays = pushed.pushed_ns(2.0, 8.0);
            let long = stays.iter().filter(|ns| **ns > 26 * MS).count();
            println!(
                "{what}: {} pushed, {long} too long, longest {:?}",
                stays.len(),
                stays.first()
            );
            assert!(long * 100 <= stays.len(), "{what}: {long} too long");
            most = most.max(stays.len());
        }
        let some = most > 170;
        let direct = name.starts_with("direct") && name != SLOW_SIGNAL;
        assert!(some || !direct, "{name}: {most}");
    }
}

/// Text that stands still is right in every real frame, and damaged in every generated image. A push away from the one and
/// then from the other would make it flicker more, 30 times a second.
#[test]
fn what_only_generated_images_have_wrong_flickers_no_more_than_without_a_push() {
    type Trouble = (&'static str, fn(&mut Simulation));
    let troubles: [Trouble; 3] = [
        ("all is well", |_| ()),
        ("another mode and back", |sim| {
            for i in 1..8 {
                sim.run(0.5 * f64::from(i));
                let direct = i % 2 == 1;
                sim.set(|s| {
                    s.mode = if direct {
                        FrameGenMode::Direct
                    } else {
                        FrameGenMode::Smooth
                    };
                });
            }
        }),
        ("the generator is too slow for a while", |sim| {
            let usual = std::mem::replace(&mut sim.cost, Box::new(|_| USUAL));
            sim.cost = Box::new(move |now| {
                if now < START + 2 * S {
                    usual(now)
                } else {
                    (60.0, 60.0)
                }
            });
        }),
    ];
    for (name, make) in ways() {
        for (trouble, bring) in troubles {
            // Auto on a slow panel is what this Mac gets.
            let [plain, auto, strong] =
                [Response::Off, Response::Auto, Response::Kuat].map(|response| {
                    let mut sim = make();
                    sim.shared.engine().slow_panel = true;
                    sim.set(|s| s.response = response);
                    bring(&mut sim);
                    sim.run(6.0);
                    sim
                });
            let what = format!("{name}, {trouble}");
            println!("{what}: {:?}, {:?}", plain.swing(), strong.swing());
            assert!(plain.told == auto.told, "{what}: {:?}", auto.swing());
            assert!(plain.told == strong.told, "{what}: {:?}", strong.swing());
            let has_generated = plain.swing().1 > 0.1;
            assert!(
                has_generated || name.starts_with("direct"),
                "{what} proves nothing"
            );
        }
    }
}

#[test]
fn it_says_when_nothing_is_pushed_and_why() {
    let after = |mut sim: Simulation, response, slow| {
        sim.shared.engine().slow_panel = slow;
        sim.set(|s| s.response = response);
        sim.run(4.0);
        let engine = sim.shared.engine();
        engine.responds()
    };
    let game = || direct(120, 59.94);
    assert_eq!(after(game(), Response::Off, true), Responds::Off);
    assert_eq!(after(game(), Response::Auto, false), Responds::Off);
    assert_eq!(after(game(), Response::Auto, true), Responds::On);
    assert_eq!(after(game(), Response::Ringan, false), Responds::On);
    let smooth = like_a_card(30, OutputFps::F60, |_| ());
    assert_eq!(
        after(smooth, Response::Kuat, false),
        Responds::NotToGenerated
    );
    // As many pictures as refreshes, when each of them takes one refresh to the screen and when it takes two.
    for (way, said) in [(1, Responds::On), (2, Responds::NotInTime)] {
        let mut sim = direct(60, 59.94);
        sim.screen.way = Box::new(move |_| way);
        assert_eq!(after(sim, Response::Ringan, false), said);
    }
    for (name, make) in ways() {
        let said = after(make(), Response::Ringan, false);
        assert_eq!(said == Responds::NotInTime, name == SLOW_SIGNAL, "{name}");
    }
}

/// At 120 Hz a picture is pushed for two refreshes. One more is what it takes to find out that nothing comes, and one that
/// the display may be late.
#[test]
fn no_picture_stays_pushed() {
    type Trouble = (&'static str, fn(&mut Simulation));
    let troubles: [Trouble; 5] = [
        ("all is well", |_| ()),
        ("the game stands still", |sim| {
            let usual = std::mem::replace(&mut sim.game, Box::new(|i| i));
            sim.game = Box::new(move |i| usual(i.min(301)));
        }),
        ("the game is uneven", |sim| {
            let usual = std::mem::replace(&mut sim.game, Box::new(|i| i));
            sim.game = Box::new(move |i| usual(if i % 17 < 5 { i - i % 17 } else { i }));
        }),
        ("images are late", |sim| {
            sim.cost = Box::new(|now| {
                if now % (S / 2) < 60 * MS {
                    (30.0, 9.0)
                } else {
                    USUAL
                }
            });
        }),
        ("the display loses refreshes", |sim| {
            sim.takes = Box::new(|refresh| refresh % 97 != 7);
        }),
    ];
    let roads = Road::all().filter(|road| road.frees_early == (road.way == 2));
    let roads: Vec<Road> = roads.filter(|road| road.settles.is_none()).collect();
    let cases = ways();
    let each = cases
        .iter()
        .flat_map(|case| roads.iter().map(move |road| (case, *road)));
    for ((name, make), road) in each {
        for (trouble, bring) in troubles {
            let mut sim = make();
            road.lay(&mut sim);
            sim.set(|s| s.response = Response::Kuat);
            bring(&mut sim);
            sim.run(5.0);
            // And then the signal is gone.
            sim.signal_ns = 1e15;
            sim.frames += 1;
            sim.run(7.0);
            assert!(sim.shared.engine().pushed.is_none(), "{name}, {trouble}");
            assert!(!sim.link, "it does not go to sleep: {name}, {trouble}");
            assert!(sim.pushes.last().is_some_and(|(_, pushed)| !pushed));
            let period = S / sim.screen.hz;
            let stays = sim.pushed_ns(1.0, 7.0);
            let longest = stays.first().map_or(0, |ns| ns.div_ceil(period / 10) / 10);
            let over = stays.iter().filter(|ns| **ns > 17 * MS).count();
            println!(
                "{name}, {road:?}, {trouble}: {} pushed, longest {longest} refreshes, {over} over 17 ms",
                stays.len()
            );
            let most = if sim.screen.hz == 120 { 4 } else { 3 };
            assert!(
                longest <= most,
                "{name}, {road:?}, {trouble}: {longest} refreshes"
            );
        }
    }
}

#[test]
fn a_picture_that_is_reset_or_hidden_does_not_stay_pushed() {
    for (name, make) in ways() {
        for hide in [false, true] {
            let mut sim = make();
            sim.set(|s| s.response = Response::Kuat);
            let mut at = 3.0;
            while sim.shared.engine().pushed.is_none() && at < 3.2 {
                at += 0.001;
                sim.run(at);
            }
            sim.signal_ns = 1e15;
            sim.frames += 1;
            if hide {
                drop(sim.shared.engine().show(false));
                assert!(sim.shared.engine().pushed.is_none());
                continue;
            }
            drop(sim.shared.engine().clear());
            sim.run(at + 1.0);
            let engine = sim.shared.engine();
            assert!(engine.pushed.is_none() && engine.shown.is_none(), "{name}");
            drop(engine);
            assert!(!sim.link, "{name}");
            assert!(
                sim.pushes.last().is_some_and(|(_, pushed)| !pushed),
                "{name}"
            );
        }
    }
}

#[test]
fn a_cut_is_not_pushed() {
    let mut sim = direct(120, 60.0);
    sim.set(|s| s.response = Response::Kuat);
    sim.run(1.0);
    let (arrival_ns, points) = (sim.now + MS, ChangeMeter::grid_points(640, 360) as f64);
    let light = |level: u8, at: u64| {
        let bytes = vec![level; 640 * 360 * 3 / 2];
        Frame::from_nv12(640, 360, &bytes, at, at).unwrap()
    };
    let mut push = |i: u64, level: u8, difference: f64| {
        let change = Change {
            strength: difference * difference * points,
            changed: Some(0.9),
        };
        let at = arrival_ns + i * 20 * MS;
        sim.sink.frame(light(level, at), change);
        let next = sim.shared.engine().woken(Line::default());
        let Next::Draw {
            push, new: true, ..
        } = next
        else {
            panic!("{next:?}");
        };
        push
    };
    // A flash, and motion before and after it.
    let pushed: Vec<bool> = [(100, 20.0), (200, 100.0), (100, 100.0), (110, 10.0)]
        .iter()
        .enumerate()
        .map(|(i, (level, difference))| push(i as u64, *level, *difference).is_some())
        .collect();
    assert_eq!(pushed, [true, false, false, true]);
}

/// A cut in a frame that is not shown, because the plan leaves it out or because a newer one came first. The next one shown
/// belongs to the new scene, and the one after that moves like any other.
#[test]
fn a_cut_in_a_frame_that_is_left_out_is_not_pushed() {
    let points = ChangeMeter::grid_points(640, 360) as f64;
    // Whether the frame before the cut is shown too, or only every second one.
    let is_pushed = |by_plan: bool, cut_at: u64| -> Vec<(u64, bool)> {
        let shared = Arc::new(Shared::new());
        let mut sink = Sink::new(shared.clone());
        sink.reset((640, 360), 120);
        let mut settings = Settings {
            response: Response::Kuat,
            output: OutputFps::F60,
            ..Settings::default()
        };
        if !by_plan {
            settings.mode = FrameGenMode::Direct;
        }
        shared.engine().apply(&settings);
        let mut shown = Vec::new();
        for i in 0..400 {
            let level = if i < cut_at { 60 } else { 200 };
            let difference = if i == cut_at { 140.0 } else { 10.0 };
            let change = Change {
                strength: difference * difference * points,
                changed: Some(0.95),
            };
            let at = START + i * S / 120;
            let bytes = vec![level + (i % 2) as u8 * 10; 640 * 360 * 3 / 2];
            let frame = Frame::from_nv12(640, 360, &bytes, at, at).unwrap();
            sink.frame(frame, change);
            // Without the plan it is the screen that has no room for every second one.
            if by_plan || i % 2 == 1 {
                let next = shared.engine().woken(Line::default());
                if let Next::Draw {
                    push, new: true, ..
                } = next
                {
                    shown.push((i, push.is_some()));
                }
            }
        }
        shown
    };
    for by_plan in [true, false] {
        for cut_at in [300, 301] {
            let shown = is_pushed(by_plan, cut_at);
            let near = |(i, _): &&(u64, bool)| (290..320).contains(i);
            let near: Vec<_> = shown.iter().filter(near).collect();
            assert_eq!(near.len(), 15, "every second frame: {near:?}");
            let first = near.iter().position(|(i, _)| *i >= cut_at).unwrap();
            for (n, (i, pushed)) in near.iter().enumerate() {
                let what = format!("by the plan {by_plan}, cut at {cut_at}, shown {i}");
                assert_eq!(*pushed, n != first, "{what}");
            }
        }
    }
}
