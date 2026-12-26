//! Keeps a capture running: finds the card, picks its mode, and opens it again after it was unplugged, went
//! silent, or was held by another app. What to do when is decided by [`SourceMachine`]; this carries it out
//! on a thread of its own, because opening a device blocks.

mod health;
mod history;

use std::iter;
use std::mem;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::Duration;

use b30_core::source_state::{LASTING_NS, SourceAction, SourceEvent, SourceMachine, SourceState};

use self::health::{Health, Verdict};
use self::history::History;
use crate::MediaError;
use crate::capture::{
    CameraAccess, Capture, DeviceInfo, DeviceKind, FrameSink, OnFrame, camera_access, now_ns,
    request_camera_access,
};
use crate::change::FrameSample;
use crate::modes::{
    CaptureMode, ProbeMeter, ProbeResult, Wanted, choose_probed, is_steady, keeps_rate,
    probe_candidates, rank_modes,
};

const TICK: Duration = Duration::from_millis(250);
/// How often to look for devices while none is open.
const SCAN_NS: u64 = 1_000_000_000;
/// When a mode is measured: how long its first frames are ignored, how long the rest is measured, and how
/// late the frame may be that ends it.
const SETTLE_NS: u64 = 400_000_000;
const MEASURE_NS: u64 = 1_600_000_000;
const GRACE_NS: u64 = 200_000_000;
/// How long a mode may stay black before it is measured, when another one showed a picture. Some cards need more
/// than two seconds after a change of mode. Shorter than what the state machine puts up with in use.
const BLACK_START_NS: u64 = 2_500_000_000;
/// How long to wait for the first frame of a mode that is tried.
const GIVE_UP_NS: u64 = 3_000_000_000;
/// How often a remembered mode is opened again without a picture until others get their turn. The console is
/// probably just off.
const MAX_PATIENCE: u32 = 3;
/// The same for a mode that worked before and sends black on time, as a card does while the console is off: for a minute,
/// then the others get their turn, because a card may have a mode that is only black.
const MAX_PATIENCE_BLACK: u32 = 5;
/// How often the other modes are tried again when the last resort stalls. The console may have been off when
/// they were tried, but each time costs seconds of picture.
const MAX_SECOND_LOOKS: u32 = 3;

/// How long a mode that did well before may be slow in use until it is left. The Mac may just be busy.
const SLOW_PATIENCE_NS: u64 = 20_000_000_000;
/// Pixels per second that any card sends without compression: 1080p60. More is at the limit of what USB carries.
const SAFE_LOAD: u64 = 1920 * 1080 * 60;

/// What the user chose, and what was learned before.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SourceConfig {
    /// ID and [`DeviceInfo::choice`] of the device to use. In another USB port a card has another ID, so then only
    /// the choice counts. `None` uses the first capture card, or one of `allowed`.
    pub device: Option<(String, String)>,
    /// Devices of [`DeviceKind::Unknown`] that the user wants to be used like a card, by [`DeviceInfo::choice`].
    /// Others are only offered, see [`SourceStatus::asking`].
    pub allowed: Vec<String>,
    /// Those that the user said are no cards. They are not offered, and opened only when chosen by hand.
    pub refused: Vec<String>,
    /// `None` for Auto: the mode in `tested`, or one found by trying.
    pub mode: Option<CaptureMode>,
    /// Size and rate that Auto tries first.
    pub wanted: Wanted,
    /// Modes that Auto found before, by device model. Take them from [`SourceStatus::tested`], and leave them
    /// out when `wanted` changes, or to try again.
    pub tested: Vec<(String, CaptureMode)>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SourceStatus {
    pub state: SourceState,
    pub device: Option<DeviceInfo>,
    /// While there is no card: devices that may be one, which only the user can say. Those that can do what a card
    /// does come first.
    pub asking: Vec<DeviceInfo>,
    pub mode: Option<CaptureMode>,
    /// The mode being tried by Auto. No frames arrive meanwhile.
    pub trying: Option<CaptureMode>,
    /// What Auto measured since the device was found.
    pub trials: Vec<ModeTrial>,
    /// Worth keeping for [`SourceConfig::tested`], together with [`SourceStatus::wanted`].
    pub tested: Vec<(String, CaptureMode)>,
    /// What [`SourceConfig::wanted`] was.
    pub wanted: Wanted,
    /// How large the frames really are. A device may send another size than its mode says.
    pub frame_size: Option<(u32, u32)>,
    /// Set while many pictures are damaged, see [`FrameSample::damaged`], or after the mode was left because of it.
    pub damage: Option<Damage>,
    /// Names both modes when the device says it runs in another one than `mode`. It is used all the same,
    /// because no mode was free of this or because the user chose it.
    pub mismatch: Option<MediaError>,
    /// Why the device could not be opened, or why nothing usable comes from it. `Busy` stands for any reason
    /// not to open that may pass.
    pub error: Option<MediaError>,
}

/// More than 2% of the pictures of ten seconds were damaged. Nothing says whether by the card, a cable or the port.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Damage {
    /// Where it happened.
    pub mode: CaptureMode,
    /// The mode without compression that is used instead now. `None` if `mode` stays in use, because the user chose it
    /// or because there is nothing better to try.
    pub instead: Option<CaptureMode>,
}

/// A source that recovers by itself. The main thread must run its run loop, as in any app, or macOS does not
/// tell us about devices that come and go.
pub struct Source {
    messages: Sender<Message>,
    /// How many configurations are waiting. A mode that is being tried is given up for them.
    waiting: Arc<AtomicUsize>,
    thread: Option<JoinHandle<()>>,
}

enum Message {
    Configure(SourceConfig),
    Access(bool),
    /// A frame changed the state.
    StateChanged,
    Stop,
}

impl Source {
    /// Frames go to `sink`, on the capture queue, without those that the card damaged. `on_status` is called on a thread of its own whenever
    /// something changed, up to a quarter of a second later. Neither may drop the source, nor wait for the
    /// main thread, which may be waiting in `drop` for them.
    pub fn start(
        config: SourceConfig,
        sink: Box<dyn FrameSink>,
        on_status: impl FnMut(&SourceStatus) + Send + 'static,
    ) -> Result<Source, MediaError> {
        let (messages, inbox) = channel();
        let waiting = Arc::new(AtomicUsize::new(0));
        let (answers, waits) = (messages.clone(), waiting.clone());
        let on_status: OnStatus = Box::new(on_status);
        let thread = std::thread::Builder::new()
            .name("bye30fps.source".to_owned())
            // Built there, because an open capture does not move between threads.
            .spawn(move || Driver::new(System, config, sink, on_status, answers, waits).run(&inbox))
            .map_err(|_| MediaError::Create("source thread"))?;
        Ok(Source {
            messages,
            waiting,
            thread: Some(thread),
        })
    }

    /// Starts over with other choices. The same ones again are a way to retry by hand.
    pub fn configure(&self, config: SourceConfig) {
        self.waiting.fetch_add(1, Relaxed);
        // Fails only when the thread is gone, and then there is nothing to configure.
        _ = self.messages.send(Message::Configure(config));
    }
}

impl Drop for Source {
    /// Closes the device and waits for that. Opening or closing one that is under way has to finish first, which
    /// can take seconds, so an app does this off its main thread or while it quits.
    fn drop(&mut self) {
        self.waiting.fetch_add(1, Relaxed);
        _ = self.messages.send(Message::Stop);
        if let Some(thread) = self.thread.take() {
            _ = thread.join();
        }
    }
}

/// How a mode did when it was tried.
#[derive(Clone, Debug, PartialEq)]
pub struct ModeTrial {
    pub result: ProbeResult,
    /// Whether anything but black came.
    pub picture: bool,
    /// How long only black came before that, or in all.
    pub black_ms: f64,
    /// Whether frames came until the end. If not, the mode does not work or the source paused.
    pub complete: bool,
    pub frame_size: Option<(u32, u32)>,
    /// Set if the device said it was in another mode.
    pub mismatch: Option<MediaError>,
}

impl ModeTrial {
    fn has_its_size(&self) -> bool {
        self.frame_size == Some((self.result.mode.width, self.result.mode.height))
    }

    /// Whether the mode kept all it promised.
    fn is_good(&self) -> bool {
        is_steady(&self.result) && self.has_its_size()
    }

    fn is_wanted(&self, wanted: Wanted) -> bool {
        let mode = &self.result.mode;
        wanted == Some((mode.width, mode.height, mode.nominal_fps()))
    }

    /// Whether it is good, or good enough for who asked for this very size and rate: all frames came whole, only not evenly, as
    /// large ones do while the Mac is busy. The pacer evens that out, but nobody can give back the size. A flash in a compressed
    /// picture is the game's; the cards that flicker do so without compression.
    fn serves(&self, wanted: Wanted) -> bool {
        let result = &self.result;
        self.is_good()
            || self.is_wanted(wanted)
                && self.picture
                && self.complete
                && self.has_its_size()
                && keeps_rate(result)
                && (result.flashes == 0 || result.mode.compressed)
    }

    /// Whether all that was wrong is when the frames came.
    fn is_uneven(&self) -> bool {
        self.picture && self.complete && self.has_its_size() && !is_steady(&self.result)
    }

    fn is_better_than(&self, other: &ModeTrial) -> bool {
        let worth = |t: &ModeTrial| {
            let reached = (t.result.fps / t.result.mode.fps).min(1.0);
            (t.is_good(), reached, -t.result.jitter_ms)
        };
        worth(self) > worth(other)
    }
}

/// One line for the log, with the first reason why the mode is not good.
impl std::fmt::Display for ModeTrial {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let result = &self.result;
        let verdict = if result.fps == 0.0 {
            "no video"
        } else if !self.picture {
            "black"
        } else if !self.has_its_size() {
            "another size"
        } else if !self.complete {
            "stopped"
        } else if !is_steady(result) {
            "uneven"
        } else {
            "good"
        };
        write!(
            f,
            "Trial {}{}: {verdict}, {:.1} fps, jitter {:.1} ms, {} flashes, black for {:.0} ms, frames {:?}",
            result.mode,
            if result.mode.compressed {
                " compressed"
            } else {
                ""
            },
            result.fps,
            result.jitter_ms,
            result.flashes,
            self.black_ms,
            self.frame_size
        )
    }
}

/// Tries one mode for about two seconds.
pub fn probe_mode(id: &str, mode: &CaptureMode) -> Result<ModeTrial, MediaError> {
    probe(&System, id, mode, false, 0, &|| false)
}

/// What the driver needs from the outside world, so that tests can stand in for it.
trait Hardware {
    type Session;
    fn devices(&self) -> Vec<DeviceInfo>;
    fn access(&self) -> CameraAccess;
    fn request_access(&self, answer: Sender<Message>);
    fn open(&self, id: &str, mode: &CaptureMode, f: OnFrame) -> Result<Self::Session, MediaError>;
    /// What is wrong with the mode the device runs in.
    fn mismatch(&self, session: &Self::Session, asked: &CaptureMode) -> Option<MediaError>;
    fn is_connected(&self, session: &Self::Session) -> bool;
    fn problem(&self, session: &Self::Session) -> Option<MediaError>;
    fn now_ns(&self) -> u64;
    fn wait(&self, time: Duration);
}

struct System;

impl Hardware for System {
    type Session = Capture;

    fn devices(&self) -> Vec<DeviceInfo> {
        Capture::devices()
    }

    fn access(&self) -> CameraAccess {
        camera_access()
    }

    fn request_access(&self, answer: Sender<Message>) {
        request_camera_access(move |granted| _ = answer.send(Message::Access(granted)));
    }

    fn open(&self, id: &str, mode: &CaptureMode, f: OnFrame) -> Result<Capture, MediaError> {
        Capture::watch_unchecked(id, mode, f)
    }

    fn mismatch(&self, session: &Capture, asked: &CaptureMode) -> Option<MediaError> {
        session.mismatch(asked)
    }

    fn is_connected(&self, session: &Capture) -> bool {
        session.is_connected()
    }

    fn problem(&self, session: &Capture) -> Option<MediaError> {
        session.problem()
    }

    fn now_ns(&self) -> u64 {
        now_ns()
    }

    fn wait(&self, time: Duration) {
        std::thread::sleep(time);
    }
}

/// Used by the capture queue and the driver.
struct Shared {
    /// Locked for each frame and each tick, only while the machine thinks, which is nanoseconds.
    gate: Mutex<Gate>,
    /// Locked only on the capture queue. A capture is closed before the next one opens, so nobody waits.
    sink: Mutex<Box<dyn FrameSink>>,
}

#[derive(Default)]
struct Gate {
    machine: SourceMachine,
    /// Counts openings. A frame of an earlier one, still under way when it was given up, is ignored.
    session: u64,
}

impl Shared {
    fn gate(&self) -> MutexGuard<'_, Gate> {
        self.gate.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn on(&self, event: SourceEvent) -> Option<SourceAction> {
        let mut gate = self.gate();
        let (_, action) = gate.machine.on(event);
        if matches!(action, Some(SourceAction::Open | SourceAction::Reopen)) {
            gate.session += 1;
        }
        action
    }

    fn state(&self) -> SourceState {
        self.gate().machine.state()
    }
}

type OnStatus = Box<dyn FnMut(&SourceStatus) + Send>;

/// How we came to the mode in use.
#[derive(Clone, Copy, PartialEq)]
enum Origin {
    /// By the user, who is never overruled.
    Chosen,
    /// It was good when it was measured.
    Tested,
    /// Nobody saw a picture in it yet, so it is measured when there is one.
    Unproven,
    /// Nothing works for long, and this one lasted longest.
    LastResort,
}

struct Running<S> {
    capture: S,
    watch: Arc<Watch>,
}

/// The size of the last frame, in one piece. 0 before the first.
#[derive(Default)]
struct Size(AtomicU64);

impl Size {
    fn set(&self, (w, h): (u32, u32)) {
        self.0.store(u64::from(w) << 32 | u64::from(h), Relaxed);
    }

    fn get(&self) -> Option<(u32, u32)> {
        let size = self.0.load(Relaxed);
        (size != 0).then_some(((size >> 32) as u32, size as u32))
    }
}

/// What the capture queue notes about one opening.
#[derive(Default)]
struct Watch {
    /// Arrival of the first frame that was not black, or 0, and of the last frame.
    first_picture_ns: AtomicU64,
    last_ns: AtomicU64,
    size: Size,
    /// Set when the mode is accepted. Frames before that do not count, because another mode may follow.
    accepted: AtomicBool,
    /// For a mode that is not proven.
    trial: Option<Trial>,
    /// Locked for each frame and each tick, for nanoseconds.
    health: Mutex<Health>,
}

impl Watch {
    fn note(&self, arrival_ns: u64, size: (u32, u32), sample: &FrameSample) {
        self.size.set(size);
        self.last_ns.store(arrival_ns, Relaxed);
        if !sample.black && self.first_picture_ns.load(Relaxed) == 0 {
            self.first_picture_ns.store(arrival_ns, Relaxed);
        }
        if let Some(trial) = &self.trial
            && self.has_picture()
        {
            trial.add(arrival_ns, size, sample);
        }
        self.health().add(arrival_ns, sample.black, sample.damaged);
    }

    fn health(&self) -> MutexGuard<'_, Health> {
        self.health.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn has_picture(&self) -> bool {
        self.first_picture_ns.load(Relaxed) != 0
    }

    /// How long there was a picture, if there was one.
    fn lasted_ns(&self) -> Option<u64> {
        let first = self.first_picture_ns.load(Relaxed);
        (first != 0).then(|| self.last_ns.load(Relaxed).saturating_sub(first))
    }
}

struct Driver<H: Hardware> {
    hardware: H,
    config: SourceConfig,
    shared: Arc<Shared>,
    running: Option<Running<H::Session>>,
    origin: Origin,
    history: History,
    /// Modes that worked in an earlier session or lasted in this one, by device model. If one fails it is
    /// only passed over for a while and stays in `status.tested`, because the console or the cable may have
    /// been the reason.
    trusted: Vec<(String, CaptureMode)>,
    /// Modes that did well in use for ten seconds, by device model.
    proven: Vec<(String, CaptureMode)>,
    /// The mode in use while the one in `status.tested` counts as failed.
    substitute: Option<CaptureMode>,
    /// Try all modes, although one is known.
    measure_all: bool,
    /// How the modes did that were tried last.
    trials: Vec<ModeTrial>,
    /// How often the device was opened in vain since the last picture.
    in_vain: u32,
    second_looks: u32,
    /// There was a picture a moment ago, so a mode without one is to blame itself.
    expect_picture: bool,
    /// The remembered mode was opened once more, although another one had a picture just before and it had none.
    doubted: bool,
    /// Take the device at its frames and not at its word: every mode it could use was refused.
    unchecked: bool,
    /// Try the wanted mode although another one is known.
    look_again: bool,
    /// Whether a mode was left because it was slow in use. That is done once.
    left_slow: bool,
    slow_since_ns: Option<u64>,
    status: SourceStatus,
    reported: Option<SourceStatus>,
    on_status: OnStatus,
    messages: Sender<Message>,
    waiting: Arc<AtomicUsize>,
    next_scan_ns: u64,
}

/// Why no mode was found.
enum NoMode {
    /// Something else is to be done first.
    Interrupted,
    Failed(MediaError),
}

impl<H: Hardware> Driver<H> {
    fn new(
        hardware: H,
        config: SourceConfig,
        sink: Box<dyn FrameSink>,
        on_status: OnStatus,
        messages: Sender<Message>,
        waiting: Arc<AtomicUsize>,
    ) -> Self {
        let status = SourceStatus {
            tested: config.tested.clone(),
            wanted: config.wanted,
            ..Default::default()
        };
        let trusted = config.tested.clone();
        Driver {
            hardware,
            config,
            shared: Arc::new(Shared {
                gate: Mutex::default(),
                sink: Mutex::new(sink),
            }),
            running: None,
            origin: Origin::Unproven,
            history: History::default(),
            trusted,
            proven: Vec::new(),
            substitute: None,
            measure_all: false,
            trials: Vec::new(),
            in_vain: 0,
            second_looks: 0,
            expect_picture: false,
            doubted: false,
            unchecked: false,
            look_again: true,
            left_slow: false,
            slow_since_ns: None,
            status,
            reported: None,
            on_status,
            messages,
            waiting,
            next_scan_ns: 0,
        }
    }

    fn run(&mut self, inbox: &Receiver<Message>) {
        self.poll();
        loop {
            let go_on = match inbox.recv_timeout(TICK) {
                Ok(message) => self.receive(message, inbox),
                Err(RecvTimeoutError::Timeout) => {
                    self.poll();
                    true
                }
                Err(RecvTimeoutError::Disconnected) => false,
            };
            if !go_on {
                break;
            }
        }
        self.running = None;
    }

    /// Takes `first` and everything that waits behind it. Of several configurations only the last matters.
    /// Returns false when it is time to stop.
    fn receive(&mut self, first: Message, inbox: &Receiver<Message>) -> bool {
        let (mut config, mut access) = (None, None);
        for message in iter::once(first).chain(inbox.try_iter()) {
            match message {
                Message::Configure(newer) => {
                    self.waiting.fetch_sub(1, Relaxed);
                    config = Some(newer);
                }
                Message::Access(granted) => access = Some(granted),
                Message::StateChanged => {}
                Message::Stop => return false,
            }
        }
        if let Some(config) = config {
            // Asks for access itself.
            self.status = SourceStatus {
                tested: config.tested.clone(),
                wanted: config.wanted,
                ..Default::default()
            };
            self.trusted = config.tested.clone();
            self.config = config;
            self.next_scan_ns = 0;
            self.look_again = true;
            self.forget_device();
            self.start_over();
            self.poll();
        } else if let Some(granted) = access {
            self.feed(if granted {
                SourceEvent::PermissionGranted
            } else {
                SourceEvent::PermissionDenied
            });
        }
        self.report();
        true
    }

    /// Forgets how the device behaved, because it may be another one or the user wants a new attempt.
    fn forget_device(&mut self) {
        self.history = History::default();
        self.substitute = None;
        self.measure_all = false;
        self.trials.clear();
        self.in_vain = 0;
        self.second_looks = 0;
        self.expect_picture = false;
        self.doubted = false;
        self.unchecked = false;
        self.left_slow = false;
        self.slow_since_ns = None;
        self.status.damage = None;
    }

    /// Closes the device and begins as if it had just been found.
    fn start_over(&mut self) {
        self.running = None;
        let mut gate = self.shared.gate();
        gate.machine = SourceMachine::default();
        gate.session += 1;
    }

    fn poll(&mut self) {
        match &self.running {
            Some(running) if !self.hardware.is_connected(&running.capture) => {
                self.next_scan_ns = 0;
                self.feed(SourceEvent::DeviceGone);
            }
            Some(running) => {
                self.status.error = self.hardware.problem(&running.capture);
                self.status.frame_size = running.watch.size.get();
                self.trust_mode();
                self.judge_mode();
                self.judge_use();
            }
            None => self.look_around(),
        }
        // Asked only now: the above may have taken seconds to open the device.
        let ns = self.hardware.now_ns();
        self.feed(SourceEvent::Tick { ns });
        self.report();
    }

    /// Notes that the mode in use lasts.
    fn trust_mode(&mut self) {
        let (Some(running), Some(mode), Some(device)) =
            (&self.running, self.status.mode, &self.status.device)
        else {
            return;
        };
        let lasts = running.watch.lasted_ns().is_some_and(|ns| ns >= LASTING_NS);
        if lasts && !self.is_trusted(&mode) {
            self.trusted.push((device.model.clone(), mode));
        }
    }

    fn is_trusted(&self, mode: &CaptureMode) -> bool {
        let model = self.status.device.as_ref().map(|d| &d.model);
        let mut trusted = self.trusted.iter();
        trusted.any(|(m, trusted)| Some(m) == model && trusted.is_same(mode))
    }

    /// Once there is a picture in a mode that nobody had seen one in: goes back to the remembered mode if there
    /// is one, else measures this one and keeps it or finds a better one. Measuring does not disturb the
    /// picture, the rest interrupts it once.
    fn judge_mode(&mut self) {
        let (Some(running), Some(mode), Some(device)) =
            (&self.running, self.status.mode, self.status.device.clone())
        else {
            return;
        };
        if self.origin != Origin::Unproven || !running.watch.has_picture() {
            return;
        }
        if self.known(&device).is_none() {
            let Some(trial) = running.watch.trial.as_ref().filter(|t| t.is_done()) else {
                return;
            };
            let trial = trial.outcome(&mode, self.status.mismatch.clone());
            let good = trial.serves(self.config.wanted);
            self.trials.retain(|t| !t.result.mode.is_same(&mode));
            self.trials.push(trial);
            self.show_trials();
            let usable = self.usable(&device);
            let mut better = usable.iter().take_while(|m| !m.is_same(&mode));
            if good && better.all(|m| self.was_worse(m)) {
                self.remember(mode);
                return;
            }
        }
        self.change_mode();
    }

    /// Whether the mode sent something when it was tried, but was not good. One that sent nothing may have failed only
    /// because there was no signal.
    fn was_worse(&self, mode: &CaptureMode) -> bool {
        let wanted = self.config.wanted;
        let bad = |t: &ModeTrial| t.result.fps > 0.0 && !t.serves(wanted);
        let mut trials = self.trials.iter();
        trials.any(|t| t.result.mode.is_same(mode) && bad(t))
    }

    /// Opens the device again in the mode that is to be used now. There is a picture, so the next one has to have one.
    fn change_mode(&mut self) {
        self.expect_picture = true;
        self.status.mode = None;
        self.start_over();
        self.feed(SourceEvent::DeviceFound);
    }

    /// Watches the mode in use. If it does not keep up for long, or sends damaged pictures, it is left for a lighter one, but
    /// never against the user's choice. For damage that is a mode without compression, so it happens once as well.
    fn judge_use(&mut self) {
        let (Some(running), Some(mode), Some(device)) =
            (&self.running, self.status.mode, self.status.device.clone())
        else {
            return;
        };
        let verdict = running.watch.health().verdict(mode.fps);
        let now = self.hardware.now_ns();
        if verdict != Some(Verdict::Slow) {
            self.slow_since_ns = None;
        }
        let may_leave = self.origin == Origin::Tested;
        let is_it =
            |(model, known): &(String, CaptureMode)| *model == device.model && known.is_same(&mode);
        let was_good = self.proven.iter().any(is_it);
        match verdict {
            None => {}
            Some(Verdict::Good) => {
                if !was_good {
                    self.proven.push((device.model, mode));
                }
                self.status.damage.take_if(|d| d.mode.is_same(&mode));
            }
            Some(Verdict::Damaged) => {
                // Without compression there is nothing better, whatever the reason is.
                let leaves = may_leave && mode.compressed;
                let instead = leaves.then(|| self.lighter(&device, &mode, false));
                let instead = instead.flatten();
                self.status.damage = Some(Damage { mode, instead });
                if instead.is_some() {
                    self.history.failed_for_good(&mode, now);
                    // The mode stays remembered: the next time the cable may be another one.
                    self.substitute = instead;
                    self.change_mode();
                }
            }
            Some(Verdict::Slow) => {
                let since = *self.slow_since_ns.get_or_insert(now);
                let waits = was_good && now.saturating_sub(since) < SLOW_PATIENCE_NS;
                if !may_leave || self.left_slow || waits {
                    return;
                }
                let Some(instead) = self.lighter(&device, &mode, true) else {
                    return;
                };
                self.left_slow = true;
                self.proven.retain(|known| !is_it(known));
                self.trusted.retain(|known| !is_it(known));
                self.history.failed_for_good(&mode, now);
                self.forget_mode(&mode);
                self.remember(instead);
                self.change_mode();
            }
        }
    }

    /// The best mode that asks no more of the card than this one. Without compression a large picture may be too much for
    /// it after all, so such a mode has to have proven itself.
    fn lighter(
        &self,
        device: &DeviceInfo,
        than: &CaptureMode,
        or_compressed: bool,
    ) -> Option<CaptureMode> {
        let load =
            |m: &CaptureMode| u64::from(m.width) * u64::from(m.height) * u64::from(m.nominal_fps());
        let is_proven = |mode: &CaptureMode| {
            let mut proven = self.proven.iter();
            proven.any(|(model, m)| *model == device.model && m.is_same(mode))
        };
        self.usable(device).into_iter().find(|m| {
            let fits = if m.compressed {
                or_compressed
            } else {
                load(m) <= SAFE_LOAD || is_proven(m)
            };
            fits && !m.is_same(than)
                && load(m) <= load(than)
                && m.nominal_fps() >= 50
                && !self.was_worse(m)
        })
    }

    /// The mode to use without trying: the one Auto found before, or else its substitute.
    fn known(&self, device: &DeviceInfo) -> Option<CaptureMode> {
        let known = [self.saved(device), self.substitute];
        let good = |m: &CaptureMode| !self.history.has_failed(m) && !self.history.has_refused(m);
        known.into_iter().flatten().find(good)
    }

    /// The mode Auto found before, if the device still offers it.
    fn saved(&self, device: &DeviceInfo) -> Option<CaptureMode> {
        let (_, mode) = self
            .status
            .tested
            .iter()
            .find(|(m, _)| *m == device.model)?;
        offered(device, mode)
    }

    /// The candidates of Auto that are not known to be bad.
    fn usable(&self, device: &DeviceInfo) -> Vec<CaptureMode> {
        let mut modes = probe_candidates(&device.modes, self.config.wanted);
        modes.retain(|m| !self.history.has_failed(m) && !self.history.has_refused(m));
        modes
    }

    fn show_trials(&mut self) {
        self.status.trials.clone_from(&self.trials);
    }

    fn remember(&mut self, mode: CaptureMode) {
        let Some(device) = self.status.device.clone() else {
            return;
        };
        self.origin = Origin::Tested;
        let saved = self.saved(&device).filter(|saved| !saved.is_same(&mode));
        if let Some(saved) = saved.filter(|saved| self.is_trusted(saved)) {
            self.history.failed(&saved, self.hardware.now_ns());
            self.substitute = Some(mode);
            return;
        }
        self.substitute = None;
        self.status.tested.retain(|(m, _)| *m != device.model);
        self.status.tested.push((device.model, mode));
    }

    /// The mode is no longer to be used without trying.
    fn forget_mode(&mut self, mode: &CaptureMode) {
        self.origin = Origin::Unproven;
        self.substitute.take_if(|m| m.is_same(mode));
        if let Some(device) = &self.status.device {
            let is_it =
                |(m, known): &(String, CaptureMode)| *m == device.model && known.is_same(mode);
            self.status.tested.retain(|known| !is_it(known));
        }
    }

    /// While nothing is open: whether the device came or went, or access changed in System Settings.
    fn look_around(&mut self) {
        let now = self.hardware.now_ns();
        if now < self.next_scan_ns {
            return;
        }
        self.next_scan_ns = now + SCAN_NS;
        let state = self.shared.state();
        let devices = self.hardware.devices();
        if matches!(state, SourceState::NoDevice | SourceState::Lost) {
            self.status.asking = asking(&devices, &self.config);
            if let Some(device) = pick(devices, &self.config, self.status.device.as_ref()) {
                self.status.asking.clear();
                self.status.trials.clear();
                self.status.mode = None;
                self.forget_device();
                self.status.device = Some(device);
                self.feed(SourceEvent::DeviceFound);
            }
            return;
        }
        let id = self.status.device.as_ref().map(|device| &device.id);
        if !devices.iter().any(|device| Some(&device.id) == id) {
            self.feed(SourceEvent::DeviceGone);
        } else if state == SourceState::Denied && self.hardware.access() == CameraAccess::Allowed {
            self.feed(SourceEvent::PermissionGranted);
        }
    }

    /// Tells the machine and does what it says, until there is nothing left to do.
    fn feed(&mut self, event: SourceEvent) {
        let mut next = Some(event);
        while let Some(event) = next {
            if matches!(
                event,
                SourceEvent::DeviceGone | SourceEvent::PermissionDenied
            ) {
                self.running = None;
                (self.status.frame_size, self.status.mismatch) = (None, None);
                self.status.damage = None;
            }
            next = match self.shared.on(event) {
                Some(SourceAction::AskPermission) => self.ask(),
                Some(SourceAction::Open) => self.open(false),
                Some(SourceAction::Reopen) => self.open(true),
                // Frames only, which do not come through here.
                Some(SourceAction::ResetPipeline) | None => None,
            };
        }
    }

    fn ask(&mut self) -> Option<SourceEvent> {
        match self.hardware.access() {
            CameraAccess::Allowed => Some(SourceEvent::PermissionGranted),
            CameraAccess::Denied => Some(SourceEvent::PermissionDenied),
            CameraAccess::NotAsked => {
                self.hardware.request_access(self.messages.clone());
                None
            }
        }
    }

    /// Opens the device, `again` if it was open before. Returns what the machine has to know.
    fn open(&mut self, again: bool) -> Option<SourceEvent> {
        // Closes the device before `watch` is read, so nothing is added to it any more.
        let ended = self.running.take().map(|running| running.watch);
        self.status.frame_size = None;
        self.report();
        if self.waiting.load(Relaxed) > 0 {
            return None;
        }
        let device = self.status.device.clone()?;
        let mode = again.then(|| self.mode_again(ended.as_deref(), &device));
        let result = self.open_mode(&device, mode.flatten());
        self.status.trying = None;
        self.status.mismatch = None;
        let error = match result {
            Ok((running, mismatch)) => {
                self.running = Some(running);
                self.status.mismatch = mismatch;
                self.status.error = None;
                return None;
            }
            Err(NoMode::Interrupted) => return None,
            Err(NoMode::Failed(error)) => error,
        };
        self.status.error = Some(error.clone());
        Some(match error {
            MediaError::DeviceGone => {
                self.next_scan_ns = self.hardware.now_ns() + SCAN_NS;
                SourceEvent::DeviceGone
            }
            MediaError::NoCameraAccess(_) => SourceEvent::PermissionDenied,
            _ => SourceEvent::OpenFailedBusy,
        })
    }

    /// Opens `mode`, or the one that should be used. If the device then runs in another one, finds another.
    /// That ends: a mode is refused once, and when none is left they are used all the same.
    fn open_mode(
        &mut self,
        device: &DeviceInfo,
        mut mode: Option<CaptureMode>,
    ) -> Result<(Running<H::Session>, Option<MediaError>), NoMode> {
        loop {
            let mode = match mode.take() {
                Some(mode) => mode,
                None => self.find_mode(device)?,
            };
            self.status.mode = Some(mode);
            let watch = Arc::new(Watch {
                trial: (self.origin == Origin::Unproven).then(Trial::default),
                ..Default::default()
            });
            let on_frame = self.on_frame(watch.clone(), mode.nominal_fps());
            let picky = !self.unchecked && matches!(self.origin, Origin::Tested | Origin::Unproven);
            match self.hardware.open(&device.id, &mode, on_frame) {
                Ok(capture) => {
                    let mismatch = self.hardware.mismatch(&capture, &mode);
                    if mismatch.is_none() || !picky {
                        watch.accepted.store(true, Relaxed);
                        return Ok((Running { capture, watch }, mismatch));
                    }
                    // Closed here, before another mode is opened.
                }
                Err(MediaError::NoSuchMode(_)) if picky => {}
                Err(error) => return Err(NoMode::Failed(error)),
            }
            self.history.refused(&mode);
            if self.origin == Origin::Tested && !self.is_trusted(&mode) {
                self.forget_mode(&mode);
            }
            if self.waiting.load(Relaxed) > 0 {
                return Err(NoMode::Interrupted);
            }
        }
    }

    /// The mode for another attempt after the last one ended. `None` to find one by trying.
    fn mode_again(&mut self, ended: Option<&Watch>, device: &DeviceInfo) -> Option<CaptureMode> {
        let mode = self.status.mode?;
        let expected = mem::take(&mut self.expect_picture);
        let watch = ended?;
        let lasted = watch.lasted_ns();
        if let Some(lasted) = lasted {
            let at = watch.last_ns.load(Relaxed);
            self.history.stalled(&mode, at, lasted);
            self.in_vain = 0;
            self.doubted = false;
        } else {
            self.history.no_picture();
            self.in_vain += 1;
        }
        let only_black = lasted.is_none() && watch.last_ns.load(Relaxed) != 0;
        let trusts_black = only_black && self.is_trusted(&mode);
        let patience = if trusts_black {
            MAX_PATIENCE_BLACK
        } else {
            MAX_PATIENCE
        };
        // There is no picture to interrupt now, so this is the time to go back to a mode that failed long ago.
        if self.origin != Origin::Chosen
            && let Some(saved) = self.saved(device)
            && self.history.second_chance(&saved, self.hardware.now_ns())
        {
            self.origin = Origin::Tested;
            return Some(saved);
        }
        match self.origin {
            Origin::LastResort if lasted.is_some() && self.second_looks < MAX_SECOND_LOOKS => {
                self.second_looks += 1;
                self.expect_picture = true;
                return None;
            }
            Origin::Chosen | Origin::LastResort => return Some(mode),
            Origin::Tested if lasted.is_none() && !expected && self.in_vain <= patience => {
                return Some(mode);
            }
            // The console may be black for some seconds just now, as between its logo and its menu.
            Origin::Tested if expected && trusts_black && !self.doubted => {
                self.doubted = true;
                self.expect_picture = true;
                return Some(mode);
            }
            Origin::Tested if lasted.is_none() && expected => {
                // Another mode had a picture just before, so perhaps this one no longer works.
                self.measure_all = true;
                self.expect_picture = true;
                return None;
            }
            Origin::Tested | Origin::Unproven => {}
        }
        if self.history.has_failed(&mode) {
            if !self.is_trusted(&mode) {
                self.forget_mode(&mode);
            }
            self.expect_picture = true;
            return None;
        }
        if lasted.is_some() {
            return Some(mode);
        }
        // Perhaps the card shows nothing in this mode, so the next one gets its turn. A remembered one stays
        // remembered, and is back in use as soon as there is a picture.
        let at = self.usable(device).iter().position(|m| m.is_same(&mode));
        let mut next = at.map_or(0, |at| at + 1);
        if next >= self.usable(device).len() {
            next = 0;
            self.stop_checking();
        }
        let next = self.usable(device).get(next).copied()?;
        let known = self.known(device);
        self.origin = if known.is_some_and(|m| m.is_same(&next)) {
            Origin::Tested
        } else {
            Origin::Unproven
        };
        Some(next)
    }

    /// Gives refused modes a chance, when the others do not help. There must not be no picture only because of
    /// what the device says about itself. Returns whether that adds any.
    fn stop_checking(&mut self) -> bool {
        let more = self.history.any_refused();
        self.unchecked |= more;
        self.history.forgive_refusals();
        more
    }

    /// The user's mode, the one that worked before, or the best one found by trying.
    fn find_mode(&mut self, device: &DeviceInfo) -> Result<CaptureMode, NoMode> {
        let chosen = self.config.mode.and_then(|mode| offered(device, &mode));
        let measure_all = mem::take(&mut self.measure_all);
        if let Some(mode) = chosen {
            self.origin = Origin::Chosen;
            return Ok(mode);
        }
        if let Some(known) = self.known(device).filter(|_| !measure_all) {
            let mode = self.look_again(device)?.unwrap_or(known);
            self.origin = Origin::Tested;
            return Ok(mode);
        }
        self.origin = Origin::Unproven;
        self.trials.clear();
        self.try_modes(device, &self.usable(device), 0)?;
        self.try_silent_ones_again(device)?;
        let works = |t: &ModeTrial| t.result.fps > 0.0 && (t.picture || !self.expect_picture);
        if !self.trials.iter().any(works) && self.stop_checking() {
            self.try_modes(device, &self.usable(device), 0)?;
        }
        let wanted = self.config.wanted;
        let best = choose_trial(&self.trials, wanted).cloned();
        // A picture for a few seconds is more than none.
        let least_bad = self.history.least_bad();
        let hopeless = |t: &ModeTrial| self.expect_picture && !t.picture && least_bad.is_some();
        if let Some(best) = best.filter(|best| !hopeless(best)) {
            // Without a picture nobody can tell whether a mode is good. It is measured when there is one.
            if best.picture {
                self.remember(best.result.mode);
            }
            return Ok(best.result.mode);
        }
        if let Some(mode) = least_bad {
            self.origin = Origin::LastResort;
            return Ok(mode);
        }
        let mut usable = self.usable(device).into_iter();
        usable
            .next()
            .or_else(|| rank_modes(&device.modes, wanted).first().copied())
            .ok_or(NoMode::Failed(MediaError::Capture(
                "the device lists no video modes".to_owned(),
            )))
    }

    /// Another mode than the wanted one may be in use only because that one was uneven on a bad day. So it is tried once
    /// more after each start of the app and each change of the settings. Returns it if it is good now.
    fn look_again(&mut self, device: &DeviceInfo) -> Result<Option<CaptureMode>, NoMode> {
        let wanted = self.config.wanted;
        let is_wanted = |m: &CaptureMode| wanted == Some((m.width, m.height, m.nominal_fps()));
        let is_due = mem::take(&mut self.look_again);
        if !is_due || self.known(device).is_some_and(|m| is_wanted(&m)) {
            return Ok(None);
        }
        let mut modes = self.usable(device);
        modes.retain(is_wanted);
        self.trials.clear();
        self.try_modes(device, &modes, 0)?;
        let serves = |t: &&ModeTrial| t.picture && t.serves(wanted);
        let mut good = self.trials.iter().filter(serves);
        let mode = good.next().map(|t| t.result.mode);
        if let Some(mode) = mode {
            self.status.tested.retain(|(m, _)| *m != device.model);
            self.status.tested.push((device.model.clone(), mode));
        }
        Ok(mode)
    }

    /// If a mode had a picture and better ones before it did not, or not to the end, the console may just have
    /// started in between. So those get one more try.
    fn try_silent_ones_again(&mut self, device: &DeviceInfo) -> Result<(), NoMode> {
        if !self.trials.iter().any(|t| t.picture) {
            return Ok(());
        }
        let trial = |mode: &CaptureMode| self.trials.iter().find(|t| t.result.mode.is_same(mode));
        let usable = self.usable(device).into_iter();
        let silent: Vec<CaptureMode> = usable
            .take_while(|m| !trial(m).is_some_and(|t| t.picture && t.serves(self.config.wanted)))
            .filter(|m| trial(m).is_some_and(|t| !t.picture || !t.complete))
            .collect();
        self.try_modes(device, &silent, BLACK_START_NS)
    }

    /// Tries these modes, best first, until one is good.
    /// `black_ns` is how long a mode may stay black before it is measured.
    fn try_modes(
        &mut self,
        device: &DeviceInfo,
        modes: &[CaptureMode],
        black_ns: u64,
    ) -> Result<(), NoMode> {
        for mode in modes {
            self.status.trying = Some(*mode);
            self.show_trials();
            self.report();
            let waiting = self.waiting.clone();
            let stop = move || waiting.load(Relaxed) > 0;
            match self.try_mode(device, mode, black_ns, &stop) {
                Ok(trial) => {
                    let good = trial.serves(self.config.wanted);
                    self.trials.retain(|t| !t.result.mode.is_same(mode));
                    self.trials.push(trial);
                    // Black is good enough only as long as nothing shows that the console is on.
                    let on = self.expect_picture || self.trials.iter().any(|t| t.picture);
                    if good && (!on || self.trials.last().is_some_and(|t| t.picture)) {
                        // All that follow rank lower.
                        break;
                    }
                }
                Err(MediaError::WrongMode { .. }) => self.history.refused(mode),
                Err(
                    error @ (MediaError::DeviceGone
                    | MediaError::DeviceBusy
                    | MediaError::NoCameraAccess(_)),
                ) => return Err(NoMode::Failed(error)),
                // This mode does not work, another one may.
                Err(_) => {}
            }
            if stop() {
                return Err(NoMode::Interrupted);
            }
        }
        self.show_trials();
        Ok(())
    }

    /// Tries a mode, and right after that once more if it was uneven, as a good one can be while the Mac is busy with
    /// something else. The better attempt counts.
    fn try_mode(
        &self,
        device: &DeviceInfo,
        mode: &CaptureMode,
        black_ns: u64,
        stop: &dyn Fn() -> bool,
    ) -> Result<ModeTrial, MediaError> {
        let check = !self.unchecked;
        let probe = || probe(&self.hardware, &device.id, mode, check, black_ns, stop);
        let first = probe()?;
        if !first.is_uneven() || first.serves(self.config.wanted) || stop() {
            return Ok(first);
        }
        let second = probe().ok().filter(|t| t.is_better_than(&first));
        Ok(second.unwrap_or(first))
    }

    /// What happens to each frame, on the capture queue.
    fn on_frame(&self, watch: Arc<Watch>, signal_hz: u32) -> OnFrame {
        let shared = self.shared.clone();
        let messages = self.messages.clone();
        let session = shared.gate().session;
        let mut first = true;
        Box::new(move |frame, sample| {
            if !watch.accepted.load(Relaxed) {
                return;
            }
            let mut gate = shared.gate();
            if gate.session != session {
                return;
            }
            let before = gate.machine.state();
            let (state, action) = gate.machine.on(SourceEvent::Frame {
                ns: frame.arrival_ns(),
                size: frame.size(),
                black: sample.black,
            });
            drop(gate);
            watch.note(frame.arrival_ns(), frame.size(), sample);
            if state != before {
                // Rare, so it may allocate. Fails only when the driver is gone, which closes this capture.
                _ = messages.send(Message::StateChanged);
            }
            if sample.held {
                return;
            }
            let mut sink = shared.sink.lock().unwrap_or_else(PoisonError::into_inner);
            if mem::take(&mut first) || action == Some(SourceAction::ResetPipeline) {
                sink.reset(frame.size(), signal_hz);
            }
            sink.frame(frame, sample.change);
        })
    }

    fn report(&mut self) {
        self.status.state = self.shared.state();
        if self.reported.as_ref() != Some(&self.status) {
            (self.on_status)(&self.status);
            self.reported = Some(self.status.clone());
        }
    }
}

/// The device's own entry for a mode. What an older version saved does not say whether a mode is compressed, so that only
/// counts if there is a choice.
fn offered(device: &DeviceInfo, mode: &CaptureMode) -> Option<CaptureMode> {
    let otherwise = CaptureMode {
        compressed: !mode.compressed,
        ..*mode
    };
    let find = |mode: &CaptureMode| device.modes.iter().find(|m| m.is_same(mode)).copied();
    find(mode).or_else(|| find(&otherwise))
}

/// The best mode among those that sent anything: with a picture before without, then the wanted one if it will do, then steady,
/// then in the size it promised. Where nothing is wanted, a steady picture in another size is of more use than an uneven one in
/// the right size.
fn choose_trial(trials: &[ModeTrial], wanted: Wanted) -> Option<&ModeTrial> {
    let worth = |t: &ModeTrial| {
        let asked_for = t.is_wanted(wanted) && t.serves(wanted);
        (t.picture, asked_for, is_steady(&t.result), t.has_its_size())
    };
    let sent = || trials.iter().filter(|t| t.result.fps > 0.0);
    let best = sent().map(worth).max()?;
    let results: Vec<ProbeResult> = sent()
        .filter(|t| worth(t) == best)
        .map(|t| t.result)
        .collect();
    let mode = choose_probed(&results, wanted)?;
    sent().find(|t| t.result.mode.is_same(&mode))
}

/// The device to use, if it is there. `last` is the one used before, which is waited for.
fn pick(
    devices: Vec<DeviceInfo>,
    config: &SourceConfig,
    last: Option<&DeviceInfo>,
) -> Option<DeviceInfo> {
    let last = last.map(|device| (device.id.clone(), device.choice()));
    let Some((id, choice)) = config.device.clone().or(last) else {
        let at = automatic(&devices, config)?;
        return devices.into_iter().nth(at);
    };
    let is_it = |d: &DeviceInfo| d.choice() == choice;
    let at = devices
        .iter()
        .position(|d| d.id == id && is_it(d))
        .or_else(|| devices.iter().position(is_it))
        // Without a choice by the user any other card will do.
        .or_else(|| {
            config
                .device
                .is_none()
                .then(|| automatic(&devices, config))
                .flatten()
        })?;
    devices.into_iter().nth(at)
}

/// The device to use when the user chose none by hand.
fn automatic(devices: &[DeviceInfo], config: &SourceConfig) -> Option<usize> {
    let card = devices.iter().position(|d| d.kind == DeviceKind::Card);
    card.or_else(|| {
        let mut unknown = devices.iter();
        unknown.position(|d| {
            let choice = d.choice();
            d.kind == DeviceKind::Unknown
                && config.allowed.contains(&choice)
                && !config.refused.contains(&choice)
        })
    })
}

/// What to ask the user about, see [`SourceStatus::asking`].
fn asking(devices: &[DeviceInfo], config: &SourceConfig) -> Vec<DeviceInfo> {
    if config.device.is_some() || automatic(devices, config).is_some() {
        return Vec::new();
    }
    // 1080p at 50 fps or more, as cards do and nearly no webcam does.
    let is_fast = |d: &DeviceInfo| d.modes.iter().any(|m| m.height >= 1080 && m.fps > 49.0);
    let unknown = devices
        .iter()
        .filter(|d| d.kind == DeviceKind::Unknown && !config.refused.contains(&d.choice()));
    let mut unknown: Vec<_> = unknown.cloned().collect();
    unknown.sort_by_key(|d| !is_fast(d));
    unknown
}

/// Measures the frames of one mode for two seconds, on the capture queue.
struct Trial {
    /// How long it may stay black at first. Those frames are not measured.
    black_ns: u64,
    /// Arrival of the first frame, of the one that begins the measurement, and of the first that was not black, or 0.
    first_ns: AtomicU64,
    begun_ns: AtomicU64,
    picture_ns: AtomicU64,
    last_ns: AtomicU64,
    done: AtomicBool,
    size: Size,
    /// The driver takes this lock only when the trial is done or its capture closed, so the capture queue never
    /// waits.
    measured: Mutex<ProbeMeter>,
}

impl Default for Trial {
    fn default() -> Self {
        Trial {
            black_ns: 0,
            first_ns: AtomicU64::new(0),
            begun_ns: AtomicU64::new(0),
            picture_ns: AtomicU64::new(0),
            last_ns: AtomicU64::new(0),
            done: AtomicBool::new(false),
            size: Size::default(),
            measured: Mutex::new(ProbeMeter::with_capacity(512)),
        }
    }
}

impl Trial {
    fn add(&self, arrival_ns: u64, size: (u32, u32), sample: &FrameSample) {
        if self.is_done() {
            return;
        }
        self.size.set(size);
        // Only the capture queue writes these.
        let keep_first = |time: &AtomicU64| {
            if time.load(Relaxed) == 0 {
                time.store(arrival_ns, Relaxed);
            }
            time.load(Relaxed)
        };
        self.last_ns.store(arrival_ns, Relaxed);
        let first = keep_first(&self.first_ns);
        if !sample.black {
            keep_first(&self.picture_ns);
        }
        let begun = self.begun_ns.load(Relaxed) != 0;
        if !begun && sample.black && arrival_ns.saturating_sub(first) < self.black_ns {
            return;
        }
        let age = arrival_ns.saturating_sub(keep_first(&self.begun_ns));
        if age > SETTLE_NS + MEASURE_NS {
            self.done.store(true, Relaxed);
        } else if age >= SETTLE_NS {
            self.measured()
                .add(arrival_ns, sample.luma, sample.transport_ns);
        }
    }

    fn is_done(&self) -> bool {
        self.done.load(Relaxed)
    }

    /// When to stop waiting for it, if it was begun at `started_ns`.
    fn deadline_ns(&self, started_ns: u64) -> u64 {
        let measuring = SETTLE_NS + MEASURE_NS + GRACE_NS;
        match (self.first_ns.load(Relaxed), self.begun_ns.load(Relaxed)) {
            (0, _) => started_ns + GIVE_UP_NS,
            (first, 0) => first + self.black_ns + measuring,
            (_, begun) => begun + measuring,
        }
    }

    fn measured(&self) -> MutexGuard<'_, ProbeMeter> {
        self.measured.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn outcome(&self, mode: &CaptureMode, mismatch: Option<MediaError>) -> ModeTrial {
        let picture = self.picture_ns.load(Relaxed);
        let seen = if picture == 0 {
            self.last_ns.load(Relaxed)
        } else {
            picture
        };
        ModeTrial {
            result: self.measured().result(*mode),
            picture: picture != 0,
            black_ms: seen.saturating_sub(self.first_ns.load(Relaxed)) as f64 / 1e6,
            complete: self.is_done(),
            frame_size: self.size.get(),
            mismatch,
        }
    }
}

/// Tries a mode. With `check`, fails if the device says it runs in another one. Black does not count for the first
/// `black_ns`.
fn probe<H: Hardware>(
    hardware: &H,
    id: &str,
    mode: &CaptureMode,
    check: bool,
    black_ns: u64,
    stop: &dyn Fn() -> bool,
) -> Result<ModeTrial, MediaError> {
    let trial = Arc::new(Trial {
        black_ns,
        ..Default::default()
    });
    let on_frame: OnFrame = {
        let trial = trial.clone();
        Box::new(move |frame, sample| trial.add(frame.arrival_ns(), frame.size(), sample))
    };
    let capture = hardware.open(id, mode, on_frame)?;
    let mismatch = hardware.mismatch(&capture, mode);
    if check && let Some(error) = mismatch {
        return Err(error);
    }
    let started = hardware.now_ns();
    while !trial.is_done() && !stop() && hardware.now_ns() < trial.deadline_ns(started) {
        if !hardware.is_connected(&capture) {
            return Err(MediaError::DeviceGone);
        }
        hardware.wait(Duration::from_millis(50));
    }
    let ended = hardware.now_ns();
    drop(capture);
    if !trial.is_done() {
        // It went silent, and the rate up to the last frame would not show it.
        trial.measured().stopped(ended);
    }
    Ok(trial.outcome(mode, mismatch))
}

#[cfg(test)]
mod tests;
