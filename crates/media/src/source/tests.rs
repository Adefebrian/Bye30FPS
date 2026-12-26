//! The driver with a simulated card, on simulated time.

use b30_core::cadence::Change;
use objc2_core_foundation::Type;

use super::*;
use crate::capture::{Eyes, FrameSink};
use crate::change::FrameSample;
use crate::frame::{Frame, FramePool};

const MS: u64 = 1_000_000;

#[derive(Default)]
struct World {
    now_ms: u64,
    devices: Vec<DeviceInfo>,
    access: Option<CameraAccess>,
    busy: bool,
    /// What each mode really delivers, else its nominal rate.
    real_fps: Vec<(CaptureMode, f64)>,
    size: Option<(u32, u32)>,
    black: bool,
    /// A card that sends only black until it was opened this many times.
    black_openings: usize,
    silent: bool,
    /// Modes that stop this long after every opening.
    dies_after_ms: Vec<(CaptureMode, u64)>,
    /// Modes the card has no video in at all.
    dead: Vec<CaptureMode>,
    /// Modes the card does not switch to, by its own account.
    refused: Vec<CaptureMode>,
    /// Modes in which it sends nothing but black.
    dark: Vec<CaptureMode>,
    /// Modes with real pictures, which are looked at as those of a real card.
    shows: Vec<(CaptureMode, Frame)>,
    /// Modes that begin with so much black after every opening, at half the rate.
    dark_ms: Vec<(CaptureMode, u64)>,
    /// Modes with frames in another size.
    other_size: Vec<(CaptureMode, (u32, u32))>,
    /// The same, but only for the first so many openings of the mode.
    bad_days: Vec<(CaptureMode, usize, f64)>,
    /// Modes that keep their rate for so long after every opening, and what they deliver then.
    tired_after_ms: Vec<(CaptureMode, u64, f64)>,
    /// Modes in which one frame in ten is 12 ms late. None is missing.
    uneven: Vec<CaptureMode>,
    /// Modes in which it damages one in so many frames.
    damages: Vec<(CaptureMode, u64)>,
    /// From when to when it sends nothing, whatever is done.
    gaps: Vec<(u64, u64)>,
    /// It sends nothing until it is opened again.
    stuck: bool,
    /// Filled again and again, because new frames of this size take long.
    pools: Vec<((u32, u32), FramePool)>,
    problem: Option<MediaError>,
    unplug_at_ms: Option<u64>,
    /// How long opening blocks, and how long after it the first frame comes.
    slow_start_ms: (u64, u64),
    openings: usize,
    opened: Vec<CaptureMode>,
    all_opened: Vec<CaptureMode>,
    running: Option<Running>,
    asked: Vec<Sender<Message>>,
}

struct Running {
    number: usize,
    id: String,
    mode: CaptureMode,
    on_frame: OnFrame,
    eyes: Eyes,
    frames: u64,
    since_ms: u64,
    /// How often this mode was opened, with this time.
    openings: usize,
}

#[derive(Clone, Default)]
struct Fake(Arc<Mutex<World>>);

struct Session {
    world: Fake,
    number: usize,
    id: String,
}

impl Drop for Session {
    fn drop(&mut self) {
        self.world.with(|w| {
            if w.running.as_ref().is_some_and(|r| r.number == self.number) {
                w.running = None;
            }
        });
    }
}

impl Fake {
    fn with<R>(&self, f: impl FnOnce(&mut World) -> R) -> R {
        f(&mut self.0.lock().unwrap())
    }

    /// Lets a millisecond pass and sends what the card sends in it.
    fn step(&self) {
        self.with(|w| {
            w.now_ms += 1;
            let now = w.now_ms;
            let black = w.black || w.openings <= w.black_openings;
            if w.unplug_at_ms == Some(now) {
                w.devices.clear();
            }
            let Some(running) = &mut w.running else {
                return;
            };
            let gap = w.gaps.iter().any(|(from, to)| (*from..*to).contains(&now));
            if w.silent || gap || w.stuck || !w.devices.iter().any(|d| d.id == running.id) {
                return;
            }
            let age = now.saturating_sub(running.since_ms);
            let dies = w.dies_after_ms.iter().find(|(m, _)| *m == running.mode);
            if dies.is_some_and(|(_, ms)| age > *ms) || w.dead.contains(&running.mode) {
                return;
            }
            let real = w.real_fps.iter().find(|(m, _)| *m == running.mode);
            let bad_day = w.bad_days.iter().find(|(m, _, _)| *m == running.mode);
            let bad_day = bad_day.filter(|(_, openings, _)| running.openings <= *openings);
            let fps = real.map_or(running.mode.fps, |(_, fps)| *fps);
            let fps = bad_day.map_or(fps, |(_, _, fps)| *fps);
            let late = w.dark_ms.iter().find(|(m, _)| *m == running.mode);
            let dark_ms = late.map_or(0, |(_, ms)| *ms);
            let mut due = (age as f64 - age.min(dark_ms) as f64 / 2.0) * fps / 1000.0;
            let tired = w.tired_after_ms.iter().find(|(m, _, _)| *m == running.mode);
            if let Some((_, ms, slow)) = tired {
                due -= age.saturating_sub(*ms) as f64 * (fps - slow) / 1000.0;
            }
            let mut due = due as u64;
            if w.uneven.contains(&running.mode) && due.is_multiple_of(10) {
                let before = age.saturating_sub(12) as f64 * fps / 1000.0;
                due = (before as u64).max(due.saturating_sub(1));
            }
            if due > running.frames {
                running.frames = due;
                if let Some((_, picture)) = w.shows.iter().find(|(m, _)| *m == running.mode) {
                    let buffer = picture.pixel_buffer().retain();
                    let frame = Frame::from_pixel_buffer(buffer, now * MS, now * MS).unwrap();
                    let (frame, sample) = running.eyes.see(frame).unwrap();
                    (running.on_frame)(frame, &sample);
                    return;
                }
                let black = black || w.dark.contains(&running.mode) || age < dark_ms;
                let other = w.other_size.iter().find(|(m, _)| *m == running.mode);
                let own = (running.mode.width, running.mode.height);
                let size = w.size.or(other.map(|(_, size)| *size)).unwrap_or(own);
                if !w.pools.iter().any(|(s, _)| *s == size) {
                    let pool = FramePool::new(size.0, size.1).unwrap();
                    w.pools.push((size, pool));
                }
                let (_, pool) = w.pools.iter().find(|(s, _)| *s == size).unwrap();
                let frame = pool.frame(now * MS, now * MS).unwrap();
                let damages = w.damages.iter().find(|(m, _)| *m == running.mode);
                let damaged = damages.is_some_and(|(_, every)| due.is_multiple_of(*every));
                let sample = FrameSample {
                    change: Change {
                        strength: 0.0,
                        changed: Some(0.0),
                    },
                    luma: if black { 16.0 } else { 90.0 },
                    lowest: 16,
                    highest: 90,
                    black,
                    damaged,
                    held: damaged,
                    transport_ns: Some(MS),
                };
                (running.on_frame)(frame, &sample);
            }
        });
    }
}

impl Hardware for Fake {
    type Session = Session;

    fn devices(&self) -> Vec<DeviceInfo> {
        self.with(|w| w.devices.clone())
    }

    fn access(&self) -> CameraAccess {
        self.with(|w| w.access.unwrap_or(CameraAccess::Allowed))
    }

    fn request_access(&self, answer: Sender<Message>) {
        self.with(|w| w.asked.push(answer));
    }

    fn open(&self, id: &str, mode: &CaptureMode, on_frame: OnFrame) -> Result<Session, MediaError> {
        self.with(|w| {
            if !w.devices.iter().any(|d| d.id == id) {
                return Err(MediaError::DeviceGone);
            }
            if w.busy {
                return Err(MediaError::DeviceBusy);
            }
            assert!(w.running.is_none(), "opened twice at once");
            w.opened.push(*mode);
            w.all_opened.push(*mode);
            let openings = w.all_opened.iter().filter(|m| *m == mode).count();
            w.stuck = false;
            w.openings += 1;
            let number = w.openings;
            w.now_ms += w.slow_start_ms.0;
            w.running = Some(Running {
                number,
                id: id.to_owned(),
                mode: *mode,
                on_frame,
                eyes: Eyes::new(mode),
                frames: 0,
                since_ms: w.now_ms + w.slow_start_ms.1,
                openings,
            });
            Ok(Session {
                world: self.clone(),
                number,
                id: id.to_owned(),
            })
        })
    }

    fn is_connected(&self, session: &Session) -> bool {
        self.with(|w| w.devices.iter().any(|d| d.id == session.id))
    }

    fn mismatch(&self, _: &Session, asked: &CaptureMode) -> Option<MediaError> {
        let refused = self.with(|w| w.refused.contains(asked));
        refused.then_some(MediaError::WrongMode {
            asked: *asked,
            got: Some(mode(640, 480, 30.0)),
        })
    }

    fn problem(&self, _: &Session) -> Option<MediaError> {
        self.with(|w| w.problem.clone())
    }

    fn now_ns(&self) -> u64 {
        self.with(|w| w.now_ms * MS)
    }

    fn wait(&self, time: Duration) {
        for _ in 0..time.as_millis() {
            self.step();
        }
    }
}

/// Writes down what the pipeline would see.
#[derive(Clone, Default)]
struct Log(Arc<Mutex<Logged>>);

#[derive(Default)]
struct Logged {
    resets: Vec<(u32, u32)>,
    frames: usize,
}

impl FrameSink for Log {
    fn frame(&mut self, f: Frame, _: Change) {
        let mut log = self.0.lock().unwrap();
        assert_eq!(
            log.resets.last(),
            Some(&f.size()),
            "a frame of an unknown size"
        );
        log.frames += 1;
    }

    fn reset(&mut self, size: (u32, u32), _: u32) {
        self.0.lock().unwrap().resets.push(size);
    }
}

struct Rig {
    world: Fake,
    log: Log,
    driver: Driver<Fake>,
    inbox: Receiver<Message>,
    states: Arc<Mutex<Vec<SourceState>>>,
}

impl Rig {
    fn new(world: World, config: SourceConfig) -> Rig {
        let world = Fake(Arc::new(Mutex::new(world)));
        let log = Log::default();
        let states = Arc::new(Mutex::new(Vec::new()));
        let seen = states.clone();
        let (messages, inbox) = channel();
        let driver = Driver::new(
            world.clone(),
            config,
            Box::new(log.clone()),
            Box::new(move |status| {
                let mut seen = seen.lock().unwrap();
                if seen.last() != Some(&status.state) {
                    seen.push(status.state);
                }
            }),
            messages,
            Arc::default(),
        );
        Rig {
            world,
            log,
            driver,
            inbox,
            states,
        }
    }

    /// What `run` does, for this long.
    fn run(&mut self, ms: u64) {
        let end = self.world.with(|w| w.now_ms) + ms;
        while self.world.with(|w| w.now_ms) < end {
            self.driver.poll();
            for _ in 0..TICK.as_millis() {
                self.world.step();
                if let Ok(message) = self.inbox.try_recv() {
                    assert!(self.driver.receive(message, &self.inbox));
                }
            }
        }
    }

    fn state(&self) -> SourceState {
        self.driver.status.state
    }

    fn states(&self) -> Vec<SourceState> {
        std::mem::take(&mut self.states.lock().unwrap())
    }

    fn opened(&self) -> Vec<CaptureMode> {
        self.world.with(|w| std::mem::take(&mut w.opened))
    }

    fn frames(&self) -> usize {
        std::mem::take(&mut self.log.0.lock().unwrap().frames)
    }

    fn resets(&self) -> Vec<(u32, u32)> {
        self.log.0.lock().unwrap().resets.clone()
    }
}

fn mode(width: u32, height: u32, fps: f64) -> CaptureMode {
    CaptureMode {
        width,
        height,
        fps,
        fourcc: u32::from_be_bytes(*b"yuvs"),
        compressed: false,
    }
}

fn device(id: &str, model: &str, kind: DeviceKind) -> DeviceInfo {
    DeviceInfo {
        id: id.to_owned(),
        name: id.to_owned(),
        model: model.to_owned(),
        kind,
        modes: vec![mode(1920, 1080, 60.0), mode(2560, 1440, 60.0)],
    }
}

fn card() -> DeviceInfo {
    device("port 1", "UHC08", DeviceKind::Card)
}

/// A card whose mode is known, so that nothing is tried first.
fn known() -> SourceConfig {
    SourceConfig {
        tested: vec![("UHC08".to_owned(), mode(2560, 1440, 60.0))],
        ..Default::default()
    }
}

fn with_card() -> World {
    World {
        devices: vec![card()],
        ..Default::default()
    }
}

use SourceState::*;

#[test]
fn a_known_card_goes_live_at_once() {
    let mut rig = Rig::new(with_card(), known());
    rig.run(1_000);
    assert_eq!(rig.states(), [Starting, Live]);
    assert_eq!(rig.opened(), [mode(2560, 1440, 60.0)]);
    assert!((55..=60).contains(&rig.frames()));
    assert_eq!(rig.resets(), [(2560, 1440)]);
    assert_eq!(rig.driver.status.frame_size, Some((2560, 1440)));
}

#[test]
fn auto_tries_modes_and_remembers_the_best() {
    let mut world = with_card();
    world.real_fps = vec![(mode(2560, 1440, 60.0), 18.0)];
    let mut rig = Rig::new(world, SourceConfig::default());
    rig.run(6_000);
    assert_eq!(rig.state(), Live);
    let (best, liar) = (mode(1920, 1080, 60.0), mode(2560, 1440, 60.0));
    // The liar gets a second try, for it may have been a bad moment.
    assert_eq!(rig.opened(), [liar, liar, best, best]);
    let status = &rig.driver.status;
    assert_eq!(status.mode, Some(best));
    assert_eq!(status.tested, [("UHC08".to_owned(), best)]);
    assert_eq!(status.trying, None);
    assert_eq!(status.trials.len(), 2);
    assert!(
        (status.trials[0].result.fps - 18.0).abs() < 1.0,
        "{status:?}"
    );
    // The next time it is used straight away.
    rig.world.with(|w| w.devices.clear());
    rig.run(1_000);
    rig.world.with(|w| w.devices.push(card()));
    rig.run(1_500);
    assert_eq!(rig.state(), Live);
    assert_eq!(rig.opened(), [best]);
}

#[test]
fn a_damaged_frame_is_not_handed_on() {
    let mut world = with_card();
    world.damages = vec![(best(), 100)];
    let mut rig = Rig::new(world, known());
    rig.run(10_000);
    assert_eq!(rig.states(), [Starting, Live]);
    assert!((593..=594).contains(&rig.frames()));
}

fn best() -> CaptureMode {
    mode(2560, 1440, 60.0)
}

fn safe() -> CaptureMode {
    mode(1920, 1080, 60.0)
}

/// How many times the card was opened since the last look.
fn openings(rig: &Rig) -> usize {
    rig.opened().len()
}

#[test]
fn a_mode_found_without_a_picture_is_measured_with_one() {
    let mut world = with_card();
    world.black = true;
    let mut rig = Rig::new(world, SourceConfig::default());
    rig.run(9_000);
    assert_eq!(rig.state(), NoSignal);
    assert_eq!(rig.driver.status.tested, []);
    // One opening to try the mode, one to use it, and then the next one because it stayed black.
    assert_eq!(rig.opened(), [best(), best(), safe()]);
    rig.world.with(|w| w.black = false);
    rig.run(250);
    assert_eq!(rig.state(), Live);
    assert_eq!(rig.driver.status.tested, [], "not measured yet");
    rig.run(6_000);
    let status = &rig.driver.status;
    assert_eq!((status.state, status.mode), (Live, Some(best())));
    assert_eq!(status.tested, [("UHC08".to_owned(), best())]);
    assert!(is_steady(&status.trials.last().unwrap().result));
    assert_eq!(rig.opened(), [best(); 2], "interrupted once");
}

#[test]
fn a_good_mode_is_measured_without_an_interruption() {
    let mut world = with_card();
    world.black = true;
    let mut rig = Rig::new(world, SourceConfig::default());
    // Black for as long as the first trial and a little more.
    rig.run(3_500);
    assert_eq!(rig.opened(), [best(); 2]);
    rig.world.with(|w| w.black = false);
    rig.run(4_000);
    assert_eq!(rig.driver.status.tested, [("UHC08".to_owned(), best())]);
    assert_eq!(openings(&rig), 0);
}

#[test]
fn a_liar_behind_a_black_start_is_replaced() {
    for silent in [false, true] {
        let mut world = with_card();
        (world.black, world.silent) = (!silent, silent);
        let mut rig = Rig::new(world, SourceConfig::default());
        rig.run(20_000);
        assert_eq!(rig.state(), NoSignal);
        // Only the real picture shows that it cannot keep up.
        rig.world.with(|w| {
            (w.black, w.silent) = (false, false);
            w.real_fps = vec![(best(), 18.0)];
        });
        rig.run(20_000);
        let status = &rig.driver.status;
        assert_eq!((status.state, status.mode), (Live, Some(safe())));
        assert_eq!(status.tested, [("UHC08".to_owned(), safe())]);
        rig.opened();
        rig.run(30_000);
        assert_eq!(openings(&rig), 0, "settled");
    }
}

/// While nothing comes, each attempt takes the next mode, because the card may have no video in this one.
#[test]
fn a_dead_mode_is_not_held_on_to() {
    let mut world = with_card();
    world.silent = true;
    world.dead = vec![best()];
    let mut rig = Rig::new(world, SourceConfig::default());
    rig.run(10_000);
    rig.world.with(|w| w.silent = false);
    rig.run(40_000);
    let status = &rig.driver.status;
    assert_eq!((status.state, status.mode), (Live, Some(safe())));
    assert_eq!(status.tested, [("UHC08".to_owned(), safe())]);
}

#[test]
fn a_mode_that_dies_is_not_chosen() {
    let mut world = with_card();
    world.dies_after_ms = vec![(best(), 600)];
    let mut rig = Rig::new(world, SourceConfig::default());
    rig.run(20_000);
    let status = &rig.driver.status;
    let probe = status.trials.iter().find(|t| t.result.mode == best());
    assert!(probe.unwrap().result.fps < 20.0, "{status:?}");
    assert_eq!((status.state, status.mode), (Live, Some(safe())));
    assert_eq!(status.tested, [("UHC08".to_owned(), safe())]);
    assert_eq!(rig.opened(), [best(), safe(), best(), safe()]);
}

#[test]
fn a_tested_mode_that_keeps_dying_is_replaced_for_the_session() {
    let mut world = with_card();
    world.dies_after_ms = vec![(best(), 600)];
    let mut rig = Rig::new(world, known());
    rig.run(35_000);
    let status = &rig.driver.status;
    assert_eq!((status.state, status.mode), (Live, Some(safe())));
    assert_eq!(status.tested, known().tested);
    // Used twice, and then the other one tried and used.
    assert_eq!(rig.opened(), [best(), best(), safe(), safe()]);
}

#[test]
fn a_console_that_was_off_does_not_cost_the_tested_mode() {
    let mut rig = Rig::new(with_card(), known());
    for _ in 0..4 {
        rig.world.with(|w| w.silent = false);
        rig.run(12_000);
        assert_eq!(rig.state(), Live);
        rig.world.with(|w| w.silent = true);
        rig.run(30_000);
        assert_eq!(rig.state(), NoSignal);
    }
    assert_eq!(rig.driver.status.tested, known().tested);
    assert!(rig.opened().iter().all(|m| *m == best()));
}

#[test]
fn a_mode_the_user_chose_stays() {
    let mut world = with_card();
    world.dies_after_ms = vec![(best(), 600)];
    let config = SourceConfig {
        mode: Some(best()),
        ..Default::default()
    };
    let mut rig = Rig::new(world, config);
    rig.run(40_000);
    assert!(rig.opened().iter().all(|m| *m == best()));
}

#[test]
fn a_mode_the_card_does_not_switch_to_is_passed_over() {
    for config in [SourceConfig::default(), known()] {
        // One known from before is only replaced for the session.
        let saved = config.tested.first().map_or(safe(), |(_, mode)| *mode);
        let mut world = with_card();
        world.refused = vec![best()];
        let mut rig = Rig::new(world, config);
        rig.run(8_000);
        let status = &rig.driver.status;
        assert_eq!((status.state, status.mode), (Live, Some(safe())));
        assert_eq!(status.tested, [("UHC08".to_owned(), saved)]);
        assert_eq!(status.error, None);
    }
}

#[test]
fn a_known_reason_for_no_picture_is_reported() {
    let mut world = with_card();
    world.silent = true;
    world.problem = Some(MediaError::NoIoSurface);
    let mut rig = Rig::new(world, known());
    rig.run(8_000);
    assert_eq!(rig.state(), NoSignal);
    assert_eq!(rig.driver.status.error, Some(MediaError::NoIoSurface));
}

#[test]
fn unplugged_and_plugged_into_another_port() {
    let mut rig = Rig::new(with_card(), known());
    rig.run(1_000);
    rig.world.with(|w| w.devices.clear());
    rig.run(5_000);
    assert_eq!(rig.states(), [Starting, Live, Lost]);
    rig.frames();
    let moved = device("port 2", "UHC08", DeviceKind::Card);
    rig.world.with(|w| w.devices.push(moved));
    rig.run(2_000);
    assert_eq!(rig.states(), [Starting, Live]);
    assert!(rig.frames() > 40);
    assert_eq!(rig.resets().len(), 2, "the pipeline starts over");
}

#[test]
fn a_black_start_is_cured_by_opening_again() {
    let mut world = with_card();
    world.black_openings = 1;
    let mut rig = Rig::new(world, known());
    rig.run(4_500);
    assert_eq!(rig.states(), [Starting, Live]);
    assert_eq!(rig.opened().len(), 2);
}

#[test]
fn a_slow_start_is_not_silence() {
    let mut world = with_card();
    world.slow_start_ms = (4_000, 2_000);
    let mut rig = Rig::new(world, known());
    rig.run(8_000);
    assert_eq!(rig.states(), [Starting, Live]);
    assert_eq!(rig.opened().len(), 1);
}

#[test]
fn a_silent_card_is_reopened_and_comes_back() {
    let mut rig = Rig::new(with_card(), known());
    rig.run(1_000);
    rig.world.with(|w| w.silent = true);
    rig.run(30_000);
    // The attempts every 10 s do not show.
    assert_eq!(rig.states(), [Starting, Live, Starting, NoSignal]);
    assert_eq!(openings(&rig), 4);
    rig.world.with(|w| w.silent = false);
    rig.run(250);
    assert_eq!(rig.state(), Live);
}

#[test]
fn a_new_size_resets_before_its_first_frame() {
    let mut rig = Rig::new(with_card(), known());
    rig.run(500);
    rig.world.with(|w| w.size = Some((32, 32)));
    rig.run(500);
    // `Log` checks that no frame arrives before the reset for its size.
    assert_eq!(rig.resets(), [(2560, 1440), (32, 32)]);
    assert_eq!(rig.state(), Live);
    assert_eq!(rig.opened().len(), 1);
}

#[test]
fn a_busy_card_is_tried_until_it_is_free() {
    let mut world = with_card();
    world.busy = true;
    let mut rig = Rig::new(world, known());
    rig.run(7_000);
    assert_eq!(rig.state(), Busy);
    assert_eq!(rig.driver.status.error, Some(MediaError::DeviceBusy));
    rig.world.with(|w| w.busy = false);
    rig.run(2_500);
    assert_eq!(rig.state(), Live);
    assert_eq!(rig.driver.status.error, None);
}

#[test]
fn unplugged_while_busy_and_while_trying_modes() {
    let mut world = with_card();
    world.busy = true;
    let mut rig = Rig::new(world, known());
    rig.run(1_000);
    rig.world.with(|w| w.devices.clear());
    rig.run(1_500);
    assert_eq!(rig.state(), Lost);

    let mut world = with_card();
    world.unplug_at_ms = Some(700);
    let mut rig = Rig::new(world, SourceConfig::default());
    rig.run(4_000);
    assert_eq!(rig.opened().len(), 1, "gone while the first mode was tried");
    assert_eq!(rig.state(), Lost);
}

#[test]
fn permission_is_asked_once_and_noticed_later() {
    let mut world = with_card();
    world.access = Some(CameraAccess::NotAsked);
    let mut rig = Rig::new(world, known());
    rig.run(3_000);
    assert_eq!(rig.state(), NeedsPermission);
    let mut asked = rig.world.with(|w| std::mem::take(&mut w.asked));
    assert_eq!(asked.len(), 1);
    rig.world.with(|w| w.access = Some(CameraAccess::Denied));
    asked.remove(0).send(Message::Access(false)).unwrap();
    rig.run(5_000);
    assert_eq!(rig.state(), Denied);
    assert_eq!(rig.opened(), [], "never opened without permission");
    // Allowed in System Settings.
    rig.world.with(|w| w.access = Some(CameraAccess::Allowed));
    rig.run(1_500);
    assert_eq!(rig.state(), Live);
}

#[test]
fn only_a_card_is_picked_by_itself() {
    let obs = device("obs", "OBS", DeviceKind::Virtual);
    let webcam = device("webcam", "C920", DeviceKind::Camera);
    let others = vec![obs.clone(), webcam.clone()];
    let auto = SourceConfig::default();
    assert_eq!(pick(others.clone(), &auto, None), None);
    let all = [others.clone(), vec![card()]].concat();
    assert_eq!(pick(all.clone(), &auto, None), Some(card()));
    // Not either when the card was unplugged.
    assert_eq!(pick(others.clone(), &auto, Some(&card())), None);
    // An unknown device only if the user said so, however well it looks.
    let unknown = device("usb", "USB3 Video", DeviceKind::Unknown);
    let with = |more: &[DeviceInfo]| [others.as_slice(), more].concat();
    let alone = with(std::slice::from_ref(&unknown));
    assert_eq!(pick(alone.clone(), &auto, None), None);
    let allowed = SourceConfig {
        allowed: vec![unknown.choice()],
        ..Default::default()
    };
    assert_eq!(pick(alone, &allowed, None), Some(unknown.clone()));
    let twin = DeviceInfo {
        name: "Other product with the same numbers".to_owned(),
        ..unknown.clone()
    };
    assert_eq!(
        pick(with(std::slice::from_ref(&twin)), &allowed, None),
        None
    );
    // A card goes first.
    let beside = with(&[unknown.clone(), card()]);
    assert_eq!(pick(beside, &allowed, None), Some(card()));
    // A known webcam does not become a card that way.
    let webcams = SourceConfig {
        allowed: vec![webcam.choice(), obs.choice()],
        ..Default::default()
    };
    assert_eq!(pick(others, &webcams, None), None);
    // By hand anything goes, and is waited for.
    let by_hand = |device: &DeviceInfo| SourceConfig {
        device: Some((device.id.clone(), device.choice())),
        ..Default::default()
    };
    assert_eq!(pick(all, &by_hand(&obs), None), Some(obs.clone()));
    assert_eq!(pick(vec![card(), webcam], &by_hand(&obs), None), None);
    // In another port, but not another product, not even in the same port.
    let moved = DeviceInfo {
        id: "other port".to_owned(),
        ..unknown.clone()
    };
    let chosen = by_hand(&unknown);
    assert_eq!(pick(vec![moved.clone()], &chosen, None), Some(moved));
    assert_eq!(pick(vec![twin], &chosen, None), None);
}

#[test]
fn a_refused_device_is_neither_offered_nor_opened() {
    let unknown = |id| device(id, id, DeviceKind::Unknown);
    let (a, b) = (unknown("a"), unknown("b"));
    let world = World {
        devices: vec![a.clone(), b.clone()],
        ..Default::default()
    };
    let refusing = |refused: &[&DeviceInfo]| SourceConfig {
        refused: refused.iter().map(|d| d.choice()).collect(),
        ..Default::default()
    };
    let mut rig = Rig::new(world, refusing(&[&a]));
    rig.run(3_000);
    assert_eq!(rig.driver.status.asking, std::slice::from_ref(&b), "next");
    rig.driver.waiting.fetch_add(1, Relaxed);
    let messages = rig.driver.messages.clone();
    messages
        .send(Message::Configure(refusing(&[&a, &b])))
        .unwrap();
    rig.run(3_000);
    assert_eq!((rig.state(), rig.driver.status.asking.len()), (NoDevice, 0));
    // Plugged in again.
    let devices = rig.world.with(|w| std::mem::take(&mut w.devices));
    rig.run(3_000);
    rig.world.with(|w| w.devices = devices);
    rig.run(3_000);
    assert_eq!((rig.state(), rig.driver.status.asking.len()), (NoDevice, 0));
    assert!(rig.opened().is_empty());
    // Not even if it was allowed before, but by hand.
    let mut config = refusing(&[&a]);
    config.allowed = vec![a.choice()];
    assert_eq!(pick(vec![a.clone()], &config, None), None);
    config.device = Some((a.id.clone(), a.choice()));
    assert_eq!(pick(vec![a.clone()], &config, None), Some(a));
}

#[test]
fn a_device_that_may_be_a_card_is_offered_and_not_opened() {
    let unknown = device("usb", "USB3 Video", DeviceKind::Unknown);
    let slow = DeviceInfo {
        modes: vec![mode(1920, 1080, 30.0), mode(640, 480, 60.0)],
        ..device("slow", "USB2.0 Video", DeviceKind::Unknown)
    };
    let mut world = World {
        devices: vec![
            slow.clone(),
            device("webcam", "C920", DeviceKind::Camera),
            unknown.clone(),
        ],
        ..Default::default()
    };
    let mut rig = Rig::new(std::mem::take(&mut world), SourceConfig::default());
    rig.run(5_000);
    assert_eq!(rig.state(), NoDevice);
    assert_eq!(rig.driver.status.asking, [unknown.clone(), slow]);
    assert!(rig.opened().is_empty());
    // One click.
    let config = SourceConfig {
        allowed: vec![unknown.choice()],
        ..Default::default()
    };
    rig.driver.waiting.fetch_add(1, Relaxed);
    let messages = rig.driver.messages.clone();
    messages.send(Message::Configure(config.clone())).unwrap();
    rig.run(8_000);
    assert_eq!((rig.state(), rig.driver.status.asking.len()), (Live, 0));
    assert_eq!(rig.driver.status.device, Some(unknown.clone()));
    // A card needs no question, and one that was chosen by hand is waited for without.
    let mut rig = Rig::new(with_card(), known());
    rig.world.with(|w| w.devices.push(unknown.clone()));
    rig.run(1_000);
    assert_eq!((rig.state(), rig.driver.status.asking.len()), (Live, 0));
    let by_hand = SourceConfig {
        device: Some((card().id, card().choice())),
        ..known()
    };
    let world = World {
        devices: vec![unknown],
        ..Default::default()
    };
    let mut rig = Rig::new(world, by_hand);
    rig.run(3_000);
    assert_eq!((rig.state(), rig.driver.status.asking.len()), (NoDevice, 0));
}

#[test]
fn a_new_choice_starts_over() {
    let mut rig = Rig::new(with_card(), known());
    rig.run(1_000);
    // Only the last of several counts.
    let messages = rig.driver.messages.clone();
    for chosen in [safe(), best(), safe()] {
        let config = SourceConfig {
            mode: Some(chosen),
            ..known()
        };
        rig.driver.waiting.fetch_add(1, Relaxed);
        messages.send(Message::Configure(config)).unwrap();
    }
    rig.run(1_000);
    assert_eq!(rig.state(), Live);
    assert_eq!(rig.opened(), [best(), safe()]);
    assert_eq!(rig.driver.waiting.load(Relaxed), 0);
}

#[test]
fn stopping_goes_before_everything_else() {
    let mut rig = Rig::new(with_card(), known());
    let messages = rig.driver.messages.clone();
    rig.driver.waiting.fetch_add(2, Relaxed);
    messages.send(Message::Configure(known())).unwrap();
    messages.send(Message::Stop).unwrap();
    let inbox = rig.inbox;
    rig.driver.run(&inbox);
    assert_eq!(rig.world.with(|w| w.openings), 0);
}

/// Deaths soon after opening and after a while, with and without a mode known from before.
#[test]
fn a_mode_that_does_not_last_is_left_for_good() {
    for dies in [600, 2_100, 2_500, 3_000, 4_000, 4_900, 5_500] {
        for config in [SourceConfig::default(), known()] {
            let mut world = with_card();
            world.dies_after_ms = vec![(best(), dies)];
            let fresh = config.tested.is_empty();
            let mut rig = Rig::new(world, config);
            rig.run(60_000);
            rig.opened();
            rig.frames();
            rig.run(60_000);
            let status = &rig.driver.status;
            assert_eq!((status.state, status.mode), (Live, Some(safe())), "{dies}");
            // One that was good before, or lasted once, gets another chance after a restart.
            let trusted = dies > 5_000 || !fresh;
            let saved = if trusted { best() } else { safe() };
            assert_eq!(status.tested, [("UHC08".to_owned(), saved)], "{dies}");
            assert_eq!(openings(&rig), 0, "{dies} ms: settled");
            assert!(rig.frames() > 3_590, "{dies}");
        }
    }
}

#[test]
fn plugging_it_in_again_gives_a_mode_another_chance() {
    let mut world = with_card();
    world.dies_after_ms = vec![(best(), 2_500)];
    let mut rig = Rig::new(world, known());
    rig.run(60_000);
    assert_eq!(rig.driver.status.mode, Some(safe()));
    rig.world.with(|w| {
        w.devices.clear();
        w.dies_after_ms.clear();
    });
    rig.run(2_000);
    rig.world.with(|w| w.devices.push(card()));
    rig.run(10_000);
    assert_eq!(rig.driver.status.mode, Some(best()));
}

#[test]
fn a_rare_stall_does_not_cost_the_mode() {
    let mut rig = Rig::new(with_card(), known());
    for _ in 0..6 {
        rig.run(600_000);
        rig.world.with(|w| w.stuck = true);
    }
    rig.run(10_000);
    let status = &rig.driver.status;
    assert_eq!((status.state, status.mode), (Live, Some(best())));
    assert_eq!(status.tested, known().tested);
    assert_eq!(rig.opened(), [best(); 7]);
}

#[test]
fn if_no_mode_lasts_the_longest_one_is_used() {
    let mut world = with_card();
    world.dies_after_ms = vec![(best(), 5_500), (safe(), 2_500)];
    let mut rig = Rig::new(world, SourceConfig::default());
    rig.run(120_000);
    rig.opened();
    rig.run(60_000);
    let opened = rig.opened();
    assert!(!opened.is_empty() && opened.iter().all(|m| *m == best()));
}

#[test]
fn a_short_picture_is_better_than_none() {
    let mut world = with_card();
    world.dies_after_ms = vec![(best(), 5_500)];
    world.dark = vec![safe()];
    let mut rig = Rig::new(world, known());
    rig.run(120_000);
    rig.frames();
    rig.run(60_000);
    assert_eq!(rig.driver.status.mode, Some(best()));
    assert!(rig.frames() > 1_800);
}

/// The console goes off just when the other mode is tried, which says nothing about that mode.
#[test]
fn the_last_resort_is_not_for_ever() {
    let mut world = with_card();
    world.dies_after_ms = vec![(best(), 5_500)];
    let mut rig = Rig::new(world, known());
    while !rig.world.with(|w| w.openings == 3) {
        rig.run(250);
    }
    // The third stall is about 9 s away, and the trial follows it.
    rig.run(5_500);
    rig.world.with(|w| w.dark = vec![safe()]);
    rig.run(12_000);
    assert_eq!(rig.driver.status.mode, Some(best()));
    assert!(rig.opened().contains(&safe()));
    rig.world.with(|w| w.dark.clear());
    rig.run(60_000);
    rig.opened();
    rig.run(60_000);
    assert_eq!(rig.driver.status.mode, Some(safe()));
    assert_eq!(openings(&rig), 0);
}

#[test]
fn a_mode_that_is_always_black_is_left() {
    for config in [SourceConfig::default(), known()] {
        // One known from before is only replaced for the session.
        let saved = config.tested.first().map_or(safe(), |(_, mode)| *mode);
        let mut world = with_card();
        world.dark = vec![best()];
        let mut rig = Rig::new(world, config);
        rig.run(90_000);
        rig.opened();
        rig.run(60_000);
        let status = &rig.driver.status;
        assert_eq!((status.state, status.mode), (Live, Some(safe())));
        assert_eq!(status.tested, [("UHC08".to_owned(), saved)]);
        assert_eq!(openings(&rig), 0, "settled");
    }
}

/// A picture that is `ground` all over, and brighter by `light` in a corner.
fn picture(m: CaptureMode, ground: u8, light: u8) -> Frame {
    let (w, h) = (m.width as usize, m.height as usize);
    let mut bytes = vec![ground; w * h];
    for line in bytes.chunks_exact_mut(w).take(h / 8) {
        line[..w / 8].fill(ground + light);
    }
    bytes.resize(w * h * 3 / 2, 128);
    Frame::from_nv12(m.width, m.height, &bytes, 0, 0).unwrap()
}

/// With the levels of the UHC08, whose black in MJPEG is 30, and with those of a card that does it right.
#[test]
fn in_a_compressed_mode_black_is_told_from_a_dark_game() {
    let [large, small] = [best(), safe()].map(|m| CaptureMode {
        compressed: true,
        ..m
    });
    for black in [30, 16] {
        let world = |picture_of_large| World {
            devices: vec![DeviceInfo {
                modes: vec![large, small],
                ..card()
            }],
            shows: vec![
                (large, picture_of_large),
                (small, picture(small, black, 20)),
            ],
            ..Default::default()
        };
        // It has a dark game in one mode and nothing in the other.
        let mut rig = Rig::new(world(picture(large, black, 0)), SourceConfig::default());
        rig.run(20_000);
        let status = &rig.driver.status;
        assert_eq!((status.state, status.mode), (Live, Some(small)), "{black}");
        let had = |mode| {
            let trial = status.trials.iter().find(|t| t.result.mode == mode);
            trial.map(|t| t.picture)
        };
        assert_eq!((had(large), had(small)), (Some(false), Some(true)));
        // It has the dark game in both.
        let mut rig = Rig::new(world(picture(large, black, 20)), SourceConfig::default());
        rig.run(10_000);
        let status = &rig.driver.status;
        assert_eq!((status.state, status.mode), (Live, Some(large)), "{black}");
        assert_eq!(rig.opened(), [large, large], "tried, and then used");
    }
}

/// The UHC08 did this: its uncompressed modes were only black for the time of a trial, and a compressed mode with an
/// uneven rate won.
#[test]
fn a_mode_whose_picture_comes_late_is_still_found() {
    let mut world = with_card();
    world.dark_ms = vec![(best(), 2_300)];
    let mut rig = Rig::new(world, SourceConfig::default());
    rig.run(20_000);
    let status = &rig.driver.status;
    assert_eq!((status.state, status.mode), (Live, Some(best())));
    assert_eq!(status.tested, [("UHC08".to_owned(), best())]);
    let trial = status.trials.iter().find(|t| t.result.mode == best());
    let trial = trial.unwrap();
    assert!(trial.picture && trial.complete, "{trial:?}");
    assert!((2_200.0..2_400.0).contains(&trial.black_ms), "{trial:?}");
    let told = trial.to_string();
    assert!(
        told.starts_with("Trial 2560x1440@60/yuvs: good, 60.0 fps"),
        "{told}"
    );
    assert_eq!(rig.opened(), [best(), safe(), best(), best()]);
    rig.run(30_000);
    assert_eq!(openings(&rig), 0, "settled");
}

/// Black or silent, and coming back at any point of the rotation.
#[test]
fn a_console_that_is_off_for_minutes_keeps_the_known_mode() {
    for black in [false, true] {
        for off in (180_000..=230_000).step_by(5_000) {
            let mut rig = Rig::new(with_card(), known());
            rig.run(60_000);
            rig.opened();
            rig.world.with(|w| (w.black, w.silent) = (black, !black));
            // Black after a picture is the game, so the card is opened anew as after a restart of the app.
            if black {
                rig.world.with(|w| w.stuck = true);
            }
            rig.run(off);
            assert_eq!(rig.state(), NoSignal);
            assert_eq!(rig.driver.status.tested, known().tested);
            let opened = rig.opened();
            assert_eq!(opened[..4], [best(); 4], "patient at first");
            assert!(opened.contains(&safe()), "then the others");
            rig.world.with(|w| (w.black, w.silent) = (false, false));
            rig.run(20_000);
            let status = &rig.driver.status;
            assert_eq!((status.state, status.mode), (Live, Some(best())));
            assert_eq!(status.tested, known().tested);
            assert!(openings(&rig) <= 2);
        }
    }
}

/// The card sends black for as long as the console is off, on time, so the mode works.
#[test]
fn black_from_a_console_that_starts_within_a_minute_costs_no_other_mode() {
    for off_ms in (1_000..=55_000).step_by(3_000) {
        let mut rig = Rig::new(large_card(), wants(None, &[large()]));
        rig.world.with(|w| w.black = true);
        rig.run(off_ms);
        rig.world.with(|w| w.black = false);
        rig.run(20_000);
        let status = &rig.driver.status;
        assert_eq!((status.state, status.mode), (Live, Some(large())));
        assert!(rig.opened().iter().all(|m| *m == large()), "{off_ms} ms");
    }
}

/// Between the logo and the home screen there is nothing for some seconds.
#[test]
fn black_right_after_the_return_to_a_known_mode_is_no_reason_to_try_all() {
    for black_ms in [2_000, 3_500, 4_500, 6_000] {
        let mut rig = Rig::new(large_card(), wants(None, &[large()]));
        rig.world.with(|w| w.black = true);
        rig.run(30_000);
        while rig.driver.status.mode == Some(large()) {
            rig.run(250);
        }
        rig.opened();
        rig.world.with(|w| w.black = false);
        // Black from its very first frame on.
        while rig.driver.status.mode != Some(large()) {
            rig.run(250);
            rig.driver.poll();
        }
        rig.world.with(|w| w.black = true);
        rig.run(black_ms);
        rig.world.with(|w| w.black = false);
        rig.run(30_000);
        let status = &rig.driver.status;
        assert_eq!((status.state, status.mode), (Live, Some(large())));
        assert_eq!(tested(&rig), [large()]);
        let opened = rig.opened();
        assert!(
            opened.len() <= 2 && opened.iter().all(|m| *m == large()),
            "{black_ms} ms: {opened:?}"
        );
    }
}

#[test]
fn if_every_mode_is_refused_there_is_a_picture_all_the_same() {
    for config in [SourceConfig::default(), known()] {
        let mut world = with_card();
        world.refused = vec![best(), safe()];
        let mut rig = Rig::new(world, config);
        rig.run(15_000);
        let status = &rig.driver.status;
        assert_eq!((status.state, status.mode), (Live, Some(best())));
        let text = status.mismatch.as_ref().unwrap().to_string();
        assert!(text.contains("2560x1440") && text.contains("640x480"));
        assert_eq!(status.error, None);
        assert!(is_steady(&status.trials.last().unwrap().result), "measured");
        assert!(!rig.states().contains(&Busy));
        rig.opened();
        rig.run(60_000);
        assert_eq!(openings(&rig), 0);
    }
}

/// The only mode that passes the check has no picture.
#[test]
fn a_refused_mode_is_used_if_the_others_are_no_help() {
    let mut world = with_card();
    world.refused = vec![best()];
    world.dark = vec![safe()];
    let mut rig = Rig::new(world, SourceConfig::default());
    rig.run(60_000);
    let status = &rig.driver.status;
    assert_eq!((status.state, status.mode), (Live, Some(best())));
    assert!(status.mismatch.is_some());
}

#[test]
fn a_mode_with_frames_of_another_size_is_the_second_choice() {
    let mut world = with_card();
    world.other_size = vec![(best(), (1280, 720))];
    let mut rig = Rig::new(world, SourceConfig::default());
    rig.run(10_000);
    let status = &rig.driver.status;
    assert_eq!((status.state, status.mode), (Live, Some(safe())));
    assert_eq!(status.frame_size, Some((1920, 1080)));

    // Better than one that is not steady, and told.
    let mut world = with_card();
    world.other_size = vec![(best(), (1280, 720))];
    world.real_fps = vec![(safe(), 20.0)];
    let mut rig = Rig::new(world, SourceConfig::default());
    rig.run(10_000);
    let status = &rig.driver.status;
    assert_eq!((status.state, status.mode), (Live, Some(best())));
    assert_eq!(status.frame_size, Some((1280, 720)));
}

fn compressed(width: u32, height: u32) -> CaptureMode {
    CaptureMode {
        fourcc: u32::from_be_bytes(*b"420v"),
        compressed: true,
        ..mode(width, height, 60.0)
    }
}

/// 4K, which this card only sends compressed.
fn large() -> CaptureMode {
    compressed(3840, 2160)
}

/// A card with 4K, and with 2K both ways.
fn large_card() -> World {
    let mut world = with_card();
    world.devices[0]
        .modes
        .extend([large(), compressed(2560, 1440)]);
    world
}

const UHD: Wanted = Some((3840, 2160, 60));
const QHD: Wanted = Some((2560, 1440, 60));

fn wants(wanted: Wanted, tested: &[CaptureMode]) -> SourceConfig {
    let tested = tested.iter().map(|m| ("UHC08".to_owned(), *m));
    SourceConfig {
        wanted,
        tested: tested.collect(),
        ..Default::default()
    }
}

fn tested(rig: &Rig) -> Vec<CaptureMode> {
    let tested = rig.driver.status.tested.iter();
    tested.map(|(_, mode)| *mode).collect()
}

#[test]
fn a_compressed_mode_that_damages_pictures_is_left_once() {
    let mut world = large_card();
    world.damages = vec![(large(), 30), (safe(), 30)];
    let mut rig = Rig::new(world, wants(UHD, &[large()]));
    rig.run(9_000);
    assert_eq!(rig.driver.status.damage, None, "too early to tell");
    rig.run(3_000);
    assert_eq!(rig.opened(), [large(), safe()]);
    let left = Damage {
        mode: large(),
        instead: Some(safe()),
    };
    assert_eq!(rig.driver.status.damage, Some(left));
    assert_eq!(rig.driver.status.mode, Some(safe()));
    // The next start may be with a better cable.
    assert_eq!(tested(&rig), [large()]);
    // So it was not the compression.
    rig.run(15_000);
    let stays = Damage {
        mode: safe(),
        instead: None,
    };
    assert_eq!(rig.driver.status.damage, Some(stays));
    assert_eq!(rig.state(), Live);
    assert_eq!(openings(&rig), 0);
    // Then someone puts the plug in properly.
    rig.world.with(|w| w.damages.clear());
    rig.run(11_000);
    assert_eq!(rig.driver.status.damage, None);
    assert_eq!(openings(&rig), 0);
}

#[test]
fn a_few_damaged_pictures_cost_nothing() {
    let mut world = large_card();
    world.damages = vec![(large(), 150)];
    let mut rig = Rig::new(world, wants(UHD, &[large()]));
    rig.run(20_000);
    assert_eq!(rig.driver.status.damage, None);
    assert_eq!(rig.opened(), [large()]);
}

#[test]
fn a_chosen_mode_stays_in_spite_of_damage() {
    let mut world = large_card();
    world.damages = vec![(large(), 10)];
    let config = SourceConfig {
        mode: Some(large()),
        ..wants(UHD, &[])
    };
    let mut rig = Rig::new(world, config);
    rig.run(20_000);
    let stays = Damage {
        mode: large(),
        instead: None,
    };
    assert_eq!(rig.driver.status.damage, Some(stays));
    assert_eq!(rig.opened(), [large()]);
}

#[test]
fn without_compression_2k_has_to_prove_itself_first() {
    let mut world = large_card();
    world.damages = vec![(large(), 30)];
    let mut rig = Rig::new(world, wants(QHD, &[best()]));
    rig.run(12_000);
    assert_eq!(rig.opened(), [best()]);
    // It did, so it is better than 1080p.
    rig.driver
        .messages
        .send(Message::Configure(wants(UHD, &[large()])))
        .unwrap();
    rig.driver.waiting.fetch_add(1, Relaxed);
    rig.run(12_000);
    assert_eq!(rig.opened(), [large(), best()]);
    let instead = rig.driver.status.damage.and_then(|d| d.instead);
    assert_eq!(instead, Some(best()));
}

#[test]
fn a_mode_that_gets_slow_in_use_is_left_once() {
    let mut world = large_card();
    // As measured on the card: good for the two seconds of the trial.
    world.tired_after_ms = vec![(best(), 2_500, 54.0), (compressed(2560, 1440), 2_500, 54.0)];
    let mut rig = Rig::new(world, wants(QHD, &[]));
    rig.run(9_000);
    assert_eq!(rig.opened(), [best(), best()]);
    assert_eq!(tested(&rig), [best()]);
    rig.run(8_000);
    assert_eq!(rig.opened(), [compressed(2560, 1440)]);
    assert_eq!(tested(&rig), [compressed(2560, 1440)]);
    assert_eq!(rig.driver.status.damage, None);
    assert!(rig.driver.history.has_failed(&best()));
    // This one is no better, but going from mode to mode is worse.
    rig.run(30_000);
    assert_eq!(openings(&rig), 0);
    assert_eq!(rig.driver.status.mode, Some(compressed(2560, 1440)));
}

#[test]
fn auto_prefers_what_is_steady_to_what_is_large() {
    let mut world = large_card();
    world.tired_after_ms = vec![(best(), 2_500, 54.0)];
    let mut rig = Rig::new(world, wants(None, &[]));
    rig.run(18_000);
    assert_eq!(rig.opened(), [best(), best(), safe()]);
    assert_eq!(tested(&rig), [safe()]);
    // The next start does not begin with the other one again.
    let world = large_card();
    let mut rig = Rig::new(world, wants(None, &[safe()]));
    rig.run(5_000);
    assert_eq!(rig.opened(), [safe()]);
}

#[test]
fn a_chosen_mode_stays_although_it_is_slow() {
    let mut world = large_card();
    world.real_fps = vec![(best(), 50.0)];
    let config = SourceConfig {
        mode: Some(best()),
        ..wants(QHD, &[])
    };
    let mut rig = Rig::new(world, config);
    rig.run(20_000);
    assert_eq!(rig.opened(), [best()]);
}

#[test]
fn a_mode_that_did_well_is_not_left_for_a_busy_moment() {
    let mut rig = Rig::new(large_card(), wants(QHD, &[best()]));
    rig.run(12_000);
    rig.world
        .with(|w| w.tired_after_ms = vec![(best(), 12_000, 50.0)]);
    rig.run(20_000);
    assert_eq!(rig.opened(), [best()]);
    rig.run(20_000);
    assert_eq!(rig.opened(), [compressed(2560, 1440)]);
}

#[test]
fn an_uneven_mode_is_tried_twice() {
    let mut world = large_card();
    world.bad_days = vec![(large(), 1, 48.0)];
    let mut rig = Rig::new(world, wants(UHD, &[]));
    rig.run(8_000);
    assert_eq!(rig.opened(), [large(), large(), large()]);
    assert_eq!(tested(&rig), [large()]);

    // The better of both counts.
    let mut world = large_card();
    world.bad_days = vec![(large(), 1, 55.0)];
    world.real_fps = vec![(large(), 40.0)];
    let mut rig = Rig::new(world, wants(UHD, &[]));
    rig.run(8_000);
    let trials = &rig.driver.status.trials;
    assert_eq!(trials[0].result.mode, large());
    assert!((trials[0].result.fps - 55.0).abs() < 1.0, "{trials:?}");
}

#[test]
fn the_wanted_mode_is_tried_again_at_the_next_start() {
    let after = |world: World, config: SourceConfig| {
        let mut rig = Rig::new(world, config);
        rig.run(10_000);
        assert_eq!(rig.state(), Live);
        (rig.opened(), tested(&rig))
    };
    // Last time it was uneven, so 1080p was saved for it.
    let config = || wants(UHD, &[safe()]);
    let (opened, saved) = after(large_card(), config());
    assert_eq!((opened, saved), (vec![large(), large()], vec![large()]));
    // It still is.
    let mut world = large_card();
    world.real_fps = vec![(large(), 48.0)];
    let (opened, saved) = after(world, config());
    let twice = vec![large(), large(), safe()];
    assert_eq!((opened, saved), (twice, vec![safe()]));
    // Not for Auto, which wants nothing in particular, and not if the size and the rate are right.
    let (opened, _) = after(large_card(), wants(None, &[safe()]));
    assert_eq!(opened, [safe()]);
    let half = compressed(2560, 1440);
    let (opened, _) = after(large_card(), wants(QHD, &[half]));
    assert_eq!(opened, [half]);
}

/// "4K 60" was 1080p for the user, and nothing said so: during the trial some frames had come late, as they do while a Mac is
/// busy, and 1080p was saved for it.
#[test]
fn the_wanted_size_is_not_given_up_for_frames_that_come_unevenly() {
    let uneven = || {
        let mut world = large_card();
        world.uneven = vec![large()];
        world
    };
    for saved in [vec![], vec![safe()]] {
        let mut rig = Rig::new(uneven(), wants(UHD, &saved));
        rig.run(10_000);
        assert_eq!(rig.state(), Live);
        assert_eq!(rig.driver.status.mode, Some(large()), "{saved:?}");
        assert_eq!(tested(&rig), [large()], "{saved:?}");
    }
    // Who wants nothing in particular gets what is steady.
    let mut world = large_card();
    world.uneven = vec![best()];
    let mut rig = Rig::new(world, wants(None, &[]));
    rig.run(12_000);
    assert_eq!(rig.driver.status.mode, Some(safe()));
}

#[test]
fn a_mode_saved_by_an_older_version_is_still_the_same() {
    // It did not know that this mode is compressed.
    let older = CaptureMode {
        compressed: false,
        ..large()
    };
    let config = SourceConfig {
        mode: Some(older),
        ..Default::default()
    };
    let mut rig = Rig::new(large_card(), config);
    rig.run(1_000);
    assert_eq!(rig.opened(), [large()]);
    // Where the card has both, the exact one counts.
    let card = &large_card().devices[0];
    for mode in &card.modes {
        assert_eq!(offered(card, mode), Some(*mode));
    }
}

/// Silences of this length, with this much picture after each.
fn gaps(first_ms: u64, count: u64, length_ms: u64, picture_ms: u64) -> Vec<(u64, u64)> {
    let starts = (0..count).map(|i| first_ms + i * (length_ms + picture_ms));
    starts.map(|start| (start, start + length_ms)).collect()
}

/// A card with a good 1440p mode after three gaps, so on 1080p for now.
fn after_three_gaps(config: SourceConfig) -> Rig {
    let mut world = with_card();
    world.gaps = gaps(30_000, 3, 4_000, 20_000);
    let mut rig = Rig::new(world, config);
    rig.run(120_000);
    let status = &rig.driver.status;
    assert_eq!((status.state, status.mode), (Live, Some(safe())));
    assert_eq!(status.tested, known().tested, "for the session only");
    rig.opened();
    rig
}

#[test]
fn a_good_mode_comes_back_at_a_later_gap() {
    for config in [SourceConfig::default(), known()] {
        let mut rig = after_three_gaps(config);
        // Too early.
        rig.world.with(|w| w.gaps = vec![(150_000, 154_000)]);
        rig.run(60_000);
        assert_eq!(rig.driver.status.mode, Some(safe()));
        rig.opened();
        rig.run(20 * 60_000);
        assert_eq!(openings(&rig), 0, "a working picture is left alone");
        let now = rig.world.with(|w| w.now_ms);
        rig.world
            .with(|w| w.gaps = vec![(now + 1_000, now + 5_000)]);
        rig.run(20_000);
        let status = &rig.driver.status;
        assert_eq!((status.state, status.mode), (Live, Some(best())));
        assert_eq!(rig.opened(), [best()]);
    }
}

#[test]
fn a_good_mode_comes_back_after_the_console_slept() {
    let mut rig = after_three_gaps(known());
    rig.run(300_000);
    let now = rig.world.with(|w| w.now_ms);
    rig.world.with(|w| w.gaps = vec![(now, now + 600_000)]);
    rig.run(630_000);
    let status = &rig.driver.status;
    assert_eq!((status.state, status.mode), (Live, Some(best())));
}

#[test]
fn a_second_demotion_stays_until_replug() {
    let mut world = with_card();
    world.dies_after_ms = vec![(best(), 5_500)];
    let mut rig = Rig::new(world, known());
    // Six gaps far apart. Only the first may bring the dying mode back.
    rig.run(60_000);
    rig.opened();
    let mut tries = Vec::new();
    for _ in 0..6 {
        rig.run(400_000);
        rig.world.with(|w| w.stuck = true);
        rig.run(60_000);
        tries.push(rig.opened().iter().filter(|m| **m == best()).count());
        assert_eq!(rig.driver.status.mode, Some(safe()));
    }
    assert_eq!(tries, [3, 0, 0, 0, 0, 0]);
    rig.world.with(|w| w.devices.clear());
    rig.run(2_000);
    rig.world.with(|w| w.devices.push(card()));
    rig.run(2_000);
    assert_eq!(rig.opened(), [best()]);
}

#[test]
fn a_good_mode_comes_back_after_replug_and_restart() {
    for config in [SourceConfig::default(), known()] {
        let mut rig = after_three_gaps(config);
        let saved = rig.driver.status.tested.clone();
        rig.world.with(|w| w.devices.clear());
        rig.run(2_000);
        rig.world.with(|w| w.devices.push(card()));
        rig.run(10_000);
        let status = &rig.driver.status;
        assert_eq!((status.state, status.mode), (Live, Some(best())));
        assert_eq!(rig.opened(), [best()]);

        let config = SourceConfig {
            tested: saved,
            ..Default::default()
        };
        let mut rig = Rig::new(with_card(), config);
        rig.run(5_000);
        assert_eq!(rig.opened(), [best()]);
    }
}

/// It worked for minutes before the replug, so two short pictures after it do not cost it for good.
#[test]
fn trust_outlives_a_replug() {
    let mut rig = Rig::new(with_card(), SourceConfig::default());
    rig.run(120_000);
    rig.world.with(|w| w.devices.clear());
    rig.run(2_000);
    rig.world.with(|w| {
        w.devices.push(card());
        w.dies_after_ms = vec![(best(), 2_500)];
    });
    rig.run(60_000);
    let status = &rig.driver.status;
    assert_eq!((status.state, status.mode), (Live, Some(safe())));
    assert_eq!(status.tested, known().tested);
}

#[test]
fn a_restless_boot_does_not_cost_the_mode_for_good() {
    for config in [SourceConfig::default(), known()] {
        let mut world = with_card();
        world.gaps = gaps(10_000, 4, 3_500, 7_000);
        let mut rig = Rig::new(world, config);
        rig.run(600_000);
        assert_eq!(rig.state(), Live);
        assert_eq!(rig.driver.status.tested, known().tested);
        let now = rig.world.with(|w| w.now_ms);
        rig.world.with(|w| w.gaps = vec![(now, now + 3_500)]);
        rig.run(20_000);
        let status = &rig.driver.status;
        assert_eq!((status.state, status.mode), (Live, Some(best())));
    }
}

#[test]
fn a_silent_first_start_ends_on_the_best_mode() {
    for silence in (0..=8_000).step_by(500) {
        let mut world = with_card();
        world.gaps = vec![(0, silence)];
        let mut rig = Rig::new(world, SourceConfig::default());
        rig.run(40_000);
        let status = &rig.driver.status;
        let found = (status.state, status.mode);
        assert_eq!(found, (Live, Some(best())), "{silence} ms");
        assert_eq!(status.tested, known().tested, "{silence} ms");
        let pictures = rig.states().iter().filter(|s| **s == Live).count();
        assert!(pictures <= 2, "{silence} ms: interrupted once at most");
        rig.opened();
        rig.run(60_000);
        assert_eq!(openings(&rig), 0, "{silence} ms");
    }
}

/// The first trial has frames, and then the console changes its output.
#[test]
fn a_gap_during_the_first_trial_does_not_cost_the_mode() {
    for start in (0..=2_000).step_by(250) {
        let mut world = with_card();
        world.gaps = vec![(start, start + 3_000)];
        let mut rig = Rig::new(world, SourceConfig::default());
        rig.run(40_000);
        assert_eq!(rig.driver.status.tested, known().tested, "{start} ms");
        assert_eq!(rig.driver.status.mode, Some(best()), "{start} ms");
    }
}

/// The other mode brought the picture, and the best one is given one more try, not more.
#[test]
fn a_dead_best_mode_is_tried_once_more() {
    let mut world = with_card();
    world.dead = vec![best()];
    let mut rig = Rig::new(world, SourceConfig::default());
    rig.run(60_000);
    assert_eq!(rig.opened(), [best(), safe(), best(), safe()]);
    assert_eq!(rig.driver.status.mode, Some(safe()));
}

/// The real devices of this Mac, none of which exists under this name.
#[test]
fn a_source_starts_and_stops() {
    let config = SourceConfig {
        device: Some(("no such device".to_owned(), "none".to_owned())),
        ..Default::default()
    };
    let (sender, statuses) = channel();
    let source = Source::start(config, Box::new(Log::default()), move |status| {
        _ = sender.send(status.state);
    })
    .unwrap();
    assert_eq!(statuses.recv_timeout(Duration::from_secs(5)), Ok(NoDevice));
    source.configure(SourceConfig {
        device: Some(("nor this one".to_owned(), "none".to_owned())),
        ..Default::default()
    });
    drop(source);
}
