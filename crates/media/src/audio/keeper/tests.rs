use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Mutex;

use super::*;

const S: u64 = 1_000_000_000;

/// What the devices do, and what was asked of them.
struct Fake {
    there: Cell<bool>,
    /// Which one it is.
    input: Cell<u32>,
    /// How often all devices were listed.
    listed: Cell<u32>,
    access: Cell<CameraAccess>,
    asked: Cell<u32>,
    /// The default output, which the fake goes by when no other is chosen.
    default: RefCell<&'static str>,
    broken: Cell<bool>,
    input_gone: Cell<bool>,
    /// What a device that is open but does nothing is reported as, 2 s after it was opened.
    dead: Cell<Option<Health>>,
    now: Cell<u64>,
    log: RefCell<Vec<String>>,
}

struct Route {
    log: Rc<Fake>,
    output: String,
    opened_ns: u64,
}

impl Drop for Route {
    fn drop(&mut self) {
        self.log.log.borrow_mut().push("close".to_owned());
    }
}

impl Fake {
    fn wanted(&self, output: Option<&str>) -> String {
        output.map_or_else(|| self.default.borrow().to_string(), str::to_owned)
    }

    fn check(&self) -> Result<(), MediaError> {
        let error = MediaError::CoreAudio { call: "x", code: 1 };
        if self.broken.get() {
            Err(error)
        } else {
            Ok(())
        }
    }
}

impl Devices for Rc<Fake> {
    type Route = Route;

    fn allows(&self, video: &DeviceInfo) -> bool {
        may_be_heard(video)
    }

    fn pair(&self, video: &DeviceInfo) -> Option<AudioInput> {
        self.listed.set(self.listed.get() + 1);
        let other = ["", "another "][self.input.get() as usize];
        self.there.get().then(|| AudioInput {
            id: format!("{other}sound of {}", video.id),
            name: "Card".to_owned(),
            ..AudioInput::default()
        })
    }

    fn access(&self) -> CameraAccess {
        self.access.get()
    }

    fn request_access(&self, _: Sender<Message>) {
        self.asked.set(self.asked.get() + 1);
    }

    fn open(&self, input: &AudioInput, output: Option<&str>) -> Result<Route, MediaError> {
        self.check()?;
        let output = self.wanted(output);
        self.log
            .borrow_mut()
            .push(format!("open {} to {output}", input.id));
        Ok(Route {
            log: self.clone(),
            output,
            opened_ns: self.now.get(),
        })
    }

    fn health(&self, route: &mut Route, output: Option<&str>, look: bool) -> Health {
        self.listed.set(self.listed.get() + u32::from(look));
        let stalled = self.now.get() > route.opened_ns + 2 * S;
        if let Some(dead) = self.dead.get().filter(|_| stalled) {
            dead
        } else if self.input_gone.take() {
            Health::Input
        } else if !look || route.output == self.wanted(output) {
            Health::Good
        } else {
            Health::Output
        }
    }

    fn set_output(&self, route: &mut Route, output: Option<&str>) -> Result<(), MediaError> {
        self.check()?;
        route.output = self.wanted(output);
        route.opened_ns = self.now.get();
        self.log
            .borrow_mut()
            .push(format!("output {}", route.output));
        Ok(())
    }

    fn output_name(&self, route: &Route) -> String {
        route.output.clone()
    }
}

struct Test {
    fake: Rc<Fake>,
    keeper: Keeper<Rc<Fake>>,
    reports: Arc<Mutex<Vec<SoundState>>>,
    now: u64,
    _inbox: Receiver<Message>,
}

fn card(id: &str) -> Option<DeviceInfo> {
    Some(DeviceInfo {
        id: id.to_owned(),
        name: "Card".to_owned(),
        model: String::new(),
        kind: DeviceKind::Card,
        modes: Vec::new(),
    })
}

impl Test {
    /// To be heard, with permission, and no card yet.
    fn new() -> Test {
        let fake = Rc::new(Fake {
            there: Cell::new(true),
            input: Cell::new(0),
            listed: Cell::new(0),
            access: Cell::new(CameraAccess::Allowed),
            asked: Cell::new(0),
            default: RefCell::new("speaker"),
            broken: Cell::new(false),
            input_gone: Cell::new(false),
            dead: Cell::new(None),
            now: Cell::new(100 * S),
            log: RefCell::default(),
        });
        let (messages, inbox) = channel();
        let reports = Arc::<Mutex<Vec<SoundState>>>::default();
        let seen = reports.clone();
        let on_status = move |status: &SoundStatus| seen.lock().unwrap().push(status.state.clone());
        let mut test = Test {
            keeper: Keeper::new(fake.clone(), messages, Box::new(on_status)),
            fake,
            reports,
            now: 100 * S,
            _inbox: inbox,
        };
        test.send(Message::Settings(true, String::new()));
        test
    }

    fn send(&mut self, message: Message) {
        assert!(self.keeper.receive(message));
        self.keeper.step(self.now);
    }

    /// Lets time pass the way the thread does.
    fn pass(&mut self, seconds: u64) {
        let end = self.now + seconds * S;
        while let Some(wait) = self.keeper.step(self.now) {
            assert!(wait > 0, "it would never sleep");
            if self.now + wait > end {
                break;
            }
            self.now += wait;
            self.fake.now.set(self.now);
        }
        self.now = end;
        self.fake.now.set(end);
        self.keeper.step(self.now);
    }

    fn state(&self) -> SoundState {
        self.keeper.status.state.clone()
    }

    fn log(&self) -> Vec<String> {
        std::mem::take(&mut self.fake.log.borrow_mut())
    }

    fn sleeps(&mut self) -> bool {
        self.keeper.step(self.now).is_none()
    }
}

#[test]
fn sound_comes_and_goes_with_the_card() {
    let mut test = Test::new();
    assert_eq!((test.state(), test.sleeps()), (SoundState::Off, true));
    // The card is there, and its mode is being looked for.
    test.send(Message::Source(card("a"), false));
    test.pass(60);
    assert!(test.log().is_empty());
    assert!(test.sleeps());
    test.send(Message::Source(card("a"), true));
    assert_eq!(test.state(), SoundState::On);
    assert_eq!(test.log(), ["open sound of a to speaker"]);
    assert_eq!(test.keeper.status.output, "speaker");
    test.pass(60);
    assert!(test.log().is_empty());
    // Unplugged, and back in another port.
    test.send(Message::Source(None, false));
    assert_eq!((test.state(), test.sleeps()), (SoundState::Off, true));
    assert_eq!(test.log(), ["close"]);
    test.send(Message::Source(card("b"), true));
    assert_eq!(test.log(), ["open sound of b to speaker"]);
    // Another card at once.
    test.send(Message::Source(card("c"), true));
    assert_eq!(test.log(), ["close", "open sound of c to speaker"]);
}

#[test]
fn it_rests_when_nobody_can_hear_it() {
    let mut test = Test::new();
    test.send(Message::Source(card("a"), true));
    test.log();
    // At volume 0 for a moment.
    test.send(Message::Settings(false, String::new()));
    test.pass(9);
    test.send(Message::Settings(true, String::new()));
    test.pass(9);
    // The picture is away for a moment, as when the card is opened again.
    test.send(Message::Source(card("a"), false));
    test.pass(9);
    test.send(Message::Source(card("a"), true));
    assert!(test.log().is_empty());
    for quiet in [
        Message::Settings(false, String::new()),
        Message::Source(card("a"), false),
    ] {
        let silent = matches!(quiet, Message::Settings(..));
        test.send(quiet);
        test.pass(11);
        assert_eq!((test.state(), test.sleeps()), (SoundState::Resting, true));
        assert_eq!(test.log(), ["close"]);
        test.send(if silent {
            Message::Settings(true, String::new())
        } else {
            Message::Source(card("a"), true)
        });
        assert_eq!(test.state(), SoundState::On);
        assert_eq!(test.log(), ["open sound of a to speaker"]);
    }
}

#[test]
fn a_new_output_leaves_the_input_alone() {
    let mut test = Test::new();
    test.send(Message::Source(card("a"), true));
    test.log();
    // In System Settings.
    test.fake.default.replace("headphones");
    test.send(Message::DevicesChanged);
    assert_eq!(test.log(), ["output headphones"]);
    // Even if nobody says so, only later.
    test.fake.default.replace("speaker");
    test.pass(11);
    assert_eq!(test.log(), ["output speaker"]);
    assert_eq!(test.keeper.status.output, "speaker");
    // In the app. The default one does not matter then.
    test.send(Message::Settings(true, "tv".to_owned()));
    test.fake.default.replace("headphones");
    test.send(Message::DevicesChanged);
    assert_eq!(test.log(), ["output tv"]);
    // It cannot be opened, and then it can.
    test.fake.broken.set(true);
    test.send(Message::Settings(true, String::new()));
    assert!(matches!(test.state(), SoundState::Failed(_)));
    test.pass(10);
    assert!(test.log().is_empty());
    test.fake.broken.set(false);
    test.pass(3);
    assert_eq!(test.log(), ["output headphones"]);
    assert_eq!(test.state(), SoundState::On);
}

#[test]
fn a_broken_input_is_opened_again() {
    let mut test = Test::new();
    test.send(Message::Source(card("a"), true));
    test.log();
    test.fake.input_gone.set(true);
    test.pass(1);
    assert_eq!(test.log(), ["close", "open sound of a to speaker"]);
    test.fake.input_gone.set(true);
    test.fake.broken.set(true);
    test.pass(30);
    assert_eq!(test.log(), ["close"]);
    assert!(matches!(test.state(), SoundState::Failed(_)));
    test.fake.broken.set(false);
    test.pass(3);
    assert_eq!(test.state(), SoundState::On);
}

#[test]
fn a_device_that_is_open_but_never_does_anything_is_told() {
    for dead in [Health::Input, Health::Output] {
        let mut test = Test::new();
        test.fake.dead.set(Some(dead));
        test.send(Message::Source(card("a"), true));
        // Some take a while to start.
        assert_eq!(test.state(), SoundState::On);
        test.pass(6);
        assert_eq!(test.state(), SoundState::Stuck);
        // Without going back and forth while it is tried again.
        test.reports.lock().unwrap().clear();
        test.pass(30);
        assert!(test.reports.lock().unwrap().is_empty());
        assert!(test.log().len() > 5, "it is tried again");
        test.fake.dead.set(None);
        test.pass(6);
        assert_eq!(test.state(), SoundState::On);
        // One interruption after that is nothing to tell.
        test.reports.lock().unwrap().clear();
        test.fake.input_gone.set(true);
        test.pass(10);
        assert!(test.reports.lock().unwrap().is_empty());
        // Another card starts anew.
        test.fake.dead.set(Some(dead));
        test.pass(6);
        assert_eq!(test.state(), SoundState::Stuck);
        test.fake.dead.set(None);
        test.send(Message::Source(card("b"), true));
        assert_eq!(test.state(), SoundState::On);
    }
}

#[test]
fn without_permission_there_is_only_a_status() {
    let mut test = Test::new();
    test.fake.access.set(CameraAccess::NotAsked);
    // Nobody is asked without a card, nor without an input of its own.
    test.pass(10);
    test.fake.there.set(false);
    test.send(Message::Source(card("a"), true));
    test.pass(10);
    assert_eq!(test.fake.asked.get(), 0);
    assert_eq!(test.state(), SoundState::NoInput);
    test.fake.there.set(true);
    test.pass(30);
    assert_eq!(test.fake.asked.get(), 1);
    assert_eq!(test.state(), SoundState::NeedsPermission);
    test.fake.access.set(CameraAccess::Denied);
    test.send(Message::Access);
    test.pass(30);
    assert_eq!(test.state(), SoundState::Denied);
    assert!(test.log().is_empty());
    // Allowed in System Settings.
    test.fake.access.set(CameraAccess::Allowed);
    test.pass(3);
    assert_eq!(test.state(), SoundState::On);
}

#[test]
fn an_input_that_comes_later_is_no_trouble() {
    let mut test = Test::new();
    test.fake.there.set(false);
    test.send(Message::Source(card("a"), true));
    test.pass(1);
    test.fake.there.set(true);
    test.send(Message::DevicesChanged);
    test.send(Message::Source(None, false));
    let reports = test.reports.lock().unwrap().clone();
    assert_eq!(
        reports,
        [SoundState::Starting, SoundState::On, SoundState::Off]
    );
}

#[test]
fn half_way_is_a_quarter() {
    let at = |percent| {
        volume(&Settings {
            volume: percent,
            ..Settings::default()
        })
    };
    assert_eq!((at(0), at(50), at(100)), (0.0, 0.25, 1.0));
    assert_eq!(volume(&Settings::default()), 1.0);
}

#[test]
fn it_starts_by_itself_with_every_picture() {
    let of = |id, kind| card(id).map(|video| DeviceInfo { kind, ..video });
    for kind in [DeviceKind::Card, DeviceKind::Unknown] {
        let mut test = Test::new();
        // The app was there first.
        test.pass(100);
        test.send(Message::Source(of("a", kind), false));
        test.pass(100);
        test.send(Message::Source(of("a", kind), true));
        assert_eq!(test.state(), SoundState::On);
        test.log();
        // Another mode of the card is tried for a while, or the PS5 is in rest mode.
        test.send(Message::Source(of("a", kind), false));
        test.pass(40);
        test.send(Message::Source(of("a", kind), true));
        assert_eq!(test.state(), SoundState::On);
        assert_eq!(test.log(), ["close", "open sound of a to speaker"]);
        // Out and in again, in the same port.
        test.send(Message::Source(None, false));
        test.pass(100);
        test.send(Message::Source(of("a", kind), true));
        assert_eq!(test.state(), SoundState::On);
        test.log();
        // Its sound appears only after a minute, and nobody says so.
        test.send(Message::Source(None, false));
        test.fake.there.set(false);
        test.send(Message::Source(of("a", kind), true));
        test.pass(60);
        assert_eq!(test.state(), SoundState::NoInput);
        test.fake.there.set(true);
        test.pass(11);
        assert_eq!(test.state(), SoundState::On);
    }
    // The microphone of a known webcam stays closed.
    let mut test = Test::new();
    test.send(Message::Source(of("a", DeviceKind::Camera), true));
    test.pass(60);
    assert_eq!(test.state(), SoundState::NoInput);
    assert!(test.log().is_empty());
}

#[test]
fn it_pairs_again_when_devices_come_or_go() {
    let mut test = Test::new();
    test.send(Message::Source(card("a"), true));
    test.log();
    test.send(Message::DevicesChanged);
    test.pass(5);
    assert!(test.log().is_empty());
    // The input turns out to be another one.
    test.fake.input.set(1);
    test.send(Message::DevicesChanged);
    assert_eq!(test.log(), ["close", "open another sound of a to speaker"]);
    // It is not certain any more, but the news of the second picture came a moment after that of its sound.
    test.send(Message::DevicesChanged);
    test.fake.there.set(false);
    test.pass(3);
    assert_eq!(test.log(), ["close"]);
    test.pass(5);
    assert_eq!(test.state(), SoundState::NoInput);
}

#[test]
fn devices_are_not_listed_all_the_time() {
    let mut test = Test::new();
    test.send(Message::Source(card("a"), true));
    test.pass(20);
    test.fake.listed.set(0);
    test.pass(60);
    let playing = test.fake.listed.replace(0);
    assert!(playing <= 12, "{playing}");
    test.fake.access.set(CameraAccess::Denied);
    test.send(Message::Source(card("b"), true));
    test.pass(60);
    let denied = test.fake.listed.replace(0);
    assert!(denied <= 12, "{denied}");
    test.fake.there.set(false);
    test.send(Message::Source(card("c"), true));
    test.pass(60);
    let missing = test.fake.listed.replace(0);
    assert!(missing <= 12, "{missing}");
}
