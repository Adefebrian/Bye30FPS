//! Opens the sound when there is a picture, and closes it when there is none. Whatever goes wrong here ends in a
//! status, never in a picture that waits: the only things shared with the video are a few numbers without a lock.

use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::thread::JoinHandle;
use std::time::Duration;

use b30_core::settings::Settings;
use b30_core::source_state::SourceState;

use super::hal::{self, AudioOutput, DeviceWatch};
use super::mixer::{Controls, Report};
use super::pairing::{AudioInput, may_be_heard, pair_audio_input};
use super::route::{AudioRoute, Health};
use crate::capture::{microphone_access, request_microphone_access};
use crate::{CameraAccess, Capture, DeviceInfo, DeviceKind, MediaError, SourceStatus, now_ns};

/// How often to look at the devices while sound plays.
const TICK_NS: u64 = 500_000_000;
/// How long to wait before trying again.
const RETRY_NS: u64 = 2_000_000_000;
/// How often to list the devices when nobody says that something changed. This is only in case nobody can.
const LOOK_NS: u64 = 10_000_000_000;
/// How often an input is looked for soon after the picture came. After that it is every [`LOOK_NS`].
const SOON: u32 = 3;
/// A device that worked for this long after it was opened is all right. Longer than it takes to see that it is not.
const PROVEN_NS: u64 = 4_000_000_000;
/// How often in a row it did not, until the user is told.
const STUCK: u32 = 2;
/// How long nobody hears anything until the devices are closed: at volume 0, or without a picture. After that it takes
/// a moment longer until something is heard again.
const REST_NS: u64 = 10_000_000_000;

#[derive(Clone, Debug, Default, PartialEq)]
pub enum SoundState {
    /// There is no card.
    #[default]
    Off,
    /// Being opened.
    Starting,
    On,
    /// Closed, because the volume is 0 or there was no picture for a while.
    Resting,
    /// The card has no sound input that is certainly its own.
    NoInput,
    /// macOS is asking the user.
    NeedsPermission,
    Denied,
    /// Open, but one of the devices never does anything. It is opened again and again.
    Stuck,
    /// It is tried again.
    Failed(MediaError),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SoundStatus {
    pub state: SoundState,
    /// The names of the devices in use, empty if there are none.
    pub input: String,
    pub output: String,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SoundStats {
    /// How late sound is heard after it entered the Mac. 0 while there is none.
    pub delay_ms: f32,
    /// How late it should be: the delay of the video and the user's offset. Less than `delay_ms` if the devices do
    /// not allow that.
    pub wanted_ms: f32,
    /// How often sound broke off because it did not come in time, since the app started.
    pub starved: u64,
}

enum Message {
    /// The card, and whether there is a picture from it.
    Source(Option<DeviceInfo>, bool),
    /// Whether anything is to be heard, and where.
    Settings(bool, String),
    Access,
    DevicesChanged,
    /// A device in use runs at another rate now, or is gone.
    RateChanged,
    Stop,
}

/// The sound of the card. Dropping it closes the devices, which may take a moment.
pub struct Sound {
    /// A test. It goes on when it cannot be heard, so that it can be run in silence.
    clicks: bool,
    messages: Sender<Message>,
    controls: Arc<Controls>,
    report: Arc<Report>,
    thread: Option<JoinHandle<()>>,
}

/// Tells the sound about the source, from any thread.
#[derive(Clone)]
pub struct SoundLink(Sender<Message>);

impl SoundLink {
    pub fn follow(&self, status: &SourceStatus) {
        use SourceState::*;
        let there = matches!(status.state, Live | Starting | NoSignal | Busy);
        let video = status.device.clone().filter(|_| there);
        _ = self.0.send(Message::Source(video, status.state == Live));
    }
}

impl Sound {
    /// Nothing is opened until a source has a picture. `controls` are those of
    /// [`Pipeline::sound`](crate::Pipeline::sound). `on_status` is called on a thread of its own when something
    /// changed, and must not wait for the main thread.
    pub fn start(
        controls: Arc<Controls>,
        on_status: impl FnMut(&SoundStatus) + Send + 'static,
    ) -> Result<Sound, MediaError> {
        Sound::with(false, controls, Box::new(on_status))
    }

    /// For tests: a quiet click every second in place of a card, by the same way. Opens no input.
    pub fn start_clicks(
        controls: Arc<Controls>,
        on_status: impl FnMut(&SoundStatus) + Send + 'static,
    ) -> Result<Sound, MediaError> {
        let sound = Sound::with(true, controls, Box::new(on_status))?;
        let clicks = DeviceInfo {
            id: String::new(),
            name: "Clicks".to_owned(),
            model: String::new(),
            kind: DeviceKind::Virtual,
            modes: Vec::new(),
        };
        _ = sound.messages.send(Message::Source(Some(clicks), true));
        Ok(sound)
    }

    fn with(
        clicks: bool,
        controls: Arc<Controls>,
        on_status: OnStatus,
    ) -> Result<Sound, MediaError> {
        let (messages, inbox) = channel();
        let report = Arc::<Report>::default();
        let system = System {
            clicks,
            controls: controls.clone(),
            report: report.clone(),
            messages: messages.clone(),
        };
        let answers = messages.clone();
        let run = move || {
            let changed = answers.clone();
            let _watch = DeviceWatch::list(move || _ = changed.send(Message::DevicesChanged));
            Keeper::new(system, answers, on_status).run(&inbox);
        };
        let thread = std::thread::Builder::new()
            .name("bye30fps.sound".to_owned())
            .spawn(run)
            .map_err(|_| MediaError::Create("sound thread"))?;
        Ok(Sound {
            clicks,
            messages,
            controls,
            report,
            thread: Some(thread),
        })
    }

    pub fn link(&self) -> SoundLink {
        SoundLink(self.messages.clone())
    }

    /// Takes over volume, offset and output.
    pub fn apply(&self, settings: &Settings) {
        let volume = volume(settings);
        self.controls.set_volume(volume);
        self.controls.set_offset_ms(settings.audio_offset_ms.into());
        let output = settings.audio_output.clone();
        let audible = volume > 0.0 || self.clicks;
        _ = self.messages.send(Message::Settings(audible, output));
    }

    pub fn stats(&self) -> SoundStats {
        SoundStats {
            delay_ms: f32::from_bits(self.report.delay_ms.load(Relaxed)),
            wanted_ms: self.controls.wanted_ms(),
            starved: self.report.starved.load(Relaxed),
        }
    }

    /// Everything that the user can choose for [`Settings::audio_output`].
    pub fn outputs() -> Vec<AudioOutput> {
        hal::outputs()
    }
}

impl Drop for Sound {
    fn drop(&mut self) {
        _ = self.messages.send(Message::Stop);
        if let Some(thread) = self.thread.take() {
            _ = thread.join();
        }
    }
}

/// As a factor. Loudness goes roughly by the logarithm, so half way is a quarter.
fn volume(settings: &Settings) -> f32 {
    (f32::from(settings.volume) / 100.0).powi(2)
}

/// What the keeper needs from the outside world, so that tests can stand in for it.
trait Devices {
    type Route;
    /// Whether the sound of this device may be opened.
    fn allows(&self, video: &DeviceInfo) -> bool;
    /// Lists all devices, which is not for every tick.
    fn pair(&self, video: &DeviceInfo) -> Option<AudioInput>;
    fn access(&self) -> CameraAccess;
    fn request_access(&self, answer: Sender<Message>);
    fn open(&self, input: &AudioInput, output: Option<&str>) -> Result<Self::Route, MediaError>;
    /// With `look` it finds out as well which output should be used now, for which it lists all devices.
    fn health(&self, route: &mut Self::Route, output: Option<&str>, look: bool) -> Health;
    fn set_output(&self, route: &mut Self::Route, output: Option<&str>) -> Result<(), MediaError>;
    fn output_name(&self, route: &Self::Route) -> String;
}

struct System {
    clicks: bool,
    controls: Arc<Controls>,
    report: Arc<Report>,
    messages: Sender<Message>,
}

impl Devices for System {
    type Route = AudioRoute;

    fn allows(&self, video: &DeviceInfo) -> bool {
        self.clicks || may_be_heard(video)
    }

    fn pair(&self, video: &DeviceInfo) -> Option<AudioInput> {
        if self.clicks {
            return Some(AudioInput::default());
        }
        pair_audio_input(video, &Capture::devices(), &hal::inputs())
    }

    fn access(&self) -> CameraAccess {
        if self.clicks {
            return CameraAccess::Allowed;
        }
        microphone_access()
    }

    fn request_access(&self, answer: Sender<Message>) {
        request_microphone_access(move |_| _ = answer.send(Message::Access));
    }

    fn open(&self, input: &AudioInput, output: Option<&str>) -> Result<AudioRoute, MediaError> {
        let input = (!self.clicks).then_some(input);
        let messages = self.messages.clone();
        let changed = Arc::new(move || _ = messages.send(Message::RateChanged));
        let (controls, report) = (self.controls.clone(), self.report.clone());
        AudioRoute::open(input, output, controls, report, changed)
    }

    fn health(&self, route: &mut AudioRoute, output: Option<&str>, look: bool) -> Health {
        route.health(output, look)
    }

    fn set_output(&self, route: &mut AudioRoute, output: Option<&str>) -> Result<(), MediaError> {
        route.set_output(output)
    }

    fn output_name(&self, route: &AudioRoute) -> String {
        route.output_name()
    }
}

type OnStatus = Box<dyn FnMut(&SoundStatus) + Send>;

struct Keeper<D: Devices> {
    devices: D,
    video: Option<DeviceInfo>,
    live: bool,
    audible: bool,
    /// Empty for the default one.
    output: String,
    route: Option<D::Route>,
    /// The input of `video`, once it was found.
    input: Option<AudioInput>,
    /// Devices came or went, or another output was chosen.
    changed: bool,
    /// When to look at the devices again in any case.
    look_ns: u64,
    /// Since when nobody hears anything.
    quiet_since: Option<u64>,
    /// Nothing is tried before that.
    retry_ns: u64,
    /// How often no input was found in a row. The sound of a card may appear later than its picture.
    not_found: u32,
    asked: bool,
    /// When a device was opened last, and how often in a row that led to nothing.
    opened_ns: u64,
    in_vain: u32,
    status: SoundStatus,
    reported: SoundStatus,
    on_status: OnStatus,
    messages: Sender<Message>,
}

impl<D: Devices> Keeper<D> {
    fn new(devices: D, messages: Sender<Message>, on_status: OnStatus) -> Self {
        Keeper {
            devices,
            video: None,
            live: false,
            audible: false,
            output: String::new(),
            route: None,
            input: None,
            changed: false,
            look_ns: 0,
            quiet_since: None,
            retry_ns: 0,
            not_found: 0,
            asked: false,
            opened_ns: 0,
            in_vain: 0,
            status: SoundStatus::default(),
            reported: SoundStatus::default(),
            on_status,
            messages,
        }
    }

    fn run(&mut self, inbox: &Receiver<Message>) {
        loop {
            let message = match self.step(now_ns()) {
                Some(ns) => match inbox.recv_timeout(Duration::from_nanos(ns)) {
                    Ok(message) => Some(message),
                    Err(RecvTimeoutError::Timeout) => None,
                    Err(RecvTimeoutError::Disconnected) => return,
                },
                // Nothing happens by itself.
                None => match inbox.recv() {
                    Ok(message) => Some(message),
                    Err(_) => return,
                },
            };
            if let Some(message) = message
                && !self.receive(message)
            {
                return;
            }
        }
    }

    /// Returns false when it is time to stop.
    fn receive(&mut self, message: Message) -> bool {
        match message {
            Message::Source(video, live) => {
                let id = |video: &Option<DeviceInfo>| video.as_ref().map(|v| v.id.clone());
                if id(&video) != id(&self.video) {
                    self.route = None;
                    self.input = None;
                    self.retry_ns = 0;
                    self.not_found = 0;
                    self.in_vain = 0;
                }
                (self.video, self.live) = (video, live);
            }
            Message::Settings(audible, output) => {
                (self.audible, self.output) = (audible, output);
                self.retry_ns = 0;
                self.changed = true;
            }
            Message::Access => self.retry_ns = 0,
            Message::DevicesChanged => {
                self.retry_ns = 0;
                self.changed = true;
            }
            // To look at the devices is all it takes.
            Message::RateChanged => {}
            Message::Stop => return false,
        }
        true
    }

    /// Does what is to be done now. Returns after how long to come back, if nothing happens before that.
    fn step(&mut self, now_ns: u64) -> Option<u64> {
        let wait = self.act(now_ns);
        if self.route.is_none() {
            (self.status.input, self.status.output) = Default::default();
        }
        if self.status != self.reported {
            self.reported = self.status.clone();
            (self.on_status)(&self.status);
        }
        wait
    }

    fn act(&mut self, now_ns: u64) -> Option<u64> {
        let Some(video) = self.video.clone() else {
            self.quiet_since = None;
            self.status.state = SoundState::Off;
            return None;
        };
        if !self.devices.allows(&video) {
            self.route = None;
            self.input = None;
            self.status.state = SoundState::NoInput;
            return None;
        }
        if !self.live || !self.audible {
            let since = *self.quiet_since.get_or_insert(now_ns);
            let rest_ns = since + REST_NS;
            if self.route.is_some() && now_ns < rest_ns {
                return Some(rest_ns - now_ns);
            }
            self.route = None;
            self.status.state = SoundState::Resting;
            return None;
        }
        self.quiet_since = None;
        if now_ns < self.retry_ns {
            return Some(self.retry_ns - now_ns);
        }
        let changed = std::mem::take(&mut self.changed);
        let look = changed || now_ns >= self.look_ns || self.input.is_none();
        if look {
            // The picture of a new card may be listed a moment after its sound, so soon once more.
            self.look_ns = now_ns + if changed { RETRY_NS } else { LOOK_NS };
            let input = self.devices.pair(&video);
            let id = |input: &Option<AudioInput>| input.as_ref().map(|i| (i.id.clone(), i.device));
            if id(&input) != id(&self.input) {
                self.route = None;
            }
            self.input = input;
        }
        let output = Some(self.output.as_str()).filter(|output| !output.is_empty());
        if let Some(route) = &mut self.route {
            let health = self.devices.health(route, output, look);
            let proven = now_ns.saturating_sub(self.opened_ns) >= PROVEN_NS;
            if proven {
                self.in_vain = 0;
            } else if health != Health::Good {
                self.in_vain += 1;
            }
            let opened = match health {
                Health::Good => {
                    if proven {
                        self.status.state = SoundState::On;
                    }
                    return Some(TICK_NS);
                }
                Health::Output => self.devices.set_output(route, output),
                Health::Input => {
                    self.route = None;
                    self.input = self.devices.pair(&video);
                    return self.open(now_ns);
                }
            };
            return self.opened(opened, now_ns);
        }
        self.open(now_ns)
    }

    /// Opens `input`, if there is one.
    fn open(&mut self, now_ns: u64) -> Option<u64> {
        self.retry_ns = now_ns + RETRY_NS;
        let Some(input) = self.input.clone() else {
            self.not_found += 1;
            let wait_ns = if self.not_found < SOON || self.look_ns <= now_ns + RETRY_NS {
                RETRY_NS
            } else {
                LOOK_NS
            };
            self.retry_ns = now_ns + wait_ns;
            self.status.state = if self.not_found > 1 {
                SoundState::NoInput
            } else {
                SoundState::Starting
            };
            return Some(wait_ns);
        };
        self.not_found = 0;
        match self.devices.access() {
            CameraAccess::Allowed => {}
            CameraAccess::Denied => {
                self.status.state = SoundState::Denied;
                return Some(RETRY_NS);
            }
            CameraAccess::NotAsked => {
                if !std::mem::replace(&mut self.asked, true) {
                    self.devices.request_access(self.messages.clone());
                }
                self.status.state = SoundState::NeedsPermission;
                return Some(RETRY_NS);
            }
        }
        let output = Some(self.output.as_str()).filter(|output| !output.is_empty());
        let opened = self.devices.open(&input, output).map(|route| {
            self.route = Some(route);
            self.status.input = input.name;
        });
        self.opened(opened, now_ns)
    }

    fn opened(&mut self, opened: Result<(), MediaError>, now_ns: u64) -> Option<u64> {
        match opened {
            Ok(()) => {
                self.retry_ns = 0;
                self.opened_ns = now_ns;
                self.status.state = if self.in_vain < STUCK {
                    SoundState::On
                } else {
                    SoundState::Stuck
                };
                let name = self.route.as_ref().map(|r| self.devices.output_name(r));
                self.status.output = name.unwrap_or_default();
                Some(TICK_NS)
            }
            Err(error) => {
                // That says it already.
                self.in_vain = 0;
                self.retry_ns = now_ns + RETRY_NS;
                self.input = self.input.take().filter(|_| self.route.is_some());
                self.status.state = SoundState::Failed(error);
                Some(RETRY_NS)
            }
        }
    }
}

#[cfg(test)]
mod tests;
