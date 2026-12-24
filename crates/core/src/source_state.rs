//! Decides what to do about the video source: when to ask, open, try again, or give up.
//!
//! Times are nanoseconds on any clock that never goes back. Nothing here waits or measures: the caller
//! reports what happens and carries out what it is told.

/// How long without a picture means something is wrong.
const SILENCE_NS: u64 = 3_000_000_000;
/// How long to wait before trying a device again that another app holds.
const BUSY_RETRY_NS: u64 = 2_000_000_000;
/// How often to open again while there is no signal. The console may be switched on long after the app, and
/// some cards stay black until they are opened again.
const NO_SIGNAL_RETRY_NS: u64 = 10_000_000_000;
/// How long a picture has to last until the source counts as working again.
pub const LASTING_NS: u64 = 5_000_000_000;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SourceState {
    #[default]
    NoDevice,
    NeedsPermission,
    Denied,
    /// Another app holds the device.
    Busy,
    /// Opened, no picture yet.
    Starting,
    Live,
    /// The device is there but sends nothing, or only black since it was opened. Stays while it is opened
    /// again every now and then.
    NoSignal,
    /// Unplugged after it was in use.
    Lost,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceEvent {
    DeviceFound,
    DeviceGone,
    PermissionGranted,
    PermissionDenied,
    OpenFailedBusy,
    Frame {
        ns: u64,
        size: (u32, u32),
        black: bool,
    },
    /// Time passes. Send one about four times a second, but none while an action is being carried out:
    /// waiting starts to count at the first one after it.
    Tick {
        ns: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceAction {
    AskPermission,
    Open,
    /// Close the device and open it again.
    Reopen,
    /// This frame has another size than the one before. Comes from a `Frame` event only, and is the only
    /// action that does, so it has to be carried out before that frame is used.
    ResetPipeline,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Permission {
    #[default]
    Unknown,
    Granted,
    Denied,
}

#[derive(Debug, Default)]
pub struct SourceMachine {
    state: SourceState,
    connected: bool,
    permission: Permission,
    /// Since when there is a picture, or `None` if only black came since the device was opened or stalled.
    /// Black before a picture is the card, black after it is the game.
    picture_since: Option<u64>,
    /// Whether opening again was tried since the last lasting picture.
    reopened: bool,
    /// Since when the current wait lasts: for a picture, a frame, or the other app.
    waiting_since: Option<u64>,
    size: Option<(u32, u32)>,
}

impl SourceMachine {
    pub fn state(&self) -> SourceState {
        self.state
    }

    /// Takes in what happened. Returns the state after it and what to do now, if anything.
    pub fn on(&mut self, e: SourceEvent) -> (SourceState, Option<SourceAction>) {
        let action = self.action(e);
        (self.state, action)
    }

    fn action(&mut self, e: SourceEvent) -> Option<SourceAction> {
        use SourceState::*;
        match e {
            SourceEvent::DeviceFound if !self.connected => {
                self.connected = true;
                self.reopened = false;
                self.begin()
            }
            SourceEvent::DeviceGone if self.connected => {
                self.connected = false;
                self.state = match self.state {
                    Busy | Starting | Live | NoSignal => Lost,
                    _ => NoDevice,
                };
                None
            }
            SourceEvent::PermissionGranted if self.permission != Permission::Granted => {
                self.permission = Permission::Granted;
                self.connected.then(|| self.begin()).flatten()
            }
            SourceEvent::PermissionDenied => {
                self.permission = Permission::Denied;
                if self.connected {
                    self.state = Denied;
                }
                None
            }
            SourceEvent::OpenFailedBusy if matches!(self.state, Starting | NoSignal) => {
                self.state = Busy;
                self.waiting_since = None;
                None
            }
            SourceEvent::Frame { ns, size, black } => self.frame(ns, size, black),
            SourceEvent::Tick { ns } => self.tick(ns),
            _ => None,
        }
    }

    fn begin(&mut self) -> Option<SourceAction> {
        match self.permission {
            Permission::Unknown => {
                self.state = SourceState::NeedsPermission;
                Some(SourceAction::AskPermission)
            }
            Permission::Denied => {
                self.state = SourceState::Denied;
                None
            }
            Permission::Granted => {
                self.state = SourceState::Starting;
                Some(self.open(SourceAction::Open))
            }
        }
    }

    fn open(&mut self, action: SourceAction) -> SourceAction {
        self.picture_since = None;
        self.waiting_since = None;
        action
    }

    fn frame(&mut self, ns: u64, size: (u32, u32), black: bool) -> Option<SourceAction> {
        use SourceState::*;
        if !matches!(self.state, Starting | Live | NoSignal) {
            return None;
        }
        if !black {
            self.state = Live;
            self.picture_since.get_or_insert(ns);
        }
        if let Some(since) = self.picture_since {
            self.waiting_since = Some(ns);
            self.reopened &= ns.saturating_sub(since) < LASTING_NS;
        }
        let before = self.size.replace(size);
        before
            .is_some_and(|before| before != size)
            .then_some(SourceAction::ResetPipeline)
    }

    fn tick(&mut self, ns: u64) -> Option<SourceAction> {
        use SourceState::*;
        let limit = match self.state {
            Starting | Live => SILENCE_NS,
            Busy => BUSY_RETRY_NS,
            NoSignal => NO_SIGNAL_RETRY_NS,
            _ => return None,
        };
        let since = *self.waiting_since.get_or_insert(ns);
        if ns.saturating_sub(since) < limit {
            return None;
        }
        match self.state {
            Busy => {
                self.state = Starting;
                Some(self.open(SourceAction::Open))
            }
            NoSignal => Some(self.open(SourceAction::Reopen)),
            _ if self.reopened => {
                self.state = NoSignal;
                self.picture_since = None;
                self.waiting_since = Some(ns);
                None
            }
            _ => {
                self.state = Starting;
                self.reopened = true;
                Some(self.open(SourceAction::Reopen))
            }
        }
    }
}
