use b30_core::source_state::{SourceAction, SourceEvent, SourceMachine, SourceState};

const MS: u64 = 1_000_000;
const SIZE: (u32, u32) = (2560, 1440);

/// A machine with a clock that sends a tick every 250 ms, like the app does.
struct Rig {
    machine: SourceMachine,
    ms: u64,
    actions: Vec<SourceAction>,
}

impl Rig {
    fn new() -> Self {
        Rig {
            machine: SourceMachine::default(),
            ms: 0,
            actions: Vec::new(),
        }
    }

    /// Found, allowed and opened, without a frame yet.
    fn opened() -> Self {
        let mut rig = Self::new();
        rig.on(SourceEvent::DeviceFound);
        rig.on(SourceEvent::PermissionGranted);
        rig.actions.clear();
        rig
    }

    fn live() -> Self {
        let mut rig = Self::opened();
        rig.run(500, Some(false));
        assert_eq!(rig.machine.state(), SourceState::Live);
        assert_eq!(rig.actions, []);
        rig
    }

    fn on(&mut self, event: SourceEvent) -> SourceState {
        let (state, action) = self.machine.on(event);
        self.actions.extend(action);
        assert_eq!(state, self.machine.state());
        state
    }

    fn frame(&mut self, size: (u32, u32), black: bool) -> SourceState {
        let ns = self.ms * MS;
        self.on(SourceEvent::Frame { ns, size, black })
    }

    /// Lets time pass, with a frame every 20 ms if `black` says what kind.
    fn run(&mut self, ms: u64, black: Option<bool>) {
        for _ in 0..ms / 10 {
            self.ms += 10;
            if self.ms.is_multiple_of(20)
                && let Some(black) = black
            {
                self.frame(SIZE, black);
            }
            if self.ms.is_multiple_of(250) {
                self.on(SourceEvent::Tick { ns: self.ms * MS });
            }
        }
    }

    fn take(&mut self) -> Vec<SourceAction> {
        std::mem::take(&mut self.actions)
    }
}

#[test]
fn asks_for_permission_before_opening() {
    let mut rig = Rig::new();
    assert_eq!(rig.machine.state(), SourceState::NoDevice);
    assert_eq!(
        rig.on(SourceEvent::DeviceFound),
        SourceState::NeedsPermission
    );
    assert_eq!(rig.take(), [SourceAction::AskPermission]);
    assert_eq!(
        rig.on(SourceEvent::PermissionGranted),
        SourceState::Starting
    );
    assert_eq!(rig.take(), [SourceAction::Open]);
    assert_eq!(rig.frame(SIZE, false), SourceState::Live);
    assert_eq!(rig.take(), []);
}

#[test]
fn black_start_reopens_once_and_then_every_10s() {
    let mut rig = Rig::opened();
    rig.run(2_900, Some(true));
    assert_eq!(rig.take(), []);
    assert_eq!(rig.machine.state(), SourceState::Starting);
    rig.run(600, Some(true));
    assert_eq!(rig.take(), [SourceAction::Reopen]);
    assert_eq!(rig.machine.state(), SourceState::Starting);
    rig.run(3_500, Some(true));
    assert_eq!(rig.machine.state(), SourceState::NoSignal);
    assert_eq!(rig.take(), []);
    // The console may be switched on much later.
    for _ in 0..3 {
        rig.run(10_500, Some(true));
        assert_eq!(rig.take(), [SourceAction::Reopen]);
        assert_eq!(rig.machine.state(), SourceState::NoSignal);
    }
    assert_eq!(rig.frame(SIZE, false), SourceState::Live);
}

#[test]
fn a_picture_after_the_black_start_needs_no_reopen() {
    let mut rig = Rig::opened();
    rig.run(2_500, Some(true));
    assert_eq!(rig.frame(SIZE, false), SourceState::Live);
    rig.run(10_000, Some(true));
    assert_eq!(rig.take(), []);
    assert_eq!(rig.machine.state(), SourceState::Live);
}

#[test]
fn a_black_screen_in_the_game_does_nothing() {
    let mut rig = Rig::live();
    rig.run(20_000, Some(true));
    assert_eq!(rig.take(), []);
    assert_eq!(rig.machine.state(), SourceState::Live);
}

#[test]
fn unplug_then_replug() {
    let mut rig = Rig::live();
    assert_eq!(rig.on(SourceEvent::DeviceGone), SourceState::Lost);
    // Frames that were still under way do not bring it back, and nothing is opened while it is gone.
    assert_eq!(rig.frame(SIZE, false), SourceState::Lost);
    rig.run(10_000, None);
    assert_eq!(rig.machine.state(), SourceState::Lost);
    assert_eq!(rig.take(), []);
    assert_eq!(rig.on(SourceEvent::DeviceFound), SourceState::Starting);
    assert_eq!(rig.take(), [SourceAction::Open]);
    assert_eq!(rig.frame(SIZE, false), SourceState::Live);
}

#[test]
fn unplugged_in_every_state() {
    for reach in [
        (|_: &mut Rig| ()) as fn(&mut Rig),
        |rig| rig.run(7_000, Some(true)),
        |rig| _ = rig.on(SourceEvent::OpenFailedBusy),
    ] {
        let mut rig = Rig::opened();
        reach(&mut rig);
        rig.take();
        assert_eq!(rig.on(SourceEvent::DeviceGone), SourceState::Lost);
        rig.run(5_000, None);
        assert_eq!(rig.take(), []);
        rig.on(SourceEvent::DeviceFound);
        assert_eq!(rig.take(), [SourceAction::Open]);
    }
}

#[test]
fn stall_reopens_after_3s() {
    let mut rig = Rig::live();
    rig.run(2_900, None);
    assert_eq!(rig.take(), []);
    assert_eq!(rig.machine.state(), SourceState::Live);
    rig.run(250, None);
    assert_eq!(rig.take(), [SourceAction::Reopen]);
    assert_eq!(rig.machine.state(), SourceState::Starting);
    rig.run(3_500, None);
    assert_eq!(rig.machine.state(), SourceState::NoSignal);
    assert_eq!(rig.take(), []);
    rig.run(9_000, None);
    assert_eq!(rig.take(), []);
    rig.run(1_250, None);
    assert_eq!(rig.take(), [SourceAction::Reopen]);
    assert_eq!(rig.machine.state(), SourceState::NoSignal);
    assert_eq!(rig.frame(SIZE, false), SourceState::Live);
    // Back to normal once the picture lasts, so the next stall gets its own attempt.
    rig.run(6_000, Some(false));
    rig.run(3_500, None);
    assert_eq!(rig.take(), [SourceAction::Reopen]);
    assert_eq!(rig.machine.state(), SourceState::Starting);
}

/// A mode that sends for a moment after every opening must not be reopened without end.
#[test]
fn a_short_picture_does_not_earn_another_reopen() {
    let mut rig = Rig::opened();
    rig.run(600, Some(false));
    rig.run(3_250, None);
    assert_eq!(rig.take(), [SourceAction::Reopen]);
    rig.run(600, Some(false));
    assert_eq!(rig.machine.state(), SourceState::Live);
    rig.run(3_500, None);
    assert_eq!(rig.take(), []);
    assert_eq!(rig.machine.state(), SourceState::NoSignal);
}

/// Black after a stall says no more than black after opening, so the attempts go on.
#[test]
fn black_after_a_stall_is_no_signal() {
    let mut rig = Rig::opened();
    rig.run(3_500, None);
    rig.run(600, Some(false));
    rig.run(3_500, None);
    assert_eq!(rig.machine.state(), SourceState::NoSignal);
    rig.take();
    rig.run(10_500, Some(true));
    assert_eq!(rig.take(), [SourceAction::Reopen]);
}

#[test]
fn another_app_takes_the_card_while_there_is_no_signal() {
    let mut rig = Rig::opened();
    rig.run(7_000, None);
    assert_eq!(rig.machine.state(), SourceState::NoSignal);
    rig.run(10_250, None);
    rig.take();
    assert_eq!(rig.on(SourceEvent::OpenFailedBusy), SourceState::Busy);
    rig.run(2_500, None);
    assert_eq!(rig.take(), [SourceAction::Open]);
}

#[test]
fn a_card_that_never_sends_is_reopened_once() {
    let mut rig = Rig::opened();
    rig.run(3_500, None);
    assert_eq!(rig.take(), [SourceAction::Reopen]);
    rig.run(3_500, None);
    assert_eq!(rig.machine.state(), SourceState::NoSignal);
    assert_eq!(rig.take(), []);
}

/// Opening can take seconds, more so when modes are tried first. No tick arrives meanwhile, and that time
/// does not count as silence.
#[test]
fn slow_opening_is_not_a_stall() {
    let mut rig = Rig::live();
    rig.run(3_000, None);
    assert_eq!(rig.take(), [SourceAction::Reopen]);
    rig.ms += 12_000;
    rig.run(2_750, None);
    assert_eq!(rig.take(), []);
    assert_eq!(rig.machine.state(), SourceState::Starting);
}

#[test]
fn size_change_resets_pipeline() {
    let mut rig = Rig::live();
    assert_eq!(rig.frame((1920, 1080), false), SourceState::Live);
    assert_eq!(rig.take(), [SourceAction::ResetPipeline]);
    rig.frame((1920, 1080), false);
    assert_eq!(rig.take(), []);
    // Also when the card comes back in another size, and when the picture is black.
    rig.on(SourceEvent::DeviceGone);
    rig.on(SourceEvent::DeviceFound);
    rig.take();
    rig.frame(SIZE, true);
    assert_eq!(rig.take(), [SourceAction::ResetPipeline]);
}

#[test]
fn busy_and_denied_are_distinct() {
    let mut rig = Rig::new();
    rig.on(SourceEvent::DeviceFound);
    rig.take();
    assert_eq!(rig.on(SourceEvent::PermissionDenied), SourceState::Denied);
    rig.run(10_000, None);
    rig.on(SourceEvent::DeviceFound);
    assert_eq!(rig.machine.state(), SourceState::Denied);
    assert_eq!(rig.take(), [], "never opened while denied");
    // Allowed later in System Settings.
    assert_eq!(
        rig.on(SourceEvent::PermissionGranted),
        SourceState::Starting
    );
    assert_eq!(rig.take(), [SourceAction::Open]);

    let mut rig = Rig::opened();
    assert_eq!(rig.on(SourceEvent::OpenFailedBusy), SourceState::Busy);
    let mut attempts = Vec::new();
    for _ in 0..40 {
        rig.run(250, None);
        if rig.take() == [SourceAction::Open] {
            attempts.push(rig.ms);
            assert_eq!(rig.on(SourceEvent::OpenFailedBusy), SourceState::Busy);
        }
    }
    assert!(attempts.len() >= 4, "{attempts:?}");
    for pair in attempts.windows(2) {
        assert!((2_000..=2_250).contains(&(pair[1] - pair[0])), "{pair:?}");
    }
    // Once the other app lets go.
    rig.run(2_250, None);
    assert_eq!(rig.take(), [SourceAction::Open]);
    assert_eq!(rig.frame(SIZE, false), SourceState::Live);
}

#[test]
fn permission_taken_away_while_live() {
    let mut rig = Rig::live();
    assert_eq!(rig.on(SourceEvent::PermissionDenied), SourceState::Denied);
    assert_eq!(rig.frame(SIZE, false), SourceState::Denied);
    rig.run(10_000, None);
    assert_eq!(rig.take(), []);
}

#[test]
fn repeated_events_change_nothing() {
    let mut rig = Rig::live();
    rig.on(SourceEvent::DeviceFound);
    rig.on(SourceEvent::PermissionGranted);
    assert_eq!(rig.machine.state(), SourceState::Live);
    assert_eq!(rig.take(), []);
    let mut rig = Rig::new();
    assert_eq!(rig.on(SourceEvent::DeviceGone), SourceState::NoDevice);
    assert_eq!(
        rig.on(SourceEvent::PermissionGranted),
        SourceState::NoDevice
    );
    assert_eq!(rig.take(), []);
}
