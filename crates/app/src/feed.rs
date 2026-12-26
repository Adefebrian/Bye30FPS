//! Opens and closes where frames and sound come from, on a thread of its own. Closing a card can take seconds, and
//! the window neither waits for that nor opens it again before it is over.

use std::sync::mpsc::{Receiver, Sender, channel};

use b30_core::settings::{FrameGenMode, Settings, Signal};
use b30_media::{CaptureMode, Demo, SMOOTH_PIXELS, Sound, Source, SourceConfig, Wanted, generates};

/// Where frames come from. Dropping it closes it.
pub trait Input: Send {
    fn configure(&self, config: SourceConfig);
}

impl Input for Source {
    fn configure(&self, config: SourceConfig) {
        Source::configure(self, config);
    }
}

impl Input for Demo {
    fn configure(&self, _: SourceConfig) {}
}

type Open = Box<dyn FnOnce() -> Option<Box<dyn Input>> + Send>;

enum Order {
    Open(Open),
    Configure(SourceConfig),
    Close(Option<Sound>),
    Quit(Sender<()>),
}

pub struct Feed(Sender<Order>);

impl Feed {
    /// `clean_up` runs when everything is closed and not opened anew at once.
    pub fn new(clean_up: impl Fn() + Send + 'static) -> Feed {
        let (orders, inbox) = channel();
        // Without the thread nothing opens, and there is a message on the screen.
        _ = std::thread::Builder::new()
            .name("bye30fps.feed".to_owned())
            .spawn(move || run(&inbox, &clean_up));
        Feed(orders)
    }

    /// Runs `open` when whatever was open is closed. It says itself what went wrong.
    pub fn open(&self, open: impl FnOnce() -> Option<Box<dyn Input>> + Send + 'static) {
        _ = self.0.send(Order::Open(Box::new(open)));
    }

    pub fn configure(&self, config: SourceConfig) {
        _ = self.0.send(Order::Configure(config));
    }

    /// The sound goes first, because that is quick.
    pub fn close(&self, sound: Option<Sound>) {
        _ = self.0.send(Order::Close(sound));
    }

    /// Closes everything for good. `closed` hears when it is.
    pub fn quit(&self, closed: Sender<()>) {
        _ = self.0.send(Order::Quit(closed));
    }
}

fn run(inbox: &Receiver<Order>, clean_up: &dyn Fn()) {
    let mut input: Option<Box<dyn Input>> = None;
    for order in inbox {
        match order {
            Order::Open(open) => {
                drop(input.take());
                input = open();
            }
            Order::Configure(config) => {
                if let Some(input) = &input {
                    input.configure(config);
                }
            }
            Order::Close(sound) => {
                drop(sound);
                drop(input.take());
                clean_up();
            }
            Order::Quit(closed) => {
                drop(input.take());
                _ = closed.send(());
                return;
            }
        }
    }
}

/// What the card is asked for: the mode that was chosen by hand, and the signal to try first without one. Smooth is there to
/// generate, so what it cannot do that with, at up to so many pixels, is left to Direct, and the largest signal with which it
/// can takes its place. The choice itself stays as it is, for the day it works. Nobody gets 2K without asking for it: at 60
/// frames per second cards were seen that lose one of them every second there, and none at 4K or 1080p.
pub fn asked(settings: &Settings, most_pixels: u64) -> (Option<CaptureMode>, Signal) {
    let by_hand = CaptureMode::from_text(&settings.capture_mode);
    let chosen = settings.signal_now();
    let works = |signal: &Signal| {
        let size = signal.wanted().map(|(w, h, _)| (w, h));
        size.is_some_and(|size| generates(size, most_pixels))
    };
    let largest = [Signal::Uhd60, Signal::Fhd60].into_iter().find(works);
    match largest {
        Some(largest) if settings.mode == FrameGenMode::Smooth => (
            by_hand.filter(|mode| generates((mode.width, mode.height), most_pixels)),
            if works(&chosen) { chosen } else { largest },
        ),
        _ => (by_hand, chosen),
    }
}

/// What the settings say about the source. `tested` says what was found by trying before, for what is wanted.
pub fn source_config(
    settings: &Settings,
    tested: impl FnOnce(Wanted) -> Vec<(String, CaptureMode)>,
) -> SourceConfig {
    let device = settings.device.split_once('\t');
    let (mode, signal) = asked(settings, SMOOTH_PIXELS);
    SourceConfig {
        device: device.map(|(id, choice)| (id.to_owned(), choice.to_owned())),
        allowed: settings.video_devices.clone(),
        refused: settings.refused_devices.clone(),
        mode,
        wanted: signal.wanted(),
        tested: tested(signal.wanted()),
    }
}

/// Whether the source has to start over for these settings.
pub fn restart(before: &Settings, now: &Settings) -> bool {
    let config = |s| source_config(s, |_| Vec::new());
    config(before) != config(now)
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use b30_core::settings::{FrameGenMode, Signal};

    use super::*;

    type Log = Arc<Mutex<Vec<String>>>;

    struct Fake(&'static str, Log);

    impl Fake {
        fn open(name: &'static str, log: &Log) -> Option<Box<dyn Input>> {
            log.lock().unwrap().push(format!("open {name}"));
            Some(Box::new(Fake(name, log.clone())))
        }
    }

    impl Input for Fake {
        fn configure(&self, config: SourceConfig) {
            let text = format!("{} with {:?}", self.0, config.wanted);
            self.1.lock().unwrap().push(text);
        }
    }

    impl Drop for Fake {
        fn drop(&mut self) {
            // A card that takes its time.
            std::thread::sleep(Duration::from_millis(50));
            self.1.lock().unwrap().push(format!("closed {}", self.0));
        }
    }

    #[test]
    fn nothing_is_opened_before_the_last_one_is_closed() {
        let ((), log) = ((), Log::default());
        let feed = {
            let log = log.clone();
            Feed::new(move || log.lock().unwrap().push("cleaned up".to_owned()))
        };
        let start = std::time::Instant::now();
        let open = |name| {
            let log = log.clone();
            feed.open(move || Fake::open(name, &log));
        };
        open("a");
        let config = SourceConfig {
            wanted: Some((1920, 1080, 120)),
            ..Default::default()
        };
        feed.configure(config.clone());
        // The window is closed and opened at once.
        feed.close(None);
        feed.configure(config);
        open("b");
        open("c");
        let (closed, wait) = channel();
        feed.quit(closed);
        assert!(
            start.elapsed() < Duration::from_millis(40),
            "it never waits"
        );
        wait.recv_timeout(Duration::from_secs(5)).unwrap();
        let want = [
            "open a",
            "a with Some((1920, 1080, 120))",
            "closed a",
            "cleaned up",
            "open b",
            "closed b",
            "open c",
            "closed c",
        ];
        assert_eq!(*log.lock().unwrap(), want);
    }

    #[test]
    fn only_what_the_source_goes_by_restarts_it() {
        // As the app comes both ask for the same, so that whoever goes from one to the other keeps the picture.
        let fresh = Settings::default();
        let direct = Settings {
            mode: FrameGenMode::Direct,
            ..fresh.clone()
        };
        assert!(!restart(&fresh, &direct));
        let base = Settings {
            signal_smooth: Signal::Fhd60,
            ..fresh
        };
        let with = |change: fn(&mut Settings)| {
            let mut s = base.clone();
            change(&mut s);
            restart(&base, &s)
        };
        assert!(!with(|s| s.sharpness = 3));
        assert!(!with(|s| s.volume = 3));
        assert!(with(|s| s.video_devices.push("a".to_owned())));
        assert!(with(|s| s.refused_devices.push("a".to_owned())));
        assert!(with(|s| s.device = "1\tmodel\tname".to_owned()));
        assert!(with(|s| s.capture_mode = "1920 1080 60 1 false".to_owned()));
        // Direct and Smooth each have a resolution of their own, and only the one in use counts.
        assert!(with(|s| s.signal_smooth = Signal::Fhd120));
        assert!(!with(|s| s.signal = Signal::Fhd120));
        assert!(with(|s| s.mode = FrameGenMode::Direct));
        assert!(!with(|s| {
            s.mode = FrameGenMode::Direct;
            s.signal = s.signal_smooth;
        }));
        let chosen = Settings {
            device: "0x1\tmodel\tname".to_owned(),
            ..base
        };
        let config = source_config(&chosen, |_| Vec::new());
        assert_eq!(
            config.device,
            Some(("0x1".to_owned(), "model\tname".to_owned()))
        );
    }

    #[test]
    fn smooth_asks_for_what_it_can_generate_at() {
        const HD: u64 = 1920 * 1088;
        const QHD: u64 = 2560 * 1440;
        let runs = |mode, signal, by_hand: &str, most_pixels| {
            let mut settings = Settings {
                mode,
                ..Settings::default()
            };
            settings.choose_signal(signal);
            settings.capture_mode = by_hand.to_owned();
            let (mode, signal) = asked(&settings, most_pixels);
            (mode.map(|mode| mode.to_text()), signal)
        };
        use FrameGenMode::{Direct, Smooth};
        for (chosen, at_hd, at_qhd) in [
            (Signal::Uhd60, Signal::Fhd60, Signal::Fhd60),
            (Signal::Qhd120, Signal::Fhd60, Signal::Qhd120),
            (Signal::Qhd60, Signal::Fhd60, Signal::Qhd60),
            (Signal::Fhd120, Signal::Fhd120, Signal::Fhd120),
            (Signal::Fhd60, Signal::Fhd60, Signal::Fhd60),
            // It would take a mode that is too large where there is one.
            (Signal::Auto, Signal::Fhd60, Signal::Fhd60),
        ] {
            assert_eq!(runs(Smooth, chosen, "", HD), (None, at_hd));
            assert_eq!(runs(Smooth, chosen, "", QHD), (None, at_qhd));
            let at_4k = if chosen == Signal::Auto {
                Signal::Uhd60
            } else {
                chosen
            };
            assert_eq!(runs(Smooth, chosen, "", 3840 * 2160), (None, at_4k));
            // Without images there is no reason for another one, and Direct goes by the choice.
            assert_eq!(runs(Smooth, chosen, "", 0), (None, chosen));
            assert_eq!(runs(Direct, chosen, "", HD), (None, chosen));
        }
        // The same with a mode that was chosen by hand.
        let (qhd, hd) = ("2560 1440 60 1 true", "1920 1080 60 1 false");
        let some = |text: &str| Some(text.to_owned());
        assert_eq!(runs(Smooth, Signal::Qhd60, qhd, HD), (None, Signal::Fhd60));
        assert_eq!(
            runs(Smooth, Signal::Fhd120, qhd, HD),
            (None, Signal::Fhd120)
        );
        assert_eq!(
            runs(Smooth, Signal::Qhd60, hd, HD),
            (some(hd), Signal::Fhd60)
        );
        assert_eq!(
            runs(Direct, Signal::Qhd60, qhd, HD),
            (some(qhd), Signal::Qhd60)
        );
        assert_eq!(
            runs(Smooth, Signal::Qhd60, qhd, 0),
            (some(qhd), Signal::Qhd60)
        );
        // The card is opened anew only for a choice that makes a difference in this version.
        let with = |signal_smooth| Settings {
            signal_smooth,
            ..Settings::default()
        };
        for (a, b) in Signal::ALL.iter().zip(Signal::ALL.iter().skip(1)) {
            let (a, b) = (with(*a), with(*b));
            let [before, now] = [&a, &b].map(|s| asked(s, SMOOTH_PIXELS));
            assert_eq!(restart(&a, &b), before != now);
            let config = source_config(&a, |wanted| {
                assert_eq!(wanted, before.1.wanted());
                Vec::new()
            });
            assert_eq!((config.mode, config.wanted), (None, before.1.wanted()));
        }
    }
}
