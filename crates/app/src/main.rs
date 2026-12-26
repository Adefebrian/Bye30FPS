//! Bye30FPS: shows a console through a capture card with as little delay as possible.

mod bar;
mod controls;
#[cfg(feature = "measure")]
mod draw;
mod feed;
mod figures;
#[cfg(feature = "measure")]
mod footprint;
mod fullscreen;
mod light;
mod load;
mod look;
mod menu_bar;
mod notes;
mod only_one;
mod presence;
mod prompt;
#[cfg(feature = "measure")]
mod record;
mod rows;
mod scene;
mod screen;
mod settings_panel;
mod statistics;
mod store;
mod text;
mod window;

use std::cell::{Cell, OnceCell, RefCell};
use std::io::Write;
use std::process::ExitCode;
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::mpsc::channel;
use std::time::{Duration, Instant};

use b30_core::settings::{ContentOverride, FrameGenMode, OutputFps, ScreenSync, Settings};
use b30_media::{Gpu, MediaError, Pipeline, guard};
use block2::RcBlock;
use dispatch2::DispatchQueue;
use objc2::rc::{Allocated, Retained};
use objc2::runtime::{NSObjectProtocol, ProtocolObject};
use objc2::{DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, sel};
use objc2_app_kit::*;
use objc2_foundation::{
    NSDistributedNotificationCenter, NSNotification, NSObject, NSString, NSTimer,
};
use objc2_quartz_core::CAMetalLayer;

use crate::only_one::Lock;
use crate::store::{Model, Store};
use crate::window::{DemoOptions, Viewer};

const USAGE: &str = "usage: Bye30FPS [options]

For developers:
  --demo 30|40|60    show a synthetic game at this rate instead of a capture card
  --mode direct|smooth
  --output 60|120
  --sync auto|on|off start with these instead of the saved settings, and save nothing
  --sound 0..100     with --demo: play a quiet click every second at this volume, and save nothing
  --fullscreen       start in fullscreen
  --seconds N        print statistics and load every second and quit after N";

/// Closing a device can take seconds. After this long the app quits all the same.
const CLOSE_TIMEOUT: Duration = Duration::from_secs(3);

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Options {
    demo: Option<u32>,
    mode: Option<FrameGenMode>,
    output: Option<OutputFps>,
    sync: Option<ScreenSync>,
    sound: Option<u8>,
    fullscreen: bool,
    seconds: Option<u32>,
    /// With `sync` off: hand images over so many microseconds before a refresh, see `Pipeline::hold_until`.
    #[cfg(feature = "measure")]
    hold: Option<u32>,
    /// With `seconds`: write what was shown when, and some generated images, to this folder.
    #[cfg(feature = "measure")]
    record: Option<std::path::PathBuf>,
    /// Draw the controls into pictures in this folder and quit, see `draw::draw`.
    #[cfg(feature = "measure")]
    draw: Option<std::path::PathBuf>,
    /// With `seconds`: do this after so many of them, see `act::act`.
    #[cfg(feature = "measure")]
    acts: Vec<(u32, String)>,
}

impl Options {
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Options, String> {
        let mut options = Options::default();
        while let Some(arg) = args.next() {
            let mut number = || {
                let value = args.next().and_then(|v| v.parse::<u32>().ok());
                value.ok_or_else(|| format!("{arg} needs a number"))
            };
            match arg.as_str() {
                "--mode" => match args.next().as_deref() {
                    Some("direct") => options.mode = Some(FrameGenMode::Direct),
                    Some("smooth") => options.mode = Some(FrameGenMode::Smooth),
                    _ => return Err("the mode is direct or smooth".to_owned()),
                },
                "--output" => match args.next().as_deref() {
                    Some("60") => options.output = Some(OutputFps::F60),
                    Some("120") => options.output = Some(OutputFps::F120),
                    _ => return Err("the output is 60 or 120".to_owned()),
                },
                "--sync" => match args.next().as_deref() {
                    Some("auto") => options.sync = Some(ScreenSync::Auto),
                    Some("on") => options.sync = Some(ScreenSync::Hidup),
                    Some("off") => options.sync = Some(ScreenSync::Mati),
                    _ => return Err("sync is auto, on or off".to_owned()),
                },
                #[cfg(feature = "measure")]
                "--hold" => match number()? {
                    us @ 1..=6000 => options.hold = Some(us),
                    _ => return Err("--hold takes 1 to 6000 microseconds".to_owned()),
                },
                #[cfg(feature = "measure")]
                "--draw" => {
                    let folder = args.next().ok_or("--draw needs a folder")?;
                    options.draw = Some(folder.into());
                }
                #[cfg(feature = "measure")]
                "--record" => {
                    let folder = args.next().ok_or("--record needs a folder")?;
                    options.record = Some(folder.into());
                }
                #[cfg(feature = "measure")]
                "--act" => {
                    let act = args.next().unwrap_or_default();
                    let act = act.split_once(':');
                    let act = act.and_then(|(at, what)| Some((at.parse().ok()?, what.to_owned())));
                    options.acts.push(act.ok_or("--act needs seconds:what")?);
                }
                "--demo" => match number()? {
                    fps @ (30 | 40 | 60) => options.demo = Some(fps),
                    fps => return Err(format!("no demo at {fps} fps")),
                },
                "--sound" => match number()? {
                    volume @ 0..=100 => options.sound = Some(volume as u8),
                    _ => return Err("the volume is 0 to 100".to_owned()),
                },
                "--fullscreen" => options.fullscreen = true,
                "--seconds" => options.seconds = Some(number()?),
                _ => return Err(format!("unknown option {arg}")),
            }
        }
        if options.sound.is_some() && options.demo.is_none() {
            return Err("--sound needs --demo".to_owned());
        }
        #[cfg(feature = "measure")]
        if options.record.is_some() && options.seconds.is_none() {
            return Err("--record needs --seconds".to_owned());
        }
        Ok(options)
    }

    /// Whether there are none.
    fn is_plain(&self) -> bool {
        *self == Options::default()
    }

    /// What to start with, and whether changes to it are to be remembered.
    fn settings(&self, saved: Settings) -> (Settings, bool) {
        // 40 fps in a 60 Hz signal is not recognized by itself.
        let forced = self.demo == Some(40);
        let settings = Settings {
            mode: self.mode.unwrap_or(saved.mode),
            output: self.output.unwrap_or(saved.output),
            screen_sync: self.sync.unwrap_or(saved.screen_sync),
            content: if forced {
                ContentOverride::F40
            } else {
                saved.content
            },
            volume: self.sound.unwrap_or(saved.volume),
            ..saved
        };
        let remember = self.mode.is_none()
            && self.output.is_none()
            && self.sync.is_none()
            && self.sound.is_none()
            && !forced;
        (settings, remember)
    }
}

fn main() -> ExitCode {
    let options = match Options::parse(std::env::args().skip(1)) {
        Ok(options) => options,
        Err(message) => {
            _ = writeln!(std::io::stderr(), "{message}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let Some(mtm) = MainThreadMarker::new() else {
        return ExitCode::FAILURE;
    };
    #[cfg(feature = "measure")]
    if let Some(folder) = &options.draw {
        // Nothing of it is to be seen, not even in the Dock.
        NSApplication::sharedApplication(mtm)
            .setActivationPolicy(NSApplicationActivationPolicy::Prohibited);
        return match draw::draw(mtm, folder, &Store::new().settings()) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                _ = writeln!(std::io::stderr(), "{error}");
                ExitCode::FAILURE
            }
        };
    }
    // Before anything is opened. Copies that measure run beside it, and are not found by others.
    let mut lock = None;
    if options.seconds.is_none() {
        lock = Lock::take(&Lock::place());
        if lock.is_none() {
            only_one::call_first();
            return ExitCode::SUCCESS;
        }
    }
    let app = NSApplication::sharedApplication(mtm);
    app.setActivationPolicy(NSApplicationActivationPolicy::Regular);
    app.setMainMenu(Some(&menu(mtm)));
    let delegate = AppDelegate::new(mtm, options, lock);
    app.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));
    app.run();
    ExitCode::SUCCESS
}

struct App {
    options: Options,
    viewer: OnceCell<Rc<Viewer>>,
    store: Rc<Store>,
    /// Until the app quits, unless it only measures.
    lock: Cell<Option<Lock>>,
}

define_class!(
    // SAFETY: NSObject has no rules for subclasses, and this class has no Drop.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "Bye30FPSAppDelegate"]
    #[ivars = App]
    struct AppDelegate;

    unsafe impl NSObjectProtocol for AppDelegate {}

    unsafe impl NSApplicationDelegate for AppDelegate {
        #[unsafe(method(applicationDidFinishLaunching:))]
        fn did_finish_launching(&self, _: &NSNotification) {
            guard(|| {
                if let Err(error) = self.start() {
                    _ = writeln!(std::io::stderr(), "{error}");
                    self.fail(&error);
                }
            });
        }

        /// Also when a display only changes its refresh rate.
        #[unsafe(method(applicationDidChangeScreenParameters:))]
        fn screens_changed(&self, _: &NSNotification) {
            guard(|| {
                if let Some(viewer) = self.ivars().viewer.get() {
                    viewer.follow_screen();
                    viewer.follow_light();
                }
            });
        }

        /// The item in the menu bar stays, and opens it again.
        #[unsafe(method(applicationShouldTerminateAfterLastWindowClosed:))]
        fn quit_with_window(&self, _: &NSApplication) -> bool {
            false
        }

        /// A click in the Dock.
        #[unsafe(method(applicationShouldHandleReopen:hasVisibleWindows:))]
        fn reopen(&self, _: &NSApplication, _: bool) -> bool {
            self.open();
            false
        }

        #[unsafe(method(applicationShouldTerminate:))]
        fn should_terminate(&self, _: &NSApplication) -> NSApplicationTerminateReply {
            // It must be possible to quit whatever happens.
            guard(|| self.stop()).unwrap_or(NSApplicationTerminateReply::TerminateNow)
        }
    }

    impl AppDelegate {
        /// Another copy was started, and has quit again.
        #[unsafe(method(openAgain:))]
        fn open_again(&self, _: &NSNotification) {
            self.open();
        }

        #[unsafe(method(openAbout:))]
        fn open_about(&self, _: &NSObject) {
            guard(|| {
                if let Some(viewer) = self.ivars().viewer.get() {
                    viewer.open_about();
                }
            });
        }

        #[unsafe(method(openSettings:))]
        fn open_settings(&self, _: &NSObject) {
            guard(|| {
                if let Some(viewer) = self.ivars().viewer.get() {
                    viewer.open_settings();
                }
            });
        }
    }
);

impl AppDelegate {
    fn new(mtm: MainThreadMarker, options: Options, lock: Option<Lock>) -> Retained<Self> {
        let this: Allocated<Self> = Self::alloc(mtm);
        let this = this.set_ivars(App {
            options,
            viewer: OnceCell::new(),
            store: Rc::new(Store::new()),
            lock: Cell::new(lock),
        });
        // SAFETY: NSObject's init has this signature.
        unsafe { msg_send![super(this), init] }
    }

    fn open(&self) {
        guard(|| {
            if let Some(viewer) = self.ivars().viewer.get() {
                viewer.open();
            }
        });
    }

    fn start(&self) -> Result<(), MediaError> {
        let (mtm, app) = (self.mtm(), self.ivars());
        let layer = CAMetalLayer::new();
        let gpu = Gpu::new()?;
        let pipeline = Pipeline::new(gpu.clone(), layer.clone())?;
        #[cfg(feature = "measure")]
        if let Some(us) = app.options.hold {
            pipeline.hold_until(Duration::from_micros(us.into()));
        }
        let (mut settings, remember) = app.options.settings(app.store.settings());
        // Only as the user starts it.
        let is_plain = app.options.is_plain();
        let news = is_plain.then(|| app.store.lift_veil(&mut settings));
        let old_sliders = is_plain.then(|| app.store.old_sliders());
        let model = Model::new(settings, remember.then(|| app.store.clone()));
        let demo = DemoOptions {
            fps: app.options.demo,
            clicks: app.options.sound.is_some(),
            behind: app.options.seconds.is_some() && !app.options.fullscreen,
        };
        let store = app.store.clone();
        let viewer = app
            .viewer
            .get_or_init(|| Viewer::new(mtm, layer, pipeline, model, store, demo));
        viewer.has_news(news.flatten(), old_sliders.flatten());
        viewer.open();
        if app.options.seconds.is_none() {
            let center = NSDistributedNotificationCenter::defaultCenter();
            let name = NSString::from_str(only_one::OPEN);
            // SAFETY: the method takes a notification, and the delegate lives as long as the app.
            unsafe {
                center.addObserver_selector_name_object(self, sel!(openAgain:), Some(&name), None);
            }
        }
        if app.options.fullscreen {
            viewer.toggle_fullscreen();
        }
        if let Some(seconds) = app.options.seconds {
            let each = {
                #[cfg(feature = "measure")]
                {
                    let (viewer, folder) = (viewer.clone(), app.options.record.clone());
                    let acts = app.options.acts.clone();
                    let tick = move |passed| {
                        for (_, what) in acts.iter().filter(|(at, _)| *at == passed) {
                            window::act::act(&viewer, what);
                        }
                        if let Some(folder) = &folder {
                            record::tick(viewer.pipeline(), folder, passed, seconds);
                        }
                    };
                    tick(0);
                    tick
                }
                #[cfg(not(feature = "measure"))]
                |_| ()
            };
            print_stats(viewer.clone(), gpu, seconds, each);
        }
        Ok(())
    }

    fn fail(&self, error: &MediaError) {
        let alert = NSAlert::new(self.mtm());
        alert.setMessageText(&NSString::from_str("Bye30FPS tidak bisa dibuka"));
        alert.setInformativeText(&NSString::from_str(&error.to_string()));
        alert.runModal();
        NSApplication::sharedApplication(self.mtm()).terminate(None);
    }

    /// Lets go of the device first, which other apps may be waiting for, without blocking the main thread.
    fn stop(&self) -> NSApplicationTerminateReply {
        // From here on this copy opens no window, so another one may.
        self.ivars().lock.take();
        let Some(viewer) = self.ivars().viewer.get() else {
            return NSApplicationTerminateReply::TerminateNow;
        };
        let (closed, wait) = channel();
        viewer.quit(closed);
        std::thread::spawn(move || {
            _ = wait.recv_timeout(CLOSE_TIMEOUT);
            DispatchQueue::main().exec_async(|| {
                guard(|| {
                    if let Some(mtm) = MainThreadMarker::new() {
                        let app = NSApplication::sharedApplication(mtm);
                        app.replyToApplicationShouldTerminate(true);
                    }
                });
            });
        });
        NSApplicationTerminateReply::TerminateLater
    }
}

fn viewer() -> Option<Rc<Viewer>> {
    let delegate = NSApplication::sharedApplication(MainThreadMarker::new()?).delegate()?;
    let delegate = delegate.downcast::<AppDelegate>().ok()?;
    delegate.ivars().viewer.get().cloned()
}

/// Runs `f` on the main thread some time later, from any thread and without waiting.
pub fn on_main(f: impl FnOnce(&Rc<Viewer>) + Send + 'static) {
    DispatchQueue::main().exec_async(move || {
        guard(|| {
            if let Some(viewer) = viewer() {
                f(&viewer);
            }
        });
    });
}

/// `each` is called after every second with their number.
fn print_stats(viewer: Rc<Viewer>, gpu: Gpu, seconds: u32, each: impl Fn(u32) + 'static) {
    let passed = Cell::new(0);
    let before = Cell::new((Instant::now(), load::cpu(), gpu.busy()));
    let told = RefCell::new(Vec::new());
    #[cfg(feature = "measure")]
    let looked_at = Cell::new(0);
    #[cfg(feature = "measure")]
    let threads = RefCell::new(b30_media::Threads::default());
    let tick = RcBlock::new(move |_: NonNull<NSTimer>| {
        guard(|| {
            passed.set(passed.get() + 1);
            let (stats, totals) = (viewer.pipeline().stats(), viewer.pipeline().totals());
            let now = (Instant::now(), load::cpu(), gpu.busy());
            let (time, cpu, busy) = before.replace(now);
            let share = |now: Duration, before: Duration| {
                100.0 * now.saturating_sub(before).as_secs_f64()
                    / (Instant::now() - time).as_secs_f64()
            };
            // Nobody may be reading.
            _ = writeln!(
                std::io::stdout(),
                "{stats:?}\n    {totals:?}, {} missed\n    cpu {:.1} %, gpu {:.1} %, memory {} MB, controls {}",
                totals.missed(),
                share(now.1, cpu),
                share(now.2, busy),
                load::memory() >> 20,
                if viewer.controls_shown() {
                    "shown"
                } else {
                    "hidden"
                }
            );
            let trials = viewer.trials();
            for trial in trials.iter().filter(|t| !told.borrow().contains(*t)) {
                _ = writeln!(std::io::stdout(), "    {trial}");
            }
            told.replace(trials);
            #[cfg(feature = "measure")]
            {
                let main_ms = 1e3 * load::thread_cpu().as_secs_f64();
                let ui = controls::work();
                _ = writeln!(std::io::stdout(), "    main {main_ms:.1} ms, ui {ui}");
                let (shares, held) = (footprint::Shares::now(), viewer.pipeline().held());
                _ = writeln!(std::io::stdout(), "    {shares}\n    {held:?}");
                _ = writeln!(std::io::stdout(), "    {}", threads.borrow_mut().look());
                // Also when it jumps, to see what came or went.
                let memory = load::memory();
                if passed.get() % 10 == 1 || memory.abs_diff(looked_at.get()) > 8 << 20 {
                    looked_at.set(memory);
                    let regions = footprint::Regions::now();
                    _ = writeln!(std::io::stdout(), "    regions: {regions}");
                }
            }
            if let Some(sound) = viewer.sound_stats() {
                _ = writeln!(std::io::stdout(), "    {sound:?}");
            }
            each(passed.get());
            if passed.get() >= seconds
                && let Some(mtm) = MainThreadMarker::new()
            {
                NSApplication::sharedApplication(mtm).terminate(None);
            }
        });
    });
    // SAFETY: the block runs on this thread, whose run loop the timer is added to.
    unsafe { NSTimer::scheduledTimerWithTimeInterval_repeats_block(1.0, true, &tick) };
}

fn menu(mtm: MainThreadMarker) -> Retained<NSMenu> {
    let item = |menu: &NSMenu, title: &str, action, key: &str| {
        // SAFETY: standard actions, which the responder chain answers.
        unsafe {
            menu.addItemWithTitle_action_keyEquivalent(
                &NSString::from_str(title),
                Some(action),
                &NSString::from_str(key),
            )
        }
    };
    let bar = NSMenu::new(mtm);
    let submenu = |title: &str| {
        let title = NSString::from_str(title);
        let menu = NSMenu::initWithTitle(NSMenu::alloc(mtm), &title);
        let holder = NSMenuItem::new(mtm);
        holder.setSubmenu(Some(&menu));
        bar.addItem(&holder);
        menu
    };
    let app = submenu("Bye30FPS");
    item(&app, "Tentang Bye30FPS", sel!(openAbout:), "");
    app.addItem(&NSMenuItem::separatorItem(mtm));
    item(&app, "Sembunyikan Bye30FPS", sel!(hide:), "h");
    item(&app, "Setelan\u{2026}", sel!(openSettings:), ",");
    app.addItem(&NSMenuItem::separatorItem(mtm));
    item(&app, "Keluar dari Bye30FPS", sel!(terminate:), "q");
    let window = submenu("Jendela");
    let fullscreen = item(&window, "Layar Penuh", sel!(toggleFullScreen:), "f");
    fullscreen.setKeyEquivalentModifierMask(
        NSEventModifierFlags::Command | NSEventModifierFlags::Control,
    );
    item(&window, "Kecilkan", sel!(performMiniaturize:), "m");
    item(&window, "Tutup", sel!(performClose:), "w");
    bar
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Result<Options, String> {
        Options::parse(text.split_whitespace().map(str::to_owned))
    }

    #[test]
    fn options() {
        assert_eq!(parse(""), Ok(Options::default()));
        let all = Options {
            demo: Some(40),
            mode: Some(FrameGenMode::Smooth),
            output: Some(OutputFps::F60),
            sync: Some(ScreenSync::Mati),
            sound: Some(0),
            fullscreen: true,
            seconds: Some(5),
            #[cfg(feature = "measure")]
            hold: Some(700),
            #[cfg(feature = "measure")]
            record: Some("a b".into()),
            #[cfg(feature = "measure")]
            acts: vec![(3, "hide".to_owned())],
            #[cfg(feature = "measure")]
            draw: None,
        };
        let given =
            "--demo 40 --mode smooth --output 60 --sync off --sound 0 --fullscreen --seconds 5";
        let given = given.split(' ').map(str::to_owned);
        #[cfg(feature = "measure")]
        let given =
            given.chain(["--hold", "700", "--record", "a b", "--act", "3:hide"].map(str::to_owned));
        assert_eq!(Options::parse(given), Ok(all));
        for wrong in [
            "--demo",
            "--demo 50",
            "--mode",
            "--mode fast",
            "--output 90",
            "--sync maybe",
            "--hold 0",
            "--sound 5",
            "--demo 30 --sound 101",
            "--seconds x",
            "--record folder",
            "--act hide",
            "--help",
            "60",
        ] {
            assert!(parse(wrong).is_err(), "{wrong}");
        }
    }

    #[test]
    fn a_run_with_options_is_not_the_start_of_a_new_version() {
        assert!(Options::default().is_plain());
        for given in ["--fullscreen", "--demo 60", "--mode smooth", "--seconds 5"] {
            assert!(!parse(given).unwrap().is_plain(), "{given}");
        }
    }

    #[test]
    fn settings_from_options_are_not_remembered() {
        let saved = Settings {
            sharpness: 40,
            ..Settings::default()
        };
        let plain = parse("--demo 30").unwrap().settings(saved.clone());
        assert_eq!(plain, (saved.clone(), true));
        let direct = parse("--mode direct").unwrap().settings(saved.clone());
        let want = Settings {
            mode: FrameGenMode::Direct,
            ..saved.clone()
        };
        assert_eq!(direct, (want, false));
        let unsynced = parse("--sync off").unwrap().settings(saved.clone());
        assert_eq!(
            (unsynced.0.screen_sync, unsynced.1),
            (ScreenSync::Mati, false)
        );
        let sound = parse("--demo 30 --sound 3")
            .unwrap()
            .settings(saved.clone());
        assert_eq!((sound.0.volume, sound.1), (3, false));
        let forty = parse("--demo 40").unwrap().settings(saved);
        assert_eq!((forty.0.content, forty.1), (ContentOverride::F40, false));
    }
}
