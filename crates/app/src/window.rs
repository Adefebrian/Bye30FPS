//! The window: the video, and what lies over it.

use std::cell::{Cell, RefCell};
use std::rc::{Rc, Weak};
use std::sync::mpsc::Sender;
use std::time::{Duration, Instant};

use b30_core::settings::{FrameGenMode, OutputFps, Settings, Upscale};
use b30_core::source_state::SourceState;
use b30_media::{
    Capture, CaptureMode, Condition, Demo, DeviceInfo, FrameGenEngine, Gpu, ModeTrial, MotionSpeed,
    Pipeline, SMOOTH_PIXELS, Sound, SoundState, SoundStats, SoundStatus, Source, SourceStatus,
    Upscaler, enlarges, guard,
};
use objc2::rc::{Allocated, Retained};
use objc2::runtime::{NSObjectProtocol, ProtocolObject};
use objc2::{DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send};
use objc2_app_kit::*;
use objc2_foundation::{
    NSActivityOptions, NSNotification, NSObject, NSPoint, NSProcessInfo, NSRect, NSSize, NSString,
    NSTimer, NSURL,
};
use objc2_quartz_core::{CALayer, CAMetalLayer};

use crate::bar::{Ask, Bar, Note, Remedy};
use crate::controls::{self, COLUMN, Maker, Text, activate, label, set_text, stack, timer};
use crate::feed::{Feed, Input, asked, restart, source_config};
use crate::figures::Counter;
use crate::fullscreen::{Closing, Next};
use crate::look::Chip;
use crate::menu_bar::{MenuBar, Wish};
use crate::notes::{About, Lasting, Notes};
use crate::on_main;
use crate::presence::Presence;
use crate::prompt::Prompt;
use crate::rows::Command;
use crate::scene::Scene;
use crate::screen::{is_promotion_off, is_slow};
use crate::settings_panel::{SettingsPanel, Shared};
use crate::statistics::{Halves, Statistics, fits_beside_halves};
use crate::store::{Model, OldSliders, Store};
use crate::text::{
    self, Changed, Facts, LastRate, Question, Smooth, display_limit, message, question, silence,
    trouble,
};

#[cfg(feature = "measure")]
#[path = "act.rs"]
pub mod act;

const PRIVACY: &str = "x-apple.systempreferences:com.apple.preference.security?Privacy_";

/// The animation into or out of fullscreen takes about a second.
const ANIMATION: Duration = Duration::from_secs(2);
const AFTER_ANIMATION: Duration = Duration::from_secs(1);

/// How long a note stays, and one that says why something does nothing, which takes longer to read.
const NOTE: f64 = 2.0;
const WHY_NOTE: f64 = 6.0;
/// After so many seconds none of the frames from before is in use.
const LAST_FRAMES: f64 = 3.0;
/// Shown at every `H`, so it has to be gone soon.
const HIDING_NOTE: f64 = 3.0;
const TROUBLE_NOTE: f64 = 4.0;
const NEWS_NOTE: f64 = 10.0;
/// Long enough to take the mouse and click.
const OFFER_NOTE: f64 = 15.0;
/// How often numbers are read while somebody can see them.
const PULSE: f64 = 0.5;
/// How often the signal is compared with the game where another one may suit it better, and for how long it has to before that is
/// said: the menu of a console may be slower than its games.
const SUITS: f64 = 10.0;
const SUITS_FOR: Duration = Duration::from_secs(30);

/// What a key can switch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Switch {
    /// Direct and Smooth.
    Mode,
    /// 60 and 120 fps.
    Output,
    /// To the next way to enlarge the picture, and off after the last.
    Upscale,
    /// To more light above white, and off after the most.
    Glow,
    Statistics,
}

/// Whether this Mac has what "AI" enlarges a picture with, whichever engine that is.
fn has_ai(gpu: &Gpu) -> bool {
    let best = Settings {
        mode: FrameGenMode::Direct,
        upscale: Upscale::Neural,
        ..Settings::default()
    };
    let used = enlarges(&best, (1920, 1080), (3840, 2160), 30);
    used.is_some_and(|(engine, _)| Upscaler::is_supported(gpu, engine))
}

/// Switches it. Returns why not, if the display cannot show it or nobody would see it now.
fn switch(settings: &mut Settings, what: Switch, facts: &Facts) -> Option<String> {
    if facts.testing.is_some() {
        return Some(text::TESTING.to_owned());
    }
    let display_hz = facts.display_hz;
    match what {
        Switch::Mode => {
            settings.mode = match settings.mode {
                FrameGenMode::Direct => FrameGenMode::Smooth,
                _ => FrameGenMode::Direct,
            }
        }
        Switch::Output => {
            if let Some(why) = text::promotion_hint(facts) {
                return Some(why.to_owned());
            }
            if display_hz < 120 {
                return Some(format!("Layar ini hanya {display_hz} Hz"));
            }
            settings.output = match settings.output {
                OutputFps::F60 => OutputFps::F120,
                OutputFps::F120 => OutputFps::F60,
            }
        }
        Switch::Upscale => settings.upscale = settings.upscale.next(),
        Switch::Glow => settings.glow = settings.glow.next(),
        Switch::Statistics => settings.stats = !settings.stats,
    }
    None
}

/// What to show instead of a card, for developers.
#[derive(Clone, Copy, Debug, Default)]
pub struct DemoOptions {
    pub fps: Option<u32>,
    pub clicks: bool,
    /// Do not take the keyboard from whoever is typing.
    pub behind: bool,
}

/// Everything on the main thread that belongs to the window.
pub struct Viewer {
    window: Retained<NSWindow>,
    _delegate: Retained<WindowDelegate>,
    pipeline: Rc<Pipeline>,
    video: Retained<VideoView>,
    content: Retained<ContentView>,
    /// Instead of a picture: what is wrong.
    overlay: Retained<NSStackView>,
    label: Retained<NSTextField>,
    button: Retained<Chip>,
    _maker: Maker,
    // These cover the video, and are hidden whenever they are not in use, so that the display can take the video
    // straight from us.
    bar: Bar,
    /// Only while something is asked.
    prompt: RefCell<Option<Prompt>>,
    statistics: Statistics,
    /// Only while they are compared.
    halves: Halves,
    counter: RefCell<Counter>,
    last_rate: RefCell<LastRate>,
    /// Says for a moment what was switched or went wrong.
    note: Note,
    note_timer: RefCell<Option<Retained<NSTimer>>>,
    /// What there is to say without being asked.
    notes: RefCell<Notes>,
    /// Whether one of these is shown now, and since when.
    saying: Cell<Option<(About, Instant)>>,
    /// Whether the note there says how to have the controls back.
    tells_hidden: Cell<bool>,
    /// Compares the signal with the game, see [`Viewer::look_at_signal`]. How long the mode of the card has been the worse one,
    /// and the last one for which the better one was offered.
    suits: RefCell<Option<Retained<NSTimer>>>,
    worse: RefCell<Lasting<CaptureMode>>,
    offered: Cell<Option<CaptureMode>>,

    menu: MenuBar,
    /// Only while it is open.
    panel: RefCell<Option<Rc<SettingsPanel>>>,
    panel_delegate: Retained<PanelDelegate>,

    model: Rc<Model>,
    store: Rc<Store>,
    /// The settings that the source and the rest go by.
    applied: RefCell<Settings>,
    /// Whether they are being changed by a key.
    by_key: Cell<bool>,
    facts: Shared,

    demo: DemoOptions,
    feed: Feed,
    /// Counts up whenever the source is opened or closed, so that late news of the one before is not believed.
    /// Odd while it is open.
    epoch: Cell<u64>,
    /// `None` in a demo, and if it could not be started.
    sound: RefCell<Option<Sound>>,

    condition: Cell<Condition>,
    trouble: Cell<Option<&'static str>>,

    used: Cell<Instant>,
    mouse: Cell<NSPoint>,
    /// Looks again when the controls may go.
    hide_timer: RefCell<Option<Retained<NSTimer>>>,
    /// Asks the display for light above white while the setting wants it, and since when that is so.
    light_timer: RefCell<Option<Retained<NSTimer>>>,
    light_since: Cell<Option<Instant>>,
    /// Reads the numbers while they can be seen.
    pulse: RefCell<Option<Retained<NSTimer>>>,
    /// Lists of devices are being made.
    listing: Cell<bool>,
    closing: Cell<Closing>,
    /// Keeps the display on while a game is shown: a controller is not input that macOS notices.
    awake: RefCell<Option<Retained<ProtocolObject<dyn NSObjectProtocol>>>>,
}

impl Viewer {
    pub fn new(
        mtm: MainThreadMarker,
        layer: Retained<CAMetalLayer>,
        pipeline: Pipeline,
        model: Rc<Model>,
        store: Rc<Store>,
        demo: DemoOptions,
    ) -> Rc<Viewer> {
        let gpu = pipeline.gpu().clone();
        let pipeline = Rc::new(pipeline);
        let size = NSSize::new(1280.0, 720.0);
        let style = NSWindowStyleMask::Titled
            | NSWindowStyleMask::Closable
            | NSWindowStyleMask::Miniaturizable
            | NSWindowStyleMask::Resizable;
        // SAFETY: a plain window; it is not released on closing, because we hold it.
        let window = unsafe {
            let this: Allocated<VideoWindow> = VideoWindow::alloc(mtm);
            let window: Retained<VideoWindow> = msg_send![
                super(this.set_ivars(())),
                initWithContentRect: NSRect::new(NSPoint::ZERO, size),
                styleMask: style,
                backing: NSBackingStoreType::Buffered,
                defer: false,
            ];
            window.setReleasedWhenClosed(false);
            Retained::into_super(window)
        };
        window.setTitle(&NSString::from_str("Bye30FPS"));
        window.setBackgroundColor(Some(&NSColor::blackColor()));
        // SAFETY: a constant that AppKit defines.
        let dark = NSAppearance::appearanceNamed(unsafe { NSAppearanceNameDarkAqua });
        window.setAppearance(dark.as_deref());
        // The controls fit into this.
        window.setContentMinSize(NSSize::new(640.0, 360.0));
        window.setCollectionBehavior(NSWindowCollectionBehavior::FullScreenPrimary);

        let content = ContentView::new(mtm);
        window.setContentView(Some(&content));
        window.makeFirstResponder(Some(&content));
        let video = VideoView::new(mtm, layer, pipeline.clone());
        video.setFrame(content.bounds());
        video.setAutoresizingMask(
            NSAutoresizingMaskOptions::ViewWidthSizable
                | NSAutoresizingMaskOptions::ViewHeightSizable,
        );
        // Until there is something to draw.
        video.setHidden(true);
        content.addSubview(&video);

        let maker = Maker::new(mtm);
        let text = label(mtm, "", Text::Title);
        text.setFont(Some(&NSFont::systemFontOfSize(15.0)));
        text.setAlignment(NSTextAlignment::Center);
        text.setPreferredMaxLayoutWidth(480.0);
        let button = maker.button("Buka System Settings", "Buka izin kamera", || {
            open_privacy("Camera");
        });
        let overlay = stack(mtm, COLUMN, 16.0, &[&text, &button]);
        overlay.setAlignment(NSLayoutAttribute::CenterX);
        content.addSubview(&overlay);
        activate(&[
            overlay
                .centerXAnchor()
                .constraintEqualToAnchor(&content.centerXAnchor()),
            overlay
                .centerYAnchor()
                .constraintEqualToAnchor(&content.centerYAnchor()),
        ]);

        let delegate = WindowDelegate::new(mtm);
        window.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));
        // SAFETY: the pipeline passes an object that has this method.
        pipeline.follow(|target, action| unsafe {
            video.displayLinkWithTarget_selector(target, action)
        });
        pipeline.listen(|now| on_main(move |viewer| viewer.condition_changed(now)));

        let facts = Shared::default();
        facts.borrow_mut().demo = demo.fps.is_some();
        facts.borrow_mut().smooth = Smooth {
            most_pixels: SMOOTH_PIXELS,
            engine: FrameGenEngine::best(),
        };
        facts.borrow_mut().no_ai = !has_ai(&gpu);
        let viewer = Rc::new_cyclic(|me: &Weak<Viewer>| {
            // What the controls call. They live as long as the window, which they must not keep.
            let on = |f: fn(&Rc<Viewer>)| {
                let me = me.clone();
                move || {
                    if let Some(viewer) = me.upgrade() {
                        f(&viewer);
                    }
                }
            };
            let (settings, fullscreen) = (on(Viewer::open_settings), on(Viewer::toggle_fullscreen));
            let test = {
                let me = me.clone();
                move |speed| {
                    if let Some(viewer) = me.upgrade() {
                        viewer.test(speed);
                    }
                }
            };
            let bar = Bar::new(Maker::new(mtm), &model, move |ask| match ask {
                Ask::Settings => settings(),
                Ask::Fullscreen => fullscreen(),
                Ask::Test(speed) => test(speed),
            });
            let (open, fullscreen) = (on(Viewer::open), on(Viewer::menu_fullscreen));
            let (hide, settings) = (on(Viewer::toggle_hidden), on(Viewer::open_settings));
            let (test, compare) = (on(Viewer::toggle_test), on(Viewer::toggle_compare));
            let look = on(|viewer| viewer.read_numbers());
            let menu = MenuBar::new(mtm, &model, &facts, look, move |wish| match wish {
                Wish::Open => open(),
                Wish::Fullscreen => fullscreen(),
                Wish::HideControls => hide(),
                Wish::MotionTest => test(),
                Wish::Compare => compare(),
                Wish::Settings => settings(),
                Wish::Quit => NSApplication::sharedApplication(mtm).terminate(None),
            });
            Viewer {
                window,
                _delegate: delegate.clone(),
                pipeline,
                video,
                content: content.clone(),
                overlay,
                label: text,
                button,
                _maker: maker,
                bar,
                prompt: RefCell::default(),
                statistics: Statistics::default(),
                halves: Halves::default(),
                counter: RefCell::default(),
                last_rate: RefCell::default(),
                note: Note::default(),
                note_timer: RefCell::default(),
                notes: RefCell::default(),
                saying: Cell::default(),
                tells_hidden: Cell::default(),
                suits: RefCell::default(),
                worse: RefCell::default(),
                offered: Cell::new(store.offered()),
                menu,
                panel: RefCell::default(),
                panel_delegate: PanelDelegate::new(mtm, me.clone()),
                applied: RefCell::new(model.get()),
                by_key: Cell::default(),
                model,
                store,
                facts,
                demo,
                feed: Feed::new(move || gpu.flush_textures()),
                epoch: Cell::new(0),
                sound: RefCell::default(),
                condition: Cell::default(),
                trouble: Cell::default(),
                used: Cell::new(Instant::now()),
                mouse: Cell::new(NSPoint::ZERO),
                hide_timer: RefCell::default(),
                light_timer: RefCell::default(),
                light_since: Cell::default(),
                pulse: RefCell::default(),
                listing: Cell::default(),
                closing: Cell::default(),
                awake: RefCell::default(),
            }
        });
        delegate.ivars().replace(Rc::downgrade(&viewer));
        content.ivars().replace(Rc::downgrade(&viewer));
        content.follow_mouse();
        viewer.follow_screen();
        viewer.show(SourceStatus::default());
        let me = Rc::downgrade(&viewer);
        viewer.model.listen(move |settings| {
            if let Some(viewer) = me.upgrade() {
                viewer.apply(settings);
            }
        });
        viewer.window.center();
        viewer
    }

    // Opening and closing

    /// Shows the window, and starts everything if it was closed.
    pub fn open(self: &Rc<Self>) {
        self.closing(Closing::forget);
        if !self.is_open() {
            self.start();
        }
        if self.window.isMiniaturized() {
            self.window.deminiaturize(None);
        }
        self.use_controls();
        // Also if macOS does not let the app become active, which it may refuse after another copy asked.
        self.window.orderFrontRegardless();
        if self.demo.behind {
            return;
        }
        self.window.makeKeyAndOrderFront(None);
        NSApplication::sharedApplication(self.window.mtm()).activate();
    }

    fn is_open(&self) -> bool {
        self.epoch.get() % 2 == 1
    }

    fn start(self: &Rc<Self>) {
        // Whoever opens the window wants to see how it works again.
        self.facts.borrow_mut().hidden = false;
        let epoch = self.epoch.get() + 1;
        self.epoch.set(epoch);
        let sink = self.pipeline.sink();
        let controls = self.pipeline.sound();
        let tell_sound = move |status: &SoundStatus| {
            let state = status.state.clone();
            on_main(move |viewer| viewer.sound_changed(epoch, state));
        };
        let failed = move |error: b30_media::MediaError| {
            let status = SourceStatus {
                state: SourceState::Busy,
                error: Some(error),
                ..Default::default()
            };
            on_main(move |viewer| viewer.source_changed(epoch, status));
        };
        if let Some(fps) = self.demo.fps {
            // Without the option there is not even a thread for sound.
            if self.demo.clicks {
                self.set_sound(epoch, Sound::start_clicks(controls, tell_sound));
            }
            // As large as the chosen signal, so that a demo shows what the choice does.
            let (_, signal) = asked(&self.model.get(), SMOOTH_PIXELS);
            let size = signal.wanted().map_or((1920, 1080), |(w, h, _)| (w, h));
            self.feed.open(move || {
                let demo = Demo::start(fps, size, sink).map_err(failed).ok()?;
                Some(Box::new(demo) as Box<dyn Input>)
            });
            let live = SourceStatus {
                state: SourceState::Live,
                ..Default::default()
            };
            return self.source_changed(epoch, live);
        }
        self.set_sound(epoch, Sound::start(controls, tell_sound));
        let link = self.sound.borrow().as_ref().map(Sound::link);
        let config = source_config(&self.model.get(), |wanted| self.store.tested(wanted));
        self.feed.open(move || {
            let source = Source::start(config, sink, move |status| {
                if let Some(link) = &link {
                    link.follow(status);
                }
                let status = status.clone();
                // Without waiting: the main thread may be waiting for the source.
                on_main(move |viewer| viewer.source_changed(epoch, status));
            });
            let source = source.map_err(failed).ok()?;
            Some(Box::new(source) as Box<dyn Input>)
        });
    }

    /// Stops the capture, the generator and the sound, without waiting for any of them.
    pub fn stop(self: &Rc<Self>) {
        if !self.is_open() {
            return;
        }
        self.epoch.set(self.epoch.get() + 1);
        self.feed.close(self.sound.take());
        {
            let mut facts = self.facts.borrow_mut();
            facts.sound = SoundState::Off;
            facts.sound_stats = SoundStats::default();
            facts.stats = Default::default();
            facts.last_rate = Default::default();
        }
        // This lets go of all frames, and the generator ends when it has had none for a while.
        self.show(SourceStatus::default());
        self.test(None);
        self.compare(false);
    }

    /// Everything goes. `closed` hears when the devices are free.
    pub fn quit(self: &Rc<Self>, closed: Sender<()>) {
        self.window.orderOut(None);
        let panel = self.panel.take();
        if let Some(panel) = panel {
            panel.window.orderOut(None);
        }
        self.stop();
        self.menu.remove();
        self.feed.quit(closed);
    }

    fn closing<T>(&self, f: impl FnOnce(&mut Closing) -> T) -> T {
        let mut closing = self.closing.get();
        let result = f(&mut closing);
        self.closing.set(closing);
        result
    }

    /// The red button and the menu.
    fn may_close(&self) -> bool {
        match self.closing(Closing::ask) {
            Some(Next::Close) => return true,
            Some(Next::LeaveFullscreen) => self.window.toggleFullScreen(None),
            None => {}
        }
        false
    }

    fn set_sound(&self, epoch: u64, sound: Result<Sound, b30_media::MediaError>) {
        match sound {
            Ok(sound) => {
                sound.apply(&self.model.get());
                self.sound.replace(Some(sound));
            }
            Err(error) => on_main(move |viewer| {
                viewer.sound_changed(epoch, SoundState::Failed(error));
            }),
        }
    }

    // What the user does

    pub fn toggle_fullscreen(self: &Rc<Self>) {
        self.window.toggleFullScreen(None);
    }

    fn menu_fullscreen(self: &Rc<Self>) {
        self.open();
        self.toggle_fullscreen();
    }

    fn switch(self: &Rc<Self>, what: Switch) {
        let facts = self.facts.borrow().clone();
        let mut why_not = None;
        self.by_key.set(true);
        self.model.change(|s| why_not = switch(s, what, &facts));
        self.by_key.set(false);
        if let Some(why) = why_not {
            self.say(&why, TROUBLE_NOTE);
        }
    }

    fn toggle_hidden(self: &Rc<Self>) {
        let hidden = {
            let mut facts = self.facts.borrow_mut();
            facts.hidden = !facts.hidden;
            facts.hidden
        };
        self.use_controls();
        if hidden {
            self.say(
                "Kontrol disembunyikan. Tekan H untuk memunculkannya lagi.",
                HIDING_NOTE,
            );
            self.tells_hidden.set(true);
        } else {
            // They are back, so that is not so any more.
            if self.tells_hidden.get() {
                self.quiet_note();
            }
            self.say_next();
        }
        self.tell();
    }

    /// The controls come, unless they were put away, and stay for a while.
    fn use_controls(self: &Rc<Self>) {
        self.used.set(Instant::now());
        self.present();
    }

    fn mouse_moved(self: &Rc<Self>, to: NSPoint) {
        // macOS also says so when the window moves under it.
        let from = self.mouse.replace(to);
        if from == to {
            return;
        }
        // They stay longer under the mouse.
        let crossed = self.bar.is_at(from) != self.bar.is_at(to);
        self.used.set(Instant::now());
        // The timer looks at the time by itself, so there is nothing to do for most of the way.
        let waiting = self.hide_timer.borrow().is_some();
        let (hidden, fullscreen) = {
            let facts = self.facts.borrow();
            (facts.hidden, facts.fullscreen)
        };
        // Put away, only the cursor is left to look after.
        let wanted = if hidden {
            fullscreen
        } else {
            !self.bar.is_shown()
        };
        if wanted && !waiting || crossed {
            self.present();
        }
    }

    /// A click or a drag is over. Timers waited for that, so without this the controls would go right then.
    fn mouse_released(self: &Rc<Self>, at: NSPoint) {
        self.mouse.set(at);
        if self.bar.is_shown() {
            self.use_controls();
        }
    }

    pub fn open_settings(self: &Rc<Self>) {
        let mtm = self.window.mtm();
        let open = self.panel.borrow().clone();
        let panel = open.unwrap_or_else(|| {
            let me = Rc::downgrade(self);
            let panel = SettingsPanel::new(mtm, &self.model, &self.facts, move |command| {
                if let Some(viewer) = me.upgrade() {
                    viewer.command(command);
                }
            });
            let delegate = ProtocolObject::from_ref(&*self.panel_delegate);
            panel.window.setDelegate(Some(delegate));
            let screen = self.window.screen().or_else(|| NSScreen::mainScreen(mtm));
            if let Some(screen) = screen {
                let mut frame = panel.window.frame();
                let visible = screen.visibleFrame();
                frame.size.height = frame.size.height.min(visible.size.height);
                frame.origin = controls::beside(self.window.frame(), frame.size, visible);
                panel.window.setFrame_display(frame, false);
            }
            let panel = Rc::new(panel);
            self.panel.replace(Some(panel.clone()));
            panel
        });
        self.pulse_now();
        self.apply_level(&self.model.get());
        self.list_devices();
        if self.demo.behind {
            panel.window.orderFrontRegardless();
        } else {
            panel.window.makeKeyAndOrderFront(None);
            NSApplication::sharedApplication(mtm).activate();
        }
        self.present();
    }

    /// Lets go of the window, once it is done with closing.
    fn settings_closed(self: &Rc<Self>) {
        let panel = self.panel.take();
        controls::later(move || drop(panel));
        self.facts.borrow_mut().devices = Vec::new();
        self.present();
    }

    fn command(self: &Rc<Self>, command: Command) {
        match command {
            Command::SearchModes => self.search_modes(),
            Command::MicrophoneSettings => open_privacy("Microphone"),
            Command::MotionTest => self.toggle_test(),
            Command::OldSliders => self.bring_back_sliders(),
            Command::BetterSignal => self.take_better_signal(),
        }
    }

    /// What was offered is taken, wherever that was clicked. The picture is away until the card has changed its mode.
    fn take_better_signal(self: &Rc<Self>) {
        self.quiet_note();
        self.by_key.set(true);
        self.model.change(|s| s.choose_signal(text::BETTER.1));
        self.by_key.set(false);
    }

    /// The panel of macOS with the icon and the version. Above the video too, where that stays above all other windows.
    pub fn open_about(&self) {
        let app = NSApplication::sharedApplication(self.window.mtm());
        app.orderFrontStandardAboutPanel(None);
        if let Some(about) = app.keyWindow().filter(|about| *about != self.window) {
            about.setLevel(self.window.level());
        }
    }

    /// Remembers how fast the game runs, and offers the signal that suits it better, once for each mode of the card, and when
    /// that has been so for a while.
    fn look_at_signal(self: &Rc<Self>) {
        self.read_stats();
        let settings = self.model.get();
        let mode = self.facts.borrow().status.mode;
        let may = text::may_offer(&settings, mode.as_ref(), self.offered.get().as_ref());
        let why = text::signal_offer(&settings, &self.facts.borrow()).filter(|_| may);
        let mode = mode.filter(|_| why.is_some());
        if self.worse.borrow_mut().see(mode, Instant::now()) >= SUITS_FOR {
            self.have_to_say(About::Signal, why.as_deref());
            self.say_next();
        }
    }

    /// Whoever likes them better has them again, for good.
    fn bring_back_sliders(self: &Rc<Self>) {
        let Some(old) = self.facts.borrow_mut().old_sliders.take() else {
            return;
        };
        self.store.forget_old_sliders();
        self.have_to_say(About::News, None);
        self.model.change(|s| old.bring_back(s));
        self.tell();
    }

    /// Opens the test picture "Tes gerak", with the window if that is closed, or leaves it.
    fn toggle_test(self: &Rc<Self>) {
        let speed = match self.facts.borrow().testing {
            Some(_) => None,
            None => Some(MotionSpeed::default()),
        };
        if speed.is_some() {
            // In front and with the keyboard, for `Esc`.
            self.open();
        }
        self.test(speed);
    }

    /// Shows the test picture at this speed in place of the game or of a message, or what is behind it again.
    fn test(self: &Rc<Self>, speed: Option<MotionSpeed>) {
        let before = std::mem::replace(&mut self.facts.borrow_mut().testing, speed);
        if before == speed {
            return;
        }
        if before.is_some() == speed.is_some() {
            self.pipeline.test_motion(speed);
            self.use_controls();
            return self.tell();
        }
        if speed.is_some() {
            // Whoever opens it has to see how to leave it. And what was said was about the game.
            self.facts.borrow_mut().hidden = false;
            self.quiet_note();
            self.pipeline.rest(false);
        } else {
            // The images counted meanwhile were not those of the game.
            self.counter.take();
            self.window.makeFirstResponder(Some(&self.content));
        }
        self.pipeline.test_motion(speed);
        self.used.set(Instant::now());
        self.follow_scene();
        self.look_for_trouble();
        self.say_next();
        self.tell();
    }

    /// Puts the picture as the card sends it beside what this app makes of it, or ends that.
    fn toggle_compare(self: &Rc<Self>) {
        let on = !self.facts.borrow().comparing;
        let scene = self.scene();
        let why_not = if scene.testing {
            Some(text::TESTING)
        } else if on && !scene.live {
            Some(text::NOTHING_TO_COMPARE)
        } else {
            None
        };
        if let Some(why_not) = why_not {
            return self.say(why_not, TROUBLE_NOTE);
        }
        self.compare(on);
        if on {
            self.say(text::COMPARING, WHY_NOTE);
        } else {
            self.say(text::COMPARED, NOTE);
        }
    }

    fn compare(self: &Rc<Self>, on: bool) {
        if std::mem::replace(&mut self.facts.borrow_mut().comparing, on) == on {
            return;
        }
        self.pipeline.compare(on);
        self.present();
        self.pulse_now();
    }

    /// Whether the two halves are there, so that they need names.
    fn has_halves(&self) -> bool {
        self.facts.borrow().comparing && self.scene().plays()
    }

    /// Measures the modes of the card again, as if it had never been there.
    fn search_modes(self: &Rc<Self>) {
        if !self.is_open() {
            return;
        }
        // A mode that was chosen by hand is never measured, unless Smooth leaves it to Direct.
        self.model.change(|s| {
            if text::search_forgets(s, &self.facts.borrow()) {
                s.capture_mode.clear();
            }
        });
        let device = self.facts.borrow().status.device.clone();
        let config = source_config(&self.model.get(), |wanted| {
            let mut tested = self.store.tested(wanted);
            tested.retain(|(model, _)| device.as_ref().is_some_and(|d| d.model != *model));
            tested
        });
        self.feed.configure(config);
    }

    /// Lists devices and outputs, which takes too long for the main thread.
    fn list_devices(self: &Rc<Self>) {
        if self.listing.replace(true) {
            return;
        }
        let run = || {
            let lists = guard(|| (Capture::devices(), Sound::outputs()));
            on_main(move |viewer| {
                viewer.listing.set(false);
                if let Some((devices, outputs)) = lists {
                    viewer.listed(
                        devices,
                        outputs.into_iter().map(|o| (o.id, o.name)).collect(),
                    );
                }
            });
        };
        let thread = std::thread::Builder::new().name("bye30fps.lists".to_owned());
        if thread.spawn(run).is_err() {
            self.listing.set(false);
        }
    }

    fn listed(self: &Rc<Self>, devices: Vec<DeviceInfo>, outputs: Vec<(String, String)>) {
        let mut facts = self.facts.borrow_mut();
        (facts.devices, facts.outputs) = (devices, outputs);
        drop(facts);
        self.tell();
    }

    // What follows from it

    /// Takes over settings, wherever they were changed. Nothing here waits, and nothing is opened anew unless it has
    /// to be.
    fn apply(self: &Rc<Self>, settings: &Settings) {
        let before = self.applied.replace(settings.clone());
        self.pipeline.apply(settings);
        self.facts.borrow_mut().responds = self.pipeline.responds();
        if self.bar.is_shown() {
            self.used.set(Instant::now());
        }
        if let Some(sound) = &*self.sound.borrow() {
            sound.apply(settings);
        }
        self.follow_light();
        if restart(&before, settings) && self.is_open() {
            let config = source_config(settings, |wanted| self.store.tested(wanted));
            self.feed.configure(config);
        }
        let changed = text::changed(&before, settings);
        if changed.is_some() {
            // What is said about it goes by what is so now.
            self.read_numbers();
        }
        self.bar.refresh(settings, &self.facts.borrow());
        if before.always_on_top != settings.always_on_top {
            self.apply_level(settings);
        }
        self.look_for_trouble();
        self.present();
        self.tell_panel(settings);
        let by_key = self.by_key.get();
        let notice = changed.and_then(|c| c.notice(settings, &self.facts.borrow(), by_key));
        if let Some((text, says_why)) = notice {
            let told = match changed {
                Some(Changed::Output) => Some(About::Display),
                Some(Changed::Preset(_) | Changed::Mode | Changed::Signal) => Some(About::Smooth),
                _ => None,
            };
            if let Some(about) = told.filter(|_| says_why) {
                self.notes.borrow_mut().is_told(about, Instant::now());
            }
            self.say(&text, if says_why { WHY_NOTE } else { NOTE });
        }
        self.say_next();
    }

    fn apply_level(&self, settings: &Settings) {
        let level = if settings.always_on_top {
            NSFloatingWindowLevel
        } else {
            NSNormalWindowLevel
        };
        self.window.setLevel(level);
        if let Some(panel) = &*self.panel.borrow() {
            panel.window.setLevel(level);
        }
    }

    fn source_changed(self: &Rc<Self>, epoch: u64, status: SourceStatus) {
        if epoch != self.epoch.get() {
            return;
        }
        if self.model.remembers()
            && !status.tested.is_empty()
            && self.store.tested(status.wanted) != status.tested
        {
            self.store.save_tested(status.wanted, &status.tested);
        }
        if self.panel.borrow().is_some() && status.device != self.facts.borrow().status.device {
            self.list_devices();
        }
        self.have_to_say(About::Damage, text::damage(status.damage));
        self.show(status);
        self.say_next();
    }

    fn sound_changed(self: &Rc<Self>, epoch: u64, state: SoundState) {
        if epoch != self.epoch.get() {
            return;
        }
        self.have_to_say(About::Silence, silence(&self.model.get(), &state));
        self.facts.borrow_mut().sound = state;
        self.say_next();
        self.present();
        self.tell();
    }

    fn condition_changed(self: &Rc<Self>, now: Condition) {
        #[cfg(feature = "measure")]
        controls::count_work();
        self.condition.set(now);
        self.look_for_trouble();
        self.say_next();
    }

    /// Looks for what the user has to know. Trouble is in the title too, for as long as it lasts.
    fn look_for_trouble(&self) {
        let plays = self.scene().plays();
        let settings = self.model.get();
        let now = trouble(&settings, &self.condition.get()).filter(|_| plays);
        if self.trouble.replace(now) != now {
            let title = now.map_or("Bye30FPS".to_owned(), |text| format!("Bye30FPS: {text}"));
            self.window.setTitle(&NSString::from_str(&title));
        }
        let facts = self.facts.borrow();
        self.have_to_say(About::Trouble, now);
        self.have_to_say(About::Silence, silence(&settings, &facts.sound));
        self.have_to_say(About::Display, display_limit(&settings, &facts));
        self.have_to_say(About::Smooth, text::instead(&settings, &facts).as_deref());
        // It is found by looking for a while. That it is over is known at once.
        if text::signal_offer(&settings, &facts).is_none() {
            self.have_to_say(About::Signal, None);
        }
    }

    /// What is so now about something that the user has to know, see [`Viewer::say_next`].
    fn have_to_say(&self, about: About, what: Option<&str>) {
        let what = what.map(str::to_owned);
        self.notes.borrow_mut().set(about, what, Instant::now());
    }

    /// Says what nobody asked for, after the note that is there now, and not while the controls are put away. The title and
    /// the panel have it all the same.
    fn say_next(self: &Rc<Self>) {
        if self.note.is_shown() || self.facts.borrow().hidden || !self.is_open() {
            return;
        }
        let now = Instant::now();
        let (plays, on_screen) = (self.scene().plays(), self.is_on_screen());
        let next = self.notes.borrow_mut().next(plays, on_screen, now);
        let Some((about, text)) = next else {
            return;
        };
        self.saying.set(Some((about, now)));
        let seconds = match about {
            About::News => NEWS_NOTE,
            About::Signal => OFFER_NOTE,
            About::Display | About::Smooth => WHY_NOTE,
            About::Trouble | About::Damage | About::Silence => TROUBLE_NOTE,
        };
        let command = (about == About::Signal).then_some((text::BETTER.0, Command::BetterSignal));
        self.show_note(&text, seconds, command);
        if about == About::Signal {
            let mode = self.facts.borrow().status.mode;
            self.offered.set(mode);
            if let Some(mode) = mode.filter(|_| self.model.remembers()) {
                self.store.save_offered(&mode);
            }
            self.present();
        }
    }

    /// Answers something that the user did, so at once.
    fn say(self: &Rc<Self>, text: &str, seconds: f64) {
        if let Some((about, since)) = self.saying.take() {
            self.notes.borrow_mut().is_cut_short(about, since.elapsed());
        }
        self.show_note(text, seconds, None);
    }

    /// Shows a note over the video for some seconds, maybe with a button that does something about it.
    fn show_note(
        self: &Rc<Self>,
        text: &str,
        seconds: f64,
        command: Option<(&'static str, Command)>,
    ) {
        let remedy = command.map(|(title, command)| -> Remedy {
            let viewer = Rc::downgrade(self);
            let act = move || {
                if let Some(viewer) = viewer.upgrade() {
                    viewer.command(command);
                }
            };
            (title, Box::new(act))
        });
        self.tells_hidden.set(false);
        self.note.show(text, remedy, &self.content);
        controls::announce(&self.window, text);
        let viewer = Rc::downgrade(self);
        let timer = timer(seconds, false, move || {
            if let Some(viewer) = viewer.upgrade() {
                viewer.note_is_over();
            }
        });
        if let Some(before) = self.note_timer.replace(Some(timer)) {
            before.invalidate();
        }
    }

    /// It had all of its time.
    fn note_is_over(self: &Rc<Self>) {
        if let Some((About::News, _)) = self.saying.get() {
            self.store.veil_is_told();
        }
        self.quiet_note();
        self.say_next();
    }

    fn quiet_note(&self) {
        self.saying.take();
        self.tells_hidden.set(false);
        self.note.hide();
        if let Some(timer) = self.note_timer.take() {
            timer.invalidate();
        }
    }

    /// How the card's modes did when Auto tried them.
    pub fn trials(&self) -> Vec<ModeTrial> {
        self.facts.borrow().status.trials.clone()
    }

    pub fn sound_stats(&self) -> Option<SoundStats> {
        self.sound.borrow().as_ref().map(Sound::stats)
    }

    pub fn pipeline(&self) -> &Pipeline {
        &self.pipeline
    }

    pub fn controls_shown(&self) -> bool {
        self.bar.is_shown()
    }

    fn has_picture(&self) -> bool {
        self.facts.borrow().status.state == SourceState::Live
    }

    fn scene(&self) -> Scene {
        let facts = self.facts.borrow();
        Scene {
            live: facts.status.state == SourceState::Live,
            testing: facts.testing.is_some(),
            asked: self.is_open() && question(&facts).is_some(),
        }
    }

    /// Follows the source: the video when it has a picture, else what is wrong.
    fn show(self: &Rc<Self>, status: SourceStatus) {
        let had = self.has_picture();
        let message = message(&status, &self.model.get());
        self.facts.borrow_mut().status = status;
        if let Some(message) = &message {
            set_text(&self.label, &message.text);
            self.button.setHidden(!message.settings_button);
        }
        if had && message.is_some() {
            self.condition.set(Condition::default());
            self.look_for_trouble();
        } else if !had && message.is_none() {
            // Time to see what there is.
            self.used.set(Instant::now());
        }
        self.follow_scene();
        if !had && message.is_none() {
            self.look_for_trouble();
            self.say_next();
        }
        self.tell();
    }

    /// Shows the video while something is drawn, and lets go of its images else.
    fn follow_scene(self: &Rc<Self>) {
        let draws = self.scene().draws();
        // The last picture would stay behind the message otherwise.
        if self.video.isHidden() == draws {
            self.video.setHidden(!draws);
            if !draws {
                let pipeline = self.pipeline.clone();
                timer(LAST_FRAMES, false, move || pipeline.still_resting());
            }
        }
        // The images get their size back before one is drawn, and lose it when none is any more.
        if draws {
            self.pipeline.rest(false);
        }
        self.update();
        if !draws {
            self.pipeline.rest(true);
        }
    }

    /// Something to say once there is a picture, and what can be had again, see [`Store::lift_veil`].
    pub fn has_news(&self, news: Option<String>, old_sliders: Option<OldSliders>) {
        self.have_to_say(About::News, news.as_deref());
        self.facts.borrow_mut().old_sliders = old_sliders;
    }

    /// Takes over what the display with the window is like.
    pub fn follow_screen(self: &Rc<Self>) {
        let Some(screen) = self.window.screen() else {
            return;
        };
        let Some(hz) = u32::try_from(screen.maximumFramesPerSecond())
            .ok()
            .filter(|hz| *hz > 0)
        else {
            return;
        };
        let slow = is_slow(&screen);
        self.pipeline.set_display_hz(hz);
        self.pipeline.set_slow_panel(slow);
        {
            let mut facts = self.facts.borrow_mut();
            (facts.display_hz, facts.slow_panel) = (hz, slow);
            facts.promotion_off = is_promotion_off(&screen);
            facts.responds = self.pipeline.responds();
        }
        self.look_for_trouble();
        self.say_next();
        self.tell();
    }

    /// Takes over how much light above white the display has. That goes by its brightness, and macOS makes room for it only
    /// where something asks, so while the setting is on this comes back by itself.
    pub fn follow_light(self: &Rc<Self>) {
        use crate::light;

        let screen = self.window.screen();
        let mut room = screen.map_or_else(Default::default, |screen| light::headroom(&screen));
        let asks = self.pipeline.set_headroom(room);
        let since = asks.then(|| self.light_since.get().unwrap_or_else(Instant::now));
        self.light_since.set(since);
        if since.is_none_or(|since| since.elapsed() < light::COMES) {
            room.now = room.most;
        }
        self.facts.borrow_mut().headroom = room;
        let mut timer = self.light_timer.borrow_mut();
        if asks && self.is_on_screen() {
            timer.get_or_insert_with(|| self.timer(light::ASK, true, Viewer::follow_light));
        } else if let Some(timer) = timer.take() {
            timer.invalidate();
        }
    }

    fn set_fullscreen(self: &Rc<Self>, on: bool) {
        self.facts.borrow_mut().fullscreen = on;
        self.pipeline.settle(AFTER_ANIMATION);
        self.tell();
        self.use_controls();
        match self.closing(|c| c.arrived(on)) {
            Some(Next::Close) => self.window.close(),
            Some(Next::LeaveFullscreen) => {
                // Not from within what macOS does at the end of the animation.
                let window = self.window.clone();
                controls::later(move || window.toggleFullScreen(None));
            }
            None => {}
        }
    }

    fn is_on_screen(&self) -> bool {
        let state = self.window.occlusionState();
        state.contains(NSWindowOcclusionState::Visible)
    }

    /// Nothing is drawn unless there is a picture and somebody can see it.
    fn update(self: &Rc<Self>) {
        let visible = self.is_on_screen() && self.scene().draws();
        self.pipeline.set_visible(visible);

        let process = NSProcessInfo::processInfo();
        let mut awake = self.awake.borrow_mut();
        if visible && awake.is_none() {
            let options = NSActivityOptions::UserInitiated
                | NSActivityOptions::IdleDisplaySleepDisabled
                | NSActivityOptions::LatencyCritical;
            let reason = NSString::from_str("Menampilkan game");
            *awake = Some(process.beginActivityWithOptions_reason(options, &reason));
        } else if !visible && let Some(activity) = awake.take() {
            // SAFETY: it comes from `beginActivityWithOptions_reason` and is ended once.
            unsafe { process.endActivity(&activity) };
        }
        drop(awake);
        self.follow_light();
        self.present();
    }

    /// Shows and hides what lies over the video, and stops the timers that nobody needs.
    fn present(self: &Rc<Self>) {
        let settings = self.model.get();
        let scene = self.scene();
        let picture = scene.draws();
        let (hidden, asked) = {
            let facts = self.facts.borrow();
            (facts.hidden, question(&facts).filter(|_| scene.asks()))
        };
        self.overlay.setHidden(!scene.tells());
        self.ask(asked);

        let presence = Presence {
            hidden,
            picture,
            voice_over: NSWorkspace::sharedWorkspace().isVoiceOverEnabled(),
            used: self.used.get(),
            over: self.bar.is_at(self.mouse.get()),
        };
        let stay = Duration::from_secs(settings.controls_hide_s.into());
        let (show, again) = presence.at(Instant::now(), stay);
        if show && !self.bar.is_shown() {
            self.pulse_now();
            self.bar.refresh(&settings, &self.facts.borrow());
        }
        if !show && self.bar.is_shown() {
            // Keys go to what can be seen.
            self.window.makeFirstResponder(Some(&self.content));
        }
        // The cursor goes with them, and without them all the same.
        let fullscreen = self.facts.borrow().fullscreen && picture;
        let rested = self.used.get() + presence.stay(stay);
        let left = rested.saturating_duration_since(Instant::now());
        let again = again.or((fullscreen && !show && !left.is_zero()).then_some(left));
        if fullscreen && left.is_zero() && self.window.isKeyWindow() {
            NSCursor::setHiddenUntilMouseMoves(true);
        }
        self.bar.show(show, &self.content);
        let statistics = self.wants_statistics(&settings);
        if !statistics {
            self.statistics.hide();
        } else if !self.statistics.is_shown() {
            self.pulse_now();
        }

        let halves = self.has_halves();
        if !halves {
            self.halves.hide();
        }

        let on_screen = self.is_on_screen();
        let mut hide = self.hide_timer.borrow_mut();
        if let Some(timer) = hide.take() {
            timer.invalidate();
        }
        if let Some(again) = again.filter(|_| on_screen) {
            *hide = Some(self.timer(again.as_secs_f64(), false, |viewer| viewer.present()));
        }
        drop(hide);
        let numbers = picture && on_screen && (show || statistics || halves);
        let numbers = numbers || self.panel.borrow().is_some();
        self.keep(&self.pulse, numbers, PULSE, |viewer| viewer.pulse_now());
        // Also for whoever opens the panel after pausing the game: what it ran at is only to be seen before that.
        let looks = scene.plays() && on_screen;
        self.keep(&self.suits, looks, SUITS, |viewer| viewer.look_at_signal());
    }

    /// Has a timer run for as long as it is needed.
    fn keep(
        self: &Rc<Self>,
        timer: &RefCell<Option<Retained<NSTimer>>>,
        needed: bool,
        seconds: f64,
        f: fn(&Rc<Viewer>),
    ) {
        let mut timer = timer.borrow_mut();
        if !needed {
            if let Some(timer) = timer.take() {
                timer.invalidate();
            }
        } else if timer.is_none() {
            *timer = Some(self.timer(seconds, true, f));
        }
    }

    fn timer(
        self: &Rc<Self>,
        seconds: f64,
        repeats: bool,
        f: fn(&Rc<Viewer>),
    ) -> Retained<NSTimer> {
        let viewer = Rc::downgrade(self);
        timer(seconds, repeats, move || {
            if let Some(viewer) = viewer.upgrade() {
                f(&viewer);
            }
        })
    }

    fn measure_room(&self) {
        let pixels = self.video.convertSizeToBacking(self.video.bounds().size);
        let cramped = self.has_halves() && !fits_beside_halves(self.content.frame().size.width);
        let mut facts = self.facts.borrow_mut();
        facts.room = (pixels.width as u32, pixels.height as u32);
        facts.cramped = cramped;
    }

    /// Brings the facts up to date that change all the time.
    fn read_numbers(&self) {
        self.measure_room();
        {
            let mut facts = self.facts.borrow_mut();
            facts.responds = self.pipeline.responds();
            facts.levels = self.pipeline.levels();
        }
        // Those of the test picture say nothing about the game, whose last ones stay.
        if self.is_open() && self.facts.borrow().testing.is_none() {
            self.read_stats();
            let mut facts = self.facts.borrow_mut();
            facts.ai_ms = text::ai_now_ms(&facts.stats).or(facts.ai_ms);
            facts.sound_stats = self.sound_stats().unwrap_or_default();
            let before_app_ms = self.pipeline.before_app_ms().filter(|_| !facts.demo);
            let (totals, now) = (self.pipeline.totals(), Instant::now());
            let mut counter = self.counter.borrow_mut();
            if let Some(figures) = counter.look(&facts.stats, before_app_ms, totals, now) {
                (facts.figures, facts.before_app_ms) = (figures, before_app_ms);
            }
        }
    }

    /// What the pipeline counts, and what that says about the game.
    fn read_stats(&self) {
        let settings = self.model.get();
        let mut facts = self.facts.borrow_mut();
        facts.stats = self.pipeline.stats();
        let last_rate = self.last_rate.borrow_mut().see(&settings, &facts);
        facts.last_rate = last_rate;
    }

    /// Reads the numbers and shows them.
    fn pulse_now(self: &Rc<Self>) {
        self.read_numbers();
        let settings = self.model.get();
        if self.wants_statistics(&settings) {
            self.statistics
                .show(&self.facts.borrow(), &settings, &self.content);
        } else {
            self.statistics.hide();
        }
        if self.has_halves() {
            let texts = text::halves(&self.facts.borrow());
            self.halves.show(texts, &self.content);
        }
        self.tell();
    }

    /// `H` is for the controls. The statistics have a switch of their own.
    fn wants_statistics(&self, settings: &Settings) -> bool {
        let room = !self.has_halves() || fits_beside_halves(self.content.frame().size.width);
        settings.stats && room && self.scene().plays() && self.prompt.borrow().is_none()
    }

    /// Shows the facts wherever somebody can see them, except for the statistics.
    fn tell(self: &Rc<Self>) {
        let settings = self.model.get();
        if self.bar.is_shown() {
            self.bar.refresh(&settings, &self.facts.borrow());
        }
        self.tell_panel(&settings);
    }

    /// Asks this, or nothing.
    fn ask(self: &Rc<Self>, question: Option<Question>) {
        if self.prompt.borrow().as_ref().map(|p| &p.question) == question.as_ref() {
            return;
        }
        if let Some(before) = self.prompt.take() {
            before.close();
            // One of its buttons may be what was pressed just now.
            controls::later(move || drop(before));
        }
        let Some(question) = question else {
            return;
        };
        let me = Rc::downgrade(self);
        let prompt = Prompt::new(question, &self.content, move |device, answer| {
            if let Some(viewer) = me.upgrade() {
                viewer.model.change(|s| text::answer(s, device, answer));
            }
        });
        self.prompt.replace(Some(prompt));
    }

    fn tell_panel(&self, settings: &Settings) {
        let panel = self.panel.borrow().clone();
        if let Some(panel) = panel.filter(|_| self.panel.borrow().is_some()) {
            panel.refresh(settings, &self.facts.borrow());
        }
    }
}

fn open_privacy(what: &str) {
    if let Some(url) = NSURL::URLWithString(&NSString::from_str(&format!("{PRIVACY}{what}"))) {
        NSWorkspace::sharedWorkspace().openURL(&url);
    }
}

define_class!(
    /// Says when a click is over: a control takes all events of the mouse from the button's down to its up, so only
    /// who handed it the first one can tell.
    // SAFETY: NSWindow may be subclassed, and this class has no Drop.
    #[unsafe(super(NSWindow))]
    #[thread_kind = MainThreadOnly]
    #[name = "Bye30FPSWindow"]
    struct VideoWindow;

    impl VideoWindow {
        #[unsafe(method(sendEvent:))]
        fn send_event(&self, event: &NSEvent) {
            // SAFETY: the method of NSWindow with its signature.
            let () = unsafe { msg_send![super(self), sendEvent: event] };
            guard(|| {
                if !matches!(event.r#type(), NSEventType::LeftMouseDown | NSEventType::LeftMouseUp) {
                    return;
                }
                let content = self.contentView().and_then(|c| c.downcast::<ContentView>().ok());
                if let Some(content) = content {
                    let at = content.convertPoint_fromView(self.mouseLocationOutsideOfEventStream(), None);
                    content.with_viewer(|viewer| viewer.mouse_released(at));
                }
            });
        }
    }
);

struct VideoIvars {
    layer: Retained<CAMetalLayer>,
    pipeline: Rc<Pipeline>,
}

define_class!(
    // SAFETY: NSView may be subclassed, and this class has no Drop.
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
    #[name = "Bye30FPSVideoView"]
    #[ivars = VideoIvars]
    struct VideoView;

    impl VideoView {
        #[unsafe(method_id(makeBackingLayer))]
        fn make_backing_layer(&self) -> Retained<CALayer> {
            Retained::into_super(self.ivars().layer.clone())
        }

        #[unsafe(method(setFrameSize:))]
        fn set_frame_size(&self, size: NSSize) {
            // SAFETY: the method of NSView with its signature.
            let () = unsafe { msg_send![super(self), setFrameSize: size] };
            guard(|| self.resized());
        }

        #[unsafe(method(viewDidChangeBackingProperties))]
        fn backing_changed(&self) {
            // SAFETY: the method of NSView with its signature.
            let () = unsafe { msg_send![super(self), viewDidChangeBackingProperties] };
            guard(|| self.resized());
        }
    }
);

impl VideoView {
    fn new(
        mtm: MainThreadMarker,
        layer: Retained<CAMetalLayer>,
        pipeline: Rc<Pipeline>,
    ) -> Retained<Self> {
        let this: Allocated<Self> = Self::alloc(mtm);
        let this = this.set_ivars(VideoIvars { layer, pipeline });
        // SAFETY: NSView's init has this signature.
        let this: Retained<Self> = unsafe { msg_send![super(this), init] };
        // Only we draw into the layer.
        this.setLayerContentsRedrawPolicy(NSViewLayerContentsRedrawPolicy::Never);
        this.setWantsLayer(true);
        this
    }

    fn resized(&self) {
        let pixels = self.convertSizeToBacking(self.bounds().size);
        self.ivars().pipeline.resize(pixels.width, pixels.height);
    }
}

define_class!(
    /// Takes the keys and the mouse, and the clicks on what lies over the video.
    // SAFETY: NSView may be subclassed, and this class has no Drop.
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
    #[name = "Bye30FPSContentView"]
    #[ivars = RefCell<Weak<Viewer>>]
    struct ContentView;

    impl ContentView {
        #[unsafe(method(acceptsFirstResponder))]
        fn accepts_first_responder(&self) -> bool {
            true
        }

        #[unsafe(method(keyDown:))]
        fn key_down(&self, event: &NSEvent) {
            let taken = guard(|| self.key(event)).unwrap_or(true);
            if !taken {
                // SAFETY: the method of NSView with its signature.
                unsafe { msg_send![super(self), keyDown: event] }
            }
        }

        #[unsafe(method(mouseMoved:))]
        fn mouse_moved(&self, event: &NSEvent) {
            guard(|| {
                let at = self.convertPoint_fromView(event.locationInWindow(), None);
                self.with_viewer(|viewer| viewer.mouse_moved(at));
            });
        }

        #[unsafe(method(mouseExited:))]
        fn mouse_exited(&self, _: &NSEvent) {
            // Far from everything.
            guard(|| self.with_viewer(|viewer| viewer.mouse_moved(NSPoint::new(-1.0, -1.0))));
        }
    }
);

impl ContentView {
    fn new(mtm: MainThreadMarker) -> Retained<Self> {
        let this: Allocated<Self> = Self::alloc(mtm);
        let this = this.set_ivars(RefCell::default());
        // SAFETY: NSView's init has this signature.
        let this: Retained<Self> = unsafe { msg_send![super(this), init] };
        this.setWantsLayer(true);
        this
    }

    /// Asks for the mouse, also while another app is in front. It draws nothing.
    fn follow_mouse(&self) {
        let options = NSTrackingAreaOptions::MouseMoved
            | NSTrackingAreaOptions::MouseEnteredAndExited
            | NSTrackingAreaOptions::ActiveAlways
            | NSTrackingAreaOptions::InVisibleRect;
        // SAFETY: the view has these methods, and it holds the area, so the area does not outlive it.
        let area = unsafe {
            NSTrackingArea::initWithRect_options_owner_userInfo(
                <NSTrackingArea as objc2::AnyThread>::alloc(),
                NSRect::ZERO,
                options,
                Some(self),
                None,
            )
        };
        self.addTrackingArea(&area);
    }

    fn with_viewer(&self, f: impl FnOnce(&Rc<Viewer>)) {
        let viewer = self.ivars().borrow().upgrade();
        if let Some(viewer) = viewer {
            f(&viewer);
        }
    }

    /// Whether the key was for us.
    fn key(&self, event: &NSEvent) -> bool {
        let other = NSEventModifierFlags::Command
            | NSEventModifierFlags::Control
            | NSEventModifierFlags::Option;
        if event.modifierFlags().intersects(other) {
            return false;
        }
        let key = event.charactersIgnoringModifiers();
        let key = key.map(|k| k.to_string().to_lowercase());
        let act: fn(&Rc<Viewer>) = match key.as_deref() {
            Some("f") => Viewer::toggle_fullscreen,
            Some("g") => |viewer| viewer.switch(Switch::Mode),
            Some("t") => |viewer| viewer.switch(Switch::Output),
            Some("c") => |viewer| viewer.switch(Switch::Glow),
            Some("u") => |viewer| viewer.switch(Switch::Upscale),
            Some("i") => |viewer| viewer.switch(Switch::Statistics),
            Some("b") => Viewer::toggle_compare,
            Some("h") => Viewer::toggle_hidden,
            Some("\u{1b}") => {
                // Else macOS leaves fullscreen with it.
                let mut testing = false;
                self.with_viewer(|viewer| testing = viewer.facts.borrow().testing.is_some());
                if !testing {
                    return false;
                }
                |viewer| viewer.test(None)
            }
            // Tab, forwards and backwards, goes to the controls, so they have to be there.
            Some("\t" | "\u{19}") => {
                self.with_viewer(Viewer::use_controls);
                return false;
            }
            _ => return false,
        };
        if !event.isARepeat() {
            self.with_viewer(act);
        }
        true
    }
}

define_class!(
    // SAFETY: NSObject has no rules for subclasses, and this class has no Drop.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "Bye30FPSWindowDelegate"]
    #[ivars = RefCell<Weak<Viewer>>]
    struct WindowDelegate;

    unsafe impl NSObjectProtocol for WindowDelegate {}

    unsafe impl NSWindowDelegate for WindowDelegate {
        #[unsafe(method(windowShouldClose:))]
        fn should_close(&self, _: &NSWindow) -> bool {
            let mut may = true;
            self.with_viewer(|viewer| may = viewer.may_close());
            may
        }

        #[unsafe(method(windowWillClose:))]
        fn closing(&self, _: &NSNotification) {
            self.with_viewer(Viewer::stop);
        }

        #[unsafe(method(windowDidChangeOcclusionState:))]
        fn occlusion_changed(&self, _: &NSNotification) {
            self.with_viewer(|viewer| {
                viewer.update();
                viewer.say_next();
            });
        }

        #[unsafe(method(windowDidChangeScreen:))]
        fn screen_changed(&self, _: &NSNotification) {
            self.with_viewer(|viewer| {
                viewer.follow_screen();
                viewer.follow_light();
            });
        }

        #[unsafe(method(windowWillEnterFullScreen:))]
        fn entering_fullscreen(&self, _: &NSNotification) {
            self.with_viewer(|viewer| {
                viewer.closing(|c| c.moves(true));
                viewer.pipeline.settle(ANIMATION);
            });
        }

        #[unsafe(method(windowDidFailToEnterFullScreen:))]
        fn stayed_window(&self, _: &NSWindow) {
            self.with_viewer(|viewer| viewer.set_fullscreen(false));
        }

        #[unsafe(method(windowDidFailToExitFullScreen:))]
        fn stayed_fullscreen(&self, _: &NSWindow) {
            self.with_viewer(|viewer| {
                viewer.closing(Closing::failed_to_leave);
                viewer.pipeline.settle(AFTER_ANIMATION);
            });
        }

        #[unsafe(method(windowDidEnterFullScreen:))]
        fn entered_fullscreen(&self, _: &NSNotification) {
            self.with_viewer(|viewer| {
                // By key, menu or button.
                NSCursor::setHiddenUntilMouseMoves(true);
                viewer.set_fullscreen(true);
            });
        }

        #[unsafe(method(windowWillExitFullScreen:))]
        fn leaving_fullscreen(&self, _: &NSNotification) {
            self.with_viewer(|viewer| {
                viewer.closing(|c| c.moves(false));
                viewer.pipeline.settle(ANIMATION);
            });
        }

        #[unsafe(method(windowDidExitFullScreen:))]
        fn left_fullscreen(&self, _: &NSNotification) {
            self.with_viewer(|viewer| viewer.set_fullscreen(false));
        }
    }
);

impl WindowDelegate {
    fn with_viewer(&self, f: impl FnOnce(&Rc<Viewer>)) {
        guard(|| {
            let viewer = self.ivars().borrow().upgrade();
            if let Some(viewer) = viewer {
                f(&viewer);
            }
        });
    }

    fn new(mtm: MainThreadMarker) -> Retained<Self> {
        let this: Allocated<Self> = Self::alloc(mtm);
        let this = this.set_ivars(RefCell::default());
        // SAFETY: NSObject's init has this signature.
        unsafe { msg_send![super(this), init] }
    }
}

define_class!(
    // SAFETY: NSObject has no rules for subclasses, and this class has no Drop.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "Bye30FPSPanelDelegate"]
    #[ivars = Weak<Viewer>]
    struct PanelDelegate;

    unsafe impl NSObjectProtocol for PanelDelegate {}

    unsafe impl NSWindowDelegate for PanelDelegate {
        /// Devices may have come or gone since the last time.
        #[unsafe(method(windowDidBecomeKey:))]
        fn became_key(&self, _: &NSNotification) {
            guard(|| {
                if let Some(viewer) = self.ivars().upgrade() {
                    viewer.list_devices();
                }
            });
        }

        #[unsafe(method(windowWillClose:))]
        fn closing(&self, _: &NSNotification) {
            guard(|| {
                if let Some(viewer) = self.ivars().upgrade() {
                    viewer.settings_closed();
                }
            });
        }
    }
);

impl PanelDelegate {
    fn new(mtm: MainThreadMarker, viewer: Weak<Viewer>) -> Retained<Self> {
        let this: Allocated<Self> = Self::alloc(mtm);
        let this = this.set_ivars(viewer);
        // SAFETY: NSObject's init has this signature.
        unsafe { msg_send![super(this), init] }
    }
}

#[cfg(test)]
mod tests {
    use b30_core::cadence::ContentRate;
    use b30_core::settings::{Preset, Signal};

    use super::*;

    /// What is said when a key is pressed.
    fn press(settings: &mut Settings, what: Switch, facts: &Facts) -> String {
        let before = settings.clone();
        if let Some(why_not) = switch(settings, what, facts) {
            assert_eq!(*settings, before);
            return why_not;
        }
        let changed = text::changed(&before, settings).unwrap();
        changed.notice(settings, facts, true).unwrap().0
    }

    #[test]
    fn a_key_goes_through_the_light_above_white() {
        let facts = |most| Facts {
            headroom: b30_media::Headroom { now: most, most },
            ..Facts::default()
        };
        let mut s = Settings::default();
        for want in ["Cahaya HDR: Lembut", "Cahaya HDR: Kuat", "Cahaya HDR: Mati"] {
            assert_eq!(press(&mut s, Switch::Glow, &facts(5.0)), want);
        }
        let why = press(&mut s, Switch::Glow, &facts(1.0));
        assert!(why.starts_with("Cahaya HDR: Lembut. Layar ini"), "{why}");
    }

    #[test]
    fn keys_switch_and_say_so() {
        let at = |display_hz| Facts {
            display_hz,
            ..Facts::default()
        };
        let mut s = Settings {
            signal_smooth: Signal::Auto,
            ..Settings::default()
        };
        let before = s.clone();
        assert_eq!(press(&mut s, Switch::Mode, &at(120)), "Direct");
        assert_eq!(s.mode, FrameGenMode::Direct);
        assert_eq!(press(&mut s, Switch::Mode, &at(60)), "Smooth");
        assert_eq!(press(&mut s, Switch::Output, &at(120)), "60 fps");
        assert_eq!(s.output, OutputFps::F60);
        assert_eq!(press(&mut s, Switch::Output, &at(240)), "120 fps");
        let hidden = press(&mut s, Switch::Statistics, &at(120));
        assert_eq!((hidden.as_str(), s.stats), ("Statistik hilang", false));
        let shown = press(&mut s, Switch::Statistics, &at(120));
        assert_eq!(shown, "Statistik tampil");
        assert_eq!(s, before);
        (s.mode, s.upscale) = (FrameGenMode::Direct, Upscale::Off);
        for (now, says) in [
            (Upscale::Cepat, "Upscale: Cepat"),
            (Upscale::Neural, "Upscale: AI"),
            (Upscale::Off, "Upscale: Mati"),
        ] {
            assert_eq!(press(&mut s, Switch::Upscale, &at(120)), says);
            assert_eq!(s.upscale, now);
        }
        // Nothing is claimed that does not run.
        s.mode = FrameGenMode::Smooth;
        let on = press(&mut s, Switch::Upscale, &at(120));
        let why = text::upscale_idle(&s, &at(120));
        let why = why.map_or(String::new(), |why| format!(". {why}"));
        assert_eq!(on, format!("Upscale: Cepat{why}"));
        (s.mode, s.upscale) = (FrameGenMode::Direct, Upscale::Off);
        let mut large = Facts {
            room: (3600, 2338),
            fullscreen: true,
            ..at(120)
        };
        large.status.frame_size = Some((3840, 2160));
        assert_eq!(
            press(&mut s, Switch::Upscale, &large),
            "Upscale: Cepat. Tidak dipakai: gambar sudah sebesar layar. Baru jalan di sinyal lebih kecil, misalnya 1080p 60."
        );
        // Nor that Smooth runs at what was chosen, when it does not.
        s.upscale = Upscale::Off;
        s.signal_smooth = Signal::Qhd60;
        let runs = "Smooth jalan di 1080p 60, karena frame buatan di 2K belum bisa.";
        assert_eq!(press(&mut s, Switch::Mode, &at(120)), runs);
        assert_eq!(
            (s.mode, s.signal_smooth),
            (FrameGenMode::Smooth, Signal::Qhd60)
        );
        s.signal_smooth = Signal::Auto;
        // Or that there will be more images on the screen.
        let mut game = at(120);
        game.smooth.engine = FrameGenEngine::Apple;
        game.stats.content = ContentRate::F30;
        for name in ["60 fps", "120 fps"] {
            let same = "Sama saja untuk game 30 fps: di Mac ini jadi 60 fps di layar.";
            assert_eq!(
                press(&mut s, Switch::Output, &game),
                format!("{name}. {same}")
            );
        }
        // A display that cannot show it changes nothing.
        let text = press(&mut s, Switch::Output, &at(60));
        assert_eq!(text, "Layar ini hanya 60 Hz");
        // One that is only set to less says how to have more, whichever output is chosen.
        let less = Facts {
            promotion_off: true,
            ..at(60)
        };
        for output in [OutputFps::F60, OutputFps::F120] {
            s.output = output;
            assert!(press(&mut s, Switch::Output, &less).contains("ProMotion"));
            assert_eq!(s.output, output);
        }
        let without = Settings {
            upscale: Upscale::Off,
            ..before
        };
        assert_eq!(s, without);
        // Nor does any key while something else than the game is shown, as nobody would see what it did.
        let testing = Facts {
            testing: Some(MotionSpeed::Sedang),
            ..at(120)
        };
        for what in [
            Switch::Mode,
            Switch::Output,
            Switch::Upscale,
            Switch::Statistics,
        ] {
            let said = press(&mut s, what, &testing);
            assert!(said.contains("Esc untuk kembali"), "{said}");
        }
    }

    #[test]
    fn a_click_says_only_what_the_button_does_not() {
        let mut facts = Facts {
            display_hz: 120,
            ..Facts::default()
        };
        facts.smooth.engine = FrameGenEngine::Apple;
        facts.stats.content = ContentRate::F60;
        let direct = Settings {
            chosen: Preset::Fighting,
            mode: FrameGenMode::Direct,
            upscale: Upscale::Off,
            signal_smooth: Signal::Auto,
            ..Settings::default()
        };
        let click = |change: &dyn Fn(&mut Settings), facts: &Facts| {
            let mut after = direct.clone();
            change(&mut after);
            let notice = text::changed(&direct, &after)?.notice(&after, facts, false);
            notice.map(|(text, says_why)| {
                assert!(says_why);
                text
            })
        };
        let some = |text: &str| Some(text.to_owned());
        let plain = "Game sudah 60 fps, jadi tampil apa adanya. Pilih Direct supaya gambarnya 4K.";
        let smooth = |s: &mut Settings| s.mode = FrameGenMode::Smooth;
        assert_eq!(click(&smooth, &facts), some(&format!("Smooth. {plain}")));
        let gta = |s: &mut Settings| s.apply_preset(Preset::OpenWorld);
        // It asks for 4K, which Smooth can do here.
        let with_4k = |content| {
            let mut facts = facts.clone();
            facts.smooth.most_pixels = SMOOTH_PIXELS;
            facts.stats.content = content;
            facts
        };
        let named =
            "GTA VI & open world. Game sudah 60 fps, jadi tampil apa adanya tanpa tambahan delay.";
        assert_eq!(click(&gta, &with_4k(ContentRate::F60)), some(named));
        assert_eq!(click(&gta, &with_4k(ContentRate::F30)), None);
        let upscale = |s: &mut Settings| {
            s.upscale = Upscale::Neural;
            s.aspect = b30_core::settings::Aspect::Pixel;
        };
        assert_eq!(
            click(&upscale, &facts),
            some("Upscale: AI. Tidak dipakai di Pixel asli. Pilih Fit atau Fill di Aspek.")
        );
        // What it does can be seen.
        facts.stats.content = ContentRate::F30;
        assert_eq!(click(&smooth, &facts), None);
        assert_eq!(click(&|s| s.upscale = Upscale::Neural, &facts), None);
        assert_eq!(click(&|s| s.stats = false, &facts), None);
        assert_eq!(click(&|s| s.volume = 7, &facts), None);
    }
}
