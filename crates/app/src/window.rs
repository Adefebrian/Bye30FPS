//! The window: the video, and what lies over it.

use std::cell::{Cell, RefCell};
use std::rc::{Rc, Weak};
use std::sync::mpsc::Sender;
use std::time::{Duration, Instant};

use b30_core::settings::{FrameGenMode, OutputFps, Settings, Upscale};
use b30_core::source_state::SourceState;
use b30_media::{
    Capture, Condition, Demo, DeviceInfo, FrameGenEngine, ModeTrial, Pipeline, SMOOTH_PIXELS,
    Sound, SoundState, SoundStats, SoundStatus, Source, SourceStatus, guard,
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

use crate::controls::{self, COLUMN, Maker, Text, activate, label, set_text, stack, timer};
use crate::feed::{Feed, Input, asked, restart, source_config};
use crate::fullscreen::{Closing, Next};
use crate::glass_bar::{Ask, GlassBar, Note};
use crate::menu_bar::{MenuBar, Wish};
use crate::on_main;
use crate::presence::Presence;
use crate::prompt::Prompt;
use crate::rows::Command;
use crate::screen::is_promotion_off;
use crate::settings_panel::{SettingsPanel, Shared};
use crate::statistics::{Halves, Statistics};
use crate::store::{Model, Store};
use crate::text::{
    self, Facts, Question, Smooth, Told, display_limit, message, question, silence, trouble,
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
/// So long after the first picture, when what else there is to say about that is gone, and for so long.
const NEWS_AFTER: f64 = TROUBLE_NOTE + 0.5;
const NEWS_NOTE: f64 = 10.0;
/// How often numbers are read while somebody can see them.
const PULSE: f64 = 0.5;

/// What a key can switch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Switch {
    /// Direct and Smooth.
    Mode,
    /// 60 and 120 fps.
    Output,
    /// To the next way to enlarge the picture, and off after the last.
    Upscale,
    Statistics,
}

/// Switches it. Returns why not, if the display cannot show it.
fn switch(settings: &mut Settings, what: Switch, facts: &Facts) -> Option<String> {
    let display_hz = facts.display_hz;
    match what {
        Switch::Mode => {
            settings.mode = match settings.mode {
                FrameGenMode::Direct => FrameGenMode::Smooth,
                _ => FrameGenMode::Direct,
            }
        }
        Switch::Output => {
            if let Some(why) = display_limit(settings, facts) {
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
    button: Retained<NSButton>,
    _maker: Maker,
    // These cover the video, and are hidden whenever they are not in use, so that the display can take the video
    // straight from us.
    bar: GlassBar,
    /// Only while something is asked.
    prompt: RefCell<Option<Prompt>>,
    statistics: Statistics,
    /// Shown while the left half of the window is what the card sends, for the user to compare.
    halves: Halves,
    comparing: Cell<bool>,
    /// Says for a moment what was switched or went wrong.
    note: Note,
    note_timer: RefCell<Option<Retained<NSTimer>>>,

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
    told: RefCell<Told>,
    told_silence: RefCell<Told>,
    told_damage: RefCell<Told>,
    /// What this version changed by itself, until the user was told.
    news: RefCell<Option<String>>,
    /// Whether the user was told that the display is set to less than it can.
    told_limit: Cell<bool>,
    /// Whether the user was told that Smooth runs at another signal than the chosen one.
    told_instead: Cell<bool>,

    used: Cell<Instant>,
    mouse: Cell<NSPoint>,
    /// Looks again when the controls may go.
    hide_timer: RefCell<Option<Retained<NSTimer>>>,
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
        content.addSubview(&video);

        let maker = Maker::new(mtm);
        let text = label(mtm, "", Text::Title);
        text.setFont(Some(&NSFont::systemFontOfSize(15.0)));
        text.setAlignment(NSTextAlignment::Center);
        text.setPreferredMaxLayoutWidth(480.0);
        let button = maker.button("Buka System Settings", "Buka izin kamera", || {
            open_privacy("Camera");
        });
        button.setControlSize(NSControlSize::Large);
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
            let bar = GlassBar::new(Maker::new(mtm), &model, move |ask| match ask {
                Ask::Settings => settings(),
                Ask::Fullscreen => fullscreen(),
            });
            let (open, fullscreen) = (on(Viewer::open), on(Viewer::menu_fullscreen));
            let (hide, settings) = (on(Viewer::toggle_hidden), on(Viewer::open_settings));
            let look = on(|viewer| viewer.read_numbers());
            let menu = MenuBar::new(mtm, &model, &facts, look, move |wish| match wish {
                Wish::Open => open(),
                Wish::Fullscreen => fullscreen(),
                Wish::HideControls => hide(),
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
                comparing: Cell::default(),
                note: Note::default(),
                note_timer: RefCell::default(),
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
                told: RefCell::default(),
                told_silence: RefCell::default(),
                told_damage: RefCell::default(),
                news: RefCell::default(),
                told_limit: Cell::default(),
                told_instead: Cell::default(),
                used: Cell::new(Instant::now()),
                mouse: Cell::new(NSPoint::ZERO),
                hide_timer: RefCell::default(),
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
        }
        // This lets go of all frames, and the generator ends when it has had none for a while.
        self.show(SourceStatus::default());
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

    /// Two halves: on the left what the card sends, on the right what this app makes of it.
    fn toggle_compare(self: &Rc<Self>) {
        let on = !self.comparing.get();
        self.comparing.set(on);
        self.pipeline.compare(on);
        if on {
            self.say(
                "Banding: kiri asli dari card, kanan hasil Bye30FPS. Tekan B untuk kembali.",
                6.0,
            );
        } else {
            self.halves.hide();
            self.say("Banding mati", 1.5);
        }
        self.present();
        self.pulse_now();
    }

    fn name_halves(&self, settings: &Settings) {
        let facts = self.facts.borrow();
        let (out, made) = (facts.stats.out_fps, facts.stats.made_fps);
        let richer = match settings.upscale {
            Upscale::Off => "",
            Upscale::Cepat | Upscale::Neural => " + AI",
        };
        let right = format!("BYE30FPS{richer}   {:.0} fps", out);
        let left = format!("ASLI   {:.0} fps", (out - made).max(0.0));
        drop(facts);
        self.halves.show([left, right], &self.content);
    }

    fn toggle_hidden(self: &Rc<Self>) {
        let hidden = {
            let mut facts = self.facts.borrow_mut();
            facts.hidden = !facts.hidden;
            facts.hidden
        };
        self.use_controls();
        if hidden {
            self.quiet_note();
            self.say(
                "Kontrol disembunyikan. Tekan H untuk memunculkannya lagi.",
                HIDING_NOTE,
            );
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
        }
    }

    /// Measures the modes of the card again, as if it had never been there.
    fn search_modes(self: &Rc<Self>) {
        if !self.is_open() {
            return;
        }
        self.model.change(|s| s.capture_mode.clear());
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
        if self.bar.is_shown() {
            self.used.set(Instant::now());
        }
        if let Some(sound) = &*self.sound.borrow() {
            sound.apply(settings);
        }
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
            self.say(&text, if says_why { WHY_NOTE } else { NOTE });
        }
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
        let why = text::damage(status.damage);
        let new = self.told_damage.borrow_mut().change(why, Instant::now());
        self.show(status);
        if let Some(text) = new {
            self.warn(text);
        }
    }

    fn sound_changed(self: &Rc<Self>, epoch: u64, state: SoundState) {
        if epoch != self.epoch.get() {
            return;
        }
        let why = silence(&state);
        self.facts.borrow_mut().sound = state;
        let new = self.told_silence.borrow_mut().change(why, Instant::now());
        if let Some(text) = new {
            self.warn(text);
        }
        self.present();
        self.tell();
    }

    fn condition_changed(self: &Rc<Self>, now: Condition) {
        #[cfg(feature = "measure")]
        controls::count_work();
        self.condition.set(now);
        self.look_for_trouble();
    }

    /// Tells about trouble once, and in the title for as long as it lasts.
    fn look_for_trouble(self: &Rc<Self>) {
        let live = self.has_picture();
        let now = trouble(&self.model.get(), &self.condition.get()).filter(|_| live);
        if self.trouble.replace(now) != now {
            let title = now.map_or("Bye30FPS".to_owned(), |text| format!("Bye30FPS: {text}"));
            self.window.setTitle(&NSString::from_str(&title));
        }
        let limit = display_limit(&self.model.get(), &self.facts.borrow());
        // Once, for as long as it is so.
        if live || limit.is_none() {
            let told = self.told_limit.replace(limit.is_some());
            if let Some(text) = limit.filter(|_| !told) {
                self.warn(text);
            }
        }
        // The same for what Smooth runs at instead of what was chosen.
        let instead = text::instead(&self.model.get(), &self.facts.borrow());
        if live || instead.is_none() {
            let told = self.told_instead.replace(instead.is_some());
            if let Some(text) = instead.filter(|_| !told) {
                self.warn(&text);
            }
        }
        let new = self.told.borrow_mut().change(now, Instant::now());
        if let Some(text) = new {
            self.warn(text);
        }
    }

    /// Says something that nobody asked for, so not when the controls were put away. The title and the panel have it
    /// all the same.
    fn warn(self: &Rc<Self>, text: &str) {
        if !self.facts.borrow().hidden {
            self.say(text, TROUBLE_NOTE);
        }
    }

    /// Shows a note over the video for some seconds.
    fn say(self: &Rc<Self>, text: &str, seconds: f64) {
        self.note.show(text, &self.content);
        controls::announce(&self.window, text);
        let viewer = Rc::downgrade(self);
        let timer = timer(seconds, false, move || {
            if let Some(viewer) = viewer.upgrade() {
                viewer.quiet_note();
            }
        });
        if let Some(before) = self.note_timer.replace(Some(timer)) {
            before.invalidate();
        }
    }

    fn quiet_note(&self) {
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

    /// Follows the source: the video when it has a picture, else what is wrong.
    fn show(self: &Rc<Self>, status: SourceStatus) {
        let had = self.has_picture();
        let message = message(&status, &self.model.get());
        self.facts.borrow_mut().status = status;
        if let Some(message) = &message {
            set_text(&self.label, &message.text);
            self.button.setHidden(!message.settings_button);
        }
        // The last picture would stay behind the message otherwise.
        self.video.setHidden(message.is_some());
        if had && message.is_some() {
            self.condition.set(Condition::default());
            self.look_for_trouble();
            let pipeline = self.pipeline.clone();
            timer(LAST_FRAMES, false, move || pipeline.still_resting());
        } else if !had && message.is_none() {
            // Time to see what there is.
            self.used.set(Instant::now());
        }
        // The images get their size back before one is drawn, and lose it when none is any more.
        if message.is_none() {
            self.pipeline.rest(false);
        }
        self.update();
        if message.is_some() {
            self.pipeline.rest(true);
        } else if !had {
            self.look_for_trouble();
            self.tell_news();
        }
        self.tell();
    }

    /// Something to say once there is a picture, see [`Store::lift_veil`].
    pub fn has_news(&self, news: Option<String>) {
        *self.news.borrow_mut() = news;
    }

    fn tell_news(self: &Rc<Self>) {
        if self.news.borrow().is_none() {
            return;
        }
        let viewer = Rc::downgrade(self);
        timer(NEWS_AFTER, false, move || {
            let Some(viewer) = viewer.upgrade() else {
                return;
            };
            // Else with the next picture, or after the next start.
            if !viewer.has_picture() || viewer.facts.borrow().hidden {
                return;
            }
            if let Some(news) = viewer.news.take() {
                viewer.say(&news, NEWS_NOTE);
                viewer.store.veil_is_told();
            }
        });
    }

    /// Takes over the refresh rate of the display with the window.
    pub fn follow_screen(self: &Rc<Self>) {
        let hz = self.window.screen().map(|s| s.maximumFramesPerSecond());
        if let Some(hz) = hz
            .and_then(|hz| u32::try_from(hz).ok())
            .filter(|hz| *hz > 0)
        {
            let mut facts = self.facts.borrow_mut();
            facts.display_hz = hz;
            facts.promotion_off = self.window.screen().is_some_and(|s| is_promotion_off(&s));
            drop(facts);
            self.pipeline.set_display_hz(hz);
            self.look_for_trouble();
            self.tell();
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
        let visible = self.is_on_screen() && self.has_picture();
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
        self.present();
    }

    /// Shows and hides what lies over the video, and stops the timers that nobody needs.
    fn present(self: &Rc<Self>) {
        let settings = self.model.get();
        let (picture, hidden, asked) = {
            let facts = self.facts.borrow();
            let asked = question(&facts).filter(|_| self.is_open());
            (self.has_picture(), facts.hidden, asked)
        };
        self.overlay.setHidden(picture || asked.is_some());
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

        let on_screen = self.is_on_screen();
        let mut hide = self.hide_timer.borrow_mut();
        if let Some(timer) = hide.take() {
            timer.invalidate();
        }
        if let Some(again) = again.filter(|_| on_screen) {
            *hide = Some(self.timer(again.as_secs_f64(), false, |viewer| viewer.present()));
        }
        drop(hide);
        let numbers = picture && on_screen && (show || statistics || self.comparing.get());
        let mut pulse = self.pulse.borrow_mut();
        if !(numbers || self.panel.borrow().is_some()) {
            if let Some(timer) = pulse.take() {
                timer.invalidate();
            }
        } else if pulse.is_none() {
            *pulse = Some(self.timer(PULSE, true, |viewer| viewer.pulse_now()));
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
        self.facts.borrow_mut().room = (pixels.width as u32, pixels.height as u32);
    }

    /// Brings the facts up to date that change all the time.
    fn read_numbers(&self) {
        self.measure_room();
        if self.is_open() {
            let mut facts = self.facts.borrow_mut();
            facts.stats = self.pipeline.stats();
            facts.before_app_ms = self.pipeline.before_app_ms().filter(|_| !facts.demo);
            facts.sound_stats = self.sound_stats().unwrap_or_default();
        }
    }

    /// Reads the numbers and shows them.
    fn pulse_now(self: &Rc<Self>) {
        self.read_numbers();
        let settings = self.model.get();
        if self.wants_statistics(&settings) {
            let totals = self.pipeline.totals();
            self.statistics
                .show(&self.facts.borrow(), &settings, totals, &self.content);
        }
        if self.comparing.get() && self.has_picture() {
            self.name_halves(&settings);
        }
        self.tell();
    }

    /// `H` is for the controls. The statistics have a switch of their own.
    fn wants_statistics(&self, settings: &Settings) -> bool {
        settings.stats && self.has_picture() && self.prompt.borrow().is_none()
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
            Some("u") => |viewer| viewer.switch(Switch::Upscale),
            Some("i") => |viewer| viewer.switch(Switch::Statistics),
            Some("b") => Viewer::toggle_compare,
            Some("h") => Viewer::toggle_hidden,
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
            self.with_viewer(Viewer::update);
        }

        #[unsafe(method(windowDidChangeScreen:))]
        fn screen_changed(&self, _: &NSNotification) {
            self.with_viewer(Viewer::follow_screen);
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
    use b30_core::settings::{Preset, Signal, Upscale};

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
    fn keys_switch_and_say_so() {
        let at = |display_hz| Facts {
            display_hz,
            ..Facts::default()
        };
        let mut s = Settings::default();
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
        assert_eq!(s, Settings::default());
        s.mode = FrameGenMode::Direct;
        for (now, says) in [
            (Upscale::Cepat, "Upscale: Cepat"),
            (Upscale::Neural, "Upscale: AI (Neural)"),
            (Upscale::Off, "Upscale: Mati"),
        ] {
            assert_eq!(press(&mut s, Switch::Upscale, &at(120)), says);
            assert_eq!(s.upscale, now);
        }
        // Nothing is claimed that does not run.
        s.mode = FrameGenMode::Smooth;
        let on = press(&mut s, Switch::Upscale, &at(120));
        assert_eq!(
            on,
            "Upscale: Cepat. Belum jalan di Smooth, hanya di Direct."
        );
        (s.mode, s.upscale) = (FrameGenMode::Direct, Upscale::Off);
        let mut large = Facts {
            room: (3600, 2338),
            fullscreen: true,
            ..at(120)
        };
        large.status.frame_size = Some((3840, 2160));
        assert_eq!(
            press(&mut s, Switch::Upscale, &large),
            "Upscale: Cepat. Tidak dipakai: gambar sudah sebesar layar."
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
        s.signal_smooth = Signal::Fhd60;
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
        assert_eq!(s, Settings::default());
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
            mode: FrameGenMode::Direct,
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
        let plain = "Game sudah 60 fps, jadi tampil apa adanya tanpa tambahan delay.";
        let smooth = |s: &mut Settings| s.mode = FrameGenMode::Smooth;
        assert_eq!(click(&smooth, &facts), some(&format!("Smooth. {plain}")));
        let gta = |s: &mut Settings| s.apply_preset(Preset::OpenWorld);
        let named = format!("GTA VI & open world. {plain}");
        assert_eq!(click(&gta, &facts), some(&named));
        let upscale = |s: &mut Settings| {
            s.upscale = Upscale::Neural;
            s.aspect = b30_core::settings::Aspect::Pixel;
        };
        assert_eq!(
            click(&upscale, &facts),
            some(
                "Upscale: AI (Neural). Tidak dipakai di Pixel asli. Pilih Fit atau Fill di Aspek."
            )
        );
        // What it does can be seen.
        facts.stats.content = ContentRate::F30;
        assert_eq!(click(&smooth, &facts), None);
        assert_eq!(click(&gta, &facts), None);
        assert_eq!(click(&|s| s.upscale = Upscale::Neural, &facts), None);
        assert_eq!(click(&|s| s.stats = false, &facts), None);
        assert_eq!(click(&|s| s.volume = 7, &facts), None);
    }
}
