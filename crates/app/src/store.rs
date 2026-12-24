//! What the app remembers, in `NSUserDefaults`.

use std::cell::RefCell;
use std::rc::Rc;

use b30_core::settings::{ColorRange, Settings};
use b30_media::{CaptureMode, Wanted};
use objc2::rc::Retained;
use objc2_foundation::{NSArray, NSString, NSUserDefaults};

const FOUND: &str = "found-modes";
/// Where versions kept them that preferred `yuvs` to `420v`.
const OLD_FOUND: &str = "tested-modes";
/// There once a version has run that shows the levels of the card right, see [`Store::lift_veil`].
const LEVELS: &str = "levels-corrected";
/// As long as the user has not read yet what that changed.
const UNTOLD: &str = "untold";
/// The picture sliders from before, for whoever wants them back.
const VEILED: &str = "picture-before-levels";

/// Each size and rate that can be wanted has its own, so that going back to one needs no search.
fn found_key(name: &str, wanted: Wanted) -> Retained<NSString> {
    NSString::from_str(&match wanted {
        Some((w, h, fps)) => format!("{name}-{w}x{h}x{fps}"),
        None => format!("{name}-auto"),
    })
}

/// Whether macOS has to convert the pictures of this mode, though the card may offer the same without.
fn is_converted(mode: &CaptureMode) -> bool {
    !mode.compressed && mode.fourcc != u32::from_be_bytes(*b"420v")
}

pub struct Store(Retained<NSUserDefaults>);

impl Store {
    pub fn new() -> Store {
        Store(NSUserDefaults::standardUserDefaults())
    }

    pub fn settings(&self) -> Settings {
        // The keys come from the settings themselves, so a new one needs no change here.
        let saved: Vec<(&str, String)> = Settings::default()
            .to_pairs()
            .into_iter()
            .map(|(key, _)| key)
            .chain(Settings::OLD_KEYS)
            .filter_map(|key| Some((key, self.0.stringForKey(&setting(key))?.to_string())))
            .collect();
        Settings::from_pairs(saved.iter().map(|(key, value)| (*key, value.as_str())))
    }

    /// Writes what is not as `before`, because a slider that is dragged saves all the time.
    pub fn save(&self, before: &Settings, settings: &Settings) {
        let old = Settings::OLD_KEYS.map(setting);
        // What was made of the old ones is not written yet.
        let is_old = old.iter().any(|key| self.0.objectForKey(key).is_some());
        let before = before.to_pairs();
        for (key, value) in settings.to_pairs() {
            // Without the name of the preset it would be guessed from the values next time.
            if key != "preset" && !is_old && before.contains(&(key, value.clone())) {
                continue;
            }
            let value = NSString::from_str(&value);
            // SAFETY: a string is a property list value.
            unsafe { self.0.setObject_forKey(Some(&value), &setting(key)) };
        }
        for key in old.iter().filter(|_| is_old) {
            self.0.removeObjectForKey(key);
        }
    }

    /// The pictures of 2K and 4K used to have a grey veil, and whoever set the picture sliders set them against that. With the
    /// right black and white the same values burn out what is bright and make skin orange, so they are put back, once. Says
    /// what the user has to be told about it, until [`Store::veil_is_told`]. Without `keep` it leaves no trace and tells
    /// nothing.
    pub fn lift_veil(&self, settings: &mut Settings, keep: bool) -> Option<String> {
        let read = |key| self.0.stringForKey(&NSString::from_str(key));
        let write = |key, value: &str| {
            let (key, value) = (NSString::from_str(key), NSString::from_str(value));
            // SAFETY: a string is a property list value.
            unsafe { self.0.setObject_forKey(Some(&value), &key) };
        };
        if let Some(state) = read(LEVELS) {
            let untold = keep && state.to_string() == UNTOLD;
            return read(VEILED)
                .filter(|_| untold)
                .map(|v| unveiled(&v.to_string()));
        }
        let before = settings.clone();
        let was = without_veil(settings);
        if !keep {
            return None;
        }
        if let Some(was) = &was {
            write(VEILED, was);
            self.save(&before, settings);
        }
        // Also if there was nothing to do: what is set from now on is set on right pictures.
        write(LEVELS, was.as_ref().map_or("done", |_| UNTOLD));
        was.map(|was| unveiled(&was))
    }

    pub fn veil_is_told(&self) {
        let (key, value) = (NSString::from_str(LEVELS), NSString::from_str("done"));
        // SAFETY: a string is a property list value.
        unsafe { self.0.setObject_forKey(Some(&value), &key) };
    }

    /// The capture mode found for each device model, see `SourceConfig::tested`.
    pub fn tested(&self, wanted: Wanted) -> Vec<(String, CaptureMode)> {
        let read = |name| {
            let lines = self.0.stringArrayForKey(&found_key(name, wanted))?;
            let lines = lines.iter().filter_map(|line| parse(&line.to_string()));
            Some(lines.collect::<Vec<_>>())
        };
        read(FOUND).unwrap_or_else(|| {
            let mut old = read(OLD_FOUND).unwrap_or_default();
            old.retain(|(_, mode)| !is_converted(mode));
            old
        })
    }

    pub fn save_tested(&self, wanted: Wanted, tested: &[(String, CaptureMode)]) {
        let lines: Vec<_> = tested
            .iter()
            .map(|(model, mode)| NSString::from_str(&line(model, mode)))
            .collect();
        let lines = NSArray::from_retained_slice(&lines);
        // SAFETY: an array of strings is a property list value.
        unsafe {
            self.0
                .setObject_forKey(Some(&lines), &found_key(FOUND, wanted));
        }
        self.0.removeObjectForKey(&found_key(OLD_FOUND, wanted));
    }
}

/// Puts the picture sliders back that were set against the veil, and names what they were. `None` if nothing says that they
/// were: without a change of the brightness, the contrast or the gamma the colour is a matter of taste, and any range but Auto
/// shows frames as they come.
fn without_veil(settings: &mut Settings) -> Option<String> {
    let s = settings;
    let against_it = [s.brightness, s.contrast, s.gamma] != [0; 3];
    if s.range != ColorRange::Auto || !against_it {
        return None;
    }
    // The veil took colour away as well, and the levels give that much back.
    let saturation = match s.saturation {
        n @ ..=0 => n,
        n => ((100.0 + f64::from(n)) / 1.138 - 100.0).round().max(0.0) as i8,
    };
    let was: Vec<_> = [
        ("Brightness", s.brightness, 0),
        ("Contrast", s.contrast, 0),
        ("Gamma", s.gamma, 0),
        ("Saturation", s.saturation, saturation),
    ]
    .into_iter()
    .filter(|(_, was, is)| was != is)
    .map(|(name, was, _)| format!("{name} {was}"))
    .collect();
    (s.brightness, s.contrast, s.gamma, s.saturation) = (0, 0, 0, saturation);
    Some(was.join(", "))
}

fn unveiled(was: &str) -> String {
    format!("Warna 2K dan 4K sekarang sudah benar, jadi slider warna dikembalikan (tadinya {was}).")
}

fn setting(key: &str) -> Retained<NSString> {
    NSString::from_str(&format!("setting-{key}"))
}

type Listener = Rc<dyn Fn(&Settings)>;

/// The settings in use. Everything that shows or follows them listens here, and everything that changes them does it
/// here, so all of it has the same values at once.
pub struct Model {
    settings: RefCell<Settings>,
    /// Where changes are remembered, if they are.
    store: Option<Rc<Store>>,
    listeners: RefCell<Vec<Listener>>,
}

impl Model {
    pub fn new(settings: Settings, store: Option<Rc<Store>>) -> Rc<Model> {
        Rc::new(Model {
            settings: RefCell::new(settings),
            store,
            listeners: RefCell::default(),
        })
    }

    pub fn get(&self) -> Settings {
        self.settings.borrow().clone()
    }

    /// False in a run with options for measuring, which is to leave no trace.
    pub fn remembers(&self) -> bool {
        self.store.is_some()
    }

    /// Calls `listener` now and after every change.
    pub fn listen(&self, listener: impl Fn(&Settings) + 'static) {
        listener(&self.get());
        self.listeners.borrow_mut().push(Rc::new(listener));
    }

    pub fn change(&self, change: impl FnOnce(&mut Settings)) {
        let before = self.get();
        change(&mut self.settings.borrow_mut());
        let after = self.get();
        if after == before {
            return;
        }
        if let Some(store) = &self.store {
            store.save(&before, &after);
        }
        // Not borrowed meanwhile, and asked anew for each: a listener may change something itself.
        let listeners = self.listeners.borrow().clone();
        for listener in listeners {
            listener(&self.get());
        }
    }
}

/// The model comes last, as it may contain anything.
fn line(model: &str, mode: &CaptureMode) -> String {
    format!("{} {model}", mode.to_text())
}

fn parse(line: &str) -> Option<(String, CaptureMode)> {
    let (end, _) = line.match_indices(' ').nth(4)?;
    let mode = CaptureMode::from_text(&line[..end])?;
    Some((line[end + 1..].to_owned(), mode))
}

#[cfg(test)]
mod tests {
    use b30_core::settings::{FrameGenMode, OutputFps};
    use objc2::AnyThread;

    use super::*;

    /// A store of its own, empty before and after.
    fn with_store(name: &str, test: impl Fn(&dyn Fn() -> Store)) {
        let suite = NSString::from_str(&format!("id.brian.bye30fps.test.{name}"));
        let open = || {
            let defaults = NSUserDefaults::initWithSuiteName(NSUserDefaults::alloc(), Some(&suite));
            Store(defaults.unwrap())
        };
        open().0.removePersistentDomainForName(&suite);
        test(&open);
        open().0.removePersistentDomainForName(&suite);
    }

    #[test]
    fn settings_survive() {
        with_store("settings", |open| {
            assert_eq!(open().settings(), Settings::default());
            let settings = Settings {
                mode: FrameGenMode::Direct,
                output: OutputFps::F60,
                gamma: -7,
                volume: 3,
                ..Settings::default()
            };
            open().save(&Settings::default(), &settings);
            assert_eq!(open().settings(), settings);
            let next = Settings {
                gamma: 0,
                ..settings.clone()
            };
            open().save(&settings, &next);
            assert_eq!(open().settings(), next);
        });
    }

    #[test]
    fn an_older_version_leaves_no_silence() {
        with_store("old", |open| {
            let write = |key: &str, value: &str| {
                let value = NSString::from_str(value);
                // SAFETY: a string is a property list value.
                unsafe { open().0.setObject_forKey(Some(&value), &setting(key)) };
            };
            let has = |key| open().0.objectForKey(&setting(key)).is_some();
            write("volume", "60");
            write("muted", "true");
            write("quiet_devices", "Model\tA");
            write("video_devices", "Model\tA");
            let settings = open().settings();
            let want = Settings {
                volume: 60,
                ..Settings::default()
            };
            assert_eq!(settings, want);
            // Nothing is written until something changes, and then the old keys go for good.
            assert!(has("muted"));
            let next = Settings {
                gamma: 5,
                ..settings.clone()
            };
            open().save(&settings, &next);
            assert!(Settings::OLD_KEYS.iter().all(|key| !has(key)));
            assert_eq!(open().settings(), next);
        });
    }

    /// Values from real use, on a card that sent 4K.
    #[test]
    fn sliders_against_the_veil_are_put_back_once() {
        with_store("veil", |open| {
            let saved = Settings {
                brightness: 7,
                contrast: 5,
                saturation: 39,
                gamma: 6,
                sharpness: 100,
                ..Settings::default()
            };
            let with_colour = |saturation| Settings {
                saturation,
                sharpness: 100,
                ..Settings::default()
            };
            open().save(&Settings::default(), &saved);
            // A run for measuring shows what others will see, and changes nothing.
            let mut settings = open().settings();
            assert_eq!(open().lift_veil(&mut settings, false), None);
            assert_eq!(settings, with_colour(22));
            assert_eq!(open().settings(), saved);

            let says = "Warna 2K dan 4K sekarang sudah benar, jadi slider warna dikembalikan (tadinya Brightness 7, Contrast 5, Gamma 6, Saturation 39).";
            // Until the picture was there to say it on.
            for _ in 0..2 {
                let mut settings = open().settings();
                let told = open().lift_veil(&mut settings, true);
                assert_eq!(told.as_deref(), Some(says));
                assert_eq!(settings, with_colour(22));
                assert_eq!(open().settings(), settings);
                assert_eq!(open().lift_veil(&mut settings, false), None);
            }
            let old = open().0.stringForKey(&NSString::from_str(VEILED));
            let old = old.unwrap().to_string();
            assert_eq!(old, "Brightness 7, Contrast 5, Gamma 6, Saturation 39");
            open().veil_is_told();
            // What is set from now on stays.
            open().save(&with_colour(22), &saved);
            let mut settings = open().settings();
            assert_eq!(open().lift_veil(&mut settings, true), None);
            assert_eq!((&settings, open().settings()), (&saved, saved.clone()));
        });
    }

    #[test]
    fn sliders_that_were_not_set_against_the_veil_stay() {
        let base = Settings::default();
        let range = |range| Settings {
            brightness: 7,
            saturation: 39,
            range,
            ..base.clone()
        };
        let colour = Settings {
            saturation: 39,
            ..base.clone()
        };
        let others = [
            base.clone(),
            colour,
            range(ColorRange::Full),
            range(ColorRange::Limited),
        ];
        for (i, saved) in others.into_iter().enumerate() {
            with_store(&format!("no veil {i}"), |open| {
                open().save(&base, &saved);
                let mut settings = open().settings();
                assert_eq!(open().lift_veil(&mut settings, true), None);
                assert_eq!(settings, saved);
                // They are the user's from now on, also after another start.
                settings.range = ColorRange::Auto;
                settings.gamma = 9;
                open().save(&saved, &settings);
                let mut next = open().settings();
                assert_eq!(open().lift_veil(&mut next, true), None);
                assert_eq!(next, settings);
            });
        }
    }

    #[test]
    fn colour_is_put_back_by_as_much_as_the_levels_give() {
        for (was, is, says) in [
            (39, 22, "Gamma -3, Saturation 39"),
            (100, 76, "Gamma -3, Saturation 100"),
            (10, 0, "Gamma -3, Saturation 10"),
            (0, 0, "Gamma -3"),
            (-20, -20, "Gamma -3"),
        ] {
            let mut s = Settings {
                saturation: was,
                gamma: -3,
                ..Settings::default()
            };
            assert_eq!(without_veil(&mut s).as_deref(), Some(says));
            assert_eq!((s.saturation, s.gamma), (is, 0));
        }
    }

    #[test]
    fn one_store_updates_everywhere() {
        with_store("model", |open| {
            let model = Model::new(Settings::default(), Some(Rc::new(open())));
            assert!(model.remembers());
            let surface = || {
                let shown = Rc::new(RefCell::new(Vec::new()));
                let shows = shown.clone();
                model.listen(move |s| shows.borrow_mut().push(s.output));
                shown
            };
            // The bar, the menu bar and the panel.
            let surfaces = [surface(), surface(), surface()];
            // The menu bar changes the output.
            model.change(|s| s.output = OutputFps::F60);
            for shown in &surfaces {
                assert_eq!(*shown.borrow(), [OutputFps::F120, OutputFps::F60]);
            }
            assert_eq!(model.get().output, OutputFps::F60);
            // It is remembered at once.
            assert_eq!(open().settings(), model.get());
            // The same again is no change.
            model.change(|s| s.output = OutputFps::F60);
            assert!(surfaces.iter().all(|shown| shown.borrow().len() == 2));
        });
    }

    #[test]
    fn a_change_made_by_a_listener_reaches_all() {
        let model = Model::new(Settings::default(), None);
        assert!(!model.remembers());
        let weak = Rc::downgrade(&model);
        model.listen(move |s| {
            if s.always_on_top && s.volume != 0 {
                weak.upgrade().unwrap().change(|s| s.volume = 0);
            }
        });
        let last = Rc::new(RefCell::new(Settings::default()));
        let shows = last.clone();
        model.listen(move |s| *shows.borrow_mut() = s.clone());
        model.change(|s| s.always_on_top = true);
        assert_eq!(*last.borrow(), model.get());
        assert_eq!(
            (last.borrow().volume, last.borrow().always_on_top),
            (0, true)
        );
    }

    #[test]
    fn tested_modes_survive() {
        with_store("tested", |open| {
            assert!(open().tested(None).is_empty());
            let mode = |fps, compressed| CaptureMode {
                width: 2560,
                height: 1440,
                fps,
                fourcc: u32::from_be_bytes(*b"yuvs"),
                compressed,
            };
            let tested = vec![
                (
                    "UVC Camera VendorID_1 ProductID_2".to_owned(),
                    mode(60_000.0 / 1001.0, false),
                ),
                (String::new(), mode(120.0, true)),
            ];
            open().save_tested(None, &tested);
            assert_eq!(open().tested(None), tested);
            assert!(open().tested(Some((3840, 2160, 60))).is_empty());
        });
    }

    /// Before the app preferred modes that need no conversion, it found others, and those are to be tried once more.
    #[test]
    fn a_converted_mode_of_an_older_version_is_forgotten_once() {
        with_store("old modes", |open| {
            let mode = |height, fourcc: &[u8; 4], compressed| CaptureMode {
                width: height * 16 / 9,
                height,
                fps: 60.0,
                fourcc: u32::from_be_bytes(*fourcc),
                compressed,
            };
            let named = |mode| ("Card".to_owned(), mode);
            let converted = named(mode(1080, b"yuvs", false));
            let write = |wanted: Wanted, saved: &(String, CaptureMode)| {
                let saved = [NSString::from_str(&line(&saved.0, &saved.1))];
                let key = found_key(OLD_FOUND, wanted);
                // SAFETY: an array of strings is a property list value.
                unsafe {
                    let saved = NSArray::from_retained_slice(&saved);
                    open().0.setObject_forKey(Some(&saved), &key);
                }
            };
            let wanted = |height| Some((height * 16 / 9, height, 60));
            write(wanted(1080), &converted);
            assert!(open().tested(wanted(1080)).is_empty());
            // These cost no search.
            let direct = named(mode(1440, b"420v", false));
            let decoded = named(mode(2160, b"420v", true));
            for (height, saved) in [(1440, direct), (2160, decoded)] {
                write(wanted(height), &saved);
                assert_eq!(open().tested(wanted(height)), [saved]);
            }
            // It came out best again, so now it stays.
            let best = [converted];
            open().save_tested(wanted(1080), &best);
            assert_eq!(open().tested(wanted(1080)), best);
            let old = found_key(OLD_FOUND, wanted(1080));
            assert!(open().0.objectForKey(&old).is_none());
        });
    }

    #[test]
    fn unreadable_modes_are_left_out() {
        assert_eq!(parse("2560 1440 x 1 false Card"), None);
        assert_eq!(parse("2560 1440"), None);
    }
}
