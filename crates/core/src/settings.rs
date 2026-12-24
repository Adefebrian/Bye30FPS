//! Tuning settings, their presets, and their flat key/value form for storage.

macro_rules! options {
    ($($name:ident { $($variant:ident = $text:literal),+ })+) => {$(
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum $name { $($variant),+ }

        impl $name {
            pub fn as_str(self) -> &'static str {
                match self { $(Self::$variant => $text),+ }
            }

            /// All of them, in the order in which they are offered.
            pub const ALL: &[Self] = &[$(Self::$variant),+];

            pub fn parse(text: &str) -> Option<Self> {
                match text { $($text => Some(Self::$variant),)+ _ => None }
            }
        }
    )+};
}

options! {
    FrameGenMode { Direct = "direct", Smooth = "smooth" }
    OutputFps { F60 = "60", F120 = "120" }
    MotionQuality { Hemat = "hemat", Seimbang = "seimbang", Tinggi = "tinggi" }
    MotionLimit { Rendah = "rendah", Normal = "normal", Tinggi = "tinggi", TanpaBatas = "tanpa_batas" }
    HudProtection { Off = "off", Normal = "normal", Kuat = "kuat" }
    ContentOverride { Auto = "auto", F30 = "30", F40 = "40", F60 = "60", F120 = "120" }
    ColorRange { Auto = "auto", Limited = "limited", Full = "full" }
    Signal {
        Uhd60 = "4k60", Qhd120 = "2k120", Qhd60 = "2k60", Fhd120 = "1080p120", Fhd60 = "1080p60", Auto = "auto"
    }
    Upscale { Off = "off", Cepat = "cepat", Neural = "neural" }
    Aspect { Fit = "fit", Fill = "fill", Pixel = "pixel" }
    Margin { Us100 = "0.1", Us500 = "0.5", Us1000 = "1.0" }
    Preset {
        Kompetitif = "kompetitif", Seimbang = "seimbang", Sinematik = "sinematik",
        OpenWorld = "open_world", Olahraga = "olahraga", Rpg = "rpg",
        Balapan = "balapan", Shooter = "shooter", Fighting = "fighting"
    }
}

impl Upscale {
    /// The one after this. After the last comes the first.
    pub fn next(self) -> Upscale {
        let at = Self::ALL.iter().position(|u| *u == self).unwrap_or(0);
        Self::ALL[(at + 1) % Self::ALL.len()]
    }
}

impl Signal {
    /// Width, height and frames per second. `None` for whatever has the least delay.
    pub fn wanted(self) -> Option<(u32, u32, u32)> {
        match self {
            Signal::Uhd60 => Some((3840, 2160, 60)),
            Signal::Qhd120 => Some((2560, 1440, 120)),
            Signal::Qhd60 => Some((2560, 1440, 60)),
            Signal::Fhd120 => Some((1920, 1080, 120)),
            Signal::Fhd60 => Some((1920, 1080, 60)),
            Signal::Auto => None,
        }
    }
}

/// What a preset sets: mode, frames in the buffer, motion quality, motion limit, HUD protection.
type Tuning = (FrameGenMode, u8, MotionQuality, MotionLimit, HudProtection);

impl Preset {
    /// Measured with `b30-bench games`. What measured no better than the default is the
    /// default. `Tinggi` takes longer than a refresh at 120 Hz, so it needs a frame in the buffer.
    ///
    /// The margin and the stutter guard are in no preset: they depend on this Mac, and on how evenly a game runs.
    fn tuning(self) -> Tuning {
        use FrameGenMode::{Direct, Smooth};
        use {HudProtection as H, MotionLimit as L, MotionQuality as Q};
        match self {
            Preset::Kompetitif => (Direct, 0, Q::Seimbang, L::Normal, H::Normal),
            Preset::Seimbang => (Smooth, 0, Q::Seimbang, L::Normal, H::Normal),
            Preset::Sinematik => (Smooth, 1, Q::Tinggi, L::Normal, H::Normal),
            Preset::OpenWorld => (Smooth, 0, Q::Seimbang, L::TanpaBatas, H::Kuat),
            Preset::Olahraga => (Smooth, 0, Q::Seimbang, L::Tinggi, H::Kuat),
            Preset::Rpg => (Smooth, 1, Q::Tinggi, L::Normal, H::Kuat),
            Preset::Balapan => (Smooth, 0, Q::Seimbang, L::TanpaBatas, H::Kuat),
            Preset::Shooter => (Direct, 0, Q::Seimbang, L::Normal, H::Normal),
            Preset::Fighting => (Direct, 0, Q::Seimbang, L::Normal, H::Normal),
        }
    }
}

impl Margin {
    pub fn ns(self) -> u64 {
        match self {
            Margin::Us100 => 100_000,
            Margin::Us500 => 500_000,
            Margin::Us1000 => 1_000_000,
        }
    }
}

/// A group of settings that is put back to its defaults as one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Section {
    FrameGen,
    Picture,
    Latency,
    Input,
    Audio,
    View,
}

impl Section {
    pub const ALL: [Section; 6] = [
        Section::FrameGen,
        Section::Picture,
        Section::Latency,
        Section::Input,
        Section::Audio,
        Section::View,
    ];
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Settings {
    /// The preset that was chosen last. Several have the same values, so those cannot tell. What is in use is
    /// [`Settings::preset`].
    pub chosen: Preset,
    pub mode: FrameGenMode,
    pub output: OutputFps,
    pub quality: MotionQuality,
    pub limit: MotionLimit,
    pub hud: HudProtection,
    pub content: ContentOverride,
    pub range: ColorRange,
    pub aspect: Aspect,
    /// Picture sliders, -100..=100, 0 is neutral.
    pub brightness: i8,
    pub contrast: i8,
    pub saturation: i8,
    pub gamma: i8,
    /// How much the picture is sharpened, 0..=100.
    pub sharpness: u8,
    /// How a picture smaller than the screen is enlarged.
    pub upscale: Upscale,
    /// Spare frames buffered, 0..=2.
    pub reserve: u8,
    /// Fill the gap when the game drops a frame, for half a content frame of extra delay.
    pub stutter_guard: bool,
    /// Whether images change between two refreshes of the display. Without it they are seen sooner, and a line can tear
    /// through them. Only Direct goes without, see [`Settings::is_synced`].
    pub screen_sync: bool,
    /// Kept free for generated images that take longer than usual.
    pub margin: Margin,
    pub auto_degrade: bool,
    /// ID and choice of the device to use, with a tab in between: `DeviceInfo::id` and `DeviceInfo::choice`. Empty
    /// for the first capture card.
    pub device: String,
    /// Devices that are not known to be capture cards, and that the user said are: `DeviceInfo::choice`, so model and
    /// name. Their sound belongs to it, and it may be that of a microphone, so nothing but the user's word for this very
    /// device may add one.
    pub video_devices: Vec<String>,
    /// Those that the user said are none, so that there is no need to ask again. They can still be chosen by hand.
    pub refused_devices: Vec<String>,
    /// Size and rate that are tried first in Direct. Others only if the device cannot do that.
    pub signal: Signal,
    /// The same in Smooth, where images are generated: at more pixels than this they take too long.
    pub signal_smooth: Signal,
    /// Exactly how the device is to send, as `CaptureMode::to_text` writes it. Empty to go by [`Settings::signal_now`].
    pub capture_mode: String,
    /// 0..=100. There is no other way to silence the app.
    pub volume: u8,
    /// -50..=150.
    pub audio_offset_ms: i16,
    /// The ID of the device to play sound on. Empty for the one that the system uses.
    pub audio_output: String,
    pub stats: bool,
    pub always_on_top: bool,
    /// Seconds before the on-screen controls hide, 1..=10.
    pub controls_hide_s: u8,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            chosen: Preset::Seimbang,
            mode: FrameGenMode::Smooth,
            output: OutputFps::F120,
            quality: MotionQuality::Seimbang,
            limit: MotionLimit::Normal,
            hud: HudProtection::Normal,
            content: ContentOverride::Auto,
            range: ColorRange::Auto,
            aspect: Aspect::Fit,
            brightness: 0,
            contrast: 0,
            saturation: 0,
            gamma: 0,
            sharpness: 50,
            upscale: Upscale::Off,
            reserve: 0,
            stutter_guard: false,
            screen_sync: true,
            margin: Margin::Us100,
            auto_degrade: true,
            device: String::new(),
            video_devices: Vec::new(),
            refused_devices: Vec::new(),
            capture_mode: String::new(),
            signal: Signal::Uhd60,
            signal_smooth: Signal::Fhd60,
            volume: 100,
            audio_offset_ms: 0,
            audio_output: String::new(),
            stats: true,
            always_on_top: false,
            controls_hide_s: 2,
        }
    }
}

impl Settings {
    /// Keys that only older versions wrote. [`Settings::from_pairs`] knows what to make of them, and they are to be
    /// deleted when the settings are written anew.
    pub const OLD_KEYS: [&str; 4] = ["muted", "sound_devices", "quiet_devices", "native_120"];

    /// Whether images wait for a refresh of the display. In Smooth always, for they are only even that way.
    pub fn is_synced(&self) -> bool {
        self.screen_sync || self.mode != FrameGenMode::Direct
    }

    /// Size and rate for the mode in use. Direct and Smooth each keep their own.
    pub fn signal_now(&self) -> Signal {
        match self.mode {
            FrameGenMode::Smooth => self.signal_smooth,
            _ => self.signal,
        }
    }

    /// For the mode in use. An exact choice of how the device sends would go before it, so that one ends.
    pub fn choose_signal(&mut self, signal: Signal) {
        match self.mode {
            FrameGenMode::Smooth => self.signal_smooth = signal,
            _ => self.signal = signal,
        }
        self.capture_mode.clear();
    }

    /// The preset in use. `None` once one of the values it sets has been changed.
    pub fn preset(&self) -> Option<Preset> {
        self.is_as(self.chosen).then_some(self.chosen)
    }

    fn is_as(&self, p: Preset) -> bool {
        let mut applied = self.clone();
        applied.apply_preset(p);
        applied.chosen = self.chosen;
        applied == *self
    }

    /// Sets what [`Preset::tuning`] says, and remembers the name. In Smooth the rate of the game is found out too: with a wrong
    /// one by hand nothing is generated, or images come at the wrong moments.
    pub fn apply_preset(&mut self, p: Preset) {
        self.chosen = p;
        (self.mode, self.reserve, self.quality, self.limit, self.hud) = p.tuning();
        if self.mode == FrameGenMode::Smooth {
            self.content = ContentOverride::Auto;
        }
    }

    /// Puts the settings of one group back to their defaults.
    pub fn reset(&mut self, section: Section) {
        let base = Self::default();
        match section {
            Section::FrameGen => {
                self.chosen = base.chosen;
                self.mode = base.mode;
                self.output = base.output;
                self.quality = base.quality;
                self.limit = base.limit;
                self.hud = base.hud;
                self.content = base.content;
            }
            Section::Picture => {
                self.brightness = base.brightness;
                self.contrast = base.contrast;
                self.saturation = base.saturation;
                self.gamma = base.gamma;
                self.sharpness = base.sharpness;
                self.upscale = base.upscale;
                self.range = base.range;
                self.aspect = base.aspect;
            }
            Section::Latency => {
                self.reserve = base.reserve;
                self.stutter_guard = base.stutter_guard;
                self.screen_sync = base.screen_sync;
                self.margin = base.margin;
                self.auto_degrade = base.auto_degrade;
            }
            Section::Input => {
                self.device = base.device;
                self.video_devices = base.video_devices;
                self.refused_devices = base.refused_devices;
                self.capture_mode = base.capture_mode;
                self.signal = base.signal;
                self.signal_smooth = base.signal_smooth;
            }
            Section::Audio => {
                self.audio_output = base.audio_output;
                self.volume = base.volume;
                self.audio_offset_ms = base.audio_offset_ms;
            }
            Section::View => {
                self.stats = base.stats;
                self.always_on_top = base.always_on_top;
                self.controls_hide_s = base.controls_hide_s;
            }
        }
    }

    /// For storage. Without a model a device cannot be told from others next time, so nothing about it is in there:
    /// what the user said about it counts until the app quits.
    pub fn to_pairs(&self) -> Vec<(&'static str, String)> {
        vec![
            ("preset", self.chosen.as_str().into()),
            ("mode", self.mode.as_str().into()),
            ("output", self.output.as_str().into()),
            ("quality", self.quality.as_str().into()),
            ("limit", self.limit.as_str().into()),
            ("hud", self.hud.as_str().into()),
            ("content", self.content.as_str().into()),
            ("range", self.range.as_str().into()),
            ("aspect", self.aspect.as_str().into()),
            ("brightness", self.brightness.to_string()),
            ("contrast", self.contrast.to_string()),
            ("saturation", self.saturation.to_string()),
            ("gamma", self.gamma.to_string()),
            ("sharpness", self.sharpness.to_string()),
            ("upscale", self.upscale.as_str().to_owned()),
            ("reserve", self.reserve.to_string()),
            ("stutter_guard", self.stutter_guard.to_string()),
            ("screen_sync", self.screen_sync.to_string()),
            ("margin", self.margin.as_str().into()),
            ("auto_degrade", self.auto_degrade.to_string()),
            ("device", known_device(&self.device).to_owned()),
            ("video_devices", known(&self.video_devices)),
            ("refused_devices", known(&self.refused_devices)),
            ("capture_mode", self.capture_mode.clone()),
            ("signal", self.signal.as_str().into()),
            ("signal_smooth", self.signal_smooth.as_str().into()),
            ("volume", self.volume.to_string()),
            ("audio_offset_ms", self.audio_offset_ms.to_string()),
            ("audio_output", self.audio_output.clone()),
            ("stats", self.stats.to_string()),
            ("always_on_top", self.always_on_top.to_string()),
            ("controls_hide_s", self.controls_hide_s.to_string()),
        ]
    }

    /// Starts from the defaults. Unknown keys and unreadable values are
    /// ignored; out of range numbers are clamped. Without a preset it is the first one with these values.
    pub fn from_pairs<'a>(it: impl Iterator<Item = (&'a str, &'a str)>) -> Settings {
        let mut s = Self::default();
        let mut chosen = None;
        let mut quiet = Vec::new();
        let (mut signal, mut prefers_120) = (None, false);
        for (key, v) in it {
            match key {
                "preset" => chosen = Preset::parse(v),
                "mode" => set(&mut s.mode, FrameGenMode::parse(v)),
                "output" => set(&mut s.output, OutputFps::parse(v)),
                "quality" => set(&mut s.quality, MotionQuality::parse(v)),
                "limit" => set(&mut s.limit, MotionLimit::parse(v)),
                "hud" => set(&mut s.hud, HudProtection::parse(v)),
                "content" => set(&mut s.content, ContentOverride::parse(v)),
                "range" => set(&mut s.range, ColorRange::parse(v)),
                "aspect" => set(&mut s.aspect, Aspect::parse(v)),
                "brightness" => set(&mut s.brightness, number(v, -100, 100)),
                "contrast" => set(&mut s.contrast, number(v, -100, 100)),
                "saturation" => set(&mut s.saturation, number(v, -100, 100)),
                "gamma" => set(&mut s.gamma, number(v, -100, 100)),
                "sharpness" => set(&mut s.sharpness, number(v, 0, 100)),
                // "auto" of older versions did what Off does.
                "upscale" => set(&mut s.upscale, Upscale::parse(v)),
                "reserve" => set(&mut s.reserve, number(v, 0, 2)),
                "stutter_guard" => set(&mut s.stutter_guard, v.parse().ok()),
                "screen_sync" => set(&mut s.screen_sync, v.parse().ok()),
                "margin" => set(&mut s.margin, Margin::parse(v)),
                "device" => s.device = known_device(v).to_owned(),
                "video_devices" => s.video_devices = lines(v),
                "refused_devices" => s.refused_devices = lines(v),
                "capture_mode" => s.capture_mode = v.to_owned(),
                "signal" => signal = Signal::parse(v),
                // "Utamakan 1080p 120 fps", before there was a choice of signals.
                "native_120" => prefers_120 = v == "true",
                "signal_smooth" => set(&mut s.signal_smooth, Signal::parse(v)),
                "auto_degrade" => set(&mut s.auto_degrade, v.parse().ok()),
                "volume" => set(&mut s.volume, number(v, 0, 100)),
                "audio_offset_ms" => set(&mut s.audio_offset_ms, number(v, -50, 150)),
                "audio_output" => s.audio_output = v.to_owned(),
                "quiet_devices" => quiet = lines(v),
                "stats" => set(&mut s.stats, v.parse().ok()),
                "always_on_top" => set(&mut s.always_on_top, v.parse().ok()),
                "controls_hide_s" => set(&mut s.controls_hide_s, number(v, 1, 10)),
                _ => {}
            }
        }
        set(
            &mut s.signal,
            signal.or(prefers_120.then_some(Signal::Fhd120)),
        );
        // An older version could open a device for its picture only. That is another answer than the one of today.
        s.video_devices.retain(|d| !quiet.contains(d));
        if let Some((_, choice)) = s.device.split_once('\t')
            && quiet.iter().any(|d| d == choice)
        {
            s.device.clear();
        }
        let same = || Preset::ALL.iter().copied().find(|&p| s.is_as(p));
        s.chosen = chosen.or_else(same).unwrap_or(s.chosen);
        s
    }
}

/// Whether a device, as "model\tname", can be told from others the next time.
fn has_model(choice: &str) -> bool {
    !choice.starts_with('\t')
}

/// The same for one that was chosen by hand, which has its ID before that.
fn known_device(device: &str) -> &str {
    let choice = device.split_once('\t').map(|(_, choice)| choice);
    if choice.is_none_or(has_model) {
        device
    } else {
        ""
    }
}

/// One per line, only those with a model.
fn known(choices: &[String]) -> String {
    let known = choices.iter().map(String::as_str).filter(|c| has_model(c));
    known.collect::<Vec<_>>().join("\n")
}

fn lines(text: &str) -> Vec<String> {
    let known = text.lines().filter(|c| has_model(c));
    known.map(str::to_owned).collect()
}

fn set<T>(field: &mut T, value: Option<T>) {
    if let Some(value) = value {
        *field = value;
    }
}

fn number<T: TryFrom<i64>>(text: &str, min: i64, max: i64) -> Option<T> {
    let n = text.parse::<i64>().ok()?;
    T::try_from(n.clamp(min, max)).ok()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::field_reassign_with_default)] // tests edit one setting, as the UI does
    use super::*;

    fn from(s: &Settings) -> Settings {
        let pairs = s.to_pairs();
        Settings::from_pairs(pairs.iter().map(|(k, v)| (*k, v.as_str())))
    }

    #[test]
    fn defaults() {
        let s = Settings::default();
        assert_eq!(
            (
                s.mode,
                s.output,
                s.reserve,
                s.audio_offset_ms,
                s.controls_hide_s
            ),
            (FrameGenMode::Smooth, OutputFps::F120, 0, 0, 2)
        );
        assert_eq!(s.preset(), Some(Preset::Seimbang));
    }

    #[test]
    fn remaining_defaults() {
        let s = Settings::default();
        assert_eq!(
            (s.quality, s.limit, s.hud, s.content, s.range, s.aspect),
            (
                MotionQuality::Seimbang,
                MotionLimit::Normal,
                HudProtection::Normal,
                ContentOverride::Auto,
                ColorRange::Auto,
                Aspect::Fit
            )
        );
        assert_eq!(
            (s.brightness, s.contrast, s.saturation, s.gamma),
            (0, 0, 0, 0)
        );
        assert_eq!(
            (s.volume, s.stats, s.always_on_top, s.auto_degrade),
            (100, true, false, true)
        );
        assert!(!s.stutter_guard);
        assert!(s.screen_sync);
    }

    #[test]
    fn editing_makes_custom() {
        // Everything that a preset sets.
        let edits: [fn(&mut Settings); 6] = [
            |s| s.mode = FrameGenMode::Direct,
            |s| s.reserve = 2,
            |s| s.quality = MotionQuality::Hemat,
            |s| s.limit = MotionLimit::Rendah,
            |s| s.hud = HudProtection::Off,
            |s| s.content = ContentOverride::F60,
        ];
        for edit in edits {
            let mut s = Settings::default();
            s.apply_preset(Preset::OpenWorld);
            let before = s.clone();
            edit(&mut s);
            assert_eq!(s.preset(), None);
            // Back as it was, it is the preset again.
            (s.mode, s.reserve, s.quality) = (before.mode, before.reserve, before.quality);
            (s.limit, s.hud, s.content) = (before.limit, before.hud, before.content);
            assert_eq!(s.preset(), Some(Preset::OpenWorld));
        }
    }

    #[test]
    fn volume_does_not_make_custom() {
        let mut s = Settings::default();
        s.volume = 10;
        assert_eq!(s.preset(), Some(Preset::Seimbang));
    }

    #[test]
    fn presets_leave_everything_else_alone() {
        for &p in Preset::ALL {
            let mut s = all_changed();
            s.apply_preset(p);
            assert_eq!(s.preset(), Some(p));
            let mut sets = vec!["preset", "mode", "reserve", "quality", "limit", "hud"];
            if s.mode == FrameGenMode::Smooth {
                sets.push("content");
            }
            for ((key, now), (_, before)) in s.to_pairs().into_iter().zip(all_changed().to_pairs())
            {
                assert!(now == before || sets.contains(&key), "{p:?} sets {key}");
            }
        }
    }

    /// With 120 by hand, which was meant as a wish, no preset made Smooth generate anything.
    #[test]
    fn a_smooth_preset_finds_the_rate_of_the_game_out() {
        for &p in Preset::ALL {
            let mut s = Settings::default();
            s.content = ContentOverride::F120;
            s.apply_preset(p);
            let auto = s.content == ContentOverride::Auto;
            assert_eq!(auto, s.mode == FrameGenMode::Smooth, "{p:?}");
        }
    }

    #[test]
    fn what_presets_set() {
        use FrameGenMode::*;
        let of = |p| {
            let mut s = Settings::default();
            s.apply_preset(p);
            (s.mode, s.reserve, s.quality, s.limit, s.hud)
        };
        use {HudProtection as H, MotionLimit as L, MotionQuality as Q};
        let direct = (Direct, 0, Q::Seimbang, L::Normal, H::Normal);
        for p in [Preset::Kompetitif, Preset::Shooter, Preset::Fighting] {
            assert_eq!(of(p), direct, "{p:?}");
        }
        assert_eq!(
            of(Preset::Seimbang),
            (Smooth, 0, Q::Seimbang, L::Normal, H::Normal)
        );
        for &p in Preset::ALL {
            let (_, reserve, quality, ..) = of(p);
            // It takes longer than one refresh at 120 Hz.
            assert!(quality != Q::Tinggi || reserve > 0, "{p:?}");
        }
    }

    #[test]
    fn the_chosen_name_is_remembered_also_among_equals() {
        let mut s = Settings::default();
        for p in [Preset::Shooter, Preset::Fighting, Preset::Kompetitif] {
            s.apply_preset(p);
            assert_eq!(from(&s).preset(), Some(p));
        }
    }

    #[test]
    fn settings_from_before_presets_had_names_still_load() {
        let of = |pairs: &[(&str, &str)]| Settings::from_pairs(pairs.iter().copied()).preset();
        assert_eq!(of(&[]), Some(Preset::Seimbang));
        assert_eq!(
            of(&[("mode", "direct"), ("output", "60")]),
            Some(Preset::Kompetitif)
        );
        let sinematik = [("reserve", "1"), ("quality", "tinggi")];
        assert_eq!(of(&sinematik), Some(Preset::Sinematik));
        // Images at a strength of 40 were 40 % image and 60 % the frame before, so everything was seen twice. Nothing is
        // left to set it back with, so it does not count any more.
        assert_eq!(of(&[("strength", "40")]), Some(Preset::Seimbang));
        // From a later version.
        assert_eq!(of(&[("preset", "puzzle")]), Some(Preset::Seimbang));
    }

    #[test]
    fn round_trip() {
        let mut s = Settings::default();
        s.apply_preset(Preset::Kompetitif);
        s.gamma = -20;
        assert_eq!(from(&s), s);
    }

    #[test]
    fn reset_section_only_touches_section() {
        let (changed, base) = (all_changed(), Settings::default());
        let keys = |a: &Settings, b: &Settings| -> Vec<&'static str> {
            let pairs = a.to_pairs().into_iter().zip(b.to_pairs());
            pairs.filter(|(a, b)| a != b).map(|(a, _)| a.0).collect()
        };
        let mut seen: Vec<&'static str> = Vec::new();
        for section in Section::ALL {
            let mut s = changed.clone();
            s.reset(section);
            let touched = keys(&s, &changed);
            assert!(!touched.is_empty(), "{section:?}");
            // Back to the default, all that it touched.
            let left = keys(&s, &base);
            assert!(touched.iter().all(|key| !left.contains(key)), "{section:?}");
            // Nothing belongs to two sections.
            assert!(touched.iter().all(|key| !seen.contains(key)), "{section:?}");
            seen.extend(touched);
        }
        // And nothing to none.
        assert_eq!(seen.len(), changed.to_pairs().len());
    }

    #[test]
    fn reset_input_withdraws_what_was_allowed() {
        let list =
            |names: &[&str]| -> Vec<String> { names.iter().map(|n| (*n).to_owned()).collect() };
        let mut s = Settings {
            device: "0x1\tModel\tBy hand".to_owned(),
            video_devices: list(&["Model\tAllowed"]),
            refused_devices: list(&["Model\tRefused"]),
            ..Settings::default()
        };
        s.reset(Section::Input);
        assert!(s.video_devices.is_empty() && s.refused_devices.is_empty());
    }

    #[test]
    fn a_device_without_a_model_is_not_remembered() {
        let named = |lead: &str| vec![format!("{lead}\tUSB Video")];
        let s = Settings {
            device: "0x1\t\tUSB Video".to_owned(),
            video_devices: [named(""), named("Model")].concat(),
            refused_devices: named(""),
            ..Settings::default()
        };
        let kept = Settings {
            video_devices: named("Model"),
            ..Settings::default()
        };
        assert_eq!(from(&s), kept);
    }

    #[test]
    fn a_saved_device_without_a_model_is_not_honoured() {
        // As an earlier build wrote them.
        let lists = ["video_devices", "refused_devices"];
        let mut pairs = lists
            .map(|key| (key, "\tUSB Video\nModel\tUSB Video"))
            .to_vec();
        pairs.push(("device", "0x1\t\tUSB Video"));
        let s = Settings::from_pairs(pairs.into_iter());
        let kept = vec!["Model\tUSB Video".to_owned()];
        assert_eq!(s.device, "");
        for list in [&s.video_devices, &s.refused_devices] {
            assert_eq!(*list, kept);
        }
        let s = Settings::from_pairs([("device", "0x1\tModel\tUSB Video")].into_iter());
        assert_eq!(s.device, "0x1\tModel\tUSB Video");
    }

    #[test]
    fn what_an_older_version_silenced_is_heard() {
        let old = [("volume", "60"), ("muted", "true")];
        let s = Settings::from_pairs(old.into_iter());
        let want = Settings {
            volume: 60,
            ..Settings::default()
        };
        assert_eq!(s, want);
        assert!(s.to_pairs().iter().all(|(key, _)| *key != "muted"));
    }

    #[test]
    fn the_automatic_upscale_of_older_versions_is_off() {
        let upscale = |v| Settings::from_pairs([("upscale", v)].into_iter()).upscale;
        assert_eq!(upscale("auto"), Upscale::Off);
        assert_eq!(upscale("cepat"), Upscale::Cepat);
        assert_eq!(Settings::default().upscale, Upscale::Off);
        let mut s = Settings::default();
        for preset in Preset::ALL {
            s.apply_preset(*preset);
            assert_eq!(s.upscale, Upscale::Off);
        }
        let steps = [Upscale::Cepat, Upscale::Neural, Upscale::Off];
        assert_eq!(
            Upscale::ALL.iter().map(|u| u.next()).collect::<Vec<_>>(),
            steps
        );
    }

    #[test]
    fn the_old_wish_for_120_fps_still_counts() {
        let signal = |pairs: &[(&str, &str)]| Settings::from_pairs(pairs.iter().copied()).signal;
        assert_eq!(signal(&[("native_120", "true")]), Signal::Fhd120);
        assert_eq!(signal(&[("native_120", "false")]), Signal::Uhd60);
        // What was chosen since then wins, in any order.
        for pairs in [
            [("native_120", "true"), ("signal", "2k60")],
            [("signal", "2k60"), ("native_120", "true")],
        ] {
            assert_eq!(signal(&pairs), Signal::Qhd60);
        }
    }

    #[test]
    fn a_device_that_was_not_to_be_heard_is_asked_about_again() {
        // The answer was only to its picture, and now its sound comes with it.
        let old = [
            ("quiet_devices", "Model\tA"),
            ("video_devices", "Model\tA\nModel\tB"),
            ("sound_devices", "Model\tB"),
            ("device", "0x1\tModel\tA"),
        ];
        let s = Settings::from_pairs(old.into_iter());
        assert_eq!(
            (s.video_devices, s.device),
            (vec!["Model\tB".to_owned()], String::new())
        );
    }

    #[test]
    fn margins() {
        let ns: Vec<_> = Margin::ALL.iter().map(|m| m.ns()).collect();
        assert_eq!(ns, [100_000, 500_000, 1_000_000]);
        assert_eq!(Settings::default().margin, Margin::Us100);
    }

    #[test]
    fn round_trip_every_field_changed() {
        let s = all_changed();
        assert_eq!(from(&s), s);
    }

    fn all_changed() -> Settings {
        Settings {
            chosen: Preset::Fighting,
            mode: FrameGenMode::Direct,
            output: OutputFps::F60,
            quality: MotionQuality::Hemat,
            limit: MotionLimit::TanpaBatas,
            hud: HudProtection::Kuat,
            content: ContentOverride::F40,
            range: ColorRange::Limited,
            aspect: Aspect::Pixel,
            brightness: -100,
            contrast: 100,
            saturation: 33,
            gamma: -7,
            sharpness: 35,
            upscale: Upscale::Neural,
            reserve: 2,
            stutter_guard: true,
            screen_sync: false,
            margin: Margin::Us1000,
            auto_degrade: false,
            device: "0x1\tModel 1\tName".to_owned(),
            video_devices: vec!["Model 1\tName".to_owned()],
            refused_devices: vec!["Model 4\tD".to_owned()],
            capture_mode: "1920 1080 60 1 false".to_owned(),
            signal: Signal::Fhd120,
            signal_smooth: Signal::Qhd60,
            volume: 0,
            audio_offset_ms: 150,
            audio_output: "BuiltInSpeakerDevice".to_owned(),
            stats: false,
            always_on_top: true,
            controls_hide_s: 10,
        }
    }

    #[test]
    fn only_direct_goes_without_waiting_for_the_screen() {
        let synced = |mode, screen_sync| {
            let s = Settings {
                mode,
                screen_sync,
                ..Settings::default()
            };
            s.is_synced()
        };
        assert!(synced(FrameGenMode::Direct, true) && synced(FrameGenMode::Smooth, false));
        assert!(!synced(FrameGenMode::Direct, false));
    }

    #[test]
    fn bad_values_fall_back_or_clamp() {
        let s = Settings::from_pairs(
            [
                ("sharpness", "900"),
                ("mode", "xyz"),
                ("audio_offset_ms", "-999"),
            ]
            .into_iter(),
        );
        assert_eq!(
            (s.sharpness, s.mode, s.audio_offset_ms),
            (100, FrameGenMode::Smooth, -50)
        );
    }

    #[test]
    fn every_range_is_clamped() {
        let s = Settings::from_pairs(
            [
                ("brightness", "-500"),
                ("gamma", "500"),
                ("reserve", "9"),
                ("controls_hide_s", "0"),
                ("audio_offset_ms", "999"),
                ("volume", "-1"),
                ("contrast", ""),
                ("unknown", "1"),
            ]
            .into_iter(),
        );
        assert_eq!(
            (s.brightness, s.gamma, s.reserve, s.controls_hide_s),
            (-100, 100, 2, 1)
        );
        assert_eq!((s.audio_offset_ms, s.volume, s.contrast), (150, 0, 0));
    }
}
