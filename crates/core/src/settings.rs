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
    ScreenSync { Auto = "auto", Hidup = "hidup", Mati = "mati" }
    Response { Auto = "auto", Off = "off", Ringan = "ringan", Kuat = "kuat" }
    Glow { Off = "off", Lembut = "lembut", Kuat = "kuat" }
    Aspect { Fit = "fit", Fill = "fill", Pixel = "pixel" }
    Margin { Us100 = "0.1", Us500 = "0.5", Us1000 = "1.0" }
    Preset {
        OpenWorld = "open_world", Rpg = "rpg", Balapan = "balapan",
        Olahraga = "olahraga", Shooter = "shooter", Fighting = "fighting"
    }
}

impl Upscale {
    /// The one after this. After the last comes the first.
    pub fn next(self) -> Upscale {
        let at = Self::ALL.iter().position(|u| *u == self).unwrap_or(0);
        Self::ALL[(at + 1) % Self::ALL.len()]
    }
}

impl Glow {
    /// The one after this. After the last comes the first.
    pub fn next(self) -> Glow {
        let at = Self::ALL.iter().position(|g| *g == self).unwrap_or(0);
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

/// What a preset sets. All else is the user's: colours, sound, sync, and what depends on the Mac and the card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tuning {
    pub mode: FrameGenMode,
    /// For this mode only. The other one keeps its own.
    pub signal: Signal,
    pub upscale: Upscale,
    pub limit: MotionLimit,
    pub glow: Glow,
    /// These three are only for Macs without Apple's engine, which has one quality, keeps text by itself, and is in time.
    pub quality: MotionQuality,
    pub hud: HudProtection,
    pub reserve: u8,
}

impl Preset {
    /// Each differs from every other in something that can be seen or felt on every Mac, see
    /// `every_preset_does_something_of_its_own` in the app.
    ///
    /// Smooth is for games at 30 fps; one that has 60 of its own goes through it without delay. What came of the other values is
    /// measured with `b30-bench games`. `Tinggi` takes longer than a refresh at 120 Hz, so it needs a
    /// frame in the buffer.
    pub fn tuning(self) -> Tuning {
        let smooth = Tuning {
            mode: FrameGenMode::Smooth,
            signal: Signal::Uhd60,
            // Rests at 4K, where nothing is to be enlarged, and is there once a smaller signal is chosen.
            upscale: Upscale::Neural,
            limit: MotionLimit::TanpaBatas,
            glow: Glow::Off,
            quality: MotionQuality::Seimbang,
            hud: HudProtection::Kuat,
            reserve: 0,
        };
        // Nothing here waits: AI would hold every frame back.
        let direct = Tuning {
            mode: FrameGenMode::Direct,
            upscale: Upscale::Cepat,
            limit: MotionLimit::Normal,
            hud: HudProtection::Normal,
            ..smooth
        };
        match self {
            Preset::OpenWorld => smooth,
            // Slow cameras: what moves too fast to be generated well stays as it is.
            Preset::Rpg => Tuning {
                limit: MotionLimit::Normal,
                glow: Glow::Lembut,
                quality: MotionQuality::Tinggi,
                reserve: 1,
                ..smooth
            },
            // The card sends the small signal about 12 ms sooner, and AI makes up for the size.
            Preset::Balapan => Tuning {
                signal: Signal::Fhd60,
                ..smooth
            },
            Preset::Olahraga => direct,
            Preset::Shooter => Tuning {
                signal: Signal::Fhd120,
                ..direct
            },
            Preset::Fighting => Tuning {
                signal: Signal::Fhd60,
                ..direct
            },
        }
    }

    /// Names that only older versions wrote.
    fn from_older(text: &str) -> Option<Preset> {
        match text {
            "kompetitif" => Some(Preset::Shooter),
            "seimbang" => Some(Preset::OpenWorld),
            "sinematik" => Some(Preset::Rpg),
            _ => None,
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
    /// How much of what `upscale` adds is used, or without it how far the filter of the window sharpens, 0..=100.
    pub sharpness: u8,
    /// How a picture smaller than the screen is enlarged. `Neural` is "AI", whatever network that is in this version.
    pub upscale: Upscale,
    /// How far the slow pixels of the display are pushed when the picture changes.
    pub response: Response,
    /// How far lamps, the sun and glints go above white, on a display that can show that.
    pub glow: Glow,
    /// Spare frames buffered, 0..=2.
    pub reserve: u8,
    /// Fill the gap when the game drops a frame, for half a content frame of extra delay.
    pub stutter_guard: bool,
    /// Whether images change between two refreshes of the display. Without it they are seen sooner, and a line can tear
    /// through them. Auto goes without for as long as they are seen whole. Only Direct does, see [`Settings::sync`].
    pub screen_sync: ScreenSync,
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
            chosen: Preset::OpenWorld,
            mode: FrameGenMode::Smooth,
            output: OutputFps::F120,
            quality: MotionQuality::Seimbang,
            limit: MotionLimit::TanpaBatas,
            hud: HudProtection::Kuat,
            content: ContentOverride::Auto,
            range: ColorRange::Auto,
            aspect: Aspect::Fit,
            brightness: 0,
            contrast: 0,
            saturation: 0,
            gamma: 0,
            sharpness: 100,
            upscale: Upscale::Neural,
            response: Response::Auto,
            glow: Glow::Off,
            reserve: 0,
            stutter_guard: false,
            screen_sync: ScreenSync::Auto,
            margin: Margin::Us100,
            auto_degrade: true,
            device: String::new(),
            video_devices: Vec::new(),
            refused_devices: Vec::new(),
            capture_mode: String::new(),
            signal: Signal::Uhd60,
            signal_smooth: Signal::Uhd60,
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
    pub fn sync(&self) -> ScreenSync {
        match self.mode {
            FrameGenMode::Direct => self.screen_sync,
            FrameGenMode::Smooth => ScreenSync::Hidup,
        }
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

    /// The preset that was chosen last, although some of what it sets may have been changed since.
    pub fn chosen_preset(&self) -> Preset {
        self.chosen
    }

    /// Sets what [`Preset::tuning`] says, and remembers the name. In Smooth the rate of the game is found out too: with a wrong
    /// one by hand nothing is generated, or images come at the wrong moments.
    pub fn apply_preset(&mut self, p: Preset) {
        let tuning = p.tuning();
        self.chosen = p;
        (self.mode, self.upscale, self.limit) = (tuning.mode, tuning.upscale, tuning.limit);
        (self.quality, self.hud) = (tuning.quality, tuning.hud);
        (self.reserve, self.glow) = (tuning.reserve, tuning.glow);
        self.choose_signal(tuning.signal);
        // 60 only ever takes images away.
        self.output = OutputFps::F120;
        if self.mode == FrameGenMode::Smooth {
            self.content = ContentOverride::Auto;
        }
    }

    /// Puts the settings of one group back to what they are with the chosen preset, or to their defaults where it says nothing
    /// about them. The preset stays: somebody with one for shooters does not want another game by resetting the sound.
    pub fn reset(&mut self, section: Section) {
        let mut base = Self::default();
        base.apply_preset(self.chosen);
        match section {
            Section::FrameGen => {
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
                self.response = base.response;
                self.glow = base.glow;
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
            ("response", self.response.as_str().into()),
            ("glow", self.glow.as_str().into()),
            ("reserve", self.reserve.to_string()),
            ("stutter_guard", self.stutter_guard.to_string()),
            ("screen_sync", self.screen_sync.as_str().into()),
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
                "preset" => chosen = Preset::parse(v).or_else(|| Preset::from_older(v)),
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
                "response" => set(&mut s.response, Response::parse(v)),
                "glow" => set(&mut s.glow, Glow::parse(v)),
                "reserve" => set(&mut s.reserve, number(v, 0, 2)),
                "stutter_guard" => set(&mut s.stutter_guard, v.parse().ok()),
                // It was only on or off in older versions. On was the default, so nobody chose it.
                "screen_sync" => {
                    let off = (v == "false").then_some(ScreenSync::Mati);
                    set(&mut s.screen_sync, ScreenSync::parse(v).or(off));
                }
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
        assert_eq!(s.preset(), Some(Preset::OpenWorld));
    }

    #[test]
    fn remaining_defaults() {
        let s = Settings::default();
        assert_eq!(
            (s.quality, s.limit, s.hud, s.content, s.range, s.aspect),
            (
                MotionQuality::Seimbang,
                MotionLimit::TanpaBatas,
                HudProtection::Kuat,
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
        assert_eq!(s.screen_sync, ScreenSync::Auto);
    }

    #[test]
    fn editing_makes_custom() {
        // Everything that a preset sets.
        let edits: [fn(&mut Settings); 11] = [
            |s| s.mode = FrameGenMode::Direct,
            |s| s.output = OutputFps::F60,
            |s| s.reserve = 2,
            |s| s.quality = MotionQuality::Hemat,
            |s| s.limit = MotionLimit::Rendah,
            |s| s.hud = HudProtection::Off,
            |s| s.content = ContentOverride::F60,
            |s| s.upscale = Upscale::Off,
            |s| s.glow = Glow::Kuat,
            |s| s.choose_signal(Signal::Qhd60),
            |s| s.capture_mode = "1920 1080 60 1 false".to_owned(),
        ];
        for edit in edits {
            let mut s = Settings::default();
            s.apply_preset(Preset::OpenWorld);
            let before = s.clone();
            edit(&mut s);
            assert_eq!(s.preset(), None);
            assert_eq!(s.chosen_preset(), Preset::OpenWorld);
            // Chosen once more, it is as it was.
            s.apply_preset(Preset::OpenWorld);
            assert_eq!(s, before);
        }
    }

    #[test]
    fn volume_does_not_make_custom() {
        let mut s = Settings::default();
        s.volume = 10;
        assert_eq!(s.preset(), Some(Preset::OpenWorld));
    }

    #[test]
    fn presets_leave_everything_else_alone() {
        for &p in Preset::ALL {
            let mut s = all_changed();
            s.apply_preset(p);
            assert_eq!(s.preset(), Some(p));
            let mut sets = vec!["preset", "mode", "reserve", "quality", "limit", "hud"];
            sets.extend(["output", "upscale", "glow", "capture_mode"]);
            // The other mode keeps its own signal.
            sets.extend(match s.mode {
                FrameGenMode::Smooth => vec!["signal_smooth", "content"],
                FrameGenMode::Direct => vec!["signal"],
            });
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
        for &p in Preset::ALL {
            let tuning = p.tuning();
            // It takes longer than one refresh at 120 Hz.
            let late = tuning.quality == MotionQuality::Tinggi && tuning.reserve == 0;
            assert!(!late, "{p:?}");
            // In Direct AI would hold every frame back, and who chooses such a preset wants the least delay.
            let waits = tuning.mode == FrameGenMode::Direct && tuning.upscale == Upscale::Neural;
            assert!(!waits, "{p:?}");
            // Presets are chosen for a game. No two may come to the same.
            let same = Preset::ALL.iter().filter(|other| other.tuning() == tuning);
            assert_eq!(same.count(), 1, "{p:?}");
        }
    }

    #[test]
    fn the_chosen_name_is_remembered() {
        let mut s = Settings::default();
        for &p in Preset::ALL {
            s.apply_preset(p);
            assert_eq!(from(&s).preset(), Some(p));
            s.choose_signal(Signal::Qhd60);
            let again = from(&s);
            assert_eq!((again.preset(), again.chosen_preset()), (None, p));
        }
    }

    #[test]
    fn settings_from_before_presets_had_names_still_load() {
        let of = |pairs: &[(&str, &str)]| Settings::from_pairs(pairs.iter().copied()).preset();
        assert_eq!(of(&[]), Some(Preset::OpenWorld));
        assert_eq!(of(&[("signal_smooth", "1080p60")]), Some(Preset::Balapan));
        // Images at a strength of 40 were 40 % image and 60 % the frame before, so everything was seen twice. Nothing is
        // left to set it back with, so it does not count any more.
        assert_eq!(of(&[("strength", "40")]), Some(Preset::OpenWorld));
        // From a later version.
        assert_eq!(of(&[("preset", "puzzle")]), Some(Preset::OpenWorld));
    }

    /// Presets that no longer exist go by the name of the one that took their place, with the values that were saved.
    #[test]
    fn older_presets_have_a_new_name() {
        for (old, new) in [
            ("kompetitif", Preset::Shooter),
            ("seimbang", Preset::OpenWorld),
            ("sinematik", Preset::Rpg),
        ] {
            let s = Settings::from_pairs([("preset", old), ("mode", "direct")].into_iter());
            assert_eq!((s.chosen_preset(), s.mode), (new, FrameGenMode::Direct));
        }
    }

    #[test]
    fn round_trip() {
        let mut s = Settings::default();
        s.apply_preset(Preset::Shooter);
        s.gamma = -20;
        assert_eq!(from(&s), s);
    }

    #[test]
    fn reset_section_only_touches_section() {
        let (changed, mut base) = (all_changed(), Settings::default());
        base.apply_preset(changed.chosen);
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
            // Back to what the preset says, or to the default, all that it touched.
            let left = keys(&s, &base);
            assert!(touched.iter().all(|key| !left.contains(key)), "{section:?}");
            // Nothing belongs to two sections.
            assert!(touched.iter().all(|key| !seen.contains(key)), "{section:?}");
            seen.extend(touched);
        }
        // And nothing to none, but for the preset itself.
        assert_eq!(seen.len() + 1, changed.to_pairs().len());
        assert!(!seen.contains(&"preset"));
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
    fn the_automatic_upscale_of_older_versions_is_what_a_new_user_gets() {
        let upscale = |v| Settings::from_pairs([("upscale", v)].into_iter()).upscale;
        // Nobody chose it, so it is what a new user gets.
        assert_eq!(upscale("auto"), Settings::default().upscale);
        assert_eq!(upscale("cepat"), Upscale::Cepat);
        assert_eq!(upscale("off"), Upscale::Off);
        let steps = [Upscale::Cepat, Upscale::Neural, Upscale::Off];
        assert_eq!(
            Upscale::ALL.iter().map(|u| u.next()).collect::<Vec<_>>(),
            steps
        );
    }

    #[test]
    fn the_response_of_the_display_is_left_to_the_app_unless_chosen() {
        let response = |v| Settings::from_pairs([("response", v)].into_iter()).response;
        for &chosen in Response::ALL {
            assert_eq!(response(chosen.as_str()), chosen);
        }
        assert_eq!(response("extreme"), Response::Auto);
        assert_eq!(Settings::default().response, Response::Auto);
    }

    /// Not before the user has seen it.
    #[test]
    fn light_above_white_is_off_unless_chosen() {
        let glow = |v| Settings::from_pairs([("glow", v)].into_iter()).glow;
        for &chosen in Glow::ALL {
            assert_eq!(glow(chosen.as_str()), chosen);
        }
        assert_eq!(glow("terang"), Glow::Off);
        assert_eq!(Settings::default().glow, Glow::Off);
        let steps = [Glow::Lembut, Glow::Kuat, Glow::Off];
        assert_eq!(
            Glow::ALL.iter().map(|g| g.next()).collect::<Vec<_>>(),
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
            chosen: Preset::Rpg,
            mode: FrameGenMode::Direct,
            output: OutputFps::F60,
            quality: MotionQuality::Hemat,
            limit: MotionLimit::Rendah,
            hud: HudProtection::Off,
            content: ContentOverride::F40,
            range: ColorRange::Limited,
            aspect: Aspect::Pixel,
            brightness: -100,
            contrast: 100,
            saturation: 33,
            gamma: -7,
            sharpness: 35,
            upscale: Upscale::Off,
            response: Response::Kuat,
            glow: Glow::Kuat,
            reserve: 2,
            stutter_guard: true,
            screen_sync: ScreenSync::Hidup,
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
        for screen_sync in ScreenSync::ALL.iter().copied() {
            let sync = |mode| {
                let s = Settings {
                    mode,
                    screen_sync,
                    ..Settings::default()
                };
                s.sync()
            };
            assert_eq!(sync(FrameGenMode::Direct), screen_sync);
            assert_eq!(sync(FrameGenMode::Smooth), ScreenSync::Hidup);
        }
    }

    /// Older versions had a switch, which was on unless the user turned it off.
    #[test]
    fn a_saved_switch_for_the_screen_becomes_a_choice() {
        let read = |v| Settings::from_pairs([("screen_sync", v)].into_iter()).screen_sync;
        for (saved, want) in [
            ("true", ScreenSync::Auto),
            ("false", ScreenSync::Mati),
            ("auto", ScreenSync::Auto),
            ("hidup", ScreenSync::Hidup),
            ("mati", ScreenSync::Mati),
            ("", ScreenSync::Auto),
        ] {
            assert_eq!(read(saved), want, "{saved:?}");
        }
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
