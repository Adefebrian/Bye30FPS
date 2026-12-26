//! What the settings panel offers, as a list. The panel only draws it.

use b30_core::settings::{
    Aspect, ColorRange, ContentOverride, FrameGenMode, HudProtection, Margin, MotionLimit,
    MotionQuality, OutputFps, Preset, Response, ScreenSync, Section, Settings, Signal, Upscale,
};
use b30_core::source_state::SourceState;
use b30_media::{CaptureMode, DeviceKind, FrameGenEngine, SoundState, rank_modes};

use crate::feed::asked;
use crate::light::{self, Glow};
use crate::text::{self, Facts};

/// What a button does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command {
    SearchModes,
    MicrophoneSettings,
    /// Opens the test picture, or leaves it.
    MotionTest,
    /// Sets the picture sliders as they were before this version put them back.
    OldSliders,
    /// Takes the signal that the game does better with, see [`text::BETTER`].
    BetterSignal,
}

pub enum Kind {
    /// A few values side by side.
    Choice {
        titles: &'static [&'static str],
        get: fn(&Settings) -> usize,
        set: fn(&mut Settings, usize),
    },
    Slider {
        range: (i32, i32),
        unit: &'static str,
        get: fn(&Settings) -> i32,
        set: fn(&mut Settings, i32),
    },
    Switch {
        get: fn(&Settings, &Facts) -> bool,
        set: fn(&mut Settings, &Facts, bool),
    },
    /// Whatever there is at the moment, as title and value.
    List {
        items: fn(&Settings, &Facts) -> Vec<(String, String)>,
        get: fn(&Settings) -> &str,
        set: fn(&mut Settings, &str),
    },
    Button {
        /// It has one of these, the one with this number now.
        titles: &'static [&'static str],
        now: fn(&Facts) -> usize,
        what: Command,
        /// Whether there is anything to do it with.
        can: fn(&Facts) -> bool,
    },
}

pub struct Row {
    pub section: Section,
    pub label: &'static str,
    /// Empty if there is nothing to say.
    about: fn(&Settings, &Facts) -> String,
    /// Why the choice changes nothing now that another one would not, and what to do. No setting may do nothing without
    /// saying so.
    idle: fn(&Settings, &Facts) -> Option<String>,
    /// Not where it can never do anything, as on a Mac that cannot do it.
    pub shown: fn(&Settings, &Facts) -> bool,
    /// Its place among the few that most people want, which are always there. The others are folded away.
    pub main: Option<u8>,
    pub kind: Kind,
}

impl Row {
    const fn idle(self, idle: fn(&Settings, &Facts) -> Option<String>) -> Row {
        Row { idle, ..self }
    }

    const fn only(self, shown: fn(&Settings, &Facts) -> bool) -> Row {
        Row { shown, ..self }
    }

    const fn main(self, place: u8) -> Row {
        Row {
            main: Some(place),
            ..self
        }
    }

    /// Empty if there is nothing to say.
    /// The same in one sentence, for the few that are always there. Why it does nothing is said in full.
    pub fn brief(&self, settings: &Settings, facts: &Facts) -> String {
        let hint = self.hint(settings, facts);
        if self.main.is_none() || (self.idle)(settings, facts).is_some() {
            return hint;
        }
        match hint.split_once(". ") {
            Some((first, _)) => format!("{first}."),
            None => hint,
        }
    }

    pub fn hint(&self, settings: &Settings, facts: &Facts) -> String {
        (self.idle)(settings, facts).unwrap_or_else(|| (self.about)(settings, facts))
    }
}

pub struct PresetText {
    pub title: &'static str,
    /// What it is good at. What it only does on some Macs or with some cards is in [`preset_extra`].
    about: &'static str,
    /// What to choose on the console. General, because it is different in every game.
    advice: &'static str,
}

/// What is said here has to be true with any card. What depends on it is in [`text::promise`].
pub const fn preset_text(preset: Preset) -> PresetText {
    let (title, about, advice) = match preset {
        Preset::OpenWorld => (
            "GTA VI & open world",
            "Tetap mulus saat kamera berputar cepat.",
            "Di PS5, pilih mode Performance kalau ada. Game jadi 60 fps asli, tanpa perlu frame buatan.",
        ),
        Preset::Rpg => (
            "RPG & cerita",
            "Gambar paling rapi untuk kamera pelan.",
            "Di PS5, mode Quality boleh dipakai kalau fps-nya stabil.",
        ),
        Preset::Balapan => (
            "Balapan",
            "Tetap mulus di tikungan tajam.",
            "Di PS5, pilih mode Performance kalau ada. Game jadi 60 fps asli, gerakan cepat lebih rapi.",
        ),
        Preset::Olahraga => (
            "Olahraga",
            "Gambar terbesar dengan fps asli game.",
            "Di PS5, pilih mode Performance kalau ada. Bola lebih mudah diikuti.",
        ),
        Preset::Shooter => (
            "Shooter",
            "Untuk game 120 fps, tanpa frame buatan.",
            "Di PS5, pilih mode 120 fps kalau ada.",
        ),
        Preset::Fighting => (
            "Fighting",
            "Sinyal paling ringan, tanpa frame buatan.",
            "Di PS5, pilih mode Performance kalau ada.",
        ),
    };
    PresetText {
        title,
        about,
        advice,
    }
}

/// What this preset also does here.
fn preset_extra(preset: Preset, settings: &Settings, facts: &Facts) -> &'static str {
    match preset {
        Preset::Rpg if light::idle(settings, facts).is_none() => " Lampu dan api lebih terang.",
        Preset::Balapan if text::is_enlarging(settings, facts) => " Gambar 1080p diperbesar AI.",
        _ => "",
    }
}

/// What to choose on the console for this preset. Where the game then has 60 frames per second of its own, for which Smooth only
/// makes the picture smaller, it says so.
pub fn preset_advice(preset: Preset, settings: &Settings, facts: &Facts) -> String {
    let settings = with_preset(preset, settings);
    let advice = preset_text(preset).advice;
    let real = settings.mode == FrameGenMode::Smooth && advice.contains("60 fps asli");
    match text::sixty_in_direct(&settings, facts).filter(|_| real) {
        Some(size) => format!(
            "Di PS5, pilih mode Performance kalau ada, lalu Direct: 60 fps asli dengan gambar {size}."
        ),
        None => advice.to_owned(),
    }
}

fn with_preset(preset: Preset, settings: &Settings) -> Settings {
    let mut settings = settings.clone();
    settings.apply_preset(preset);
    settings
}

/// What there is to see with this preset, see [`text::promise`].
pub fn preset_promise(preset: Preset, settings: &Settings, facts: &Facts) -> String {
    text::promise(&with_preset(preset, settings), facts)
}

/// What this preset adds with the settings that it leaves alone.
pub fn preset_delay(preset: Preset, settings: &Settings, facts: &Facts) -> String {
    added(&with_preset(preset, settings), facts)
}

/// Two lines about the preset in use, always, so that nothing below them moves.
pub fn preset_hint(settings: &Settings, facts: &Facts) -> String {
    let (about, advice) = settings.preset().map_or_else(
        || {
            let title = preset_text(settings.chosen_preset()).title;
            let advice = format!("Klik {title} lagi untuk memakai setelan aslinya.");
            let about = "Presetnya sudah kamu ubah sendiri.".to_owned();
            (about, advice)
        },
        |preset| {
            let advice = preset_advice(preset, settings, facts);
            let extra = preset_extra(preset, settings, facts);
            (format!("{}{extra}", preset_text(preset).about), advice)
        },
    );
    // Those without generated images are there for the least delay.
    let direct = settings.preset().is_some() && settings.mode == FrameGenMode::Direct;
    let quicker = text::quicker_signal(settings, facts).filter(|_| direct);
    let advice = match quicker {
        Some(quicker) => format!("Di PS5, pilih mode Performance. {quicker}"),
        None => advice,
    };
    // Without generated images it comes to the same as those that have none.
    let now = text::smooth_idle(settings, facts)
        .unwrap_or_else(|| format!("{about} {}", text::delay_line(settings, facts)));
    format!("{now}\n{advice}")
}

pub fn section_title(section: Section) -> &'static str {
    match section {
        Section::FrameGen => "Gerakan",
        Section::Picture => "Gambar",
        Section::Latency => "Delay",
        Section::Input => "Capture card",
        Section::Audio => "Suara",
        Section::View => "Tampilan",
    }
}

fn added(settings: &Settings, facts: &Facts) -> String {
    text::delay_hint(settings, facts)
}

/// A choice between all values of a type, in the order of `ALL`.
macro_rules! choice {
    ($type:ident, $field:ident, $titles:expr) => {
        Kind::Choice {
            titles: $titles,
            get: |s| {
                let mut all = $type::ALL.iter();
                all.position(|v| *v == s.$field).unwrap_or(0)
            },
            set: |s, i| s.$field = $type::ALL.get(i).copied().unwrap_or(s.$field),
        }
    };
}

macro_rules! slider {
    ($field:ident, $range:expr, $unit:expr) => {
        Kind::Slider {
            range: $range,
            unit: $unit,
            get: |s| s.$field.into(),
            set: |s, value| {
                let value = value.clamp($range.0, $range.1);
                s.$field = value.try_into().unwrap_or(s.$field);
            },
        }
    };
}

macro_rules! switch {
    ($field:ident) => {
        Kind::Switch {
            get: |s, _| s.$field,
            set: |s, _, on| s.$field = on,
        }
    };
}

const fn row(
    section: Section,
    label: &'static str,
    about: fn(&Settings, &Facts) -> String,
    kind: Kind,
) -> Row {
    Row {
        section,
        label,
        about,
        idle: |_, _| None,
        shown: |_, _| true,
        main: None,
        kind,
    }
}

/// Apple's engine has one quality, keeps text by itself and is in time, so what is about that is only for other Macs.
fn has_own_engine(_: &Settings, facts: &Facts) -> bool {
    facts.smooth.engine == FrameGenEngine::Own
}

pub const ROWS: &[Row] = &[
    row(
        Section::FrameGen,
        "Mode",
        |s, f| match s.mode {
            FrameGenMode::Direct if text::waits(s, f) => {
                format!("Tanpa frame buatan. {}", text::delay_line(s, f))
            }
            FrameGenMode::Direct => "Tanpa frame buatan, delay paling kecil.".to_owned(),
            FrameGenMode::Smooth => {
                let out = text::comes_out(s, f).map_or(String::new(), |out| format!("{out} "));
                let delay = added(s, f);
                format!("{out}Total delay {delay} dibanding Direct tanpa cadangan.")
            }
        },
        choice!(FrameGenMode, mode, &["Direct", "Smooth"]),
    )
    .idle(text::smooth_idle)
    .main(1),
    row(
        Section::FrameGen,
        "Output",
        |s, f| match text::display_limit(s, f) {
            Some(limit) => limit.to_owned(),
            None => text::comes_out(s, f).unwrap_or_default(),
        },
        choice!(OutputFps, output, &["60 fps", "120 fps"]),
    )
    .idle(text::output_idle)
    .only(text::output_counts),
    row(
        Section::FrameGen,
        "Kualitas gerak",
        |s, f| {
            let hurried = s.output == OutputFps::F120 && f.display_hz >= 120 && s.reserve == 0;
            match s.quality {
                MotionQuality::Tinggi if hurried => {
                    "Tinggi bisa telat tanpa Buffer cadangan 1 frame."
                }
                _ => "Makin tinggi makin rapi, GPU makin berat.",
            }
            .to_owned()
        },
        choice!(MotionQuality, quality, &["Hemat", "Seimbang", "Tinggi"]),
    )
    .idle(text::quality_idle)
    .only(has_own_engine),
    row(
        Section::FrameGen,
        "Batas gerakan cepat",
        |_, _| "Gerakan yang lebih cepat dari ini tidak diberi frame buatan.".to_owned(),
        choice!(
            MotionLimit,
            limit,
            &["Rendah", "Normal", "Tinggi", "Tanpa batas"]
        ),
    )
    .idle(text::images_idle),
    row(
        Section::FrameGen,
        "Proteksi HUD",
        |_, _| "Menjaga teks dan ikon yang diam.".to_owned(),
        choice!(HudProtection, hud, &["Off", "Normal", "Kuat"]),
    )
    .idle(text::hud_idle)
    .only(has_own_engine),
    row(
        Section::FrameGen,
        "Deteksi fps konten",
        |s, f| match (s.content, text::fps(f.stats.content)) {
            // The last game is of no interest once its picture is gone.
            (ContentOverride::Auto, Some(fps)) if f.status.state == SourceState::Live => {
                format!("Terbaca {fps} fps.")
            }
            (ContentOverride::Auto, _) => "Pilih manual kalau Auto salah baca.".to_owned(),
            _ => text::by_hand_note(s, f).unwrap_or_else(|| {
                "Ini fps asli game, bukan target. Dipakai selama game tidak terbaca lebih lambat."
                    .to_owned()
            }),
        },
        choice!(ContentOverride, content, &["Auto", "30", "40", "60", "120"]),
    )
    .idle(text::content_idle),
    row(
        Section::FrameGen,
        "Tes gerak",
        |_, f| text::test_hint(f),
        Kind::Button {
            titles: &["Buka", text::BACK],
            now: |f| f.testing.is_some().into(),
            what: Command::MotionTest,
            can: |_| true,
        },
    ),
    row(
        Section::Picture,
        "Brightness",
        none,
        slider!(brightness, (-100, 100), ""),
    ),
    row(
        Section::Picture,
        "Contrast",
        none,
        slider!(contrast, (-100, 100), ""),
    ),
    row(
        Section::Picture,
        "Saturation",
        none,
        slider!(saturation, (-100, 100), ""),
    ),
    row(
        Section::Picture,
        "Gamma",
        none,
        slider!(gamma, (-100, 100), ""),
    ),
    Row {
        shown: |s, f| f.old_sliders.as_ref().is_some_and(|old| !old.are_in(s)),
        main: Some(0),
        ..row(
            Section::Picture,
            "Slider warna yang lama",
            |_, f| {
                let old = f.old_sliders.as_ref();
                old.map_or(String::new(), |old| {
                    format!("Dari sebelum warna 2K dan 4K benar: {old}.")
                })
            },
            Kind::Button {
                titles: &["Kembalikan"],
                now: |_| 0,
                what: Command::OldSliders,
                can: |_| true,
            },
        )
    },
    row(
        Section::Picture,
        "AI Upscale",
        text::upscale_hint,
        choice!(Upscale, upscale, &text::UPSCALE),
    )
    .idle(text::upscale_idle)
    .main(3),
    row(
        Section::Picture,
        "Kekuatan upscale",
        |s, f| text::sharpness_hint(s, f).to_owned(),
        slider!(sharpness, (0, 100), "%"),
    )
    .idle(text::sharpness_idle),
    row(
        Section::Picture,
        "Respon layar",
        text::response_hint,
        choice!(Response, response, &["Auto", "Mati", "Ringan", "Kuat"]),
    )
    .idle(text::response_idle),
    row(
        Section::Picture,
        "Range warna",
        |s, f| text::range_hint(s, f).to_owned(),
        choice!(ColorRange, range, &["Auto", "Tanpa koreksi", "Full"]),
    )
    .idle(text::range_idle),
    row(
        Section::Picture,
        "Aspek",
        text::aspect_hint,
        choice!(Aspect, aspect, &["Fit", "Fill", "Pixel asli"]),
    )
    .idle(text::aspect_idle),
    row(
        Section::Picture,
        "Cahaya HDR",
        light::hint,
        choice!(Glow, glow, &light::TITLES),
    )
    .idle(light::idle),
    row(
        Section::Latency,
        "Sinkron layar",
        text::sync_hint,
        choice!(ScreenSync, screen_sync, &["Auto", "Hidup", "Mati"]),
    )
    .idle(text::sync_idle),
    row(
        Section::Latency,
        "Buffer cadangan",
        |s, f| match s.reserve {
            0 => format!(
                "Tiap frame menambah delay {}.",
                text::reserve_hint(1, f.display_hz)
            ),
            n => format!("Delay {}.", text::reserve_hint(n, f.display_hz)),
        },
        Kind::Choice {
            titles: &["0", "1 frame", "2 frame"],
            get: |s| s.reserve.into(),
            set: |s, i| s.reserve = i.min(2) as u8,
        },
    )
    .idle(text::reserve_idle),
    row(
        Section::Latency,
        "Jarak aman frame buatan",
        |s, _| {
            match s.margin {
                Margin::Us100 => "Delay paling kecil. Naikkan kalau frame buatan sering telat.",
                Margin::Us500 => "Smooth lebih jarang telat, delay sampai +0,4 ms.",
                Margin::Us1000 => "Smooth paling jarang telat, delay sampai +0,9 ms.",
            }
            .to_owned()
        },
        choice!(Margin, margin, &["0,1 ms", "0,5 ms", "1 ms"]),
    )
    .idle(text::images_idle),
    row(
        Section::Latency,
        "Isi frame yang hilang",
        |s, f| {
            let more = text::guard_hint(s, f);
            format!("Kalau game telat setengah frame. Delay {more}.")
        },
        switch!(stutter_guard),
    )
    .idle(text::guard_idle)
    .only(has_own_engine),
    row(
        Section::Latency,
        "Turun kualitas otomatis",
        |s, f| {
            // This engine makes all images or none.
            let all = f.smooth.engine == FrameGenEngine::Apple;
            match (s.auto_degrade, all) {
                (true, true) => "Frame buatan dijeda dulu saat Mac kewalahan.",
                (true, false) => {
                    "Kualitas gerak atau jumlah frame buatan turun saat Mac kewalahan."
                }
                (false, true) => "Baru dijeda kalau sebagian besar gambar telat.",
                (false, false) => "Baru turun kalau sebagian besar gambar telat.",
            }
            .to_owned()
        },
        switch!(auto_degrade),
    )
    .idle(text::images_idle),
    row(
        Section::Input,
        "Card",
        |_, f| match &f.status.device {
            Some(device) => {
                let title = text::device_title(device);
                let sound = if device.kind == DeviceKind::Unknown {
                    " Kalau ini webcam, mikrofonnya ikut terdengar."
                } else {
                    ""
                };
                format!("Dipakai: {title}.{sound}")
            }
            None if f.demo => "Demo, tanpa card.".to_owned(),
            None => "Belum ada card yang dipakai.".to_owned(),
        },
        Kind::List {
            items: devices,
            get: |s| &s.device,
            set: |s, value| s.device = value.to_owned(),
        },
    ),
    row(
        Section::Input,
        "Resolusi",
        text::signal_hint,
        Kind::List {
            items: signals,
            // A mode chosen by hand goes before it.
            get: |s| {
                if s.capture_mode.is_empty() {
                    s.signal_now().as_str()
                } else {
                    BY_HAND
                }
            },
            set: |s, value| {
                if let Some(signal) = Signal::parse(value) {
                    s.choose_signal(signal);
                }
            },
        },
    )
    .idle(|s, f| text::signal_idle(s, f).filter(|_| f.status.damage.is_none()))
    .main(2),
    Row {
        shown: |_, f| text::has_purer_signal(f),
        main: Some(0),
        ..row(
            Section::Input,
            "Sinyal untuk game ini",
            |_, f| text::better_signal_hint(f),
            Kind::Button {
                titles: &[text::BETTER.0],
                now: |_| 0,
                what: Command::BetterSignal,
                can: |_| true,
            },
        )
    },
    row(
        Section::Input,
        "Mode capture",
        |_, f| match (&f.status.trying, &f.status.mode) {
            (Some(mode), _) => format!("Mencoba {}.", text::mode_name(mode)),
            (None, Some(mode)) => format!("Dipakai: {}.", text::mode_title(mode)),
            (None, None) => "Auto mencoba beberapa mode dan memakai yang terbaik.".to_owned(),
        },
        Kind::List {
            items: modes,
            get: |s| &s.capture_mode,
            set: |s, value| s.capture_mode = value.to_owned(),
        },
    )
    .idle(text::by_hand_idle),
    row(
        Section::Input,
        "Cari ulang mode",
        |s, f| {
            let forgets = if text::search_forgets(s, f) {
                " Pilihanmu di Mode capture dihapus."
            } else {
                ""
            };
            format!(
                "Mengukur lagi mode card. Gambar berhenti selama itu, paling lama sekitar 40 detik.{forgets}"
            )
        },
        Kind::Button {
            titles: &["Cari Ulang"],
            now: |_| 0,
            what: Command::SearchModes,
            can: |f| f.status.device.is_some(),
        },
    ),
    row(
        Section::Audio,
        "Output suara",
        |_, f| {
            text::no_sound(&f.sound)
                .map_or(String::new(), |text| format!("{text}.").replace("..", "."))
        },
        Kind::List {
            items: outputs,
            get: |s| &s.audio_output,
            set: |s, value| s.audio_output = value.to_owned(),
        },
    ),
    Row {
        shown: |_, f| f.sound == SoundState::Denied,
        main: Some(0),
        ..row(
            Section::Audio,
            "Izin mikrofon",
            |_, _| "macOS menganggap suara card sebagai mikrofon.".to_owned(),
            Kind::Button {
                titles: &["Buka System Settings"],
                now: |_| 0,
                what: Command::MicrophoneSettings,
                can: |_| true,
            },
        )
    },
    row(
        Section::Audio,
        "Volume",
        |s, _| {
            let silent = (s.volume == 0).then_some(text::NO_VOLUME);
            silent.unwrap_or_default().to_owned()
        },
        slider!(volume, (0, 100), "%"),
    )
    .idle(|s, f| text::volume_idle(s, &f.sound))
    .main(4),
    row(
        Section::Audio,
        "Offset suara",
        |s, f| text::sound_delay_hint(&f.sound_stats, s.audio_offset_ms),
        slider!(audio_offset_ms, (-50, 150), " ms"),
    )
    .idle(|s, f| text::sound_idle(s, &f.sound)),
    row(
        Section::View,
        "Statistik",
        |_, f| text::statistics_hint(f),
        switch!(stats),
    )
    .idle(text::statistics_idle)
    .main(5),
    row(
        Section::View,
        "Selalu di atas",
        none,
        switch!(always_on_top),
    )
    .idle(|_, f| {
        let full = f.fullscreen;
        full.then(|| "Baru terasa setelah keluar dari layar penuh.".to_owned())
    }),
    row(
        Section::View,
        "Waktu kontrol hilang",
        |_, _| "Tombol H menyembunyikan kontrol sepenuhnya.".to_owned(),
        slider!(controls_hide_s, (1, 10), " dtk"),
    )
    .idle(|_, f| {
        let hidden = f.hidden;
        hidden.then(|| "Kontrol sedang disembunyikan. Tekan H untuk memunculkannya.".to_owned())
    }),
];

fn none(_: &Settings, _: &Facts) -> String {
    String::new()
}

fn devices(settings: &Settings, facts: &Facts) -> Vec<(String, String)> {
    let mut items = vec![("Auto".to_owned(), String::new())];
    let saved = settings.device.split_once('\t');
    let mut found = saved.is_none();
    for device in &facts.devices {
        let choice = device.choice();
        // In another port it has another ID, and is still the one that was chosen.
        let is_saved = !found && saved.is_some_and(|(_, saved)| saved == choice);
        found |= is_saved;
        let value = if is_saved {
            settings.device.clone()
        } else {
            format!("{}\t{choice}", device.id)
        };
        items.push((text::device_title(device), value));
    }
    if !found {
        let name = settings.device.rsplit('\t').next().unwrap_or_default();
        items.push((
            format!("{name} (tidak tersambung)"),
            settings.device.clone(),
        ));
    }
    items
}

/// Stands for the mode that was chosen by hand in the list of signals.
const BY_HAND: &str = "";

fn signals(settings: &Settings, facts: &Facts) -> Vec<(String, String)> {
    let by_hand = CaptureMode::from_text(&settings.capture_mode)
        .map_or("Mode capture".to_owned(), |mode| text::mode_name(&mode));
    let by_hand = (format!("{by_hand} (pilihanmu)"), BY_HAND.to_owned());
    let by_hand = (!settings.capture_mode.is_empty()).then_some(by_hand);
    let all = Signal::ALL.iter();
    let all = all.map(|s| {
        let title = text::signal_title(*s, settings, facts);
        (title, s.as_str().to_owned())
    });
    by_hand.into_iter().chain(all).collect()
}

fn modes(settings: &Settings, facts: &Facts) -> Vec<(String, String)> {
    let mut items = vec![("Ikuti resolusi".to_owned(), String::new())];
    let device = facts.status.device.as_ref();
    let offered = device.map_or(Vec::new(), |d| {
        let (_, signal) = asked(settings, facts.smooth.most_pixels);
        rank_modes(&d.modes, signal.wanted())
    });
    items.extend(offered.iter().map(|m| (text::mode_title(m), m.to_text())));
    let saved = &settings.capture_mode;
    if !items.iter().any(|(_, value)| value == saved)
        && let Some(mode) = CaptureMode::from_text(saved)
    {
        let title = format!("{} (tidak ada di card ini)", text::mode_title(&mode));
        items.push((title, saved.clone()));
    }
    items
}

fn outputs(settings: &Settings, facts: &Facts) -> Vec<(String, String)> {
    let mut items = vec![("Ikuti sistem".to_owned(), String::new())];
    items.extend(
        facts
            .outputs
            .iter()
            .map(|(id, name)| (name.clone(), id.clone())),
    );
    let saved = &settings.audio_output;
    if !items.iter().any(|(_, value)| value == saved) {
        items.push((
            "Output pilihan (tidak tersambung)".to_owned(),
            saved.clone(),
        ));
    }
    items
}

#[cfg(test)]
#[path = "honest.rs"]
mod honest;

#[cfg(test)]
mod tests {
    use b30_core::cadence::ContentRate;
    use b30_media::{DeviceInfo, MotionSpeed, SourceStatus};

    use super::*;
    use crate::store::OldSliders;

    fn mode(fps: f64) -> CaptureMode {
        CaptureMode {
            width: 1920,
            height: 1080,
            fps,
            fourcc: 1,
            compressed: false,
        }
    }

    fn facts() -> Facts {
        let device = DeviceInfo {
            id: "0x1".to_owned(),
            name: "USB Video".to_owned(),
            model: "Model".to_owned(),
            kind: DeviceKind::Unknown,
            modes: vec![mode(30.0), mode(60.0)],
        };
        Facts {
            devices: vec![device.clone()],
            status: SourceStatus {
                device: Some(device),
                ..Default::default()
            },
            outputs: vec![("tv".to_owned(), "TV".to_owned())],
            display_hz: 120,
            ..Default::default()
        }
    }

    /// Changes a setting the way a click does. `None` for a button.
    fn click(row: &Row, settings: &mut Settings, facts: &Facts) -> Option<()> {
        match &row.kind {
            Kind::Choice { titles, get, set } => {
                let other = (get(settings) + 1) % titles.len();
                set(settings, other);
                assert_eq!(get(settings), other, "{}", row.label);
            }
            Kind::Slider {
                range, get, set, ..
            } => {
                for value in [range.0, range.1] {
                    set(settings, value);
                    assert_eq!(get(settings), value, "{}", row.label);
                }
                set(settings, range.1 + 1000);
                assert_eq!(get(settings), range.1);
                set(settings, (range.0 + range.1) / 2 + 1);
            }
            Kind::Switch { get, set } => {
                let other = !get(settings, facts);
                set(settings, facts, other);
                assert_eq!(get(settings, facts), other, "{}", row.label);
            }
            Kind::List { items, get, set } => {
                let items = items(settings, facts);
                assert!(items.iter().any(|(_, value)| value == get(settings)));
                let mut others = items.iter().filter(|(_, value)| value != get(settings));
                let (_, last) = others.next_back().unwrap();
                set(settings, last);
                assert_eq!(get(settings), last, "{}", row.label);
            }
            Kind::Button { titles, now, .. } => {
                assert!(now(facts) < titles.len(), "{}", row.label);
                return None;
            }
        }
        Some(())
    }

    #[test]
    fn every_row_changes_its_own_section_and_every_setting_has_a_row() {
        let (base, facts) = (Settings::default(), facts());
        let mut changed = Vec::new();
        // The resolution is that of the mode in use.
        let direct = Settings {
            mode: FrameGenMode::Direct,
            ..base.clone()
        };
        let input = ROWS.iter().filter(|row| row.section == Section::Input);
        let in_direct = input.map(|row| (row, &direct));
        for (row, base) in ROWS.iter().map(|row| (row, &base)).chain(in_direct) {
            let mut s = base.clone();
            if click(row, &mut s, &facts).is_none() {
                continue;
            }
            assert_ne!(s, *base, "{}", row.label);
            let pairs = s.to_pairs().into_iter().zip(base.to_pairs());
            changed.extend(pairs.filter(|(a, b)| a != b).map(|(a, _)| a.0));
            s.reset(row.section);
            assert_eq!(s, *base, "{}", row.label);
        }
        for (key, _) in base.to_pairs() {
            // The preset is above the rows, and the rest are answers to a question that is asked when it matters.
            let elsewhere = ["preset", "video_devices", "refused_devices"];
            assert!(elsewhere.contains(&key) || changed.contains(&key), "{key}");
        }
        for section in Section::ALL {
            assert!(ROWS.iter().any(|row| row.section == section));
        }
    }

    #[test]
    fn modes_are_searched_only_on_a_device_that_is_there() {
        let row = ROWS.iter().find(|row| row.label == "Cari ulang mode");
        let Some(Kind::Button { what, can, .. }) = row.map(|row| &row.kind) else {
            panic!("no button");
        };
        assert_eq!(*what, Command::SearchModes);
        assert!(can(&facts()));
        // As when the window is closed.
        assert!(!can(&Facts::default()));
    }

    #[test]
    fn the_button_of_the_test_picture_opens_and_leaves_it() {
        let row = ROWS.iter().find(|row| row.label == "Tes gerak").unwrap();
        let Kind::Button {
            titles, now, can, ..
        } = &row.kind
        else {
            panic!("no button");
        };
        // Also without a card.
        let mut facts = Facts {
            display_hz: 120,
            ..Facts::default()
        };
        assert!(can(&facts));
        assert_eq!(titles[now(&facts)], "Buka");
        let hint = row.hint(&Settings::default(), &facts);
        assert!(hint.contains("30, 60 dan 120 fps"), "{hint}");
        facts.testing = Some(MotionSpeed::Cepat);
        assert_eq!(titles[now(&facts)], "Kembali ke game");
        let hint = row.hint(&Settings::default(), &facts);
        assert!(hint.contains("Esc"), "{hint}");
        // Such a display has no lane of 120.
        (facts.testing, facts.display_hz) = (None, 60);
        let hint = row.hint(&Settings::default(), &facts);
        assert!(
            hint.contains("30 dan 60 fps") && !hint.contains("120"),
            "{hint}"
        );
    }

    #[test]
    fn what_is_gone_stays_chosen() {
        let facts = Facts::default();
        let mut s = Settings {
            device: "0x9\tModel\tUSB Video".to_owned(),
            capture_mode: mode(60.0).to_text(),
            audio_output: "tv".to_owned(),
            ..Settings::default()
        };
        for row in ROWS {
            if let Kind::List { items, get, .. } = &row.kind {
                let items = items(&s, &facts);
                let (title, _) = items.iter().find(|(_, v)| v == get(&s)).unwrap();
                // It shows the mode.
                if row.label == "Resolusi" {
                    assert_eq!(title, "1920 x 1080, 60 fps (pilihanmu)");
                    continue;
                }
                assert!(title.contains("(tidak "), "{title}");
            }
        }
        // The same device in another port is not listed twice.
        let there = devices(&s, &self::facts());
        assert_eq!(there.len(), 2);
        assert_eq!(there[1].0, "USB Video (belum dikenali)");
        assert_eq!(there[1].1, s.device);
        // Another product with the same numbers is not it.
        s.device = "0x1\tModel\tOther".to_owned();
        assert_eq!(devices(&s, &self::facts()).len(), 3);
    }

    #[test]
    fn a_mode_chosen_by_hand_is_what_the_resolution_shows() {
        let row = ROWS.iter().find(|row| row.label == "Resolusi").unwrap();
        let Kind::List { items, get, set } = &row.kind else {
            panic!("no list");
        };
        let facts = facts();
        let shown = |s: &Settings| {
            let items = items(s, &facts);
            let mut chosen = items.iter().filter(|(_, value)| value == get(s));
            let title = chosen.next().unwrap().0.clone();
            assert!(chosen.next().is_none());
            (title, items.len())
        };
        let mut s = Settings::default();
        // Its own signal, though this card has none so large.
        assert_eq!(shown(&s), ("4K 60 fps, tidak ada di card".to_owned(), 6));
        set(&mut s, "auto");
        assert_eq!(shown(&s), ("Auto, gambar terbesar".to_owned(), 6));
        set(&mut s, "1080p60");
        assert_eq!(shown(&s), ("1080p 60 fps, tanpa kompresi".to_owned(), 6));
        s.capture_mode = mode(60.0).to_text();
        assert_eq!(shown(&s), ("1920 x 1080, 60 fps (pilihanmu)".to_owned(), 7));
        // Choosing what is chosen changes nothing, and any other does away with it.
        let before = s.clone();
        set(&mut s, BY_HAND);
        assert_eq!(s, before);
        set(&mut s, "2k60");
        assert_eq!(
            (s.signal_smooth, s.capture_mode.as_str()),
            (Signal::Qhd60, "")
        );
        assert_eq!(shown(&s).0.split(',').next(), Some("2K 60 fps"));
        // Direct has its own.
        s.mode = FrameGenMode::Direct;
        assert_eq!(shown(&s), ("4K 60 fps, tidak ada di card".to_owned(), 6));
    }

    #[test]
    fn questions_of_the_moment_come_and_go() {
        let shown = |facts: &Facts| -> Vec<&str> {
            let rows = ROWS
                .iter()
                .filter(|r| (r.shown)(&Settings::default(), facts));
            rows.map(|r| r.label).collect()
        };
        assert!(!shown(&facts()).contains(&"Izin mikrofon"));
        // The sliders from before, until they are set like that again.
        let label = "Slider warna yang lama";
        assert!(!shown(&facts()).contains(&label));
        let old = OldSliders::parse("Gamma 6, Saturation 39").unwrap();
        let mut veiled = facts();
        veiled.old_sliders = Some(old.clone());
        assert!(shown(&veiled).contains(&label));
        let row = ROWS.iter().find(|r| r.label == label).unwrap();
        let hint = row.hint(&Settings::default(), &veiled);
        assert!(hint.ends_with("Gamma 6, Saturation 39."), "{hint}");
        let mut settings = Settings::default();
        old.bring_back(&mut settings);
        assert!(!(row.shown)(&settings, &veiled));
        let denied = Facts {
            sound: SoundState::Denied,
            ..Default::default()
        };
        assert!(shown(&denied).contains(&"Izin mikrofon"));
    }

    #[test]
    fn hints_are_honest() {
        let hint = |label: &str, s: &Settings| {
            let row = ROWS.iter().find(|r| r.label == label).unwrap();
            row.hint(s, &facts())
        };
        let mut s = Settings::default();
        assert!(hint("Mode", &s).contains("+17 ms"));
        assert!(hint("Buffer cadangan", &s).contains("+8 ms"));
        (s.mode, s.upscale) = (FrameGenMode::Direct, Upscale::Off);
        assert!(hint("Buffer cadangan", &s).contains("Di Direct hanya dipakai selama AI"));
        s.upscale = Upscale::Neural;
        assert!(hint("Buffer cadangan", &s).contains("+8 ms"));
        assert!(hint("Sinkron layar", &s).contains("selama gambar utuh"));
        s.screen_sync = ScreenSync::Hidup;
        assert!(hint("Sinkron layar", &s).contains("selalu utuh"));
        s.screen_sync = ScreenSync::Mati;
        assert!(hint("Buffer cadangan", &s).contains("Sinkron layar mati"));
        assert!(hint("Sinkron layar", &s).contains("sobek"));
        (s.mode, s.upscale) = (FrameGenMode::Smooth, Upscale::Off);
        assert!(hint("Sinkron layar", &s).contains("Hanya untuk Direct"));
        assert!(hint("Buffer cadangan", &s).contains("+8 ms"));
        s.margin = Margin::Us1000;
        assert!(hint("Jarak aman frame buatan", &s).contains("+0,9 ms"));
        for row in ROWS {
            let text = row.hint(&s, &facts());
            assert!(text.is_empty() || text.ends_with('.'), "{text}");
        }
        s.content = ContentOverride::F120;
        let row = ROWS.iter().find(|r| r.label == "Deteksi fps konten");
        let detected = |signal: f64| {
            let mut facts = facts();
            facts.status.mode = Some(mode(signal));
            row.unwrap().hint(&s, &facts).contains("dideteksi")
        };
        assert!(detected(60.0) && detected(59.94) && !detected(120.0) && !detected(119.88));
        s.quality = MotionQuality::Tinggi;
        assert!(hint("Kualitas gerak", &s).contains("Buffer cadangan"));
        s.reserve = 1;
        assert!(!hint("Kualitas gerak", &s).contains("Buffer cadangan"));
    }

    #[test]
    fn every_preset_is_offered_with_its_delay_and_advice() {
        for &p in Preset::ALL {
            let mut s = Settings::default();
            s.apply_preset(p);
            let delay = match (s.mode, s.reserve) {
                (FrameGenMode::Direct, _) => "+0 ms",
                (_, 0) => "+17 ms",
                _ => "+25 ms",
            };
            // The same before it is chosen.
            assert_eq!(preset_delay(p, &Settings::default(), &facts()), delay);
            let hint = preset_hint(&s, &facts());
            assert!(hint.contains(&format!("delay {delay}.")), "{hint}");
            let (_, advice) = hint.split_once('\n').unwrap();
            assert!(
                advice.starts_with("Di PS5") && advice.ends_with('.'),
                "{advice}"
            );
        }
        // Where there is nothing to generate none of them promises anything.
        let mut game = facts();
        game.smooth.engine = FrameGenEngine::Apple;
        game.stats.content = ContentRate::F60;
        for &p in Preset::ALL {
            let mut s = Settings::default();
            s.apply_preset(p);
            let hint = preset_hint(&s, &game);
            assert!(
                hint.contains("+0 ms") || hint.starts_with("Game sudah 60 fps"),
                "{hint}"
            );
        }
        // The game mode that they ask for has 60 frames of its own, and Direct shows them larger.
        let advice = |signal, facts: &Facts| {
            let s = Settings {
                signal,
                ..Settings::default()
            };
            preset_advice(Preset::OpenWorld, &s, facts)
        };
        let plain = preset_text(Preset::OpenWorld).advice;
        assert_eq!(advice(Signal::Uhd60, &game), plain, "this card has no 4K");
        game.status.device = None;
        let larger =
            "Di PS5, pilih mode Performance kalau ada, lalu Direct: 60 fps asli dengan gambar 4K.";
        assert_eq!(advice(Signal::Uhd60, &game), larger);
        assert_eq!(advice(Signal::Fhd60, &game), plain);
        // Smooth makes 120 of it with this engine.
        assert_eq!(advice(Signal::Uhd60, &facts()), plain);
        let mut s = Settings {
            limit: MotionLimit::Rendah,
            ..Settings::default()
        };
        let changed = preset_hint(&s, &facts());
        assert!(changed.starts_with("Presetnya sudah kamu ubah sendiri."));
        assert!(changed.ends_with("Klik GTA VI & open world lagi untuk memakai setelan aslinya."));
        // What a preset does not set counts as well.
        s.stutter_guard = true;
        let more = preset_delay(Preset::OpenWorld, &s, &facts());
        assert_ne!(
            more,
            preset_delay(Preset::OpenWorld, &Settings::default(), &facts())
        );
    }
}
