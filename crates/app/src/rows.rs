//! What the settings panel offers, as a list. The panel only draws it.

use b30_core::settings::{
    Aspect, ColorRange, ContentOverride, FrameGenMode, HudProtection, Margin, MotionLimit,
    MotionQuality, OutputFps, Preset, Section, Settings, Signal, Upscale,
};
use b30_media::{CaptureMode, DeviceKind, SoundState, rank_modes};

use crate::feed::asked;
use crate::text::{self, Facts};

/// What a button does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command {
    SearchModes,
    MicrophoneSettings,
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
    /// The last one says whether there is anything to do it with.
    Button(&'static str, Command, fn(&Facts) -> bool),
}

pub struct Row {
    pub section: Section,
    pub label: &'static str,
    /// Empty if there is nothing to say.
    about: fn(&Settings, &Facts) -> String,
    /// Why the choice changes nothing now that another one would not, and what to do. No setting may do nothing without
    /// saying so.
    idle: fn(&Settings, &Facts) -> Option<String>,
    pub shown: fn(&Settings, &Facts) -> bool,
    pub kind: Kind,
}

impl Row {
    const fn idle(self, idle: fn(&Settings, &Facts) -> Option<String>) -> Row {
        Row { idle, ..self }
    }

    /// Empty if there is nothing to say.
    pub fn hint(&self, settings: &Settings, facts: &Facts) -> String {
        (self.idle)(settings, facts).unwrap_or_else(|| (self.about)(settings, facts))
    }
}

/// Groups with lines of buttons.
pub const PRESETS: [(&str, &[[Preset; 3]]); 2] = {
    use Preset::*;
    [
        ("Umum", &[[Kompetitif, Seimbang, Sinematik]]),
        (
            "Per game",
            &[[OpenWorld, Olahraga, Rpg], [Balapan, Shooter, Fighting]],
        ),
    ]
};

pub struct PresetText {
    pub title: &'static str,
    about: &'static str,
    /// What to choose on the console. General, because it is different in every game.
    pub advice: &'static str,
}

pub const fn preset_text(preset: Preset) -> PresetText {
    let (title, about, advice) = match preset {
        Preset::Kompetitif => (
            "Kompetitif",
            "Tanpa frame buatan, delay paling kecil.",
            "Di PS5, pilih mode Performance atau 120 fps kalau ada.",
        ),
        Preset::Seimbang => (
            "Seimbang",
            "Gerakan lebih mulus dengan delay secukupnya.",
            "Di PS5, pilih mode Performance kalau ada. Game jadi 60 fps asli, tanpa perlu frame buatan.",
        ),
        Preset::Sinematik => (
            "Sinematik",
            "Gerakan mulus untuk game cerita.",
            "Di PS5, mode Quality boleh dipakai kalau fps-nya stabil.",
        ),
        Preset::OpenWorld => (
            "GTA VI & open world",
            "Tetap mulus saat kamera berputar cepat.",
            "Di PS5, pilih mode Performance kalau ada. Game jadi 60 fps asli, tanpa perlu frame buatan.",
        ),
        Preset::Olahraga => (
            "Olahraga",
            "Bola dan pemain yang bergerak cepat ikut mulus.",
            "Di PS5, pilih mode Performance kalau ada. Game jadi 60 fps asli, bola lebih mudah diikuti.",
        ),
        Preset::Rpg => (
            "RPG & petualangan",
            "Gerakan mulus untuk kamera yang pelan.",
            "Di PS5, mode Quality boleh dipakai kalau fps-nya stabil.",
        ),
        Preset::Balapan => (
            "Balapan",
            "Tetap mulus di tikungan tajam.",
            "Di PS5, pilih mode Performance kalau ada. Game jadi 60 fps asli, gerakan cepat lebih rapi.",
        ),
        Preset::Shooter => (
            "Shooter",
            "Bidikan secepat mungkin: tanpa frame buatan, delay paling kecil.",
            "Di PS5, pilih mode Performance atau 120 fps kalau ada.",
        ),
        Preset::Fighting => (
            "Fighting",
            "Tombol secepat mungkin: tanpa frame buatan, delay paling kecil.",
            "Di PS5, pilih mode Performance kalau ada.",
        ),
    };
    PresetText {
        title,
        about,
        advice,
    }
}

/// What this preset adds with the settings that it leaves alone.
pub fn preset_delay(preset: Preset, settings: &Settings, facts: &Facts) -> String {
    let mut settings = settings.clone();
    settings.apply_preset(preset);
    added(&settings, facts)
}

/// Two lines about the preset in use, always, so that nothing below them moves.
pub fn preset_hint(settings: &Settings, facts: &Facts) -> String {
    let (about, advice) = settings.preset().map_or(
        (
            "Custom: setelannya kamu ubah sendiri.",
            "Pilih preset untuk memakai setelan terbaiknya lagi.",
        ),
        |preset| {
            let text = preset_text(preset);
            (text.about, text.advice)
        },
    );
    // Those without generated images are there for the least delay.
    let direct = settings.preset().is_some() && settings.mode == FrameGenMode::Direct;
    let quicker = text::quicker_signal(settings, facts).filter(|_| direct);
    let advice = match quicker {
        Some(quicker) => format!("Di PS5, pilih mode Performance. {quicker}"),
        None => advice.to_owned(),
    };
    // Without generated images it comes to the same as those that have none.
    let now = text::smooth_idle(settings, facts)
        .unwrap_or_else(|| format!("{about} {}", text::delay_line(settings, facts)));
    format!("{now}\n{advice}")
}

pub fn section_title(section: Section) -> &'static str {
    match section {
        Section::FrameGen => "Frame Gen",
        Section::Picture => "Gambar",
        Section::Latency => "Latency",
        Section::Input => "Input",
        Section::Audio => "Audio",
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
        kind,
    }
}

pub const ROWS: &[Row] = &[
    row(
        Section::FrameGen,
        "Mode",
        |s, f| match s.mode {
            FrameGenMode::Direct => "Tanpa frame buatan, delay paling kecil.".to_owned(),
            FrameGenMode::Smooth => format!(
                "Total delay {} dibanding Direct tanpa cadangan.",
                added(s, f)
            ),
        },
        choice!(FrameGenMode, mode, &["Direct", "Smooth"]),
    )
    .idle(text::smooth_idle),
    row(
        Section::FrameGen,
        "Output",
        |s, f| text::display_limit(s, f).unwrap_or_default().to_owned(),
        choice!(OutputFps, output, &["60 fps", "120 fps"]),
    )
    .idle(text::output_idle),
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
    .idle(text::quality_idle),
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
    .idle(text::hud_idle),
    row(
        Section::FrameGen,
        "Deteksi fps konten",
        |s, f| match (s.content, text::fps(f.stats.content)) {
            (ContentOverride::Auto, Some(fps)) => format!("Terbaca {fps} fps."),
            (ContentOverride::Auto, None) => "Pilih manual kalau Auto salah baca.".to_owned(),
            _ => "Ini fps asli game, bukan target. Dipakai selama game tidak terbaca lebih lambat."
                .to_owned(),
        },
        choice!(ContentOverride, content, &["Auto", "30", "40", "60", "120"]),
    )
    .idle(text::content_idle),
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
    row(
        Section::Picture,
        "Ketajaman",
        |s, f| text::sharpness_hint(s, f).to_owned(),
        slider!(sharpness, (0, 100), "%"),
    )
    .idle(text::sharpness_idle),
    row(
        Section::Picture,
        "Upscale",
        text::upscale_hint,
        choice!(Upscale, upscale, &text::UPSCALE),
    )
    .idle(text::upscale_idle),
    row(
        Section::Picture,
        "Range warna",
        |s, _| {
            match s.range {
                ColorRange::Auto => "Auto membaca sendiri hitam dan putih dari capture card.",
                ColorRange::Limited => "Hitam jadi abu-abu di mode 2K atau 4K? Kembali ke Auto.",
                ColorRange::Full => {
                    "Hanya kalau PS5 diatur ke RGB Full. Kalau hitam jadi abu-abu, kembali ke Auto."
                }
            }
            .to_owned()
        },
        choice!(ColorRange, range, &["Auto", "Limited", "Full"]),
    ),
    row(
        Section::Picture,
        "Aspek",
        text::aspect_hint,
        choice!(Aspect, aspect, &["Fit", "Fill", "Pixel asli"]),
    )
    .idle(text::aspect_idle),
    row(
        Section::Latency,
        "Sinkron layar",
        |s, _| text::sync_hint(s).to_owned(),
        Kind::Choice {
            titles: &["Nyala", "Mati, delay paling kecil"],
            get: |s| usize::from(!s.screen_sync),
            set: |s, i| s.screen_sync = i == 0,
        },
    )
    .idle(|s, _| text::sync_idle(s)),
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
    .idle(text::guard_idle),
    row(
        Section::Latency,
        "Turun kualitas otomatis",
        |s, _| {
            if s.auto_degrade {
                "Kualitas gerak atau jumlah frame buatan turun saat Mac kewalahan."
            } else {
                "Baru turun kalau sebagian besar gambar telat."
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
    .idle(|s, f| text::signal_idle(s, f).filter(|_| f.status.damage.is_none())),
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
        |_, _| {
            "Mengukur lagi mode card. Gambar berhenti selama itu, paling lama sekitar 40 detik."
                .to_owned()
        },
        Kind::Button("Cari Ulang", Command::SearchModes, |f| {
            f.status.device.is_some()
        }),
    ),
    row(
        Section::Audio,
        "Output suara",
        |_, f| {
            text::silence(&f.sound)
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
        ..row(
            Section::Audio,
            "Izin mikrofon",
            |_, _| "macOS menganggap suara card sebagai mikrofon.".to_owned(),
            Kind::Button("Buka System Settings", Command::MicrophoneSettings, |_| {
                true
            }),
        )
    },
    row(
        Section::Audio,
        "Volume",
        none,
        slider!(volume, (0, 100), "%"),
    )
    .idle(|_, f| text::sound_idle(&f.sound)),
    row(
        Section::Audio,
        "Offset suara",
        |s, f| text::sound_delay_hint(&f.sound_stats, s.audio_offset_ms),
        slider!(audio_offset_ms, (-50, 150), " ms"),
    )
    .idle(|_, f| text::sound_idle(&f.sound)),
    row(
        Section::View,
        "Statistik",
        |_, f| text::statistics_hint(f),
        switch!(stats),
    ),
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
    use b30_media::{DeviceInfo, FrameGenEngine, SourceStatus};

    use super::*;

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
                let (_, last) = items.last().unwrap();
                set(settings, last);
                assert_eq!(get(settings), last, "{}", row.label);
            }
            Kind::Button(..) => return None,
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
        let Some(Kind::Button(_, Command::SearchModes, can)) = row.map(|row| &row.kind) else {
            panic!("no button");
        };
        assert!(can(&facts()));
        // As when the window is closed.
        assert!(!can(&Facts::default()));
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
        s.mode = FrameGenMode::Direct;
        assert!(hint("Buffer cadangan", &s).contains("Di Direct hanya dipakai kalau"));
        s.upscale = Upscale::Neural;
        assert!(hint("Buffer cadangan", &s).contains("+8 ms"));
        assert!(hint("Sinkron layar", &s).contains("Kalau mati"));
        s.screen_sync = false;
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
        let offered = PRESETS.iter().flat_map(|(_, lines)| *lines).flatten();
        assert!(offered.eq(Preset::ALL));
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
        let mut s = Settings {
            limit: MotionLimit::Rendah,
            ..Settings::default()
        };
        assert!(preset_hint(&s, &facts()).starts_with("Custom"));
        // What a preset does not set counts as well.
        s.stutter_guard = true;
        let more = preset_delay(Preset::Seimbang, &s, &facts());
        assert_ne!(
            more,
            preset_delay(Preset::Seimbang, &Settings::default(), &facts())
        );
    }
}
