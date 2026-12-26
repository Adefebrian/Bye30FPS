//! No setting may do nothing without its row saying so. This goes over the rows of the panel with every mode, signal, card,
//! game and engine, and asks the functions that the pipeline itself goes by what becomes of each value. Two values that come
//! to the same are all right only if one of them says so, and a row says so only then.

use std::collections::BTreeMap;

use b30_core::cadence::ContentRate;
use b30_core::plan::{Able, GenPlan};
use b30_core::settings::{
    Aspect, ContentOverride, FrameGenMode, Margin, MotionQuality, OutputFps, Preset, Response,
    ScreenSync, Settings, Signal, Upscale,
};
use b30_core::source_state::SourceState;
use b30_media::{
    CaptureMode, DeviceInfo, DeviceKind, FrameGenEngine, FrameGenParams, Levels, Responds, Rhythm,
    SoundState, SourceStatus, Stats, Strength, UpscaleEngine, able, enlarges, generates, params,
    plan_input, quality, rank_modes,
};

use objc2::AnyThread;
use objc2::runtime::AnyObject;
use objc2_app_kit::{NSAttributedStringNSStringDrawing, NSFont, NSFontAttributeName};
use objc2_foundation::{NSAttributedString, NSDictionary, NSString};

use super::{Kind, ROWS, Row, preset_hint, preset_promise, preset_text};
use crate::feed::asked;
use crate::light::Glow;
use crate::text::{self, Facts, Smooth};

/// What can be changed without the panel.
const ELSEWHERE: [&str; 6] = [
    "Mode",
    "Output",
    "AI Upscale",
    "Resolusi",
    "Deteksi fps konten",
    "Cahaya HDR",
];

const HD: u64 = 1920 * 1088;
const QHD: u64 = 2560 * 1440;

const fn mode(width: u32, height: u32, fps: f64, compressed: bool) -> CaptureMode {
    CaptureMode {
        width,
        height,
        fps,
        fourcc: u32::from_be_bytes(*b"420v"),
        compressed,
    }
}

/// What cards can do: all there is, the one that this app was made with, one without a small mode, and a simple one.
const CARDS: [&[CaptureMode]; 4] = [
    &[
        mode(3840, 2160, 60.0, true),
        mode(2560, 1440, 120.0, true),
        mode(2560, 1440, 60.0, true),
        mode(1920, 1080, 120.0, false),
        mode(1920, 1080, 60.0, false),
    ],
    &[
        mode(3840, 2160, 60.0, true),
        mode(2560, 1440, 60.0, true),
        mode(1920, 1080, 60.0, false),
        mode(1920, 1080, 30.0, false),
    ],
    &[mode(3840, 2160, 60.0, true), mode(2560, 1440, 60.0, true)],
    &[mode(1920, 1080, 60.0, false)],
];

fn rate(fps: u32) -> ContentRate {
    match fps {
        30 => ContentRate::F30,
        40 => ContentRate::F40,
        60 => ContentRate::F60,
        120 => ContentRate::F120,
        _ => ContentRate::Unknown,
    }
}

/// What the user cannot set here.
#[derive(Clone, Debug)]
struct Around {
    card: &'static [CaptureMode],
    /// How fast the game runs, which the cadence finds out.
    game: u32,
    display_hz: u32,
    room: (u32, u32),
    headroom: b30_media::Headroom,
    engine: FrameGenEngine,
    most_pixels: u64,
    fullscreen: bool,
    hidden: bool,
    sound: SoundState,
    /// The levels that pictures of the card have in compressed modes.
    compressed: Levels,
    /// Whether the pixels of the display are slow.
    slow_panel: bool,
    /// After how many refreshes a picture is seen, and whether some came in the middle of one, so that Auto waits.
    way: u32,
    torn: bool,
}

/// All that anybody can see, hear or feel of the settings.
#[derive(Clone, Debug, PartialEq)]
struct Outcome {
    device: String,
    /// The mode that the card is told by hand, and the one that it runs in.
    by_hand: Option<CaptureMode>,
    mode: CaptureMode,
    /// Images per frame of the game, refreshes for each, refreshes of delay, and every how many frames one is shown.
    factor: u32,
    each: u32,
    delay: u32,
    keep_every: u32,
    /// Whether a frame that is late has its images spread over the whole gap.
    guarded: bool,
    /// The rate that the game is taken to have, where that makes a difference.
    forced: Option<ContentRate>,
    images: Option<Images>,
    enlarged: Option<(UpscaleEngine, (u32, u32))>,
    size: (u32, u32),
    sharpness: Option<u8>,
    /// Which luma is black, and what luma and colours are stretched by.
    levels: (f32, f32, f32),
    sliders: [i8; 4],
    /// How far slow pixels are pushed.
    push: Option<Strength>,
    sync: ScreenSync,
    audio_output: String,
    /// Volume and offset, if there is anything to hear.
    sound: Option<(u8, i16)>,
    stats: bool,
    /// How far above white the picture goes, in hundredths of white.
    light: u16,
    on_top: Option<bool>,
    controls_hide_s: Option<u8>,
}

impl Outcome {
    fn but_for_the_rate(&self) -> Outcome {
        Outcome {
            forced: None,
            ..self.clone()
        }
    }
}

/// How they are generated.
#[derive(Clone, Debug, PartialEq)]
struct Images {
    params: FrameGenParams,
    quality: MotionQuality,
    margin: Margin,
    auto_degrade: bool,
}

impl Around {
    /// What the source makes of the settings: the mode by hand if the card has it, else the best for the signal.
    fn runs(&self, settings: &Settings) -> (Option<CaptureMode>, CaptureMode) {
        let (by_hand, signal) = asked(settings, self.most_pixels);
        let by_hand = by_hand.and_then(|mode| self.card.iter().find(|m| m.is_same(&mode)));
        let best = rank_modes(self.card, signal.wanted())[0];
        (by_hand.copied(), by_hand.copied().unwrap_or(best))
    }

    /// Compression may squeeze black and white. Nothing else does.
    fn levels(&self, mode: &CaptureMode) -> Levels {
        if mode.compressed {
            self.compressed
        } else {
            Levels::Video
        }
    }

    /// The rate that was chosen, if the signal can carry it and the game is not seen to have another, and the one that counts.
    fn rate(&self, settings: &Settings, mode: &CaptureMode) -> (Option<ContentRate>, ContentRate) {
        let chosen = match settings.content {
            ContentOverride::Auto => None,
            ContentOverride::F30 => Some(30),
            ContentOverride::F40 => Some(40),
            ContentOverride::F60 => Some(60),
            ContentOverride::F120 => Some(120),
        };
        let game = self.game.min(mode.nominal_fps());
        let chosen = chosen.filter(|fps| *fps == game);
        (chosen.map(rate), rate(chosen.unwrap_or(game)))
    }

    fn enlarged(
        &self,
        settings: &Settings,
        mode: &CaptureMode,
    ) -> Option<(UpscaleEngine, (u32, u32))> {
        let size = (mode.width, mode.height);
        enlarges(settings, size, self.room, mode.nominal_fps())
    }

    /// What becomes of a game with this rate.
    fn plan(&self, settings: &Settings, mode: &CaptureMode, rate: ContentRate) -> GenPlan {
        let enlarged = self.enlarged(settings, mode);
        let by_ai = enlarged.is_some_and(|(engine, _)| engine != UpscaleEngine::Fast);
        let holds = by_ai && settings.mode == FrameGenMode::Direct;
        let able = if generates((mode.width, mode.height), self.most_pixels) {
            able(self.engine)
        } else {
            Able::NOTHING
        };
        plan_input(settings, rate, self.display_hz, able, holds).plan(rate)
    }

    /// How far slow pixels would be pushed, and what comes of it.
    fn push(&self, settings: &Settings) -> (Option<Strength>, Responds) {
        let (_, mode) = self.runs(settings);
        let (_, rate) = self.rate(settings, &mode);
        let plan = self.plan(settings, &mode, rate);
        let scheduled = plan.factor > 1 || plan.delay_refreshes > 0;
        let rhythm = Rhythm {
            scheduled,
            image_ns: 1_000_000_000 * u64::from(plan.keep_every) / u64::from(mode.nominal_fps()),
            period_ns: 1_000_000_000 / u64::from(self.display_hz),
            way: self.way,
            synced: match settings.sync() {
                ScreenSync::Auto => scheduled || self.torn,
                sync => sync == ScreenSync::Hidup,
            },
        };
        let strength = Strength::of(settings.response, self.slow_panel);
        (strength, rhythm.responds(strength))
    }

    fn outcome(&self, settings: &Settings) -> Outcome {
        let (by_hand, mode) = self.runs(settings);
        let source = (mode.width, mode.height);
        let (forced, rate) = self.rate(settings, &mode);
        let enlarged = self.enlarged(settings, &mode);
        let plan = |rate| self.plan(settings, &mode, rate);
        let now = plan(rate);
        let (push, responds) = self.push(settings);
        let generated = now.factor > 1;
        let rates = [30, 40, 60, 120].into_iter();
        let rates = rates.filter(|fps| *fps <= mode.nominal_fps());
        let mut plans = rates.map(|fps| plan(self::rate(fps)));
        let matters = plans.any(|plan| plan.factor > 1 || plan.keep_every > 1);

        let [w, h, across, down] = [source.0, source.1, self.room.0, self.room.1].map(f64::from);
        let scale = match settings.aspect {
            Aspect::Fit => (across / w).min(down / h),
            Aspect::Fill => (across / w).max(down / h),
            Aspect::Pixel => 1.0,
        };
        let size = ((w * scale).round() as u32, (h * scale).round() as u32);
        let heard = matches!(self.sound, SoundState::On);
        Outcome {
            device: settings.device.clone(),
            by_hand,
            mode,
            factor: now.factor,
            each: if generated {
                now.refreshes_per_image
            } else {
                0
            },
            delay: now.delay_refreshes,
            keep_every: now.keep_every,
            guarded: now.stutter_guard,
            forced: forced.filter(|_| matters),
            images: generated.then(|| Images {
                params: params(settings, self.engine),
                quality: quality(settings, self.engine),
                margin: settings.margin,
                auto_degrade: settings.auto_degrade,
            }),
            enlarged,
            size,
            // The window's filter leaves a picture alone that has the right size.
            sharpness: (size != source).then_some(settings.sharpness),
            levels: self.levels(&mode).shown(settings.range),
            sliders: [
                settings.brightness,
                settings.contrast,
                settings.saturation,
                settings.gamma,
            ],
            push: push.filter(|_| responds == Responds::On),
            // What has a refresh of its own waits for that in any case.
            sync: match settings.sync() {
                ScreenSync::Auto if now.delay_refreshes > 0 => ScreenSync::Hidup,
                sync => sync,
            },
            audio_output: settings.audio_output.clone(),
            // When something comes makes no difference if it is silent.
            sound: heard.then_some(match settings.volume {
                0 => (0, 0),
                volume => (volume, settings.audio_offset_ms),
            }),
            stats: settings.stats,
            light: b30_media::Look::from(settings)
                .with_room(self.headroom.now)
                .light,
            on_top: (!self.fullscreen).then_some(settings.always_on_top),
            controls_hide_s: (!self.hidden).then_some(settings.controls_hide_s),
        }
    }

    /// What the app knows once the source and the pipeline have followed the settings.
    fn facts(&self, settings: &Settings) -> Facts {
        let (_, mode) = self.runs(settings);
        let (_, content) = self.rate(settings, &mode);
        let device = DeviceInfo {
            id: "0x1".to_owned(),
            name: "USB Video".to_owned(),
            model: "Model".to_owned(),
            kind: DeviceKind::Card,
            modes: self.card.to_vec(),
        };
        Facts {
            devices: vec![device.clone()],
            outputs: vec![("tv".to_owned(), "TV".to_owned())],
            status: SourceStatus {
                state: SourceState::Live,
                device: Some(device),
                mode: Some(mode),
                wanted: asked(settings, self.most_pixels).1.wanted(),
                frame_size: Some((mode.width, mode.height)),
                ..Default::default()
            },
            sound: self.sound.clone(),
            stats: Stats {
                content,
                out_fps: 60.0,
                upscale: self.enlarged(settings, &mode).map(|(engine, _)| engine),
                ..Default::default()
            },
            display_hz: self.display_hz,
            room: self.room,
            headroom: self.headroom,
            fullscreen: self.fullscreen,
            hidden: self.hidden,
            smooth: Smooth {
                most_pixels: self.most_pixels,
                engine: self.engine,
            },
            levels: Some(self.levels(&mode)),
            slow_panel: self.slow_panel,
            responds: self.push(settings).1,
            ..Default::default()
        }
    }
}

/// The settings with each value of a row, or of a slider with its ends and its middle.
fn values(row: &Row, settings: &Settings, facts: &Facts) -> Vec<Settings> {
    let with = |change: &dyn Fn(&mut Settings)| {
        let mut settings = settings.clone();
        change(&mut settings);
        settings
    };
    match &row.kind {
        Kind::Choice { titles, set, .. } => {
            let all = 0..titles.len();
            all.map(|i| with(&|s| set(s, i))).collect()
        }
        Kind::Slider {
            range: (from, to),
            set,
            ..
        } => {
            let all = [*from, (from + to) / 2, *to];
            all.map(|v| with(&|s| set(s, v))).to_vec()
        }
        Kind::Switch { set, .. } => [false, true]
            .map(|on| with(&|s| set(s, facts, on)))
            .to_vec(),
        Kind::List { items, set, .. } => {
            let all = items(settings, facts).into_iter();
            all.map(|(_, value)| with(&|s| set(s, &value))).collect()
        }
        Kind::Button { .. } => Vec::new(),
    }
}

/// Always the same numbers, but in no order.
struct Dice(u64);

impl Dice {
    fn pick<T: Clone>(&mut self, of: &[T]) -> T {
        // Marsaglia's xorshift.
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        of[(self.0 >> 33) as usize % of.len()].clone()
    }
}

#[test]
fn no_setting_does_nothing_without_saying_so() {
    let mut dice = Dice(0x2545_f491_4f6c_dd1d);
    let by_hand = [
        "",
        "2560 1440 60 875704438 true",
        "1280 720 60 875704438 false",
    ];
    assert_eq!(u32::from_be_bytes(*b"420v"), 875_704_438);
    let mut said = vec![0; ROWS.len()];
    let mut found = BTreeMap::new();
    // Every mode, signal, card, game and engine, and whatever else there is by chance.
    for round in 0..4 {
        for mode in [FrameGenMode::Direct, FrameGenMode::Smooth] {
            for signal in Signal::ALL {
                for card in CARDS {
                    for game in [30, 40, 60, 120] {
                        for engine in [FrameGenEngine::Apple, FrameGenEngine::Own] {
                            let mut settings = Settings {
                                mode,
                                output: dice.pick(OutputFps::ALL),
                                quality: dice.pick(MotionQuality::ALL),
                                content: dice.pick(ContentOverride::ALL),
                                upscale: dice.pick(Upscale::ALL),
                                aspect: dice.pick(Aspect::ALL),
                                glow: dice.pick(Glow::ALL),
                                sharpness: dice.pick(&[0, 50, 100]),
                                reserve: dice.pick(&[0, 1, 2]),
                                stutter_guard: dice.pick(&[false, true]),
                                screen_sync: dice.pick(ScreenSync::ALL),
                                response: dice.pick(Response::ALL),
                                ..Settings::default()
                            };
                            settings.choose_signal(*signal);
                            // The saved one first, which most have.
                            settings.capture_mode = if round < 2 {
                                String::new()
                            } else {
                                dice.pick(&by_hand).to_owned()
                            };
                            let around = Around {
                                card,
                                game,
                                engine,
                                display_hz: dice.pick(&[120, 120, 60, 144]),
                                room: dice.pick(&[
                                    (3600, 2338),
                                    (3840, 2160),
                                    (1920, 1080),
                                    (1300, 700),
                                ]),
                                headroom: dice.pick(&[
                                    b30_media::Headroom::NONE,
                                    b30_media::Headroom {
                                        now: 1.0,
                                        most: 5.0,
                                    },
                                    b30_media::Headroom {
                                        now: 1.4,
                                        most: 1.4,
                                    },
                                    b30_media::Headroom {
                                        now: 5.0,
                                        most: 5.0,
                                    },
                                ]),
                                most_pixels: dice.pick(&[HD, HD, QHD, 0]),
                                fullscreen: dice.pick(&[false, true]),
                                hidden: dice.pick(&[false, true]),
                                sound: dice.pick(&[SoundState::On, SoundState::Denied]),
                                compressed: dice.pick(&[Levels::Squeezed, Levels::Video]),
                                slow_panel: dice.pick(&[false, true]),
                                way: dice.pick(&[1, 2]),
                                torn: dice.pick(&[false, true]),
                            };
                            for (row, said) in ROWS.iter().zip(&mut said) {
                                match check(row, &settings, &around) {
                                    Ok(idle) => *said += idle,
                                    // The first of each row is enough.
                                    Err(wrong) => _ = found.entry(row.label).or_insert(wrong),
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let found: Vec<_> = found
        .iter()
        .map(|(row, wrong)| format!("{row}: {wrong}"))
        .collect();
    assert!(found.is_empty(), "{}", found.join("\n\n"));
    // Or this would find nothing.
    for (row, said) in ROWS.iter().zip(said) {
        let idles = said > 0;
        let always = [
            "Brightness",
            "Contrast",
            "Saturation",
            "Gamma",
            "Card",
            "Cari ulang mode",
            "Output suara",
            "Izin mikrofon",
            "Statistik",
            "Tes gerak",
            "Slider warna yang lama",
            "Sinyal untuk game ini",
        ];
        assert_ne!(idles, always.contains(&row.label), "{}", row.label);
    }
}

/// Returns how many values of the row say that they do nothing, or what is wrong with them.
fn check(row: &Row, settings: &Settings, around: &Around) -> Result<usize, String> {
    let values = values(row, settings, &around.facts(settings));
    let all: Vec<_> = values
        .iter()
        .map(|settings| {
            let why = (row.idle)(settings, &around.facts(settings));
            (around.outcome(settings), why)
        })
        .collect();
    let same = |a: &Outcome, b: &Outcome| match row.label {
        // Direct and Smooth each have a signal of their own. What Smooth is there for is to generate.
        "Mode" => a.factor == b.factor,
        "Deteksi fps konten" => a == b,
        // A rate that was chosen is only of interest there.
        _ => a.but_for_the_rate() == b.but_for_the_rate(),
    };
    let with = |i: usize| format!("{:?}\n{around:?}", values[i]);
    // Who changes it in the bar, in the menu or with a key does not see the row.
    for (settings, (_, why)) in values.iter().zip(&all) {
        let Some(why) = why.as_ref().filter(|_| ELSEWHERE.contains(&row.label)) else {
            continue;
        };
        let facts = around.facts(settings);
        for before in values.iter().filter(|before| *before != settings) {
            let changed = text::changed(before, settings).ok_or("a change that nobody sees")?;
            let told = changed.notice(settings, &facts, false);
            if told.is_none_or(|(text, _)| !text.ends_with(why)) {
                return Err(format!("only its row says {why:?}: {settings:?}"));
            }
        }
    }
    for (i, (outcome, why)) in all.iter().enumerate() {
        let others = all.iter().enumerate().filter(|(j, _)| *j != i);
        let mut twins = others.filter(|(_, (other, _))| same(outcome, other));
        let Some(why) = why else {
            if let Some((j, _)) = twins.find(|(_, (_, why))| why.is_none()) {
                let (one, other) = (with(i), with(j));
                return Err(format!("neither says that it does nothing: {one}\n{other}"));
            }
            continue;
        };
        if twins.next().is_none() {
            return Err(format!("it does something, but says {why:?}: {}", with(i)));
        }
        if !why.ends_with('.') || why.chars().count() > 130 {
            return Err(format!("not a short sentence: {why}"));
        }
    }
    Ok(all.iter().filter(|(_, why)| why.is_some()).count())
}

/// Whatever is said about a preset, nothing below it moves.
#[test]
fn the_lines_about_a_preset_fit_the_panel() {
    // The panel's font, and its width without the margins and what a label keeps free by itself.
    let (font, room) = (NSFont::systemFontOfSize(11.0), 516.0);
    // SAFETY: a constant that AppKit defines.
    let key = unsafe { NSFontAttributeName };
    let look = NSDictionary::from_slices::<NSString>(&[key], &[&*font as &AnyObject]);
    let width = |text: &str| {
        let (new, text) = (NSAttributedString::alloc(), NSString::from_str(text));
        // SAFETY: a font is what belongs to this key.
        let text =
            unsafe { NSAttributedString::initWithString_attributes(new, &text, Some(&look)) };
        text.size().width
    };
    let mut long = BTreeMap::new();
    for preset in Preset::ALL {
        for signal in Signal::ALL {
            for upscale in Upscale::ALL {
                for (card, game) in [
                    (CARDS[0], 30),
                    (CARDS[1], 60),
                    (CARDS[2], 0),
                    (CARDS[3], 120),
                ] {
                    for (reserve, content) in
                        [(0, ContentOverride::Auto), (2, ContentOverride::F60)]
                    {
                        let around = Around {
                            card,
                            game,
                            engine: FrameGenEngine::Apple,
                            display_hz: 120,
                            room: (3600, 2338),
                            headroom: b30_media::Headroom::NONE,
                            most_pixels: HD,
                            fullscreen: false,
                            hidden: false,
                            sound: SoundState::On,
                            compressed: Levels::Squeezed,
                            slow_panel: true,
                            way: 2,
                            torn: false,
                        };
                        let mut settings = Settings {
                            upscale: *upscale,
                            ..Settings::default()
                        };
                        settings.apply_preset(*preset);
                        settings.choose_signal(*signal);
                        (settings.reserve, settings.content) = (reserve, content);
                        let hint = preset_hint(&settings, &around.facts(&settings));
                        assert_eq!(hint.lines().count(), 2, "{hint}");
                        for line in hint.lines() {
                            let width = width(line);
                            if width > room {
                                long.insert(line.to_owned(), width as u32);
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(long.is_empty(), "{long:#?}");
}

/// This Mac and this card, with a game at 30.
fn here() -> Around {
    Around {
        card: CARDS[0],
        game: 30,
        display_hz: 120,
        room: (3600, 2338),
        headroom: b30_media::Headroom {
            now: 2.0,
            most: 16.0,
        },
        engine: FrameGenEngine::Apple,
        most_pixels: b30_media::SMOOTH_PIXELS,
        fullscreen: true,
        hidden: false,
        sound: SoundState::On,
        compressed: Levels::Squeezed,
        slow_panel: true,
        way: 2,
        torn: false,
    }
}

/// Choosing another preset once changed little more than its name: the size of the signal and AI stayed as they were. What is
/// said on each, and what comes of it, is the same now, whatever was set before.
#[test]
fn every_preset_does_something_of_its_own() {
    let around = here();
    let mut by_hand = Settings {
        mode: FrameGenMode::Direct,
        output: OutputFps::F60,
        upscale: Upscale::Off,
        content: ContentOverride::F120,
        reserve: 2,
        ..Settings::default()
    };
    by_hand.choose_signal(Signal::Qhd60);
    for before in [Settings::default(), by_hand] {
        let with = |preset| {
            let mut settings = before.clone();
            settings.apply_preset(preset);
            settings
        };
        // What it says, the signal, images per frame, whether AI enlarges, and whether lamps shine.
        let table = [
            (
                Preset::OpenWorld,
                "4K, 30 jadi 60 fps",
                (2160, 60),
                2,
                false,
                false,
            ),
            (
                Preset::Rpg,
                "4K, 30 jadi 60 fps",
                (2160, 60),
                2,
                false,
                true,
            ),
            (
                Preset::Balapan,
                "1080p + AI, 30 jadi 60 fps",
                (1080, 60),
                2,
                true,
                false,
            ),
            (
                Preset::Olahraga,
                "4K, sampai 60 fps",
                (2160, 60),
                1,
                false,
                false,
            ),
            (
                Preset::Shooter,
                "1080p, sampai 120 fps",
                (1080, 120),
                1,
                false,
                false,
            ),
            (
                Preset::Fighting,
                "1080p, sampai 60 fps",
                (1080, 60),
                1,
                false,
                false,
            ),
        ];
        for (preset, says, signal, factor, by_ai, shines) in table {
            let settings = with(preset);
            let now = around.outcome(&settings);
            let promise = preset_promise(preset, &before, &around.facts(&before));
            assert_eq!(promise, says, "{preset:?}");
            assert_eq!(
                (now.mode.height, now.mode.nominal_fps()),
                signal,
                "{preset:?}"
            );
            assert_eq!((now.factor, now.keep_every), (factor, 1), "{preset:?}");
            let ai = now
                .enlarged
                .is_some_and(|(engine, _)| engine != UpscaleEngine::Fast);
            assert_eq!(ai, by_ai, "{preset:?}");
            assert_eq!(now.light > 100, shines, "{preset:?}");
        }
        for (i, one) in Preset::ALL.iter().enumerate() {
            for other in &Preset::ALL[i + 1..] {
                let [a, b] = [one, other].map(|p| around.outcome(&with(*p)));
                // Not only something that has no effect with this engine.
                assert_ne!(a, b, "{one:?} and {other:?} come to the same");
            }
        }
    }
}

/// On the card stands what the preset will do, with any card, game, display and engine, before it is chosen and after.
#[test]
fn a_preset_promises_what_it_does() {
    let mut wide = BTreeMap::new();
    let mut seen = std::collections::BTreeSet::new();
    let engines = [
        (FrameGenEngine::Own, QHD),
        (FrameGenEngine::Apple, b30_media::SMOOTH_PIXELS),
    ];
    for card in CARDS {
        for game in [0, 30, 60, 120] {
            for (engine, most_pixels) in engines {
                for (display_hz, room) in [(60, (1920, 1080)), (120, (3600, 2338))] {
                    let around = Around {
                        card,
                        game,
                        engine,
                        most_pixels,
                        display_hz,
                        room,
                        ..here()
                    };
                    for from in Preset::ALL {
                        let mut before = Settings::default();
                        before.apply_preset(*from);
                        let facts = around.facts(&before);
                        for to in Preset::ALL {
                            let mut after = before.clone();
                            after.apply_preset(*to);
                            let now = around.outcome(&after);
                            let says = preset_promise(*to, &before, &facts);
                            let size = match now.mode.height {
                                2160 => "4K".to_owned(),
                                1440 => "2K".to_owned(),
                                height => format!("{height}p"),
                            };
                            let ai = now.enlarged.is_some_and(|(e, _)| e != UpscaleEngine::Fast);
                            let ai = if ai { " + AI" } else { "" };
                            let of_30 = around.plan(&after, &now.mode, ContentRate::F30);
                            let rest = match (after.mode, of_30.factor) {
                                (FrameGenMode::Direct, _) => {
                                    format!("sampai {} fps", now.mode.nominal_fps())
                                }
                                (_, 1) => "tanpa frame buatan".to_owned(),
                                (_, factor) => format!("30 jadi {} fps", 30 * factor),
                            };
                            assert_eq!(says, format!("{size}{ai}, {rest}"), "{to:?} {around:?}");
                            let width = crate::look::width(&says, &crate::look::detail_font());
                            if width > CARD {
                                wide.insert(says.clone(), width as u32);
                            }
                            seen.insert(says);
                        }
                    }
                }
            }
        }
    }
    assert!(wide.is_empty(), "{wide:#?}");
    assert!(seen.len() > 6, "{seen:#?}");
    for preset in Preset::ALL {
        let title = preset_text(*preset).title;
        let width = crate::look::width(title, &crate::look::Kind::Card.font());
        assert!(width <= CARD, "{title}: {width}");
    }
}

/// What a card of the panel has for its text: three of them beside each other in 512 points.
const CARD: f64 = (512.0 - 16.0) / 3.0 - 2.0 * crate::look::CARD_PAD;
