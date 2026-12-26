//! What the app says. Nothing here knows AppKit.

use b30_core::cadence::ContentRate;
use b30_core::plan::{Able, GenPlan};
use b30_core::settings::{
    Aspect, ColorRange, ContentOverride, FrameGenMode, OutputFps, Preset, Response, ScreenSync,
    Settings, Signal, Upscale,
};
use b30_core::source_state::SourceState;
use b30_media::{
    CaptureMode, Condition, Damage, DeviceInfo, DeviceKind, FrameGenEngine, Levels, MediaError,
    MotionSpeed, Responds, Slow, SoundState, SoundStats, SourceStatus, Stats, Trouble,
    UpscaleEngine, able, enlarges, generates, is_steady, plan_input, rank_modes, test_lanes,
};

use crate::feed::asked;
use crate::figures::Figures;
use crate::store::OldSliders;

/// All that the controls show besides the settings.
#[derive(Clone, Debug, Default)]
pub struct Facts {
    pub status: SourceStatus,
    /// Every video device that can be chosen, and every output for sound as ID and name.
    pub devices: Vec<DeviceInfo>,
    pub outputs: Vec<(String, String)>,
    pub sound: SoundState,
    pub sound_stats: SoundStats,
    pub stats: Stats,
    /// The last rate of the game that was known, see [`LastRate`].
    pub last_rate: ContentRate,
    /// What is told about them in numbers.
    pub figures: Figures,
    pub display_hz: u32,
    /// The Mac's own display could do 120 Hz, but is set to less.
    pub promotion_off: bool,
    /// How many pixels there are for the picture, across and down. 0 if that is not known.
    pub room: (u32, u32),
    /// How much light above white the display has. Until macOS had time to make room for it: how much it could have.
    pub headroom: b30_media::Headroom,
    pub fullscreen: bool,
    pub demo: bool,
    /// `H` was pressed.
    pub hidden: bool,
    pub smooth: Smooth,
    /// This Mac has nothing that enlarges the picture with AI.
    pub no_ai: bool,
    /// How long each frame waited for that in Direct, when it last did, in milliseconds.
    pub ai_ms: Option<f32>,
    /// What frames take from the card's stamp until this app has them, in milliseconds. `None` if the card does not say.
    pub before_app_ms: Option<f32>,
    /// Of the picture on the screen. `None` before the first.
    pub levels: Option<Levels>,
    /// Whether the pixels of the display are slow, and what the setting for that does now.
    pub slow_panel: bool,
    pub responds: Responds,
    /// The test picture "Tes gerak" is shown in place of the game, at this speed.
    pub testing: Option<MotionSpeed>,
    /// The left half of the picture is as the card sends it, to compare. It is never saved.
    pub comparing: bool,
    /// The names of the two halves leave no room for the statistics in a window as small as this.
    pub cramped: bool,
    /// What the picture sliders were before this version put them back, as long as they can be had again.
    pub old_sliders: Option<OldSliders>,
}

impl Facts {
    /// How fast the game runs, or ran when it was last to be seen. This is for what the settings make of the game. What is said
    /// to be so at the moment goes by the reading alone.
    fn game(&self) -> ContentRate {
        match self.stats.content {
            ContentRate::Unknown => self.last_rate,
            rate => rate,
        }
    }
}

/// Remembers the rate of the game. A picture that stands still does not show it, and that is how most games are paused, which
/// is when somebody has time to look at the settings.
#[derive(Debug, Default)]
pub struct LastRate {
    rate: ContentRate,
    /// What it was read from and how: the same game, as far as anybody can tell.
    with: Option<(
        ContentOverride,
        SourceState,
        Option<CaptureMode>,
        Option<DeviceInfo>,
    )>,
}

impl LastRate {
    /// The last one that was known, after another look at the figures.
    pub fn see(&mut self, settings: &Settings, facts: &Facts) -> ContentRate {
        let status = &facts.status;
        let with = Some((
            settings.content,
            status.state,
            status.mode,
            status.device.clone(),
        ));
        if self.with != with {
            *self = LastRate {
                rate: ContentRate::Unknown,
                with,
            };
        }
        if facts.stats.content != ContentRate::Unknown {
            self.rate = facts.stats.content;
        }
        self.rate
    }
}

/// What Smooth can do in this version and on this Mac.
#[derive(Clone, Copy, Debug)]
pub struct Smooth {
    /// The largest frames that it generates images between, see [`b30_media::SMOOTH_PIXELS`].
    pub most_pixels: u64,
    pub engine: FrameGenEngine,
}

impl Default for Smooth {
    fn default() -> Smooth {
        Smooth {
            most_pixels: 1920 * 1088,
            engine: FrameGenEngine::Own,
        }
    }
}

/// What to say instead of showing the video.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Message {
    pub text: String,
    /// Whether it comes with a button to the camera settings.
    pub settings_button: bool,
}

/// `None` when there is a picture to show.
pub fn message(status: &SourceStatus, settings: &Settings) -> Option<Message> {
    let text = match (status.state, &status.error) {
        (SourceState::Live, _) => return None,
        (SourceState::NoDevice, _) => match chosen_name(settings) {
            Some(name) => &format!("Menunggu {name}. Untuk card lain, pilih Auto di Setelan."),
            None => "Colok capture card untuk mulai",
        },
        (SourceState::NeedsPermission, _) => "Izinkan akses kamera supaya gambar card bisa tampil",
        (SourceState::Denied, _) => "Izin kamera dimatikan",
        (SourceState::Busy, None | Some(MediaError::DeviceBusy)) => {
            "Card sedang dipakai app lain. Tutup OBS atau QuickTime."
        }
        (SourceState::Busy, Some(error)) => &format!("Card tidak bisa dibuka: {error}"),
        (SourceState::Starting, _) => match status.trying {
            Some(mode) => &format!(
                "Mencari mode terbaik untuk card. Mencoba {}.",
                mode_name(&mode)
            ),
            None => "Menyambungkan ke card",
        },
        (SourceState::NoSignal, _) => "Tidak ada sinyal. Cek HDMI, dan matikan HDCP di PS5.",
        (SourceState::Lost, _) => "Card terputus. Menunggu tersambung lagi.",
    };
    Some(Message {
        text: text.to_owned(),
        settings_button: status.state == SourceState::Denied,
    })
}

/// The name of the device that was chosen by hand.
fn chosen_name(settings: &Settings) -> Option<&str> {
    settings
        .device
        .rsplit('\t')
        .next()
        .filter(|n| !n.is_empty())
}

/// What the user should know about the picture that is shown. `None` when all is as chosen.
pub fn trouble(settings: &Settings, now: &Condition) -> Option<&'static str> {
    if now.trouble == Some(Trouble::Drawing) {
        return Some("Gambar macet. Mencoba lagi.");
    }
    if settings.mode != FrameGenMode::Smooth {
        return None;
    }
    if now.trouble == Some(Trouble::Generating) {
        return Some("Smooth belum bisa dipakai. Sementara memakai Direct.");
    }
    Some(match (now.degraded?, now.paused) {
        (Slow::Screen, true) => "Layar Mac sedang lambat. Frame buatan dijeda dulu.",
        (Slow::Screen, false) => "Layar Mac sedang lambat. Frame buatan dikurangi dulu.",
        (Slow::Gpu, true) => "Mac sedang berat. Frame buatan dijeda dulu.",
        (Slow::Gpu, false) => "Mac sedang berat. Smooth diringankan dulu.",
    })
}

/// Why no images come out of Smooth at the moment, whatever the settings and the game are: it fails, or it waits until the Mac
/// has time again. Then the frames go the way of Direct, with the delay of that.
fn stopped(settings: &Settings, stats: &Stats) -> Option<&'static str> {
    let now = Condition {
        trouble: stats
            .trouble
            .filter(|trouble| *trouble == Trouble::Generating),
        degraded: stats.degraded,
        paused: stats.degraded.is_some() && stats.factor <= 1,
        ..Condition::default()
    };
    trouble(settings, &now).filter(|_| now.trouble.is_some() || now.paused)
}

/// Why there are fewer images per second than chosen, if the user can do something about it.
pub fn display_limit(settings: &Settings, facts: &Facts) -> Option<&'static str> {
    promotion_hint(facts).filter(|_| settings.output == OutputFps::F120)
}

/// What makes a display quicker that could be. Whoever asks for that hears it, whatever is chosen now.
pub fn promotion_hint(facts: &Facts) -> Option<&'static str> {
    facts.promotion_off.then_some(if facts.display_hz == 60 {
        "Layar Mac di 60 Hz. Pilih ProMotion di Pengaturan Layar."
    } else {
        "Layar Mac tidak di 120 Hz. Pilih ProMotion di Pengaturan Layar."
    })
}

/// As long as the slider is there. Nothing else turns the sound off, and the next start has it back.
pub const NO_VOLUME: &str = "Tanpa suara: volume di 0. Geser Volume ke kanan.";

/// Why nothing is to be heard, if the user should know: the volume first, as whatever else is wrong would not be heard anyway.
pub fn silence(settings: &Settings, state: &SoundState) -> Option<&'static str> {
    let volume = (settings.volume == 0).then_some(NO_VOLUME);
    volume.or_else(|| no_sound(state))
}

/// Why no sound comes from the card. A device that is not known is asked about instead.
pub fn no_sound(state: &SoundState) -> Option<&'static str> {
    match state {
        SoundState::Off | SoundState::Starting | SoundState::On | SoundState::Resting => None,
        SoundState::NeedsPermission => Some("Tanpa suara: menunggu izin mikrofon"),
        SoundState::Denied => Some("Tanpa suara: izin mikrofon dimatikan"),
        SoundState::NoInput => Some("Tanpa suara: input suara card tidak ditemukan"),
        SoundState::Stuck => Some("Tanpa suara: perangkat suara terbuka tapi diam. Mencoba lagi."),
        SoundState::Failed(_) => {
            Some("Tanpa suara: perangkat suara tidak bisa dibuka. Mencoba lagi.")
        }
    }
}

/// Why nobody hears how loud it is.
pub fn volume_idle(settings: &Settings, state: &SoundState) -> Option<String> {
    no_sound(state)
        .filter(|_| settings.volume > 0)
        .map(|_| "Belum ada suara. Alasannya ada di Output suara.".to_owned())
}

/// Why nobody hears what another setting for the sound does.
pub fn sound_idle(settings: &Settings, state: &SoundState) -> Option<String> {
    if settings.volume == 0 {
        return Some("Tidak terdengar selama Volume 0.".to_owned());
    }
    volume_idle(settings, state)
}

/// Whether this device is a capture card, so that it may be opened. Only the user can say that.
#[derive(Clone, Debug, PartialEq)]
pub struct Question(pub DeviceInfo);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Answer {
    /// It is, so its picture is shown and its sound is heard.
    Card,
    Refused,
}

pub fn question(facts: &Facts) -> Option<Question> {
    facts.status.asking.first().cloned().map(Question)
}

/// Remembers the answer for this very device.
pub fn answer(settings: &mut Settings, device: &DeviceInfo, answer: Answer) {
    let choice = device.choice();
    let lists = [
        (&mut settings.video_devices, Answer::Card),
        (&mut settings.refused_devices, Answer::Refused),
    ];
    for (list, on) in lists {
        list.retain(|known| *known != choice);
        if answer == on {
            list.push(choice.clone());
        }
    }
}

impl Question {
    pub fn title(&self) -> String {
        format!("Apakah \u{201c}{}\u{201d} capture card kamu?", self.0.name)
    }

    pub fn detail(&self) -> &'static str {
        "Perangkat ini belum dikenali. Kalau ini webcam, kamera dan mikrofonnya yang akan terbuka."
    }

    /// The buttons, the most likely one first.
    pub fn answers(&self) -> [(&'static str, Answer); 2] {
        // Without a model nobody can tell which sound is its own, so there is none.
        let yes = if self.0.model.is_empty() {
            "Ya, pakai gambarnya"
        } else {
            "Ya, pakai gambar dan suara"
        };
        [(yes, Answer::Card), ("Bukan", Answer::Refused)]
    }
}

/// A number the way it is written in Indonesia, without a zero after the comma.
pub fn number(value: f32) -> String {
    let text = format!("{value:.1}").replace('.', ",");
    text.strip_suffix(",0").map(str::to_owned).unwrap_or(text)
}

/// Like "2560 x 1440, 60 fps".
pub fn mode_name(mode: &CaptureMode) -> String {
    let fps = number((mode.fps * 10.0).round() as f32 / 10.0);
    format!("{} x {}, {fps} fps", mode.width, mode.height)
}

/// With how the device sends it, for the list of all modes.
pub fn mode_title(mode: &CaptureMode) -> String {
    let format = match &mode.fourcc.to_be_bytes() {
        // macOS decodes MJPEG by itself and then calls it NV12.
        b"420v" | b"420f" if mode.compressed => "MJPEG".to_owned(),
        b"dmb1" | b"jpeg" | b"mjpg" | b"MJPG" => "MJPEG".to_owned(),
        b"yuvs" | b"2vuy" => "YUV 4:2:2".to_owned(),
        b"420v" | b"420f" => "NV12".to_owned(),
        b"avc1" => "H.264".to_owned(),
        b"hvc1" => "HEVC".to_owned(),
        other => other.escape_ascii().to_string(),
    };
    format!("{}, {format}", mode_name(mode))
}

pub fn device_title(device: &DeviceInfo) -> String {
    let kind = match device.kind {
        DeviceKind::Card => "",
        DeviceKind::Unknown => " (belum dikenali)",
        DeviceKind::Camera => " (webcam)",
        DeviceKind::Virtual => " (virtual)",
    };
    format!("{}{kind}", device.name)
}

pub fn fps(rate: ContentRate) -> Option<u32> {
    match rate {
        ContentRate::Unknown => None,
        ContentRate::F30 => Some(30),
        ContentRate::F40 => Some(40),
        ContentRate::F60 => Some(60),
        ContentRate::F120 => Some(120),
    }
}

/// The rate that was chosen for the game by hand.
fn rate_by_hand(settings: &Settings) -> Option<u32> {
    match settings.content {
        ContentOverride::Auto => None,
        ContentOverride::F30 => Some(30),
        ContentOverride::F40 => Some(40),
        ContentOverride::F60 => Some(60),
        ContentOverride::F120 => Some(120),
    }
}

/// The line above the controls: the input, the content and what is made of it, and the delay.
pub fn status_line(facts: &Facts) -> [String; 3] {
    let live = facts.status.state == SourceState::Live;
    let input = match (&facts.status.mode, facts.status.frame_size) {
        _ if facts.demo => "Demo 2K 60".to_owned(),
        _ if !live => return ["Belum ada gambar".to_owned(), String::new(), String::new()],
        (Some(mode), size) => {
            let size = size.unwrap_or((mode.width, mode.height));
            format!("{} {}", size_name(size), mode.nominal_fps())
        }
        (None, _) => String::new(),
    };
    let rate = match facts.figures.rates(facts.display_hz) {
        (Some(game), Some(out)) => format!("{game} ke {out} fps"),
        (Some(game), None) => format!("{game} fps"),
        (None, Some(_)) => "fps dicari".to_owned(),
        (None, None) => format!("gambar {STILL}"),
    };
    let about = if facts.stats.unsynced { "~" } else { "" };
    let delay = match facts.figures.delay_ms {
        None => "delay - ms".to_owned(),
        Some(ms) if facts.before_app_ms.is_some() => format!("delay {about}{ms:.0} ms"),
        Some(ms) => format!("delay app {about}{ms:.0} ms"),
    };
    [input, rate, delay]
}

/// In place of a rate while the picture stands still, see [`Stats::still`].
pub const STILL: &str = "diam";

/// Why the numbers in the corner are not there although they are switched on.
pub fn statistics_idle(settings: &Settings, facts: &Facts) -> Option<String> {
    let why = "Statistik tampil lagi setelah Bandingkan selesai, karena jendela terlalu kecil.";
    (settings.stats && facts.cramped).then(|| why.to_owned())
}

/// What the numbers in the corner are.
pub fn statistics_hint(facts: &Facts) -> String {
    let delay = match facts.before_app_ms {
        Some(before) => {
            format!("delay dari card sampai layar ({before:.0} ms di antaranya sebelum app)")
        }
        None => "delay app".to_owned(),
    };
    format!(
        "Angka kecil di pojok kiri atas, tombol I. Isinya fps game dan fps di layar saat ini, {delay}, beban CPU dan GPU Mac."
    )
}

/// How much sooner the smallest signal is there than the one that Direct uses, for those who want the least delay. Measured
/// with this kind of card, which compresses the larger ones: 18.5 ms from the stamp to the app at 1080p, 26.6 at 2K and 31.2 at
/// 4K, medians of 12 to 18 frames each.
pub fn quicker_signal(settings: &Settings, facts: &Facts) -> Option<String> {
    let (ms, than) = match settings.signal_now() {
        Signal::Uhd60 => (12, "4K 60"),
        Signal::Qhd60 => (8, "2K 60"),
        _ => return None,
    };
    let is = |signal, how| sent(signal, facts) == Some(how);
    let holds = is(settings.signal_now(), Sent::Compressed) && is(Signal::Fhd60, Sent::Raw);
    // There AI has something to do, and would take as long.
    let without = if settings.upscale == Upscale::Neural {
        " tanpa AI"
    } else {
        ""
    };
    (holds && settings.capture_mode.is_empty())
        .then(|| format!("Sinyal 1080p 60{without} sekitar {ms} ms lebih cepat dari {than}."))
}

/// The button that takes the purer signal, and which one that is.
pub const BETTER: (&str, Signal) = ("Pakai 1080p 60", Signal::Fhd60);

/// Whether the card compresses the pictures that come now, more than 60 in a second, and has a signal of the same size with 60
/// that it sends whole: so do cards with 1080p. That one is better for every game with 30 or 60.
pub fn has_purer_signal(facts: &Facts) -> bool {
    let live = facts.status.state == SourceState::Live;
    let Some(mode) = facts.status.mode.filter(|_| live) else {
        return false;
    };
    let as_large = |(w, h, _)| (w, h) == size(&mode);
    is_squeezed(&mode)
        && BETTER.1.wanted().is_some_and(as_large)
        && sent(BETTER.1, facts) == Some(Sent::Raw)
}

/// It has more frames than most games, and had to be compressed for that.
fn is_squeezed(mode: &CaptureMode) -> bool {
    mode.nominal_fps() > 60 && mode.compressed
}

/// The rate of the game, if the signal has more frames than that needs. One with 40 does need 120: in 60 its pictures would
/// stay for 17 and 33 ms in turn.
fn too_quick(facts: &Facts) -> Option<u32> {
    let live = facts.status.state == SourceState::Live;
    let mode = facts.status.mode.filter(|_| live)?;
    fps(facts.stats.content).filter(|game| 60 % game == 0 && mode.nominal_fps() > 60)
}

/// Why the game in the picture does better with the purer signal, if so.
pub fn better_signal(facts: &Facts) -> Option<String> {
    let game = too_quick(facts).filter(|_| has_purer_signal(facts))?;
    let mode = facts.status.mode?;
    Some(format!(
        "Sinyal {} {} terkompresi dan tidak lebih mulus untuk game {game} fps. 1080p 60 dikirim tanpa kompresi.",
        size_name(size(&mode)),
        mode.nominal_fps()
    ))
}

/// What is said about that over the picture, without being asked. Only in Smooth: whoever takes 120 frames for Direct may want
/// the least delay, and which of the two signals is here sooner nobody has measured.
pub fn signal_offer(settings: &Settings, facts: &Facts) -> Option<String> {
    better_signal(facts).filter(|_| settings.mode == FrameGenMode::Smooth)
}

/// Whether to look from time to time if there is something to offer: only while such a mode runs, and until it was offered for
/// that one.
pub fn may_offer(
    settings: &Settings,
    mode: Option<&CaptureMode>,
    offered: Option<&CaptureMode>,
) -> bool {
    let told = |mode| offered.is_some_and(|last: &CaptureMode| last.is_same(mode));
    let smooth = settings.mode == FrameGenMode::Smooth;
    smooth && mode.is_some_and(|mode| is_squeezed(mode) && !told(mode))
}

/// The same in the panel, where it stays whatever the game does.
pub fn better_signal_hint(facts: &Facts) -> String {
    better_signal(facts).unwrap_or_else(|| match fps(facts.stats.content) {
        Some(game) => {
            format!("Game {game} fps butuh sinyal ini. 1080p 60 tanpa kompresi, tapi hanya 60 fps.")
        }
        None => {
            "Untuk game 30 dan 60 fps, 1080p 60 lebih jernih: dikirim tanpa kompresi.".to_owned()
        }
    })
}

/// How the card sends the picture for a signal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sent {
    Raw,
    Compressed,
    /// The card has no such mode.
    Never,
}

/// As far as it is known.
fn sent(signal: Signal, facts: &Facts) -> Option<Sent> {
    let wanted = signal.wanted()?;
    let is_it = |m: &CaptureMode| (m.width, m.height, m.nominal_fps()) == wanted;
    let sent = |compressed| {
        if compressed {
            Sent::Compressed
        } else {
            Sent::Raw
        }
    };
    let status = &facts.status;
    if let Some(mode) = status.mode.filter(is_it) {
        return Some(sent(mode.compressed));
    }
    let modes = &status.device.as_ref()?.modes;
    if modes.is_empty() {
        return None;
    }
    // Uncompressed is taken first, unless it did not keep up.
    let failed = |mode: &CaptureMode| {
        let mut trials = status.trials.iter();
        trials.any(|t| t.result.mode.is_same(mode) && !is_steady(&t.result))
    };
    let of_it = || modes.iter().filter(|m| is_it(m));
    let raw = of_it().any(|m| !m.compressed && !failed(m));
    let compressed = of_it().any(|m| m.compressed);
    Some(match of_it().next() {
        None => Sent::Never,
        Some(_) => sent(compressed && !raw),
    })
}

fn signal_name(signal: Signal) -> &'static str {
    match signal {
        Signal::Uhd60 => "4K 60 fps",
        Signal::Qhd120 => "2K 120 fps",
        Signal::Qhd60 => "2K 60 fps",
        Signal::Fhd120 => "1080p 120 fps",
        Signal::Fhd60 => "1080p 60 fps",
        Signal::Auto => "Auto, delay paling kecil",
    }
}

/// Auto is not the same in both: images that are generated wait anyway, so Smooth takes the most detail.
fn signal_name_in(mode: FrameGenMode, signal: Signal) -> &'static str {
    match (mode, signal) {
        (FrameGenMode::Smooth, Signal::Auto) => "Auto, gambar terbesar",
        _ => signal_name(signal),
    }
}

/// With how the card sends it, as far as that is known, or that Smooth takes another one.
pub fn signal_title(signal: Signal, settings: &Settings, facts: &Facts) -> String {
    let chosen = Settings {
        signal_smooth: signal,
        capture_mode: String::new(),
        ..settings.clone()
    };
    let how = match sent(signal, facts) {
        Some(Sent::Never) => ", tidak ada di card",
        _ if instead(&chosen, facts).is_some() => ", belum bisa di Smooth",
        None => "",
        Some(Sent::Raw) => ", tanpa kompresi",
        Some(Sent::Compressed) => ", terkompresi",
    };
    format!("{}{how}", signal_name_in(settings.mode, signal))
}

/// What to say once about pictures that the card sends damaged.
pub fn damage(damage: Option<Damage>) -> Option<&'static str> {
    Some(match damage?.instead {
        Some(_) => "Gambar dari card rusak. Pindah ke mode tanpa kompresi.",
        None => "Gambar dari card rusak. Cek kabel HDMI dan USB.",
    })
}

/// As it is called on a PS5.
fn size_name((width, height): (u32, u32)) -> String {
    match (width, height) {
        (3840, 2160) => "4K".to_owned(),
        (2560, 1440) => "2K".to_owned(),
        _ => format!("{height}p"),
    }
}

fn size(mode: &CaptureMode) -> (u32, u32) {
    (mode.width, mode.height)
}

/// What Smooth asks the card for instead of what was chosen for it, and the size of that.
fn other_signal(settings: &Settings, facts: &Facts) -> Option<(&'static str, String)> {
    let (mode, signal) = asked(settings, facts.smooth.most_pixels);
    let chosen = match CaptureMode::from_text(&settings.capture_mode) {
        Some(_) if mode.is_some() => return None,
        Some(by_hand) => size(&by_hand),
        None if signal == settings.signal_now() => return None,
        // Nobody told Auto anything else.
        None => settings.signal_now().wanted().map(|(w, h, _)| (w, h))?,
    };
    Some((
        signal_name(signal).trim_end_matches(" fps"),
        size_name(chosen),
    ))
}

/// What Smooth asks the card for instead of what was chosen for it, and why.
pub fn instead(settings: &Settings, facts: &Facts) -> Option<String> {
    let (runs, not_yet) = other_signal(settings, facts)?;
    Some(format!(
        "Smooth jalan di {runs}, karena frame buatan di {not_yet} belum bisa."
    ))
}

/// All that Smooth does otherwise than chosen, for whoever just chose it: the picture may get smaller and nothing be
/// generated all the same.
fn smooth_note(settings: &Settings, facts: &Facts) -> Option<String> {
    let idle = smooth_idle(settings, facts);
    match (idle, other_signal(settings, facts)) {
        (Some(idle), Some((runs, _))) => Some(format!("Smooth jalan di {runs}. {idle}")),
        (Some(idle), None) => Some(idle),
        (None, _) => instead(settings, facts),
    }
}

/// Why Smooth generates nothing between frames of this size, which come although it asks for smaller ones.
fn too_large(size: (u32, u32), settings: &Settings, facts: &Facts) -> Option<String> {
    let most = facts.smooth.most_pixels;
    if generates(size, most) {
        return None;
    }
    let of = |signal: Signal| signal.wanted().map(|(w, h, _)| (w, h));
    let mut works = [Signal::Uhd60, Signal::Qhd60, Signal::Fhd60]
        .into_iter()
        .filter(|signal| of(*signal).is_some_and(|size| generates(size, most)));
    let Some(largest) = works.clone().next().and_then(of) else {
        return Some("Frame buatan belum ada di versi ini. Gambar tampil apa adanya.".to_owned());
    };
    let is_there = |signal: &Signal| sent(*signal, facts) != Some(Sent::Never);
    // A new search only finds the same if the card does not have what was chosen.
    let advice = if is_there(&asked(settings, most).1) {
        " Coba Cari ulang mode.".to_owned()
    } else {
        let other = works.find(is_there).map(signal_name);
        other.map_or(String::new(), |name| format!(" Pilih {name} di Resolusi."))
    };
    Some(format!(
        "Card mengirim {}, frame buatan baru bisa sampai {}.{advice}",
        size_name(size),
        size_name(largest)
    ))
}

/// Why Smooth would do nothing with what is chosen now, as far as that is known.
pub fn smooth_idle(settings: &Settings, facts: &Facts) -> Option<String> {
    if settings.mode != FrameGenMode::Smooth {
        return None;
    }
    if let Some(why) = stopped(settings, &facts.stats) {
        return Some(why.to_owned());
    }
    let size = size_in(FrameGenMode::Smooth, settings, facts);
    if let Some(why) = size.and_then(|size| too_large(size, settings, facts)) {
        return Some(why);
    }
    let (rate, hz) = (facts.game(), facts.display_hz);
    let fps = fps(rate)?;
    if plan(settings, rate, hz, facts).factor > 1 {
        return None;
    }
    let faster = Settings {
        output: OutputFps::F120,
        ..settings.clone()
    };
    // Nobody else said so.
    let by_hand = rate_by_hand(settings) == Some(fps);
    let faster_helps = plan(&faster, rate, hz, facts).factor > 1;
    let game = if by_hand {
        format!("Kamu memilih game {fps} fps")
    } else if fps < 60 && !faster_helps {
        format!("Game {fps} fps belum bisa diberi frame buatan")
    } else {
        format!("Game sudah {fps} fps")
    };
    Some(if faster_helps {
        format!("{game}. Pilih Output 120 fps supaya framegen jalan.")
    } else if fps < hz && plan(&faster, rate, 120, facts).factor > 1 {
        // Images would come unevenly.
        format!("Layar {hz} Hz tidak pas untuk frame buatan. Pilih 120 Hz di Pengaturan Layar.")
    } else {
        // Both a preset and the corner have one line for all of it.
        match larger_in_direct(settings, facts) {
            _ if by_hand => format!("{game}, jadi tampil apa adanya. Kalau salah, pilih Auto."),
            Some(size) if fps < 60 => format!("{game}. Pilih Direct supaya gambarnya {size}."),
            Some(size) => {
                format!("{game}, jadi tampil apa adanya. Pilih Direct supaya gambarnya {size}.")
            }
            None => format!("{game}, jadi tampil apa adanya tanpa tambahan delay."),
        }
    })
}

/// How large the picture is in Direct, where the card may send a larger one than Smooth asks for.
fn larger_in_direct(settings: &Settings, facts: &Facts) -> Option<String> {
    let direct = size_in(FrameGenMode::Direct, settings, facts)?;
    let smooth = size_in(FrameGenMode::Smooth, settings, facts)?;
    let pixels = |(w, h): (u32, u32)| u64::from(w) * u64::from(h);
    (pixels(direct) > pixels(smooth)).then(|| size_name(direct))
}

/// The size of the picture in Direct for a game with 60 real frames per second, if Smooth would only make that smaller.
pub fn sixty_in_direct(settings: &Settings, facts: &Facts) -> Option<String> {
    let made = plan(settings, ContentRate::F60, facts.display_hz, facts).factor;
    larger_in_direct(settings, facts).filter(|_| made <= 1)
}

/// Of the frames that the card sends in this mode, or will send.
fn size_in(mode: FrameGenMode, settings: &Settings, facts: &Facts) -> Option<(u32, u32)> {
    let settings = Settings {
        mode,
        ..settings.clone()
    };
    let (by_hand, signal) = asked(&settings, facts.smooth.most_pixels);
    let by_hand = by_hand.filter(|mode| is_offered(mode, facts));
    if let Some(mode) = by_hand {
        return Some(size(&mode));
    }
    let (wanted, status) = (signal.wanted(), &facts.status);
    // What the card made of it, once it has.
    let answer = status.mode.as_ref().filter(|_| status.wanted == wanted);
    let wanted = wanted.filter(|_| sent(signal, facts) != Some(Sent::Never));
    answer.map(size).or(wanted.map(|(w, h, _)| (w, h)))
}

/// Whether another search for modes drops the one that was chosen by hand: it is used now, and such a one is never measured.
pub fn search_forgets(settings: &Settings, facts: &Facts) -> bool {
    let (by_hand, _) = asked(settings, facts.smooth.most_pixels);
    by_hand.is_some()
}

/// Whether the card has this mode, as far as that is known. How it was sent when it was saved does not matter.
fn is_offered(mode: &CaptureMode, facts: &Facts) -> bool {
    let modes = facts.status.device.as_ref().map(|device| &device.modes);
    let is_it = |m: &CaptureMode| {
        let compressed = m.compressed;
        m.is_same(&CaptureMode {
            compressed,
            ..*mode
        })
    };
    modes.is_none_or(|modes| modes.is_empty() || modes.iter().any(is_it))
}

/// Why the card is not asked for the mode that was chosen by hand.
pub fn by_hand_idle(settings: &Settings, facts: &Facts) -> Option<String> {
    let by_hand = CaptureMode::from_text(&settings.capture_mode)?;
    if let Some(why) = instead(settings, facts) {
        return Some(format!("{why} Direct tetap memakai pilihanmu."));
    }
    (!is_offered(&by_hand, facts)).then(|| match &facts.status.mode {
        Some(mode) => format!(
            "Card ini tidak punya mode pilihanmu. Dipakai: {}.",
            mode_name(mode)
        ),
        None => "Card ini tidak punya mode pilihanmu, jadi dipilih otomatis.".to_owned(),
    })
}

/// What the choice of a signal comes to, where that is not what it says.
pub fn signal_idle(settings: &Settings, facts: &Facts) -> Option<String> {
    let status = &facts.status;
    let (by_hand, signal) = asked(settings, facts.smooth.most_pixels);
    if by_hand.is_some_and(|mode| is_offered(&mode, facts)) {
        return None;
    }
    let smooth = settings.mode == FrameGenMode::Smooth;
    let wanted = signal.wanted();
    // While the source still goes by the choice before, its mode says nothing about this one.
    let answer = status.mode.filter(|_| status.wanted == wanted);
    if let (Some(wanted), Some(mode)) = (wanted, answer)
        && wanted != (mode.width, mode.height, mode.nominal_fps())
    {
        let without = if smooth && !generates(size(&mode), facts.smooth.most_pixels) {
            ", tanpa frame buatan"
        } else {
            ""
        };
        let (name, mode) = (signal_name(signal), mode_name(&mode));
        return Some(format!("Card belum bisa {name}. Dipakai: {mode}{without}."));
    }
    if let Some(why) = by_hand_idle(settings, facts) {
        return Some(why);
    }
    if let Some(why) = instead(settings, facts) {
        return Some(format!("{why} Pilihanmu tetap tersimpan."));
    }
    match answer {
        _ if settings.signal_now() != Signal::Auto => None,
        Some(mode) => Some(format!("Auto sekarang memakai {}.", mode_name(&mode))),
        None if signal != Signal::Auto => {
            Some(format!("Auto di Smooth memakai {}.", signal_name(signal)))
        }
        None => None,
    }
}

/// What to choose, or what runs instead of what was chosen.
pub fn signal_hint(settings: &Settings, facts: &Facts) -> String {
    if let Some(Damage { mode, instead }) = &facts.status.damage {
        let broken = format!("Gambar {} rusak", mode_name(mode));
        return match instead {
            Some(instead) => format!("{broken}, jadi dipakai {}.", mode_name(instead)),
            None => format!("{broken}, cek kabel HDMI dan USB atau pilih yang lain."),
        };
    }
    let quick = settings
        .signal_now()
        .wanted()
        .is_some_and(|(.., fps)| fps > 60);
    let is = |signal, how| sent(signal, facts) == Some(how);
    if !settings.capture_mode.is_empty() {
        "Yang dipakai adalah pilihanmu di Mode capture. Pilih di sini untuk menggantinya."
    } else if let Some(game) = too_quick(facts).filter(|_| quick) {
        return format!(
            "Sinyal 120 fps tidak membuat game {game} fps lebih mulus. Yang butuh hanya game 40 dan 120 fps."
        );
    } else if settings.mode == FrameGenMode::Smooth {
        // Measured, see `quicker_signal`.
        if is(Signal::Fhd60, Sent::Raw) && is(Signal::Uhd60, Sent::Compressed) {
            "Khusus Smooth, Direct punya pilihan sendiri. 1080p 60 tanpa kompresi dan paling cepat, 4K 60 lebih detail tapi sekitar 12 ms lebih lambat."
        } else {
            "Khusus Smooth, Direct punya pilihan sendiri. Auto memakai yang terbesar untuk frame buatan."
        }
    } else {
        "Samakan dengan resolusi di PS5. Kalau card tidak sanggup, app memilih seperti Auto."
    }
    .to_owned()
}

/// In the order of [`Upscale::ALL`].
pub const UPSCALE: [&str; 3] = ["Mati", "Cepat", "AI"];

/// Says which one is on, where there is no title beside it.
pub fn upscale_title(choice: Upscale) -> String {
    let at = Upscale::ALL.iter().position(|u| *u == choice);
    format!("Upscale: {}", UPSCALE[at.unwrap_or(0)])
}

/// What each choice does, and what waits for it. How long is measured, see [`upscale_hint`].
pub fn upscale_about(choice: Upscale) -> &'static str {
    match choice {
        Upscale::Off => "Gambar diperbesar dengan filter biasa, tanpa beban tambahan.",
        Upscale::Cepat => {
            "Memperbesar di GPU dengan tepi lebih tajam. Bukan AI, jadi detail tidak bertambah."
        }
        // What it costs in Smooth nobody has measured on the screen yet.
        Upscale::Neural => {
            "AI memperjelas garis dan detail. Di Direct tiap frame menunggu AI dulu."
        }
    }
}

/// Whether the picture can be enlarged like this in Smooth too, where images that are generated have to look the same.
fn enlarges_in_smooth(upscale: Upscale) -> bool {
    let smooth = Settings {
        mode: FrameGenMode::Smooth,
        upscale,
        ..Settings::default()
    };
    enlarges(&smooth, (1920, 1080), (3840, 2160), 30).is_some()
}

/// Why nothing enlarges the picture at the moment although the user wants it, if so.
pub fn upscale_idle(settings: &Settings, facts: &Facts) -> Option<String> {
    if settings.upscale == Upscale::Off {
        return None;
    }
    if settings.mode == FrameGenMode::Smooth && !enlarges_in_smooth(settings.upscale) {
        let direct = Settings {
            mode: FrameGenMode::Direct,
            ..settings.clone()
        };
        return Some(match upscale_idle(&direct, facts) {
            Some(why) => format!("Belum jalan di Smooth. Di Direct {}", within(&why)),
            None => "Belum jalan di Smooth, hanya di Direct.".to_owned(),
        });
    }
    let room = Some(facts.room).filter(|(w, h)| *w > 0 && *h > 0);
    let runs = |sharpness, size, fps| {
        let settings = Settings {
            sharpness,
            ..settings.clone()
        };
        enlarges(&settings, size, facts.room, fps).is_some()
    };
    let coming = coming(settings, facts).filter(|_| room.is_some());
    // Of all that decides, each is asked about with the rest as good as it gets.
    let never = |sharpness, most_fps: u32| {
        coming.is_some_and(|(size, fps)| !runs(sharpness, size, most_fps.min(fps)))
    };
    let why = if settings.upscale == Upscale::Neural && facts.no_ai {
        "Tidak jalan: model AI tidak ada di Mac ini. Pilih Cepat."
    } else if settings.aspect == Aspect::Pixel {
        "Tidak dipakai di Pixel asli. Pilih Fit atau Fill di Aspek."
    } else if never(100, 60) {
        let place = if facts.fullscreen { "layar" } else { "jendela" };
        // The other choices of the same row lead nowhere, so what does.
        let smaller = if runs(settings.sharpness, (1920, 1080), 60) {
            " Baru jalan di sinyal lebih kecil, misalnya 1080p 60."
        } else {
            ""
        };
        return Some(format!(
            "Tidak dipakai: gambar sudah sebesar {place}.{smaller}"
        ));
    } else if never(settings.sharpness, 60) {
        "Mati selama Kekuatan upscale 0, karena itu porsi AI di gambar."
    } else if never(settings.sharpness, u32::MAX) {
        "Tidak sempat di sinyal 120 fps. Pilih Cepat, atau sinyal 60 fps."
    } else if facts.stats.upscale_slow {
        "Belum sanggup di Mac ini, jadi dimatikan dulu. Nanti dicoba lagi."
    } else if coming.is_some_and(|(size, fps)| is_filter_for_ai(settings, size, facts.room, fps)) {
        "AI di Smooth baru sampai sinyal 1080p. Sekarang memakai filter Cepat."
    } else {
        return None;
    };
    Some(why.to_owned())
}

/// Whether the filter stands in for AI for frames of this size, as it does in Smooth where they are large.
fn is_filter_for_ai(settings: &Settings, size: (u32, u32), room: (u32, u32), fps: u32) -> bool {
    let engine = enlarges(settings, size, room, fps).map(|(engine, _)| engine);
    settings.upscale == Upscale::Neural && engine == Some(UpscaleEngine::Fast)
}

/// Whether the button for it is lit. One that is lit and does nothing says something that is not so.
pub fn is_enlarging(settings: &Settings, facts: &Facts) -> bool {
    settings.upscale != Upscale::Off && upscale_idle(settings, facts).is_none()
}

/// Of the frames that come now.
fn frame_size(facts: &Facts) -> Option<(u32, u32)> {
    let status = &facts.status;
    let size = status.frame_size.or(status.mode.as_ref().map(size));
    size.filter(|(w, h)| *w > 0 && *h > 0)
}

/// Size and rate of the frames that come, or that will come once the card is asked for what these settings want: Direct and
/// Smooth each have a signal of their own, and a preset may change the mode.
fn coming(settings: &Settings, facts: &Facts) -> Option<((u32, u32), u32)> {
    let (by_hand, signal) = asked(settings, facts.smooth.most_pixels);
    let by_hand = by_hand.filter(|mode| is_offered(mode, facts));
    let status = &facts.status;
    let come_already = match &by_hand {
        Some(by_hand) => status.mode.is_some_and(|mode| mode.is_same(by_hand)),
        // Nothing is asked for in a demo.
        None => status.wanted.is_none() || status.wanted == signal.wanted(),
    };
    let now = frame_size(facts);
    let now = now.map(|size| (size, status.mode.map_or(60, |mode| mode.nominal_fps())));
    let wanted = signal.wanted().map(|(w, h, fps)| ((w, h), fps));
    // Not every card has what is asked for. Then it is the nearest that it has.
    let modes = status.device.as_ref().map_or(&[][..], |card| &card.modes);
    let nearest = || rank_modes(modes, signal.wanted()).into_iter().next();
    let then = by_hand.or_else(nearest);
    let then = then.map(|mode| (size(&mode), mode.nominal_fps()));
    if come_already {
        now
    } else {
        then.or(wanted).or(now)
    }
}

/// How much larger the picture becomes. It is as large as the window: more pixels than that nobody could see.
fn enlarged_to(settings: &Settings, facts: &Facts) -> Option<String> {
    let (from, fps) = coming(settings, facts)?;
    let (_, to) = enlarges(settings, from, facts.room, fps)?;
    let pixels = |(w, h): (u32, u32)| f64::from(w) * f64::from(h);
    let times = format!("{:.1}", pixels(to) / pixels(from)).replace('.', ",");
    let times = times.trim_end_matches(",0");
    Some(format!(
        "{} jadi {} x {}, {times}x piksel.",
        size_name(from),
        to.0,
        to.1
    ))
}

/// What the choice costs, and what it does now.
pub fn upscale_hint(settings: &Settings, facts: &Facts) -> String {
    let about = match enlarged_to(settings, facts) {
        Some(size) => format!("{size} {}", upscale_about(settings.upscale)),
        None => upscale_about(settings.upscale).to_owned(),
    };
    if settings.upscale == Upscale::Off {
        return about;
    }
    let stats = &facts.stats;
    let engine = match stats.upscale {
        // Without a picture there is nothing to say about now.
        _ if stats.out_fps == 0.0 => return about,
        Some(engine) => engine_name(engine),
        None => return format!("{about} Sekarang belum jalan."),
    };
    // It takes longer than one refresh at 120 Hz, but not always, so images come unevenly without a reserve.
    let uneven = waits(settings, facts)
        && is_ai(stats)
        && settings.reserve == 0
        && settings.sync() != ScreenSync::Mati
        && facts.display_hz >= 120;
    let advice = if uneven {
        " Gerakan lebih rata dengan Buffer cadangan 1 frame."
    } else {
        ""
    };
    let delay = match stats.upscale_ms {
        // There it is what the generator waits for the enlarged pair, and not how much later anything is on the screen.
        _ if settings.mode == FrameGenMode::Smooth => String::new(),
        ..0.5 => ", tanpa tambahan delay".to_owned(),
        ms => format!(", delay +{ms:.0} ms"),
    };
    format!("{about} Sekarang jalan: {engine}{delay}.{advice}")
}

/// What runs has the name of the choice that it is for.
fn engine_name(engine: UpscaleEngine) -> &'static str {
    match engine {
        UpscaleEngine::Fast => UPSCALE[1],
        _ => UPSCALE[2],
    }
}

/// Whether what is shown now went through AI.
fn is_ai(stats: &Stats) -> bool {
    stats
        .upscale
        .is_some_and(|engine| engine != UpscaleEngine::Fast)
}

fn refreshes_ms(refreshes: u32, display_hz: u32) -> f64 {
    f64::from(refreshes) * 1e3 / f64::from(display_hz.max(1))
}

/// So many refreshes in whole milliseconds, like "+8 ms".
fn added(refreshes: u32, display_hz: u32) -> String {
    format!("+{:.0} ms", refreshes_ms(refreshes, display_hz))
}

/// What each spare frame adds.
pub fn reserve_hint(reserve: u8, display_hz: u32) -> String {
    added(reserve.into(), display_hz)
}

/// Why spare frames are not used. Direct has them only for frames that AI enlarges and that wait for the screen: for others
/// they would only be more delay.
pub fn reserve_idle(settings: &Settings, facts: &Facts) -> Option<String> {
    let punctual = is_punctual(facts);
    if settings.mode == FrameGenMode::Smooth {
        return if punctual {
            let why =
                "Khusus Direct. Di Smooth hampir semua frame buatan tepat waktu tanpa cadangan.";
            Some(why.to_owned())
        } else {
            images_idle(settings, facts)
        };
    }
    let why = if settings.sync() == ScreenSync::Mati {
        "Tidak dipakai selama Sinkron layar mati."
    } else if !waits(settings, facts) {
        "Di Direct hanya dipakai selama AI jalan."
    } else {
        return None;
    };
    Some(if punctual {
        why.to_owned()
    } else {
        format!("{why} Untuk Smooth tetap berlaku.")
    })
}

/// Whether images of this Mac's engine are in time without spare refreshes, see [`Able::punctual`].
fn is_punctual(facts: &Facts) -> bool {
    able(facts.smooth.engine).punctual
}

/// Why the stutter guard adds nothing, neither images nor delay.
pub fn guard_idle(settings: &Settings, facts: &Facts) -> Option<String> {
    if is_punctual(facts) {
        return Some("Tidak dipakai di Mac ini, supaya delay di Smooth tetap kecil.".to_owned());
    }
    images_idle(settings, facts)
}

/// Whether every frame waits until AI has enlarged it. In Smooth they wait for the images between them anyway.
pub fn waits(settings: &Settings, facts: &Facts) -> bool {
    settings.mode == FrameGenMode::Direct
        && settings.upscale == Upscale::Neural
        && upscale_idle(settings, facts).is_none()
}

/// What it means for the picture and for the delay, and what Auto does now.
pub fn sync_hint(settings: &Settings, facts: &Facts) -> String {
    let about = match settings.screen_sync {
        ScreenSync::Auto => {
            "Tidak menunggu layar selama gambar utuh, jadi delay lebih kecil. Kalau ada yang sobek, app menunggu layar."
        }
        ScreenSync::Hidup => "Gambar selalu utuh, tapi delay di Direct lebih besar.",
        ScreenSync::Mati => {
            "Delay paling kecil, tapi gambar bisa terlihat sobek di gerakan cepat. Angka delay jadi perkiraan."
        }
    };
    if settings.screen_sync != ScreenSync::Auto || facts.stats.out_fps == 0.0 {
        return about.to_owned();
    }
    let now = if facts.stats.unsynced {
        "tidak menunggu"
    } else {
        "menunggu"
    };
    format!("{about} Sekarang {now}.")
}

/// Why the choice makes no difference.
pub fn sync_idle(settings: &Settings, facts: &Facts) -> Option<String> {
    if settings.mode == FrameGenMode::Smooth {
        return Some("Hanya untuk Direct. Di Smooth selalu hidup.".to_owned());
    }
    // Then every image has a refresh of its own.
    (settings.screen_sync == ScreenSync::Auto && is_spared(settings, facts))
        .then(|| "Dengan Buffer cadangan, Auto selalu menunggu layar.".to_owned())
}

/// What the settings add to the delay of Direct with nothing else on, for the content as it is. Nobody knows how long AI takes
/// before it has run once, so then it says that this comes on top.
pub fn delay_hint(settings: &Settings, facts: &Facts) -> String {
    let refreshes = match settings.mode {
        FrameGenMode::Smooth if stopped(settings, &facts.stats).is_some() => 0,
        FrameGenMode::Smooth => smooth_plan(settings, facts).delay_refreshes,
        FrameGenMode::Direct if reserve_idle(settings, facts).is_none() => settings.reserve.into(),
        FrameGenMode::Direct => 0,
    };
    let ms = refreshes_ms(refreshes, facts.display_hz);
    match ai_ms(settings, facts) {
        Some(Some(ai)) => format!("+{:.0} ms", ms + ai),
        Some(None) => format!("+{ms:.0} ms dan AI"),
        None => format!("+{ms:.0} ms"),
    }
}

/// How long every frame waits for AI, as far as it was measured. `None` if none does.
fn ai_ms(settings: &Settings, facts: &Facts) -> Option<Option<f64>> {
    let ms = ai_now_ms(&facts.stats).or(facts.ai_ms);
    waits(settings, facts).then(|| ms.map(f64::from))
}

/// How long every frame waits for AI at the moment. `None` if none does.
pub fn ai_now_ms(stats: &Stats) -> Option<f32> {
    Some(stats.upscale_ms).filter(|ms| is_ai(stats) && *ms > 0.0)
}

/// The same as a sentence, which names what no mode and no preset adds.
pub fn delay_line(settings: &Settings, facts: &Facts) -> String {
    let delay = delay_hint(settings, facts);
    let Some(ai) = ai_ms(settings, facts) else {
        return format!("Tambahan delay {delay}.");
    };
    let spare = settings.reserve > 0 && reserve_idle(settings, facts).is_none();
    let what = if spare {
        "AI dan Buffer cadangan"
    } else {
        "AI"
    };
    match ai {
        Some(_) => format!("{what} menambah {}.", delay.trim_start_matches('+')),
        None => format!("{what} menambah delay."),
    }
}

/// What the stutter guard alone adds.
pub fn guard_hint(settings: &Settings, facts: &Facts) -> String {
    let with = |stutter_guard| {
        let settings = Settings {
            stutter_guard,
            ..settings.clone()
        };
        smooth_plan(&settings, facts).delay_refreshes
    };
    added(with(true) - with(false), facts.display_hz)
}

/// What Smooth makes of the content. If its rate is not known, of one that the output doubles, or one that the engine can
/// do.
fn smooth_plan(settings: &Settings, facts: &Facts) -> GenPlan {
    let smooth = Settings {
        mode: FrameGenMode::Smooth,
        ..settings.clone()
    };
    let of = |rate| plan(&smooth, rate, facts.display_hz, facts);
    match (facts.game(), settings.output) {
        (ContentRate::Unknown, OutputFps::F120) if of(ContentRate::F60).factor > 1 => {
            of(ContentRate::F60)
        }
        (ContentRate::Unknown, _) => of(ContentRate::F30),
        (rate, _) => of(rate),
    }
}

/// What the pipeline makes of a game with this rate.
fn plan(settings: &Settings, rate: ContentRate, display_hz: u32, facts: &Facts) -> GenPlan {
    let Smooth {
        most_pixels,
        engine,
    } = facts.smooth;
    let size = size_in(FrameGenMode::Smooth, settings, facts);
    let allowed = size.is_none_or(|size| generates(size, most_pixels));
    let able = if allowed { able(engine) } else { Able::NOTHING };
    let waits = waits(settings, facts);
    plan_input(settings, rate, display_hz, able, waits).plan(rate)
}

/// What becomes of the game on the screen with these settings, where that is not what it has. Says nothing before its rate is
/// known.
pub fn comes_out(settings: &Settings, facts: &Facts) -> Option<String> {
    let rate = facts.game();
    let game = fps(rate).filter(|_| facts.status.state == SourceState::Live)?;
    if stopped(settings, &facts.stats).is_some() {
        return None;
    }
    let plan = plan(settings, rate, facts.display_hz, facts);
    // A Mac that does not keep up makes fewer than planned.
    let slower = facts.stats.degraded.is_some();
    let factor = if slower {
        facts.stats.factor.clamp(1, plan.factor)
    } else {
        plan.factor
    };
    let shown = game * factor / plan.keep_every.max(1);
    (shown != game).then(|| format!("Game {game} fps jadi {shown} fps di layar."))
}

/// Why a setting for generated images does nothing now.
pub fn images_idle(settings: &Settings, facts: &Facts) -> Option<String> {
    match settings.mode {
        FrameGenMode::Direct => Some("Hanya dipakai di Smooth.".to_owned()),
        FrameGenMode::Smooth => smooth_idle(settings, facts).map(|_| {
            "Tidak dipakai selama tidak ada frame buatan. Alasannya ada di Mode.".to_owned()
        }),
    }
}

/// Apple's engine has one quality, see [`b30_media::quality`].
pub fn quality_idle(settings: &Settings, facts: &Facts) -> Option<String> {
    let one = facts.smooth.engine == FrameGenEngine::Apple;
    let one = one.then(|| {
        "Tidak berpengaruh di Mac ini: frame buatannya selalu dibuat dengan satu kualitas."
            .to_owned()
    });
    one.or_else(|| images_idle(settings, facts))
}

/// Apple's engine keeps text by itself, see [`b30_media::params`].
pub fn hud_idle(settings: &Settings, facts: &Facts) -> Option<String> {
    let always = facts.smooth.engine == FrameGenEngine::Apple;
    let always = always
        .then(|| "Tidak berpengaruh di Mac ini: teks dan ikon yang diam selalu dijaga.".to_owned());
    always.or_else(|| images_idle(settings, facts))
}

/// Why both outputs show the same.
pub fn output_idle(settings: &Settings, facts: &Facts) -> Option<String> {
    let hz = facts.display_hz;
    let screen = || match promotion_hint(facts) {
        Some(why) => why.to_owned(),
        None => format!("Layar ini hanya {hz} Hz."),
    };
    // Whatever the game does.
    if hz <= 60 {
        return Some(screen());
    }
    if stopped(settings, &facts.stats).is_some() {
        return images_idle(settings, facts);
    }
    let rate = facts.game();
    let fps = fps(rate)?;
    let with = |output| {
        let settings = Settings {
            output,
            ..settings.clone()
        };
        plan(&settings, rate, hz, facts)
    };
    let shown = with(OutputFps::F60);
    if differ(&shown, &with(OutputFps::F120)) {
        None
    } else if hz < 120 {
        Some(screen())
    } else if shown.factor > 1 {
        Some(format!(
            "Sama saja untuk game {fps} fps: di Mac ini jadi {} fps di layar.",
            fps * shown.factor
        ))
    } else {
        images_idle(settings, facts)
    }
}

/// Whether the choice between 60 and 120 can ever do anything with this signal, on this display and with this engine. Where it
/// cannot, it is not offered.
pub fn output_counts(settings: &Settings, facts: &Facts) -> bool {
    let hz = facts.display_hz;
    let most = coming(settings, facts).map_or(60, |(_, fps)| fps);
    let with = |output, rate| {
        let settings = Settings {
            output,
            ..settings.clone()
        };
        plan(&settings, rate, hz, facts)
    };
    [
        (30, ContentRate::F30),
        (40, ContentRate::F40),
        (60, ContentRate::F60),
        (120, ContentRate::F120),
    ]
    .into_iter()
    .filter(|(fps, _)| *fps <= most)
    .any(|(_, rate)| differ(&with(OutputFps::F60, rate), &with(OutputFps::F120, rate)))
}

/// What there is to see with these settings, in a few words: the size of the picture, what enlarges it, and how many images there
/// are. Of what the card is known to send, else of what it is asked for.
pub fn promise(settings: &Settings, facts: &Facts) -> String {
    let Some((size, fps)) = coming(settings, facts) else {
        return String::new();
    };
    let by_ai = enlarges(settings, size, facts.room, fps)
        .is_some_and(|(engine, _)| engine != UpscaleEngine::Fast);
    let ai = if by_ai { " + AI" } else { "" };
    let size = size_name(size);
    if settings.mode == FrameGenMode::Direct {
        return format!("{size}{ai}, sampai {fps} fps");
    }
    match plan(settings, ContentRate::F30, facts.display_hz, facts).factor {
        1 => format!("{size}{ai}, tanpa frame buatan"),
        factor => format!("{size}{ai}, 30 jadi {} fps", 30 * factor),
    }
}

/// Whether anybody would see a difference between these.
fn differ(a: &GenPlan, b: &GenPlan) -> bool {
    let what = |plan: &GenPlan| {
        let each = plan.refreshes_per_image * u32::from(plan.factor > 1);
        (plan.factor, each, plan.delay_refreshes, plan.keep_every)
    };
    what(a) != what(b)
}

/// Why it makes no difference which rate the game has, or which one was chosen for it: the pipeline goes by another one that it
/// sees.
pub fn content_idle(settings: &Settings, facts: &Facts) -> Option<String> {
    if let Some(chosen) = rate_by_hand(settings) {
        let mode = facts.status.mode.as_ref();
        if mode.is_some_and(|mode| mode.nominal_fps() < chosen) {
            return Some("Sinyal tidak sampai segitu, jadi fps game dideteksi sendiri.".to_owned());
        }
        if let Some(fps) = fps(facts.stats.content).filter(|fps| *fps != chosen) {
            return Some(format!(
                "Game terbaca {fps} fps, jadi pilihanmu tidak dipakai."
            ));
        }
    }
    let rates = [
        ContentRate::F30,
        ContentRate::F40,
        ContentRate::F60,
        ContentRate::F120,
    ];
    let signal = facts.status.mode.map_or(60, |mode| mode.nominal_fps());
    let mut plans = rates
        .into_iter()
        .filter(|rate| fps(*rate).is_some_and(|fps| fps <= signal))
        .map(|rate| plan(settings, rate, facts.display_hz, facts));
    let first = plans.next()?;
    if plans.any(|plan| differ(&first, &plan)) {
        None
    } else {
        images_idle(settings, facts)
    }
}

/// That it is the rate which was chosen for the game by hand that leaves Smooth nothing to do, if so.
pub fn by_hand_note(settings: &Settings, facts: &Facts) -> Option<String> {
    let chosen = rate_by_hand(settings)?;
    smooth_idle(settings, facts).filter(|_| fps(facts.stats.content) == Some(chosen))
}

/// How fast the test picture moves, in the order of [`MotionSpeed::ALL`], and what leaves it.
pub const SPEEDS: [&str; 3] = ["Pelan", "Sedang", "Cepat"];
pub const BACK: &str = "Kembali ke game";

/// To a key that changes what the game looks like, which nobody sees then.
pub const TESTING: &str = "Tes gerak masih terbuka. Tekan Esc untuk kembali ke game.";

/// To whoever wants to compare, or is done with it.
pub const COMPARING: &str = "Bagian gambar yang sama dua kali: kiri asli dari card, kanan hasil Bye30FPS. Tekan B untuk selesai.";
pub const COMPARED: &str = "Perbandingan selesai";
pub const NOTHING_TO_COMPARE: &str = "Belum ada gambar untuk dibandingkan.";

/// What the left and the right half are while they are compared, with what is counted and runs now and not with what is set.
/// The numbers are those in the corner.
pub fn halves(facts: &Facts) -> [String; 2] {
    let (game, out) = facts.figures.rates(facts.display_hz);
    let rate = |fps: Option<u32>| fps.map(|fps| format!("{fps} fps"));
    let engine = facts.stats.upscale.map(|engine| match engine {
        UpscaleEngine::Fast => format!("Upscale {}", engine_name(engine)),
        _ => engine_name(engine).to_owned(),
    });
    let join = |parts: [Option<String>; 3]| {
        let parts: Vec<_> = parts.into_iter().flatten().collect();
        parts.join(", ")
    };
    [
        join([Some("Asli".to_owned()), rate(game), None]),
        join([Some("Bye30FPS".to_owned()), rate(out.or(game)), engine]),
    ]
}

/// Which lanes the test picture has on this display. What to look at is written in the picture itself.
pub fn test_hint(facts: &Facts) -> String {
    if facts.testing.is_some() {
        return "Sedang terbuka. Tekan Esc untuk kembali ke game.".to_owned();
    }
    let lanes: Vec<_> = test_lanes(facts.display_hz)
        .map(|fps| fps.to_string())
        .collect();
    let lanes = lanes.join(", ");
    let lanes = match lanes.rsplit_once(", ") {
        Some((first, last)) => format!("{first} dan {last}"),
        None => lanes,
    };
    format!("Lihat sendiri beda {lanes} fps dan Respon layar, berdampingan di layar ini.")
}

/// Whether every frame waits for a refresh of its own in Direct: spare frames are only for what AI enlarges.
fn is_spared(settings: &Settings, facts: &Facts) -> bool {
    settings.reserve > 0 && waits(settings, facts)
}

/// Why no slow pixels are pushed although they should be, or what Auto makes of it.
pub fn response_idle(settings: &Settings, facts: &Facts) -> Option<String> {
    if settings.response == Response::Off {
        return None;
    }
    let direct = Settings {
        mode: FrameGenMode::Direct,
        ..settings.clone()
    };
    let auto = settings.response == Response::Auto;
    Some(match facts.responds {
        Responds::NotToGenerated if settings.mode == FrameGenMode::Smooth => {
            let there = if is_spared(&direct, facts) {
                ""
            } else {
                " Di Direct jalan."
            };
            format!("Berhenti selama ada frame buatan, supaya gambar tidak berkedip.{there}")
        }
        // Until the first frame of another mode the pipeline still speaks of the one before.
        Responds::NotToGenerated if is_spared(settings, facts) => {
            "Berhenti selama Buffer cadangan dipakai. Pilih 0 di sana supaya jalan.".to_owned()
        }
        Responds::NotInTime => format!(
            "Belum jalan di sinyal ini: layar {} Hz tidak sempat menampilkannya tepat waktu.",
            facts.display_hz
        ),
        Responds::Off if auto => {
            "Layar ini sudah cepat berganti warna, jadi Auto mematikannya.".to_owned()
        }
        _ if auto => {
            "Di layar ini Auto memakai Ringan, supaya benda yang bergerak lebih tajam. Bandingkan di Tes gerak."
                .to_owned()
        }
        _ => return None,
    })
}

/// What each strength of the push for slow pixels does on this display.
pub fn response_hint(settings: &Settings, facts: &Facts) -> String {
    match (settings.response, facts.slow_panel) {
        // It always comes to one of the others, see `response_idle`.
        (Response::Auto, _) => "",
        (Response::Off, true) => {
            "Layar ini lambat berganti warna, jadi benda yang bergerak tampak sedikit kabur."
        }
        (Response::Off, false) => "Layar ini sudah cepat berganti warna, jadi tidak perlu.",
        (Response::Ringan, true) => {
            "Benda yang bergerak tampak lebih tajam di layar yang lambat berganti warna."
        }
        (Response::Kuat, true) => {
            "Lebih tajam dari Ringan, tapi tepi benda yang bergerak bisa bergaris terang atau gelap."
        }
        (Response::Ringan | Response::Kuat, false) => {
            "Layar ini sudah cepat, jadi tepi benda yang bergerak bisa bergaris. Lebih baik Auto."
        }
    }
    .to_owned()
}

/// The levels of the signal, if they are known. Uncompressed ones are always right.
fn levels(facts: &Facts) -> Option<Levels> {
    match facts.status.mode?.compressed {
        true => facts.levels,
        false => Some(Levels::Video),
    }
}

/// What a range of colours shows with the signal as it is now, and what Auto has found.
pub fn range_hint(settings: &Settings, facts: &Facts) -> &'static str {
    let compressed = facts.status.mode.is_some_and(|mode| mode.compressed);
    match (settings.range, levels(facts)) {
        (ColorRange::Auto, Some(Levels::Squeezed)) => {
            "Di sinyal ini card mengirim hitam sebagai abu-abu, dan Auto memperbaikinya."
        }
        (ColorRange::Auto, Some(Levels::Video)) => {
            "Hitam dan putih sinyal ini sudah benar, jadi Auto tidak mengubah apa pun."
        }
        (ColorRange::Auto, None) => "Auto membaca sendiri hitam dan putih dari capture card.",
        (ColorRange::Limited, Some(Levels::Squeezed)) => {
            "Gambar tampil seperti dikirim card, dan hitam jadi abu-abu. Auto memperbaikinya."
        }
        (ColorRange::Limited, _) => {
            "Gambar tampil seperti dikirim card. Kalau hitam jadi abu-abu, pilih Auto."
        }
        // macOS packs what it decodes into 16 to 235, whatever the console sends.
        (ColorRange::Full, _) if compressed => {
            "Tidak cocok untuk sinyal ini: hitam jadi abu-abu dan warna pucat. Pilih Auto."
        }
        (ColorRange::Full, _) => {
            "Hanya kalau PS5 diatur ke RGB Full. Kalau hitam jadi abu-abu, pilih Auto."
        }
    }
}

/// Why a range of colours shows the same as Auto: there is nothing to put right in this signal.
pub fn range_idle(settings: &Settings, facts: &Facts) -> Option<String> {
    let levels = levels(facts)?;
    let is_same = levels.shown(settings.range) == levels.shown(ColorRange::Auto);
    (settings.range != ColorRange::Auto && is_same)
        .then(|| "Sama dengan Auto: hitam dan putih sinyal ini sudah benar.".to_owned())
}

/// What the slider "Kekuatan upscale" does, which depends on what enlarges the picture.
pub fn sharpness_hint(settings: &Settings, facts: &Facts) -> &'static str {
    let any = Settings {
        sharpness: 100,
        ..settings.clone()
    };
    match settings.upscale {
        Upscale::Neural if is_enlarging(&any, facts) => {
            "Seberapa banyak hasil AI yang dipakai. 100 memakai semuanya, 0 mematikan AI."
        }
        Upscale::Cepat if is_enlarging(&any, facts) => {
            "Seberapa tajam hasil Cepat. Terlalu tinggi bikin bintik kompresi ikut terlihat."
        }
        _ => {
            "Mempertajam gambar yang disesuaikan ke layar. Terlalu tinggi bikin bintik kompresi ikut terlihat."
        }
    }
}

/// Why sharpening does nothing: the picture is shown pixel by pixel.
pub fn sharpness_idle(settings: &Settings, facts: &Facts) -> Option<String> {
    if settings.aspect == Aspect::Pixel {
        return Some("Tidak dipakai di Pixel asli. Pilih Fit atau Fill di Aspek.".to_owned());
    }
    let source = frame_size(facts)?;
    let as_it_is = shown_size(settings.aspect, source, facts.room) == source;
    as_it_is.then(|| "Tidak dipakai: jendela sudah sebesar gambar, jadi sudah tajam.".to_owned())
}

/// Why this shape shows the same as another one.
pub fn aspect_idle(settings: &Settings, facts: &Facts) -> Option<String> {
    let source = frame_size(facts)?;
    if facts.room.0 == 0 || facts.room.1 == 0 || settings.aspect == Aspect::Fit {
        return None;
    }
    let shown = |aspect| shown_size(aspect, source, facts.room);
    let same = shown(settings.aspect) == shown(Aspect::Fit);
    same.then(|| match settings.aspect {
        Aspect::Pixel => "Sama dengan Fit: jendela sudah sebesar gambar.".to_owned(),
        _ => "Sama dengan Fit: jendela sudah sama bentuknya dengan gambar.".to_owned(),
    })
}

/// How much of the picture does not fit, on each side. Text of a game at the edge may be in there.
pub fn aspect_hint(settings: &Settings, facts: &Facts) -> String {
    let name = match settings.aspect {
        Aspect::Fit => return String::new(),
        Aspect::Fill => "Fill",
        Aspect::Pixel => "Pixel asli",
    };
    let source = frame_size(facts).filter(|_| ![facts.room.0, facts.room.1].contains(&0));
    let shown = source.map(|source| shown_size(settings.aspect, source, facts.room));
    let Some((w, h)) = shown else {
        return String::new();
    };
    let cut = |shown: u32, room: u32, sides| {
        let percent = 50.0 * (1.0 - f64::from(room) / f64::from(shown));
        let percent = match percent {
            ..=0.0 => return None,
            ..0.5 => "kurang dari 1".to_owned(),
            _ => format!("{percent:.0}"),
        };
        Some(format!("{percent}% di {sides}"))
    };
    let cuts = [
        cut(w, facts.room.0, "kiri dan kanan"),
        cut(h, facts.room.1, "atas dan bawah"),
    ];
    let cuts: Vec<_> = cuts.into_iter().flatten().collect();
    if cuts.is_empty() {
        String::new()
    } else {
        format!("{name} memotong {}.", cuts.join(", dan "))
    }
}

/// How large the picture is on the screen, as the renderer places it.
fn shown_size(aspect: Aspect, source: (u32, u32), room: (u32, u32)) -> (u32, u32) {
    let [w, h, across, down] = [source.0, source.1, room.0, room.1].map(f64::from);
    let scale = match aspect {
        Aspect::Fit => (across / w).min(down / h),
        Aspect::Fill => (across / w).max(down / h),
        Aspect::Pixel => 1.0,
    };
    ((w * scale).round() as u32, (h * scale).round() as u32)
}

/// What a change of settings was about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Changed {
    Preset(Preset),
    Mode,
    Signal,
    Output,
    Upscale,
    Glow,
    Rate,
    Statistics,
}

/// Of all that can be changed away from the panel, or that decides about what can be, what comes first. The panel has a line
/// for every setting and says there what it does.
pub fn changed(before: &Settings, after: &Settings) -> Option<Changed> {
    let signal = |s: &Settings| (s.signal_now(), s.capture_mode.clone());
    [
        (before.chosen != after.chosen, Changed::Preset(after.chosen)),
        (before.mode != after.mode, Changed::Mode),
        (signal(before) != signal(after), Changed::Signal),
        (before.output != after.output, Changed::Output),
        (before.upscale != after.upscale, Changed::Upscale),
        (before.glow != after.glow, Changed::Glow),
        (before.content != after.content, Changed::Rate),
        (before.stats != after.stats, Changed::Statistics),
    ]
    .into_iter()
    .find_map(|(is_it, what)| is_it.then_some(what))
}

impl Changed {
    /// What is on now, for whoever pressed a key and sees no button.
    fn name(self, settings: &Settings) -> String {
        match self {
            Changed::Preset(preset) => crate::rows::preset_text(preset).title.to_owned(),
            Changed::Mode if settings.mode == FrameGenMode::Smooth => "Smooth".to_owned(),
            Changed::Mode => "Direct".to_owned(),
            Changed::Signal => match CaptureMode::from_text(&settings.capture_mode) {
                Some(by_hand) => mode_name(&by_hand),
                None => signal_name_in(settings.mode, settings.signal_now()).to_owned(),
            },
            Changed::Output => format!("{} fps", settings.output.as_str()),
            Changed::Upscale => upscale_title(settings.upscale),
            Changed::Glow => crate::light::title(settings.glow),
            Changed::Rate if settings.content == ContentOverride::Auto => {
                "Fps game: Auto".to_owned()
            }
            Changed::Rate => format!("Fps game: {}", settings.content.as_str()),
            Changed::Statistics if settings.stats => "Statistik tampil".to_owned(),
            Changed::Statistics => "Statistik hilang".to_owned(),
        }
    }

    /// Why that changes nothing, or something else than it says.
    fn idle(self, settings: &Settings, facts: &Facts) -> Option<String> {
        match self {
            Changed::Preset(_) | Changed::Mode => smooth_note(settings, facts),
            Changed::Signal => signal_idle(settings, facts),
            Changed::Output => output_idle(settings, facts),
            Changed::Upscale => upscale_idle(settings, facts),
            Changed::Glow => crate::light::idle(settings, facts),
            Changed::Rate => content_idle(settings, facts),
            Changed::Statistics => statistics_idle(settings, facts),
        }
    }

    /// What to say over the picture, wherever it was changed, and whether that is more than a name. A button and a menu show
    /// what is on, so only a key has to have it said. That it does nothing neither of them shows.
    pub fn notice(
        self,
        settings: &Settings,
        facts: &Facts,
        by_key: bool,
    ) -> Option<(String, bool)> {
        let name = self.name(settings);
        let by_hand = || by_hand_note(settings, facts).filter(|_| self == Changed::Rate);
        match self.idle(settings, facts).or_else(by_hand) {
            Some(why) if why.starts_with(&name) => Some((why, true)),
            Some(why) => Some((format!("{name}. {why}"), true)),
            None => by_key.then_some((name, false)),
        }
    }
}

/// The first sentence of [`upscale_idle`], where nothing beside it says what it is about.
pub fn upscale_note(settings: &Settings, facts: &Facts) -> Option<String> {
    let why = upscale_idle(settings, facts)?;
    let first = why
        .split_once(". ")
        .map_or(why.as_str(), |(first, _)| first);
    Some(format!("Upscale {}.", within(first.trim_end_matches('.'))))
}

/// A sentence as the rest of another one.
fn within(sentence: &str) -> String {
    let mut letters = sentence.chars();
    match (letters.next(), letters.next()) {
        // Not in a name like AI.
        (Some(first), Some(second)) if !second.is_uppercase() => {
            format!("{}{}", first.to_lowercase(), &sentence[first.len_utf8()..])
        }
        _ => sentence.to_owned(),
    }
}

/// How late sound is now, and why the offset may do nothing.
pub fn sound_delay_hint(stats: &SoundStats, offset_ms: i16) -> String {
    let SoundStats {
        delay_ms,
        wanted_ms,
        ..
    } = *stats;
    if delay_ms <= 0.0 {
        return "Belum ada suara.".to_owned();
    }
    // The devices need a time of their own, and sound cannot come sooner than that.
    let short_ms = delay_ms - wanted_ms;
    if short_ms < 2.0 {
        return format!("Suara sekarang {delay_ms:.0} ms setelah masuk Mac.");
    }
    let from = f32::from(offset_ms) + short_ms;
    format!(
        "Suara sekarang {delay_ms:.0} ms, paling cepat yang bisa. Offset baru terasa mulai {from:+.0} ms."
    )
}

#[cfg(test)]
mod tests {
    use b30_media::{ModeTrial, ProbeResult};

    use super::*;

    fn text(state: SourceState, error: Option<MediaError>) -> Option<String> {
        let status = SourceStatus {
            state,
            error,
            ..Default::default()
        };
        message(&status, &Settings::default()).map(|m| m.text)
    }

    fn mode(width: u32, height: u32, fps: f64, fourcc: &[u8; 4]) -> CaptureMode {
        CaptureMode {
            width,
            height,
            fps,
            fourcc: u32::from_be_bytes(*fourcc),
            compressed: false,
        }
    }

    /// What the panel says below a setting.
    fn hint(label: &str, settings: &Settings, facts: &Facts) -> String {
        let row = crate::rows::ROWS.iter().find(|r| r.label == label);
        row.unwrap().hint(settings, facts)
    }

    fn device(name: &str, kind: DeviceKind) -> DeviceInfo {
        DeviceInfo {
            id: format!("0x1{name}"),
            name: name.to_owned(),
            model: "UVC Camera VendorID_1 ProductID_2".to_owned(),
            kind,
            modes: Vec::new(),
        }
    }

    /// Nothing is claimed that is only set: neither AI that does not run nor images that nobody has seen.
    #[test]
    fn the_halves_say_what_is_counted_now() {
        let mut facts = Facts {
            display_hz: 120,
            ..Facts::default()
        };
        let is = |left: &str, right: &str| [left.to_owned(), right.to_owned()];
        assert_eq!(halves(&facts), is("Asli", "Bye30FPS, 0 fps"));
        facts.figures = Figures {
            game_fps: Some(29.9),
            out_fps: 60.1,
            made_fps: 30.0,
            ..Figures::default()
        };
        // It was planned, and enlarging was chosen, but nothing of that has come to the screen.
        facts.stats.factor = 4;
        assert_eq!(halves(&facts), is("Asli, 30 fps", "Bye30FPS, 60 fps"));
        facts.stats.upscale = Some(UpscaleEngine::Neural);
        let both = is("Asli, 30 fps", "Bye30FPS, 60 fps, AI");
        assert_eq!(halves(&facts), both);
        facts.stats.upscale = Some(UpscaleEngine::Fast);
        assert_eq!(halves(&facts)[1], "Bye30FPS, 60 fps, Upscale Cepat");
        // A card sends each picture of the game twice, which are no more images.
        (facts.figures.made_fps, facts.stats.upscale) = (0.0, None);
        assert_eq!(halves(&facts), is("Asli, 30 fps", "Bye30FPS, 30 fps"));
        // In a still picture nobody knows what the game makes.
        facts.figures.game_fps = None;
        assert_eq!(halves(&facts), is("Asli", "Bye30FPS, 60 fps"));
    }

    #[test]
    fn the_speeds_of_the_test_picture_have_their_names() {
        assert_eq!(MotionSpeed::ALL.map(|speed| format!("{speed:?}")), SPEEDS);
    }

    /// Whatever it is set to, the row says what becomes of it on this display and with what is shown now.
    #[test]
    fn the_push_for_slow_pixels_says_what_it_does_now() {
        let says = |mode, response, slow_panel, responds| {
            let settings = Settings {
                mode,
                response,
                ..Settings::default()
            };
            let facts = Facts {
                slow_panel,
                responds,
                display_hz: 120,
                ..Facts::default()
            };
            hint("Respon layar", &settings, &facts)
        };
        use FrameGenMode::{Direct, Smooth};
        let auto = says(Direct, Response::Auto, true, Responds::On);
        assert!(auto.starts_with("Di layar ini Auto memakai Ringan"));
        let auto = says(Direct, Response::Auto, false, Responds::Off);
        assert!(auto.contains("Auto mematikannya"), "{auto}");
        // Not a word about being on where images are generated, or where there is no time for it.
        for response in [Response::Auto, Response::Ringan, Response::Kuat] {
            let smooth = says(Smooth, response, true, Responds::NotToGenerated);
            assert!(
                smooth.starts_with("Berhenti selama ada frame buatan")
                    && smooth.ends_with("Di Direct jalan."),
                "{smooth}"
            );
            let late = says(Direct, response, true, Responds::NotInTime);
            assert!(
                late.starts_with("Belum jalan") && late.contains("120 Hz"),
                "{late}"
            );
        }
        let off = says(Smooth, Response::Off, true, Responds::Off);
        assert!(off.contains("sedikit kabur"), "{off}");
        // Spare frames stop it in Direct as well, so that is not promised there.
        let spared = |mode| {
            let mut facts = Facts {
                display_hz: 120,
                room: (3600, 2338),
                responds: Responds::NotToGenerated,
                ..Facts::default()
            };
            facts.status.frame_size = Some((1920, 1080));
            let settings = Settings {
                mode,
                response: Response::Ringan,
                upscale: Upscale::Neural,
                signal: Signal::Fhd60,
                reserve: 2,
                ..Settings::default()
            };
            hint("Respon layar", &settings, &facts)
        };
        assert!(spared(Direct).starts_with("Berhenti selama Buffer cadangan"));
        assert!(spared(Smooth).ends_with("tidak berkedip."));
    }

    #[test]
    fn every_state_has_its_text() {
        for (state, want) in [
            (SourceState::NoDevice, "Colok capture card untuk mulai"),
            (SourceState::Denied, "Izin kamera dimatikan"),
            (
                SourceState::Busy,
                "Card sedang dipakai app lain. Tutup OBS atau QuickTime.",
            ),
            (
                SourceState::NoSignal,
                "Tidak ada sinyal. Cek HDMI, dan matikan HDCP di PS5.",
            ),
            (
                SourceState::Lost,
                "Card terputus. Menunggu tersambung lagi.",
            ),
        ] {
            assert_eq!(text(state, None).as_deref(), Some(want));
        }
        assert_eq!(text(SourceState::Live, None), None);
        for state in [SourceState::Starting, SourceState::NeedsPermission] {
            assert!(text(state, None).is_some());
        }
        // One that was chosen by hand is waited for, by name.
        let settings = Settings {
            device: "0x1\tModel\tUSB Video".to_owned(),
            ..Settings::default()
        };
        let waiting = message(&SourceStatus::default(), &settings).unwrap().text;
        assert!(waiting.starts_with("Menunggu USB Video."), "{waiting}");
    }

    #[test]
    fn a_refused_mode_is_not_called_busy() {
        let busy = text(SourceState::Busy, Some(MediaError::DeviceBusy)).unwrap();
        assert!(busy.starts_with("Card sedang dipakai app lain"));
        let error = MediaError::Capture("the mode was refused".to_owned());
        let refused = text(SourceState::Busy, Some(error.clone())).unwrap();
        assert!(refused.contains(&error.to_string()), "{refused}");
        assert!(!refused.contains("dipakai"), "{refused}");
    }

    #[test]
    fn only_a_denied_camera_offers_the_settings() {
        for state in [
            SourceState::NoDevice,
            SourceState::Denied,
            SourceState::Busy,
            SourceState::Lost,
        ] {
            let status = SourceStatus {
                state,
                ..Default::default()
            };
            let offered = message(&status, &Settings::default()).unwrap();
            assert_eq!(offered.settings_button, state == SourceState::Denied);
        }
    }

    #[test]
    fn lowered_quality_and_trouble_are_told() {
        let smooth = Settings::default();
        let direct = Settings {
            mode: FrameGenMode::Direct,
            ..Settings::default()
        };
        // There may be more to it that is not about this.
        let condition = |degraded, paused, trouble| {
            let mut condition = Condition::default();
            (condition.degraded, condition.paused, condition.trouble) = (degraded, paused, trouble);
            condition
        };
        assert_eq!(trouble(&smooth, &Condition::default()), None);
        let texts = [
            condition(Some(Slow::Gpu), false, None),
            condition(Some(Slow::Gpu), true, None),
            condition(Some(Slow::Screen), false, None),
            condition(Some(Slow::Screen), true, None),
            condition(None, false, Some(Trouble::Generating)),
            condition(None, false, Some(Trouble::Drawing)),
        ]
        .map(|c| (trouble(&smooth, &c), trouble(&direct, &c)));
        for (i, (text, _)) in texts.iter().enumerate() {
            assert!(text.is_some());
            assert!(texts[..i].iter().all(|(other, _)| other != text));
        }
        // Direct has only one of them.
        let direct = texts.map(|(_, d)| d.is_some());
        assert_eq!(direct, [false, false, false, false, false, true]);
        for (i, cause) in ["Mac sedang berat", "Layar Mac sedang lambat"]
            .iter()
            .enumerate()
        {
            for (text, _) in &texts[2 * i..2 * i + 2] {
                assert!(text.unwrap().starts_with(cause));
            }
        }
    }

    #[test]
    fn silence_is_explained() {
        let failed = SoundState::Failed(MediaError::DeviceGone);
        let mut settings = Settings::default();
        let mut texts = [
            &SoundState::Denied,
            &SoundState::NoInput,
            &SoundState::Stuck,
            &SoundState::NeedsPermission,
            &failed,
        ]
        .map(|state| silence(&settings, state).unwrap())
        .to_vec();
        assert_eq!(texts[0], "Tanpa suara: izin mikrofon dimatikan");
        assert!(texts.iter().all(|text| text.starts_with("Tanpa suara: ")));
        texts.sort_unstable();
        texts.dedup();
        assert_eq!(texts.len(), 5);
        for fine in [
            SoundState::Off,
            SoundState::Starting,
            SoundState::On,
            SoundState::Resting,
            // There is a question for it.
        ] {
            assert_eq!(silence(&settings, &fine), None);
            assert_eq!(volume_idle(&settings, &fine), None);
        }
        // Nobody finds out by listening that it is the slider, whatever else there is.
        settings.volume = 0;
        for state in [SoundState::On, SoundState::Off, SoundState::Denied, failed] {
            assert_eq!(silence(&settings, &state), Some(NO_VOLUME));
            let facts = Facts {
                sound: state,
                ..Facts::default()
            };
            assert_eq!(hint("Volume", &settings, &facts), NO_VOLUME);
            let offset = hint("Offset suara", &settings, &facts);
            assert_eq!(offset, "Tidak terdengar selama Volume 0.");
        }
    }

    #[test]
    fn a_device_that_is_not_known_is_asked_about_by_name() {
        let unknown = device("USB Video", DeviceKind::Unknown);
        let mut facts = Facts {
            status: SourceStatus {
                asking: vec![unknown.clone(), device("Other", DeviceKind::Unknown)],
                ..Default::default()
            },
            ..Default::default()
        };
        let asked = question(&facts).unwrap();
        assert_eq!(asked, Question(unknown.clone()));
        assert!(asked.title().contains("USB Video"));
        // Once its picture is there nothing is left to ask, whatever its sound does.
        facts.status = SourceStatus {
            state: SourceState::Live,
            device: Some(unknown),
            ..Default::default()
        };
        for sound in [SoundState::Off, SoundState::On, SoundState::NoInput] {
            facts.sound = sound;
            assert_eq!(question(&facts), None);
        }
    }

    #[test]
    fn an_answer_counts_for_this_device_only() {
        let (a, b) = (
            device("USB Video", DeviceKind::Unknown),
            device("USB Webcam X", DeviceKind::Unknown),
        );
        let mut s = Settings::default();
        answer(&mut s, &a, Answer::Card);
        assert_eq!(
            s.video_devices,
            [a.choice()],
            "the same numbers, another name"
        );
        assert!(s.refused_devices.is_empty());
        // Minds are changed, and nothing is there twice.
        for _ in 0..2 {
            answer(&mut s, &b, Answer::Card);
            assert_eq!(s.video_devices, [a.choice(), b.choice()]);
            answer(&mut s, &b, Answer::Refused);
            assert_eq!(s.video_devices, [a.choice()]);
            assert_eq!(s.refused_devices, [b.choice()]);
        }
        for model in ["Model", ""] {
            let device = DeviceInfo {
                model: model.to_owned(),
                ..a.clone()
            };
            let answers = Question(device).answers();
            assert_eq!(answers[1], ("Bukan", Answer::Refused));
            // Sound is promised only where there can be some.
            assert_eq!(answers[0].0.contains("suara"), !model.is_empty());
        }
    }

    #[test]
    fn the_delay_that_settings_add_is_shown() {
        let s = Settings::default();
        let at = |rate| {
            let mut facts = Facts {
                display_hz: 120,
                ..Facts::default()
            };
            facts.stats.content = rate;
            facts
        };
        let delay_hint = |s: &Settings, rate| delay_hint(s, &at(rate));
        assert_eq!(delay_hint(&s, ContentRate::F60), "+17 ms");
        assert_eq!(delay_hint(&s, ContentRate::Unknown), "+17 ms");
        assert_eq!(reserve_hint(1, 120), "+8 ms");
        assert_eq!(reserve_hint(2, 120), "+17 ms");
        let with = |reserve, stutter_guard| Settings {
            reserve,
            stutter_guard,
            ..Settings::default()
        };
        assert_eq!(delay_hint(&with(1, false), ContentRate::F60), "+25 ms");
        assert_eq!(delay_hint(&with(0, true), ContentRate::F60), "+25 ms");
        assert_eq!(guard_hint(&s, &at(ContentRate::F60)), "+8 ms");
        // A slower game takes longer.
        assert_eq!(delay_hint(&s, ContentRate::F30), "+33 ms");
        let sixty = Settings {
            output: OutputFps::F60,
            ..Settings::default()
        };
        assert_eq!(delay_hint(&sixty, ContentRate::F30), "+25 ms");
        // Nothing to generate, and Direct with a reserve, which counts only for AI.
        assert_eq!(delay_hint(&sixty, ContentRate::F60), "+0 ms");
        let direct = Settings {
            mode: FrameGenMode::Direct,
            upscale: Upscale::Off,
            ..with(1, true)
        };
        assert_eq!(delay_hint(&direct, ContentRate::F60), "+0 ms");
        let enlarging = Settings {
            upscale: Upscale::Neural,
            ..direct
        };
        assert_eq!(delay_hint(&enlarging, ContentRate::F60), "+8 ms dan AI");
    }

    /// 4K comes 13 ms later than 1080p, and no figure showed it.
    #[test]
    fn what_the_card_takes_is_in_the_delay() {
        let mut facts = Facts::default();
        facts.status.state = SourceState::Live;
        facts.before_app_ms = Some(31.2);
        assert_eq!(status_line(&facts)[2], "delay - ms");
        facts.figures.delay_ms = Some(54.8);
        assert_eq!(status_line(&facts)[2], "delay 55 ms");
        facts.stats.unsynced = true;
        assert_eq!(status_line(&facts)[2], "delay ~55 ms");
        let says = "delay dari card sampai layar (31 ms di antaranya sebelum app), beban CPU";
        assert!(hint("Statistik", &Settings::default(), &facts).contains(says));
        facts.before_app_ms = None;
        assert!(hint("Statistik", &Settings::default(), &facts).contains("delay app, beban CPU"));
    }

    #[test]
    fn who_wants_the_least_delay_hears_what_the_signal_costs() {
        let mut s = Settings::default();
        let mut facts = Facts::default();
        let line = |s: &Settings, facts: &Facts| {
            let hint = crate::rows::preset_hint(s, facts);
            hint.split_once('\n').unwrap().1.to_owned()
        };
        s.apply_preset(Preset::Olahraga);
        let plain = crate::rows::preset_advice(Preset::Olahraga, &s, &facts);
        // Nothing is said about a card that nobody knows.
        assert_eq!(line(&s, &facts), plain);
        let as_it_sends = |w, h, compressed| CaptureMode {
            compressed,
            ..mode(w, h, 60.0, b"420v")
        };
        let mut device = card();
        device.modes = vec![
            as_it_sends(3840, 2160, true),
            as_it_sends(2560, 1440, true),
            as_it_sends(1920, 1080, false),
        ];
        facts.status.device = Some(device.clone());
        let says = "Sinyal 1080p 60 sekitar 12 ms lebih cepat dari 4K 60.";
        let there = format!("Di PS5, pilih mode Performance. {says}");
        assert_eq!(line(&s, &facts), there);
        s.signal = Signal::Qhd60;
        let quicker = |s: &Settings, facts: &Facts| quicker_signal(s, facts).unwrap_or_default();
        let says = "Sinyal 1080p 60 sekitar 8 ms lebih cepat dari 2K 60.";
        assert_eq!(quicker(&s, &facts), says);
        s.upscale = Upscale::Neural;
        assert!(quicker(&s, &facts).contains("1080p 60 tanpa AI sekitar 8 ms"));
        s.signal = Signal::Fhd60;
        assert_eq!(quicker(&s, &facts), "");
        // Who generates does not want the least delay, the others have a quick signal already, and one that sends 4K as it is
        // is not waited for.
        for other in Preset::ALL.iter().filter(|p| **p != Preset::Olahraga) {
            s.apply_preset(*other);
            assert!(!line(&s, &facts).contains("lebih cepat dari"), "{other:?}");
        }
        s.apply_preset(Preset::Olahraga);
        device.modes[0].compressed = false;
        facts.status.device = Some(device);
        assert!(!line(&s, &facts).contains("lebih cepat dari"));
    }

    /// With AI on, a preset for quick games said +0 ms while every frame waited 11, and at 4K a spare frame was announced that is not
    /// there.
    #[test]
    fn the_wait_for_ai_counts_where_it_runs() {
        let mut s = Settings {
            upscale: Upscale::Neural,
            ..enlarging()
        };
        let mut facts = Facts {
            display_hz: 120,
            room: (3600, 2338),
            fullscreen: true,
            ..Facts::default()
        };
        let direct = |facts: &mut Facts, w, h, fps: u32| {
            facts.status.wanted = Some((w, h, fps));
            facts.status.mode = Some(mode(w, h, fps.into(), b"420v"));
        };
        s.signal = Signal::Fhd60;
        direct(&mut facts, 1920, 1080, 60);
        let line = |s: &Settings, facts: &Facts| (delay_hint(s, facts), delay_line(s, facts));
        let is = |hint: &str, line: &str| (hint.to_owned(), line.to_owned());
        // Nobody has measured it yet, and no figure is made up.
        let unknown = "menambah delay.";
        assert_eq!(
            line(&s, &facts),
            is("+0 ms dan AI", &format!("AI {unknown}"))
        );
        s.reserve = 2;
        let both = format!("AI dan Buffer cadangan {unknown}");
        assert_eq!(line(&s, &facts), is("+17 ms dan AI", &both));
        // As measured, once it runs.
        (facts.stats.upscale, facts.stats.upscale_ms) = (Some(UpscaleEngine::Neural), 11.4);
        let both = "AI dan Buffer cadangan menambah 28 ms.";
        assert_eq!(line(&s, &facts), is("+28 ms", both));
        s.reserve = 0;
        let alone = is("+11 ms", "AI menambah 11 ms.");
        assert_eq!(line(&s, &facts), alone);
        let says = "Tanpa frame buatan. AI menambah 11 ms.";
        assert_eq!(super::tests::hint("Mode", &s, &facts), says);
        // Whoever turned it on by hand is told, and the presets for quick games turn it off.
        let hint = |s: &Settings, facts: &Facts| crate::rows::preset_hint(s, facts);
        let says = "Presetnya sudah kamu ubah sendiri. AI menambah 11 ms.\n";
        assert!(hint(&s, &facts).starts_with(says), "{}", hint(&s, &facts));
        let mut quick = s.clone();
        quick.apply_preset(Preset::Fighting);
        assert_eq!(line(&quick, &facts), is("+0 ms", "Tambahan delay +0 ms."));
        // The last figure counts until there is another.
        (facts.ai_ms, facts.stats) = (ai_now_ms(&facts.stats), Stats::default());
        assert_eq!(line(&s, &facts), alone);
        // Where nothing waits nothing is added, not even the spare frames.
        let none = is("+0 ms", "Tambahan delay +0 ms.");
        s.reserve = 2;
        (facts.stats.upscale, facts.stats.upscale_slow) = (None, true);
        assert_eq!(line(&s, &facts), none);
        facts.stats.upscale_slow = false;
        s.signal = Signal::Uhd60;
        direct(&mut facts, 3840, 2160, 60);
        assert_eq!(line(&s, &facts), none);
        s.upscale = Upscale::Cepat;
        s.signal = Signal::Fhd60;
        direct(&mut facts, 1920, 1080, 60);
        assert_eq!(line(&s, &facts), none);
        // Beside images that are generated nothing waits for it.
        let smooth = Settings {
            upscale: Upscale::Neural,
            signal: Signal::Fhd60,
            ..Settings::default()
        };
        assert!(!waits(&smooth, &facts) && !delay_hint(&smooth, &facts).contains("AI"));
    }

    /// At 0 every frame waited for AI, and nothing of it was in the picture.
    #[test]
    fn sharpness_says_what_it_does_with_each_way_to_enlarge() {
        let mut facts = Facts {
            room: (3600, 2338),
            ..Facts::default()
        };
        facts.status.mode = Some(mode(1920, 1080, 60.0, b"420v"));
        let of = |upscale, sharpness, facts: &Facts| {
            let s = Settings {
                upscale,
                sharpness,
                ..enlarging()
            };
            (hint("Kekuatan upscale", &s, facts), upscale_idle(&s, facts))
        };
        let plain = "Mempertajam gambar yang disesuaikan ke layar. Terlalu tinggi bikin bintik kompresi ikut terlihat.";
        let ai = "Seberapa banyak hasil AI yang dipakai. 100 memakai semuanya, 0 mematikan AI.";
        let off = "Mati selama Kekuatan upscale 0, karena itu porsi AI di gambar.";
        for sharpness in [0, 50, 100] {
            assert_eq!(
                of(Upscale::Off, sharpness, &facts),
                (plain.to_owned(), None)
            );
            let (about, idle) = of(Upscale::Neural, sharpness, &facts);
            assert_eq!(about, ai);
            assert_eq!(idle.as_deref(), (sharpness == 0).then_some(off));
            let (about, idle) = of(Upscale::Cepat, sharpness, &facts);
            assert!(about.starts_with("Seberapa tajam hasil Cepat") && idle.is_none());
        }
        let zero = Settings {
            upscale: Upscale::Neural,
            sharpness: 0,
            ..enlarging()
        };
        assert_eq!(
            upscale_note(&zero, &facts).unwrap(),
            "Upscale mati selama Kekuatan upscale 0, karena itu porsi AI di gambar."
        );
        assert_eq!(delay_hint(&zero, &facts), "+0 ms");
        // Where it does not run the slider is that of the window's filter.
        facts.status.mode = Some(mode(3840, 2160, 60.0, b"420v"));
        assert_eq!(of(Upscale::Neural, 50, &facts).0, plain);
    }

    /// 10 ms per frame, 8.3 ms from one to the next: it went off after 7 frames and was tried again for ever.
    #[test]
    fn ai_is_not_offered_what_it_cannot_do() {
        let mut facts = Facts {
            room: (3600, 2338),
            ..Facts::default()
        };
        let mut idle = |upscale, fps| {
            facts.status.mode = Some(mode(1920, 1080, fps, b"420v"));
            let s = Settings {
                upscale,
                ..enlarging()
            };
            upscale_idle(&s, &facts)
        };
        let why = "Tidak sempat di sinyal 120 fps. Pilih Cepat, atau sinyal 60 fps.";
        assert_eq!(idle(Upscale::Neural, 120.0).as_deref(), Some(why));
        assert_eq!(idle(Upscale::Neural, 59.94), None);
        assert_eq!(idle(Upscale::Cepat, 120.0), None);
    }

    /// The minimap and the ammunition are at the edge.
    #[test]
    fn a_shape_that_cuts_says_how_much() {
        let mut facts = Facts::default();
        let mut of = |aspect, (w, h), room| {
            facts.room = room;
            facts.status.mode = Some(mode(w, h, 60.0, b"420v"));
            let s = Settings {
                aspect,
                ..Settings::default()
            };
            hint("Aspek", &s, &facts)
        };
        let (hd, uhd, full) = ((1920, 1080), (3840, 2160), (3600, 2338));
        assert_eq!(of(Aspect::Fit, hd, full), "");
        for size in [hd, uhd] {
            let says = "Fill memotong 7% di kiri dan kanan.";
            assert_eq!(of(Aspect::Fill, size, full), says);
        }
        assert_eq!(
            of(Aspect::Fill, hd, (3440, 1440)),
            "Fill memotong 13% di atas dan bawah."
        );
        let same = "Sama dengan Fit: jendela sudah sama bentuknya dengan gambar.";
        assert_eq!(of(Aspect::Fill, hd, (2560, 1440)), same);
        assert_eq!(
            of(Aspect::Pixel, uhd, full),
            "Pixel asli memotong 3% di kiri dan kanan."
        );
        assert_eq!(
            of(Aspect::Pixel, uhd, (2560, 1440)),
            "Pixel asli memotong 17% di kiri dan kanan, dan 17% di atas dan bawah."
        );
        assert_eq!(of(Aspect::Pixel, hd, full), "");
        // Nothing is claimed about what is not known.
        assert_eq!(of(Aspect::Fill, hd, (0, 0)), "");
    }

    #[test]
    fn an_offset_that_does_nothing_is_explained() {
        let stats = |delay_ms, wanted_ms| SoundStats {
            delay_ms,
            wanted_ms,
            starved: 0,
        };
        assert_eq!(sound_delay_hint(&stats(0.0, 13.0), 0), "Belum ada suara.");
        let fine = sound_delay_hint(&stats(31.0, 30.6), 0);
        assert_eq!(fine, "Suara sekarang 31 ms setelah masuk Mac.");
        let short = sound_delay_hint(&stats(26.6, 13.2), 0);
        assert_eq!(
            short,
            "Suara sekarang 27 ms, paling cepat yang bisa. Offset baru terasa mulai +13 ms."
        );
        let short = sound_delay_hint(&stats(26.6, 3.2), -10);
        assert!(short.contains("mulai +13 ms"), "{short}");
    }

    #[test]
    fn the_status_line_says_what_is_going_on() {
        let mut facts = Facts {
            status: SourceStatus {
                state: SourceState::Live,
                mode: Some(mode(2560, 1440, 60_000.0 / 1001.0, b"yuvs")),
                ..Default::default()
            },
            // Whatever is planned, only what the screen really shows is told.
            stats: Stats {
                content: ContentRate::F60,
                factor: 2,
                ..Default::default()
            },
            figures: Figures {
                game_fps: Some(59.9),
                out_fps: 117.6,
                made_fps: 58.0,
                delay_ms: Some(23.6),
                ..Default::default()
            },
            display_hz: 120,
            ..Default::default()
        };
        assert_eq!(
            status_line(&facts),
            ["2K 60", "60 ke 118 fps", "delay app 24 ms"]
        );
        // Most of it moves too fast for that, and then all of it.
        (facts.figures.out_fps, facts.figures.made_fps) = (64.0, 4.0);
        assert_eq!(status_line(&facts)[1], "60 ke 64 fps");
        (facts.figures.out_fps, facts.figures.made_fps) = (60.0, 0.0);
        assert_eq!(status_line(&facts)[1], "60 fps");
        facts.stats.unsynced = true;
        assert_eq!(status_line(&facts)[2], "delay app ~24 ms");
        facts.figures = Figures::default();
        assert_eq!(status_line(&facts)[1..], ["fps dicari", "delay - ms"]);
        facts.figures.still = true;
        assert_eq!(status_line(&facts)[1], "gambar diam");
        facts.status = SourceStatus::default();
        assert_eq!(status_line(&facts)[0], "Belum ada gambar");
    }

    /// What the user's card offers. macOS calls its MJPEG `420v` too.
    fn card() -> DeviceInfo {
        let mut modes = Vec::new();
        for (w, h, fps, compressed) in [
            (2560, 1440, 60.0, false),
            (1920, 1080, 60_000.0 / 1001.0, false),
            (3840, 2160, 30.0, false),
            (3840, 2160, 60.0, true),
            (2560, 1440, 120.0, true),
            (2560, 1440, 60.0, true),
            (1920, 1080, 120.0, true),
            (1920, 1080, 60.0, true),
        ] {
            modes.push(CaptureMode {
                compressed,
                ..mode(w, h, fps, b"420v")
            });
        }
        DeviceInfo {
            modes,
            ..device("USB Video", DeviceKind::Card)
        }
    }

    fn trial(mode: CaptureMode, fps: f64) -> ModeTrial {
        ModeTrial {
            result: ProbeResult {
                mode,
                fps,
                jitter_ms: 0.1,
                flashes: 0,
                transport_ms: 1.0,
            },
            picture: true,
            black_ms: 0.0,
            complete: true,
            frame_size: Some((mode.width, mode.height)),
            mismatch: None,
        }
    }

    #[test]
    fn a_signal_says_how_the_card_sends_it() {
        let direct = Settings {
            mode: FrameGenMode::Direct,
            ..Settings::default()
        };
        let titles = |facts: &Facts| -> Vec<String> {
            let all = Signal::ALL.iter();
            all.map(|s| signal_title(*s, &direct, facts)).collect()
        };
        let smooth = Settings::default();
        let auto = signal_title(Signal::Auto, &smooth, &Facts::default());
        assert_eq!(auto, "Auto, gambar terbesar");
        // Without a card nobody knows.
        let mut facts = Facts::default();
        assert_eq!(
            titles(&facts),
            [
                "4K 60 fps",
                "2K 120 fps",
                "2K 60 fps",
                "1080p 120 fps",
                "1080p 60 fps",
                "Auto, delay paling kecil"
            ]
        );
        facts.status.device = Some(card());
        let known = [
            "4K 60 fps, terkompresi",
            "2K 120 fps, terkompresi",
            "2K 60 fps, tanpa kompresi",
            "1080p 120 fps, terkompresi",
            "1080p 60 fps, tanpa kompresi",
            "Auto, delay paling kecil",
        ];
        assert_eq!(titles(&facts), known);
        // The uncompressed one was tried and did not keep up, so the other one is used.
        let raw = card().modes[0];
        facts.status.trials = vec![trial(raw, 46.1)];
        assert_eq!(titles(&facts)[2], "2K 60 fps, terkompresi");
        facts.status.trials = vec![trial(raw, 60.0)];
        assert_eq!(titles(&facts), known);
        // What is in use counts more than any list.
        facts.status.mode = Some(card().modes[5]);
        assert_eq!(titles(&facts)[2], "2K 60 fps, terkompresi");
        facts.status.mode = Some(raw);
        assert_eq!(titles(&facts)[2], "2K 60 fps, tanpa kompresi");
        // A card without 4K.
        let mut small = card();
        small.modes.retain(|m| m.height < 2160);
        facts.status.device = Some(small);
        assert_eq!(titles(&facts)[0], "4K 60 fps, tidak ada di card");
    }

    #[test]
    fn a_display_that_could_do_more_is_told() {
        let mut settings = Settings::default();
        let mut facts = Facts {
            display_hz: 60,
            promotion_off: true,
            ..Facts::default()
        };
        assert_eq!(
            display_limit(&settings, &facts),
            Some("Layar Mac di 60 Hz. Pilih ProMotion di Pengaturan Layar.")
        );
        facts.display_hz = 48;
        assert_eq!(
            display_limit(&settings, &facts),
            Some("Layar Mac tidak di 120 Hz. Pilih ProMotion di Pengaturan Layar.")
        );
        // 60 is enough for 60, and another display cannot be told to do more.
        settings.output = OutputFps::F60;
        assert_eq!(display_limit(&settings, &facts), None);
        settings.output = OutputFps::F120;
        facts.promotion_off = false;
        assert_eq!(display_limit(&settings, &facts), None);
    }

    #[test]
    fn smooth_says_what_it_runs_at_instead() {
        let mut settings = Settings {
            mode: FrameGenMode::Smooth,
            ..Settings::default()
        };
        let facts = Facts::default();
        let mut told = |signal| {
            settings.choose_signal(signal);
            instead(&settings, &facts)
        };
        let at = |size| {
            Some(format!(
                "Smooth jalan di 1080p 60, karena frame buatan di {size} belum bisa."
            ))
        };
        assert_eq!(told(Signal::Uhd60), at("4K"));
        assert_eq!(told(Signal::Qhd60), at("2K"));
        assert_eq!(told(Signal::Qhd120), at("2K"));
        for signal in [Signal::Fhd60, Signal::Fhd120, Signal::Auto] {
            assert_eq!(told(signal), None);
        }
        // Whoever looks for it in the row finds that the choice was not forgotten.
        settings.choose_signal(Signal::Qhd60);
        let kept = format!("{} Pilihanmu tetap tersimpan.", at("2K").unwrap());
        assert_eq!(hint("Resolusi", &settings, &facts), kept);
        assert_eq!(settings.signal_smooth, Signal::Qhd60);
        // The list says it as well, where there is a choice.
        let title = |signal| signal_title(signal, &settings, &facts);
        assert_eq!(title(Signal::Uhd60), "4K 60 fps, belum bisa di Smooth");
        assert_eq!(title(Signal::Fhd60), "1080p 60 fps");
        // One that was chosen by hand is for both, and Direct keeps it.
        settings.capture_mode = "3840 2160 60 875704438 true".to_owned();
        let direct = format!("{} Direct tetap memakai pilihanmu.", at("4K").unwrap());
        assert_eq!(hint("Resolusi", &settings, &facts), direct);
        assert_eq!(hint("Mode capture", &settings, &facts), direct);
        settings.mode = FrameGenMode::Direct;
        assert!(hint("Resolusi", &settings, &facts).starts_with("Yang dipakai adalah pilihanmu"));
        assert_eq!(instead(&settings, &facts), None);
    }

    /// A card that compresses all but 2K and 1080p at 60, in a signal of its own, and a game.
    fn playing(signal: (u32, u32, f64, bool), content: ContentRate) -> Facts {
        let (width, height, fps, compressed) = signal;
        let mut facts = Facts {
            display_hz: 120,
            room: (3600, 2338),
            smooth: Smooth {
                engine: FrameGenEngine::Apple,
                most_pixels: 3840 * 2160,
            },
            ..Facts::default()
        };
        facts.status.state = SourceState::Live;
        facts.status.device = Some(card());
        facts.status.mode = Some(CaptureMode {
            compressed,
            ..mode(width, height, fps, b"420v")
        });
        facts.stats.content = content;
        facts
    }

    #[test]
    fn it_says_what_comes_out_of_a_game() {
        let mut settings = Settings {
            mode: FrameGenMode::Smooth,
            output: OutputFps::F120,
            ..Settings::default()
        };
        let mut facts = playing((1920, 1080, 60.0, false), ContentRate::F30);
        let twice = "Game 30 fps jadi 60 fps di layar.";
        assert_eq!(comes_out(&settings, &facts).as_deref(), Some(twice));
        assert!(hint("Mode", &settings, &facts).starts_with(twice));
        // Both outputs give that with this engine, and the row says so.
        assert!(hint("Output", &settings, &facts).ends_with("jadi 60 fps di layar."));
        // With one that makes three images out of two it says that without another word here.
        facts.smooth.engine = FrameGenEngine::Own;
        let four = "Game 30 fps jadi 120 fps di layar.";
        assert_eq!(comes_out(&settings, &facts).as_deref(), Some(four));
        assert_eq!(hint("Output", &settings, &facts), four);
        // It does not keep up with three, and then not with one.
        (facts.stats.degraded, facts.stats.factor) = (Some(Slow::Gpu), 2);
        assert_eq!(comes_out(&settings, &facts).as_deref(), Some(twice));
        facts.stats.factor = 1;
        assert_eq!(comes_out(&settings, &facts), None);
        facts.stats.degraded = None;
        settings.output = OutputFps::F60;
        assert_eq!(comes_out(&settings, &facts).as_deref(), Some(twice));
        assert_eq!(hint("Output", &settings, &facts), twice);
        // Nothing is made of it, nobody knows the game, or there is none.
        settings.mode = FrameGenMode::Direct;
        assert_eq!(comes_out(&settings, &facts), None);
        settings.mode = FrameGenMode::Smooth;
        facts.stats.content = ContentRate::Unknown;
        assert_eq!(comes_out(&settings, &facts), None);
        facts.stats.content = ContentRate::F30;
        facts.status.state = SourceState::default();
        assert_eq!(comes_out(&settings, &facts), None);
    }

    #[test]
    fn statistics_without_room_say_so() {
        let mut settings = Settings::default();
        let mut facts = Facts {
            comparing: true,
            cramped: true,
            ..Facts::default()
        };
        let why = "Statistik tampil lagi setelah Bandingkan selesai, karena jendela terlalu kecil.";
        assert!(settings.stats);
        assert_eq!(hint("Statistik", &settings, &facts), why);
        for by_key in [true, false] {
            let notice = Changed::Statistics.notice(&settings, &facts, by_key);
            assert_eq!(notice, Some((why.to_owned(), true)));
        }
        // Off is off.
        settings.stats = false;
        assert_eq!(statistics_idle(&settings, &facts), None);
        (settings.stats, facts.cramped) = (true, false);
        assert_eq!(statistics_idle(&settings, &facts), None);
    }

    /// It is the same advice before and after 120 fps is chosen.
    #[test]
    fn a_display_that_could_be_quicker_says_how() {
        let mut facts = playing((1920, 1080, 60.0, true), ContentRate::F30);
        for output in [OutputFps::F60, OutputFps::F120] {
            let settings = Settings {
                output,
                ..Settings::default()
            };
            (facts.promotion_off, facts.display_hz) = (true, 60);
            assert!(hint("Output", &settings, &facts).contains("ProMotion"));
            // One that cannot do more.
            facts.promotion_off = false;
            assert_eq!(hint("Output", &settings, &facts), "Layar ini hanya 60 Hz.");
        }
        // Nobody is told about it who does not want 120 fps.
        facts.promotion_off = true;
        let calm = Settings {
            output: OutputFps::F60,
            ..Settings::default()
        };
        assert_eq!(display_limit(&calm, &facts), None);
    }

    /// Nothing promises images, or the delay of them, while none are made.
    #[test]
    fn what_stops_smooth_is_told_by_every_row() {
        let settings = Settings {
            output: OutputFps::F120,
            ..Settings::default()
        };
        let mut facts = playing((1920, 1080, 60.0, true), ContentRate::F30);
        facts.smooth.engine = FrameGenEngine::Apple;
        facts.stats.factor = 2;
        let delay = delay_hint(&settings, &facts);
        assert_ne!(delay, "+0 ms");
        let fine = hint("Mode", &settings, &facts);
        assert_eq!(stopped(&settings, &facts.stats), None);
        assert!(fine.contains(&delay), "{fine}");
        assert!(comes_out(&settings, &facts).is_some());
        // Fewer images than planned are still images.
        facts.stats.degraded = Some(Slow::Gpu);
        assert_eq!(stopped(&settings, &facts.stats), None);
        let fails = Some(Trouble::Generating);
        for (trouble, degraded, says) in [
            (
                fails,
                None,
                "Smooth belum bisa dipakai. Sementara memakai Direct.",
            ),
            (
                fails,
                Some(Slow::Gpu),
                "Smooth belum bisa dipakai. Sementara memakai Direct.",
            ),
            (
                None,
                Some(Slow::Gpu),
                "Mac sedang berat. Frame buatan dijeda dulu.",
            ),
            (
                None,
                Some(Slow::Screen),
                "Layar Mac sedang lambat. Frame buatan dijeda dulu.",
            ),
        ] {
            (facts.stats.trouble, facts.stats.degraded) = (trouble, degraded);
            facts.stats.factor = 1;
            assert_eq!(hint("Mode", &settings, &facts), says);
            assert_eq!(delay_hint(&settings, &facts), "+0 ms");
            assert_eq!(comes_out(&settings, &facts), None);
            let elsewhere = "Tidak dipakai selama tidak ada frame buatan. Alasannya ada di Mode.";
            assert_eq!(hint("Output", &settings, &facts), elsewhere);
            let preset = crate::rows::preset_hint(&settings, &facts);
            assert!(
                preset.starts_with(says) && !preset.contains(&delay),
                "{preset}"
            );
            for row in crate::rows::ROWS {
                let text = row.hint(&settings, &facts);
                assert!(!text.contains("jadi 60 fps"), "{}: {text}", row.label);
            }
            // Direct has nothing to do with it.
            let direct = Settings {
                mode: FrameGenMode::Direct,
                ..settings.clone()
            };
            assert_eq!(stopped(&direct, &facts.stats), None);
        }
    }

    /// Whoever pauses a game to look at the settings finds there what they do for that game.
    #[test]
    fn a_paused_game_changes_nothing_in_the_panel() {
        let card = (1920, 1080, 120.0, true);
        for content in [ContentRate::F30, ContentRate::F60] {
            for output in [OutputFps::F60, OutputFps::F120] {
                let settings = Settings {
                    output,
                    ..Settings::default()
                };
                let mut facts = playing(card, content);
                facts.smooth.engine = FrameGenEngine::Apple;
                let mut last = LastRate::default();
                facts.last_rate = last.see(&settings, &facts);
                let texts = |facts: &Facts| {
                    let rows = ["Mode", "Output"].map(|label| hint(label, &settings, facts));
                    let idle = [smooth_idle, images_idle, comes_out, output_idle];
                    let idle = idle.map(|idle| idle(&settings, facts));
                    (rows, idle, delay_line(&settings, facts))
                };
                let playing = texts(&facts);
                facts.stats.content = ContentRate::Unknown;
                facts.last_rate = last.see(&settings, &facts);
                assert_eq!(texts(&facts), playing, "{content:?}, {output:?}");
                // What another signal is offered for has to be so now.
                assert_eq!(better_signal(&facts), None);
            }
        }
    }

    #[test]
    fn the_last_rate_is_that_of_the_same_game() {
        let settings = Settings::default();
        let quick = playing((1920, 1080, 120.0, true), ContentRate::F60);
        let still = Facts {
            stats: Stats::default(),
            ..quick.clone()
        };
        let mut last = LastRate::default();
        assert_eq!(last.see(&settings, &still), ContentRate::Unknown);
        assert_eq!(last.see(&settings, &quick), ContentRate::F60);
        // The picture sliders are turned in a pause, and nothing about the game changes with that.
        let darker = Settings {
            brightness: -10,
            ..settings.clone()
        };
        assert_eq!(last.see(&darker, &still), ContentRate::F60);
        // Another signal, no signal, and another way to read it.
        let other = playing((3840, 2160, 60.0, true), ContentRate::Unknown);
        assert_eq!(last.see(&settings, &other), ContentRate::Unknown);
        last.see(&settings, &quick);
        let mut lost = still.clone();
        lost.status.state = SourceState::NoSignal;
        assert_eq!(last.see(&settings, &lost), ContentRate::Unknown);
        last.see(&settings, &quick);
        let by_hand = Settings {
            content: ContentOverride::F30,
            ..settings
        };
        assert_eq!(last.see(&by_hand, &still), ContentRate::Unknown);
    }

    #[test]
    fn a_signal_that_suits_the_game_better_is_offered() {
        let quick = (1920, 1080, 120.0, true);
        let mut settings = Settings::default();
        settings.choose_signal(Signal::Fhd120);
        for (content, fps) in [(ContentRate::F30, 30), (ContentRate::F60, 60)] {
            let facts = playing(quick, content);
            let why = format!(
                "Sinyal 1080p 120 terkompresi dan tidak lebih mulus untuk game {fps} fps. 1080p 60 dikirim tanpa kompresi."
            );
            assert_eq!(better_signal(&facts).as_deref(), Some(why.as_str()));
            assert_eq!(hint("Sinyal untuk game ini", &settings, &facts), why);
            let plain = format!(
                "Sinyal 120 fps tidak membuat game {fps} fps lebih mulus. Yang butuh hanya game 40 dan 120 fps."
            );
            assert_eq!(hint("Resolusi", &settings, &facts), plain);
        }
        // The row says what it is good for all the same, as it would come and go with every cut.
        let is_shown = |facts: &Facts| {
            let label = "Sinyal untuk game ini";
            let row = crate::rows::ROWS.iter().find(|r| r.label == label);
            (row.unwrap().shown)(&settings, facts)
        };
        let row = "Sinyal untuk game ini";
        for (content, fps) in [(ContentRate::F40, 40), (ContentRate::F120, 120)] {
            let facts = playing(quick, content);
            assert_eq!((better_signal(&facts), is_shown(&facts)), (None, true));
            let needed = format!(
                "Game {fps} fps butuh sinyal ini. 1080p 60 tanpa kompresi, tapi hanya 60 fps."
            );
            assert_eq!(hint(row, &settings, &facts), needed);
            assert!(!hint("Resolusi", &settings, &facts).contains("tidak membuat"));
        }
        let facts = playing(quick, ContentRate::Unknown);
        assert_eq!((better_signal(&facts), is_shown(&facts)), (None, true));
        let unknown = "Untuk game 30 dan 60 fps, 1080p 60 lebih jernih: dikirim tanpa kompresi.";
        assert_eq!(hint(row, &settings, &facts), unknown);
        // It is as good as it gets, and at 2K nobody measured which one is better.
        let nothing = |facts: &Facts| better_signal(facts).is_none() && !is_shown(facts);
        for signal in [(1920, 1080, 60.0, false), (2560, 1440, 120.0, true)] {
            assert!(nothing(&playing(signal, ContentRate::F30)), "{signal:?}");
        }
        // There is no picture any more.
        let mut facts = playing(quick, ContentRate::F30);
        facts.status.state = SourceState::default();
        assert!(nothing(&facts));
        // This card could not keep up without, or compresses 60 as well.
        let mut facts = playing(quick, ContentRate::F30);
        facts.status.trials = vec![trial(card().modes[1], 41.0)];
        assert!(nothing(&facts));
        let mut facts = playing(quick, ContentRate::F30);
        let modes = &mut facts.status.device.as_mut().unwrap().modes;
        modes.retain(|mode| mode.compressed);
        assert!(nothing(&facts));
    }

    #[test]
    fn a_better_signal_is_looked_for_until_it_was_offered() {
        let smooth = Settings::default();
        let direct = Settings {
            mode: FrameGenMode::Direct,
            ..Settings::default()
        };
        let facts = playing((1920, 1080, 120.0, true), ContentRate::F30);
        assert_eq!(signal_offer(&smooth, &facts), better_signal(&facts));
        assert!(signal_offer(&smooth, &facts).is_some());
        // The row has it there too, but nobody is told to do something that may add delay.
        assert_eq!(signal_offer(&direct, &facts), None);
        let quick = facts.status.mode.as_ref();
        assert!(may_offer(&smooth, quick, None));
        assert!(!may_offer(&direct, quick, None));
        assert!(!may_offer(&smooth, quick, quick));
        // It was offered for another one.
        let other = card().modes[4];
        assert!(may_offer(&smooth, quick, Some(&other)));
        assert!(!may_offer(&smooth, card().modes.get(1), None));
        assert!(!may_offer(&smooth, None, None));
    }

    #[test]
    fn a_rate_chosen_by_hand_is_named_where_it_stops_smooth() {
        let mut settings = Settings {
            mode: FrameGenMode::Smooth,
            content: ContentOverride::F60,
            ..Settings::default()
        };
        let facts = playing((1920, 1080, 60.0, false), ContentRate::F60);
        let why = "Kamu memilih game 60 fps, jadi tampil apa adanya. Kalau salah, pilih Auto.";
        assert_eq!(smooth_idle(&settings, &facts).as_deref(), Some(why));
        for label in ["Mode", "Deteksi fps konten"] {
            assert_eq!(hint(label, &settings, &facts), why, "{label}");
        }
        // Over the picture as well, wherever it was chosen.
        let told = Changed::Rate.notice(&settings, &facts, false);
        assert_eq!(told, Some((format!("Fps game: 60. {why}"), true)));
        // The game itself has as much.
        settings.content = ContentOverride::Auto;
        let game = "Game sudah 60 fps, jadi tampil apa adanya tanpa tambahan delay.";
        assert_eq!(smooth_idle(&settings, &facts).as_deref(), Some(game));
        assert_eq!(
            hint("Deteksi fps konten", &settings, &facts),
            "Terbaca 60 fps."
        );
        assert_eq!(Changed::Rate.notice(&settings, &facts, false), None);
        // One that leaves Smooth something to do is no reason for anything.
        settings.content = ContentOverride::F30;
        let facts = playing((1920, 1080, 60.0, false), ContentRate::F30);
        assert_eq!(by_hand_note(&settings, &facts), None);
    }

    #[test]
    fn whoever_chooses_120_on_a_slow_display_hears_why_nothing_changes() {
        let facts = Facts {
            display_hz: 60,
            ..playing((1920, 1080, 60.0, false), ContentRate::F30)
        };
        for output in OutputFps::ALL {
            let settings = Settings {
                output: *output,
                ..Settings::default()
            };
            let (text, says_why) = Changed::Output.notice(&settings, &facts, false).unwrap();
            assert!(
                says_why && text.ends_with("Layar ini hanya 60 Hz."),
                "{text}"
            );
        }
    }

    /// What was saved on a Mac in December 2026, see the test of the pipeline with the same name.
    #[test]
    fn saved_settings_that_cannot_work_say_what_to_do() {
        let saved = [
            ("mode", "smooth"),
            ("signal_smooth", "2k60"),
            ("output", "120"),
            ("content", "120"),
            ("reserve", "2"),
            ("upscale", "neural"),
        ];
        let mut s = Settings::from_pairs(saved.into_iter());
        let mut facts = Facts {
            display_hz: 120,
            room: (3600, 2338),
            smooth: Smooth {
                engine: FrameGenEngine::Apple,
                ..Smooth::default()
            },
            ..Facts::default()
        };
        let signal = |facts: &mut Facts, width, height| {
            facts.status.mode = Some(mode(width, height, 60.0, b"420v"));
        };
        // It runs at what it can, and says so once on the picture and in the row.
        facts.status.wanted = Some((1920, 1080, 60));
        signal(&mut facts, 1920, 1080);
        facts.stats.content = ContentRate::F30;
        facts.stats.factor = 2;
        let runs = "Smooth jalan di 1080p 60, karena frame buatan di 2K belum bisa.";
        assert_eq!(instead(&s, &facts).as_deref(), Some(runs));
        let kept = format!("{runs} Pilihanmu tetap tersimpan.");
        assert_eq!(hint("Resolusi", &s, &facts), kept);
        assert_eq!(smooth_idle(&s, &facts), None);
        // Four refreshes for the generator, and two up to the middle of a game frame.
        assert_eq!(delay_hint(&s, &facts), "+50 ms");
        assert_eq!(
            hint("Mode", &s, &facts),
            "Total delay +50 ms dibanding Direct tanpa cadangan."
        );
        // Once there is a picture, first of all what comes out.
        facts.status.state = SourceState::Live;
        assert_eq!(
            hint("Mode", &s, &facts),
            "Game 30 fps jadi 60 fps di layar. Total delay +50 ms dibanding Direct tanpa cadangan."
        );
        facts.status.state = SourceState::default();
        // What they chose besides that does nothing, or not what it says.
        for (label, why) in [
            (
                "Output",
                "Sama saja untuk game 30 fps: di Mac ini jadi 60 fps di layar.",
            ),
            (
                "Deteksi fps konten",
                "Sinyal tidak sampai segitu, jadi fps game dideteksi sendiri.",
            ),
            (
                "Kualitas gerak",
                "Tidak berpengaruh di Mac ini: frame buatannya selalu dibuat dengan satu kualitas.",
            ),
            (
                "Proteksi HUD",
                "Tidak berpengaruh di Mac ini: teks dan ikon yang diam selalu dijaga.",
            ),
            (
                "AI Upscale",
                "Belum jalan di Smooth. Di Direct tidak dipakai: gambar sudah sebesar jendela. Baru jalan di sinyal lebih kecil, misalnya 1080p 60.",
            ),
            (
                "Buffer cadangan",
                "Khusus Direct. Di Smooth hampir semua frame buatan tepat waktu tanpa cadangan.",
            ),
            (
                "Isi frame yang hilang",
                "Tidak dipakai di Mac ini, supaya delay di Smooth tetap kecil.",
            ),
        ] {
            if label == "AI Upscale" && enlarges_in_smooth(s.upscale) {
                assert_eq!(upscale_idle(&s, &facts), None);
                continue;
            }
            assert_eq!(hint(label, &s, &facts), why);
        }
        // The card does not do as it is asked.
        signal(&mut facts, 2560, 1440);
        facts.stats.factor = 1;
        let limit = "Card mengirim 2K, frame buatan baru bisa sampai 1080p. Coba Cari ulang mode.";
        for content in [ContentRate::Unknown, ContentRate::F30, ContentRate::F60] {
            facts.stats.content = content;
            assert_eq!(hint("Mode", &s, &facts), limit);
            assert_eq!(
                hint("Resolusi", &s, &facts),
                "Card belum bisa 1080p 60 fps. Dipakai: 2560 x 1440, 60 fps, tanpa frame buatan."
            );
            assert_eq!(delay_hint(&s, &facts), "+0 ms");
        }
        // In Direct with 4K the panel already knows what Smooth will get.
        facts.status.wanted = Some((3840, 2160, 60));
        signal(&mut facts, 3840, 2160);
        facts.stats.content = ContentRate::F30;
        assert_eq!(smooth_idle(&s, &facts), None);
        assert_eq!(delay_hint(&s, &facts), "+50 ms");
        // Apple's engine cannot make 120 of 60, whatever the output is.
        facts.stats.content = ContentRate::F60;
        let plain = "Game sudah 60 fps, jadi tampil apa adanya. Pilih Direct supaya gambarnya 4K.";
        assert_eq!(smooth_idle(&s, &facts).as_deref(), Some(plain));
        assert_eq!(delay_hint(&s, &facts), "+0 ms");
        // With an engine that can, it says what is missing.
        facts.smooth.engine = FrameGenEngine::Own;
        s.output = OutputFps::F60;
        let more = "Game sudah 60 fps. Pilih Output 120 fps supaya framegen jalan.";
        assert_eq!(smooth_idle(&s, &facts).as_deref(), Some(more));
        // Some displays cannot show images evenly.
        s.output = OutputFps::F120;
        facts.display_hz = 144;
        let other = "Layar 144 Hz tidak pas untuk frame buatan. Pilih 120 Hz di Pengaturan Layar.";
        assert_eq!(smooth_idle(&s, &facts).as_deref(), Some(other));
        facts.display_hz = 120;
        // A version that generates nothing at all goes by the choice.
        facts.smooth.most_pixels = 0;
        facts.status.wanted = Some((2560, 1440, 60));
        signal(&mut facts, 2560, 1440);
        let none = "Frame buatan belum ada di versi ini. Gambar tampil apa adanya.";
        assert_eq!(hint("Mode", &s, &facts), none);
        assert_eq!(instead(&s, &facts), None);
        assert_eq!(delay_hint(&s, &facts), "+0 ms");
        s.mode = FrameGenMode::Direct;
        assert_eq!(smooth_idle(&s, &facts), None);
    }

    /// Smooth asks for a smaller picture to generate images, also where there is nothing to generate.
    #[test]
    fn a_game_that_smooth_only_makes_smaller_is_sent_to_direct() {
        let mut s = Settings {
            signal_smooth: Signal::Auto,
            ..Settings::default()
        };
        let mut facts = Facts {
            display_hz: 120,
            smooth: Smooth {
                engine: FrameGenEngine::Apple,
                ..Smooth::default()
            },
            ..Facts::default()
        };
        facts.status.wanted = s.signal_smooth.wanted();
        facts.status.mode = Some(mode(1920, 1080, 60.0, b"420v"));
        let told = |s: &Settings, facts: &Facts| hint("Mode", s, facts);
        facts.stats.content = ContentRate::F60;
        assert_eq!(
            told(&s, &facts),
            "Game sudah 60 fps, jadi tampil apa adanya. Pilih Direct supaya gambarnya 4K."
        );
        // It is not enough, but this engine cannot do more.
        facts.stats.content = ContentRate::F40;
        s.signal = Signal::Qhd60;
        assert_eq!(
            told(&s, &facts),
            "Game 40 fps belum bisa diberi frame buatan. Pilih Direct supaya gambarnya 2K."
        );
        // Only where Direct has more to show.
        s.signal = Signal::Fhd60;
        assert_eq!(
            told(&s, &facts),
            "Game 40 fps belum bisa diberi frame buatan, jadi tampil apa adanya tanpa tambahan delay."
        );
        facts.stats.content = ContentRate::F60;
        let plain = "Game sudah 60 fps, jadi tampil apa adanya tanpa tambahan delay.";
        assert_eq!(told(&s, &facts), plain);
        s.signal = Signal::Uhd60;
        let mut card = card();
        card.modes.retain(|mode| mode.height == 1080);
        facts.status.device = Some(card);
        assert_eq!(told(&s, &facts), plain);
        facts.status.device = None;
        // Nobody found out this rate, so another picture is not what is missing.
        s.content = ContentOverride::F60;
        assert_eq!(
            told(&s, &facts),
            "Kamu memilih game 60 fps, jadi tampil apa adanya. Kalau salah, pilih Auto."
        );
        // The pipeline does not go by a choice that cannot be.
        s.content = ContentOverride::F30;
        assert!(told(&s, &facts).starts_with("Game sudah 60 fps"));
        // Once Smooth can do that size, nothing is smaller in it.
        (s.content, s.signal_smooth) = (ContentOverride::Auto, Signal::Uhd60);
        facts.smooth.most_pixels = 3840 * 2160;
        facts.status.wanted = s.signal_smooth.wanted();
        facts.status.mode = Some(mode(3840, 2160, 60.0, b"420v"));
        assert_eq!(told(&s, &facts), plain);
    }

    /// Both at once, for one note is all that fits on the picture.
    #[test]
    fn choosing_smooth_tells_all_that_is_otherwise() {
        let mut facts = Facts {
            display_hz: 120,
            ..Facts::default()
        };
        facts.smooth.engine = FrameGenEngine::Apple;
        let s = Settings {
            signal_smooth: Signal::Qhd60,
            ..Settings::default()
        };
        let told = |facts: &Facts| Changed::Mode.notice(&s, facts, true).unwrap().0;
        assert_eq!(
            told(&facts),
            "Smooth jalan di 1080p 60, karena frame buatan di 2K belum bisa."
        );
        facts.stats.content = ContentRate::F60;
        assert_eq!(
            told(&facts),
            "Smooth jalan di 1080p 60. Game sudah 60 fps, jadi tampil apa adanya. Pilih Direct supaya gambarnya 4K."
        );
    }

    /// A card without what was chosen for Smooth sends something else, and another search finds the same again.
    #[test]
    fn a_size_that_smooth_cannot_do_says_what_would_help() {
        let mut facts = Facts {
            display_hz: 120,
            ..Facts::default()
        };
        let s = Settings {
            signal_smooth: Signal::Fhd120,
            ..Settings::default()
        };
        let mut card = card();
        card.modes = vec![
            mode(2560, 1440, 60.0, b"420v"),
            mode(1920, 1080, 60.0, b"420v"),
        ];
        facts.status.wanted = s.signal_smooth.wanted();
        facts.status.mode = Some(card.modes[0]);
        facts.status.device = Some(card.clone());
        let limit = "Card mengirim 2K, frame buatan baru bisa sampai 1080p.";
        let told = |facts: &Facts| smooth_idle(&s, facts).unwrap();
        assert_eq!(
            told(&facts),
            format!("{limit} Pilih 1080p 60 fps di Resolusi.")
        );
        // It has it, so it was only not found.
        card.modes.push(mode(1920, 1080, 120.0, b"420v"));
        facts.status.device = Some(card.clone());
        assert_eq!(told(&facts), format!("{limit} Coba Cari ulang mode."));
        // Nothing helps with this one.
        card.modes.truncate(1);
        facts.status.device = Some(card);
        assert_eq!(told(&facts), limit);
    }

    #[test]
    fn a_search_says_when_it_drops_the_mode_chosen_by_hand() {
        let facts = Facts::default();
        let mut s = Settings {
            mode: FrameGenMode::Direct,
            capture_mode: "3840 2160 60 875704438 true".to_owned(),
            ..Settings::default()
        };
        let tells = |s: &Settings| {
            let hint = hint("Cari ulang mode", s, &facts);
            let tells = hint.ends_with(" Pilihanmu di Mode capture dihapus.");
            assert_eq!(tells, search_forgets(s, &facts));
            tells
        };
        assert!(tells(&s));
        // Smooth does without it, so Direct may keep it.
        s.mode = FrameGenMode::Smooth;
        assert!(!tells(&s));
        s.capture_mode = "1920 1080 60 875704438 false".to_owned();
        assert!(tells(&s));
        s.capture_mode.clear();
        assert!(!tells(&s));
    }

    #[test]
    fn a_range_that_shows_the_same_as_auto_says_so() {
        let mut facts = Facts::default();
        let mut s = Settings {
            range: ColorRange::Limited,
            ..Settings::default()
        };
        let mut raw = mode(1920, 1080, 60.0, b"420v");
        assert_eq!(range_idle(&s, &facts), None);
        facts.status.mode = Some(raw);
        let same = "Sama dengan Auto: hitam dan putih sinyal ini sudah benar.";
        assert_eq!(hint("Range warna", &s, &facts), same);
        s.range = ColorRange::Full;
        assert_eq!(range_idle(&s, &facts), None);
        s.range = ColorRange::Limited;
        raw.compressed = true;
        facts.status.mode = Some(raw);
        assert_eq!(range_idle(&s, &facts), None);
        // Another card may compress without harm.
        facts.levels = Some(Levels::Video);
        assert_eq!(hint("Range warna", &s, &facts), same);
        facts.levels = Some(Levels::Squeezed);
        assert_eq!(range_idle(&s, &facts), None);
    }

    /// The card of the user makes black grey in all its compressed modes, and there Full is the worst of all.
    #[test]
    fn the_range_says_what_was_found_and_never_sends_to_a_worse_one() {
        let mut facts = Facts::default();
        let about = |range, facts: &Facts| {
            let settings = Settings {
                range,
                ..Settings::default()
            };
            hint("Range warna", &settings, facts)
        };
        let auto = about(ColorRange::Auto, &facts);
        assert!(auto.contains("membaca sendiri"), "{auto}");
        let mut mode = mode(3840, 2160, 60.0, b"420v");
        mode.compressed = true;
        facts.status.mode = Some(mode);
        facts.levels = Some(Levels::Squeezed);
        let auto = about(ColorRange::Auto, &facts);
        assert!(auto.contains("Auto memperbaikinya"), "{auto}");
        let none = about(ColorRange::Limited, &facts);
        assert!(none.contains("hitam jadi abu-abu. Auto"), "{none}");
        let full = about(ColorRange::Full, &facts);
        assert!(full.starts_with("Tidak cocok"), "{full}");
        assert!(full.ends_with("Pilih Auto."), "{full}");
        // Uncompressed the console may send all levels, and only then this is right.
        mode.compressed = false;
        facts.status.mode = Some(mode);
        let auto = about(ColorRange::Auto, &facts);
        assert!(auto.contains("sudah benar"), "{auto}");
        let full = about(ColorRange::Full, &facts);
        assert!(full.starts_with("Hanya kalau PS5"), "{full}");
        for range in [ColorRange::Auto, ColorRange::Limited] {
            let text = about(range, &facts);
            assert!(!text.contains("Full"), "{text}");
        }
    }

    #[test]
    fn a_signal_that_the_card_cannot_keep_up_with_is_told() {
        let mut settings = Settings {
            signal_smooth: Signal::Auto,
            ..Settings::default()
        };
        let mut facts = Facts::default();
        let auto = "Auto di Smooth memakai 1080p 60 fps.";
        assert_eq!(hint("Resolusi", &settings, &facts), auto);
        settings.choose_signal(Signal::Fhd60);
        let smooth = "Khusus Smooth, Direct punya pilihan sendiri. Auto memakai yang terbesar untuk frame buatan.";
        assert_eq!(hint("Resolusi", &settings, &facts), smooth);
        // What to choose between with this card.
        facts.status.device = Some(card());
        let smooth = "Khusus Smooth, Direct punya pilihan sendiri. 1080p 60 tanpa kompresi dan paling cepat, 4K 60 lebih detail tapi sekitar 12 ms lebih lambat.";
        assert_eq!(hint("Resolusi", &settings, &facts), smooth);
        facts.status.device = None;
        settings.mode = FrameGenMode::Direct;
        let plain =
            "Samakan dengan resolusi di PS5. Kalau card tidak sanggup, app memilih seperti Auto.";
        assert_eq!(hint("Resolusi", &settings, &facts), plain);
        facts.status.device = Some(card());
        assert_eq!(hint("Resolusi", &settings, &facts), plain);
        facts.status.wanted = settings.signal.wanted();
        facts.status.mode = Some(card().modes[3]);
        assert_eq!(hint("Resolusi", &settings, &facts), plain);
        // Another one runs.
        facts.status.mode = Some(card().modes[0]);
        let instead = "Card belum bisa 4K 60 fps. Dipakai: 2560 x 1440, 60 fps.";
        assert_eq!(hint("Resolusi", &settings, &facts), instead);
        // That is still the answer to the choice before this one.
        settings.signal = Signal::Fhd60;
        assert_eq!(hint("Resolusi", &settings, &facts), plain);
        // Auto takes whatever is best, and says what that is.
        settings.signal = Signal::Auto;
        assert_eq!(
            hint("Resolusi", &settings, &Facts::default()),
            "Samakan dengan resolusi di PS5. Kalau card tidak sanggup, app memilih seperti Auto."
        );
        facts.status.wanted = None;
        let auto = "Auto sekarang memakai 2560 x 1440, 60 fps.";
        assert_eq!(hint("Resolusi", &settings, &facts), auto);
        // Chosen by hand, that decides.
        settings.capture_mode = card().modes[1].to_text();
        let by_hand =
            "Yang dipakai adalah pilihanmu di Mode capture. Pilih di sini untuk menggantinya.";
        assert_eq!(hint("Resolusi", &settings, &facts), by_hand);
    }

    #[test]
    fn upscaling_says_when_it_has_nothing_to_do() {
        let mut facts = Facts {
            room: (3600, 2338),
            fullscreen: true,
            ..Default::default()
        };
        let idle = |aspect, (w, h), facts: &mut Facts| {
            facts.status.mode = Some(mode(w, h, 60.0, b"420v"));
            let settings = Settings {
                aspect,
                ..enlarging()
            };
            upscale_idle(&settings, facts)
        };
        let (hd, qhd, uhd) = ((1920, 1080), (2560, 1440), (3840, 2160));
        assert_eq!(idle(Aspect::Fit, hd, &mut facts), None);
        assert_eq!(idle(Aspect::Fit, qhd, &mut facts), None);
        let some = |why: &str| Some(why.to_owned());
        let smaller = "Baru jalan di sinyal lebih kecil, misalnya 1080p 60.";
        let full = &format!("Tidak dipakai: gambar sudah sebesar layar. {smaller}");
        assert_eq!(idle(Aspect::Fit, uhd, &mut facts), some(full));
        // Filling the height it is enlarged, and cut at the sides.
        assert_eq!(idle(Aspect::Fill, uhd, &mut facts), None);
        assert_eq!(
            idle(Aspect::Pixel, hd, &mut facts),
            some("Tidak dipakai di Pixel asli. Pilih Fit atau Fill di Aspek.")
        );
        // What really arrives counts, not what the mode promises.
        facts.status.frame_size = Some(hd);
        assert_eq!(idle(Aspect::Fit, uhd, &mut facts), None);
        facts.status.frame_size = None;
        facts.fullscreen = false;
        facts.room = (2560, 1440);
        let window = &format!("Tidak dipakai: gambar sudah sebesar jendela. {smaller}");
        assert_eq!(idle(Aspect::Fit, qhd, &mut facts), some(window));
        assert_eq!(idle(Aspect::Fit, hd, &mut facts), None);
        // Then no signal is small enough.
        facts.room = (1600, 900);
        assert_eq!(
            idle(Aspect::Fit, hd, &mut facts),
            some("Tidak dipakai: gambar sudah sebesar jendela.")
        );
        // Nothing is claimed about what is not known, or about what is off.
        facts.room = (0, 0);
        assert_eq!(idle(Aspect::Fit, uhd, &mut facts), None);
        facts.room = (2560, 1440);
        let off = Settings {
            upscale: Upscale::Off,
            ..enlarging()
        };
        assert_eq!(upscale_idle(&off, &facts), None);
        facts.status.mode = None;
        assert_eq!(upscale_idle(&enlarging(), &facts), None);
        // In Smooth nothing runs, whatever is known about the picture, as long as the pipeline has nothing for it.
        for upscale in [Upscale::Cepat, Upscale::Neural] {
            let smooth = Settings {
                upscale,
                ..Settings::default()
            };
            if enlarges_in_smooth(upscale) {
                assert_eq!(upscale_idle(&smooth, &facts), None);
                continue;
            }
            let why = "Belum jalan di Smooth, hanya di Direct.";
            assert_eq!(hint("AI Upscale", &smooth, &facts), why);
            assert_eq!(
                upscale_note(&smooth, &facts).unwrap(),
                "Upscale belum jalan di Smooth, hanya di Direct."
            );
            assert!(!is_enlarging(&smooth, &facts));
        }
    }

    /// Whoever changes to Direct for it is to find that it runs there.
    #[test]
    fn smooth_says_whether_upscaling_would_run_in_direct() {
        let mut facts = Facts {
            room: (3600, 2025),
            fullscreen: true,
            ..Facts::default()
        };
        let mut s = Settings {
            upscale: Upscale::Neural,
            signal_smooth: Signal::Fhd60,
            ..Settings::default()
        };
        facts.status.wanted = s.signal_smooth.wanted();
        facts.status.mode = Some(mode(1920, 1080, 60.0, b"420v"));
        if enlarges_in_smooth(s.upscale) {
            return assert_eq!(upscale_idle(&s, &facts), None);
        }
        assert_eq!(
            upscale_idle(&s, &facts).unwrap(),
            "Belum jalan di Smooth. Di Direct tidak dipakai: gambar sudah sebesar layar. Baru jalan di sinyal lebih kecil, misalnya 1080p 60."
        );
        assert_eq!(
            upscale_note(&s, &facts).unwrap(),
            "Upscale belum jalan di Smooth."
        );
        for signal in [Signal::Qhd60, Signal::Fhd60] {
            s.signal = signal;
            let why = "Belum jalan di Smooth, hanya di Direct.";
            assert_eq!(upscale_idle(&s, &facts).unwrap(), why);
        }
        // Not on every Mac.
        facts.no_ai = true;
        assert_eq!(
            upscale_idle(&s, &facts).unwrap(),
            "Belum jalan di Smooth. Di Direct tidak jalan: model AI tidak ada di Mac ini. Pilih Cepat."
        );
        s.mode = FrameGenMode::Direct;
        facts.status.wanted = s.signal.wanted();
        let none = "Tidak jalan: model AI tidak ada di Mac ini. Pilih Cepat.";
        assert_eq!(hint("AI Upscale", &s, &facts), none);
        // So nothing waits for it.
        (s.reserve, facts.display_hz) = (1, 120);
        assert_eq!(delay_hint(&s, &facts), "+0 ms");
        assert!(hint("Buffer cadangan", &s, &facts).starts_with("Di Direct hanya dipakai selama"));
        s.upscale = Upscale::Cepat;
        assert_eq!(upscale_idle(&s, &facts), None);
    }

    fn enlarging() -> Settings {
        Settings {
            mode: FrameGenMode::Direct,
            upscale: Upscale::Cepat,
            ..Settings::default()
        }
    }

    #[test]
    fn damaged_pictures_are_told() {
        let settings = Settings::default();
        let mut facts = Facts::default();
        assert_eq!(damage(None), None);
        let (mode, instead) = (card().modes[4], Some(card().modes[0]));
        let left = Damage { mode, instead };
        facts.status.damage = Some(left);
        assert_eq!(
            signal_hint(&settings, &facts),
            "Gambar 2560 x 1440, 120 fps rusak, jadi dipakai 2560 x 1440, 60 fps."
        );
        let stays = Damage {
            instead: None,
            ..left
        };
        facts.status.damage = Some(stays);
        assert!(signal_hint(&settings, &facts).contains("cek kabel HDMI dan USB"));
        assert_ne!(damage(Some(left)), damage(Some(stays)));
    }

    /// "AI 2x" sounded like little, and it was wrong in most windows.
    #[test]
    fn how_much_larger_the_picture_becomes_is_told() {
        let mut settings = enlarging();
        settings.signal = Signal::Fhd60;
        let mut facts = Facts {
            room: (3600, 2338),
            ..Facts::default()
        };
        facts.status.wanted = Some((1920, 1080, 60));
        facts.status.mode = Some(mode(1920, 1080, 60.0, b"420v"));
        for upscale in [Upscale::Cepat, Upscale::Neural] {
            settings.upscale = upscale;
            let hint = hint("AI Upscale", &settings, &facts);
            let says = "1080p jadi 3600 x 2026, 3,5x piksel. ";
            assert!(hint.starts_with(says), "{hint}");
        }
        facts.room = (3840, 2160);
        let hint = hint("AI Upscale", &settings, &facts);
        assert!(hint.starts_with("1080p jadi 3840 x 2160, 4x piksel. "));
    }

    #[test]
    fn the_hint_says_whether_upscaling_runs() {
        let mut settings = Settings {
            upscale: Upscale::Neural,
            ..enlarging()
        };
        let mut facts = Facts {
            display_hz: 120,
            ..Facts::default()
        };
        let now = |settings: &Settings, facts: &Facts| {
            let hint = upscale_hint(settings, facts);
            let now = hint.strip_prefix(upscale_about(settings.upscale)).unwrap();
            now.to_owned()
        };
        assert_eq!(now(&settings, &facts), "", "there is no picture yet");
        facts.stats.out_fps = 120.0;
        assert_eq!(now(&settings, &facts), " Sekarang belum jalan.");
        (facts.stats.upscale, facts.stats.upscale_ms) = (Some(UpscaleEngine::Neural), 11.4);
        assert_eq!(
            now(&settings, &facts),
            " Sekarang jalan: AI, delay +11 ms. Gerakan lebih rata dengan Buffer cadangan 1 frame."
        );
        settings.reserve = 1;
        let runs = " Sekarang jalan: AI, delay +11 ms.";
        assert_eq!(now(&settings, &facts), runs);
        assert!(is_enlarging(&settings, &facts));
        // In Smooth it is the generator that waits for it. What that does to the screen is not known, so nothing is said of it.
        let smooth = Settings {
            mode: FrameGenMode::Smooth,
            reserve: 0,
            ..settings.clone()
        };
        for ms in [0.0, 2.6, 11.4] {
            facts.stats.upscale_ms = ms;
            assert_eq!(now(&smooth, &facts), " Sekarang jalan: AI.");
        }
        assert!(!upscale_about(Upscale::Neural).contains("tambahan delay"));
        (facts.stats.upscale, facts.stats.upscale_slow) = (None, true);
        assert_eq!(
            hint("AI Upscale", &settings, &facts),
            "Belum sanggup di Mac ini, jadi dimatikan dulu. Nanti dicoba lagi."
        );
        assert!(!is_enlarging(&settings, &facts));
        facts.stats.upscale_slow = false;
        // Only the milliseconds of the GPU, and nothing that a reserve would even out.
        (settings.upscale, settings.reserve) = (Upscale::Cepat, 0);
        (facts.stats.upscale, facts.stats.upscale_ms) = (Some(UpscaleEngine::Fast), 1.5);
        assert_eq!(
            now(&settings, &facts),
            " Sekarang jalan: Cepat, delay +2 ms."
        );
        settings.upscale = Upscale::Off;
        assert_eq!(now(&settings, &facts), "");
    }

    /// Whoever chooses AI and gets the filter hears that, whatever comes from the card.
    #[test]
    fn a_filter_is_never_called_ai() {
        let mut stands_in = 0;
        for mode in [FrameGenMode::Direct, FrameGenMode::Smooth] {
            for (width, height) in [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)] {
                let settings = Settings {
                    mode,
                    upscale: Upscale::Neural,
                    signal: Signal::Auto,
                    signal_smooth: Signal::Auto,
                    ..Settings::default()
                };
                let room = (5120, 2880);
                let mut facts = playing((width, height, 60.0, true), ContentRate::F30);
                facts.room = room;
                facts.status.wanted = None;
                facts.status.frame_size = Some((width, height));
                let engine =
                    enlarges(&settings, (width, height), room, 60).map(|(engine, _)| engine);
                let idle = upscale_idle(&settings, &facts);
                let what = format!("{mode:?}, {width} x {height}, {engine:?}: {idle:?}");
                assert_eq!(
                    engine == Some(UpscaleEngine::Fast),
                    idle.is_some(),
                    "{what}"
                );
                if let Some(why) = idle {
                    stands_in += 1;
                    assert!(
                        why.contains("1080p") && why.contains("filter Cepat"),
                        "{what}"
                    );
                    let note = upscale_note(&settings, &facts).unwrap();
                    assert_eq!(note, "Upscale AI di Smooth baru sampai sinyal 1080p.");
                    assert!(!is_enlarging(&settings, &facts));
                    // The filter itself is no surprise to anybody who chose it.
                    let filter = Settings {
                        upscale: Upscale::Cepat,
                        ..settings
                    };
                    assert_eq!(upscale_idle(&filter, &facts), None);
                }
            }
        }
        assert!(stands_in > 0);
    }

    #[test]
    fn every_way_to_enlarge_says_what_it_costs() {
        assert_eq!(UPSCALE.len(), Upscale::ALL.len());
        let mut texts: Vec<_> = Upscale::ALL.iter().map(|u| upscale_about(*u)).collect();
        for text in &texts {
            assert!(text.ends_with('.') && !text.contains("DLSS"), "{text}");
        }
        // Only one of them is a model, and how long that takes is for the pipeline to say.
        assert!(texts[1].contains("Bukan AI") && texts[2].contains("menunggu AI"));
        assert!(texts.iter().all(|text| !text.contains(" ms")));
        let titles: Vec<_> = Upscale::ALL.iter().map(|u| upscale_title(*u)).collect();
        assert_eq!(titles, ["Upscale: Mati", "Upscale: Cepat", "Upscale: AI"]);
        texts.sort_unstable();
        texts.dedup();
        assert_eq!(texts.len(), 3);
    }

    #[test]
    fn modes_have_names() {
        let ntsc = mode(1920, 1080, 60_000.0 / 1001.0, b"dmb1");
        assert_eq!(mode_title(&ntsc), "1920 x 1080, 59,9 fps, MJPEG");
        let decoded = CaptureMode {
            compressed: true,
            ..mode(3840, 2160, 60.0, b"420v")
        };
        assert_eq!(mode_title(&decoded), "3840 x 2160, 60 fps, MJPEG");
        assert_eq!(
            mode_title(&mode(2560, 1440, 120.0, b"yuvs")),
            "2560 x 1440, 120 fps, YUV 4:2:2"
        );
        assert_eq!(number(0.25), "0,2");
    }
}
