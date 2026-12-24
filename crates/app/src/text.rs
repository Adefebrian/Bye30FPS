//! What the app says, and when. Nothing here knows AppKit.

use std::time::{Duration, Instant};

use b30_core::cadence::ContentRate;
use b30_core::plan::{Able, GenPlan};
use b30_core::settings::{
    Aspect, ContentOverride, FrameGenMode, OutputFps, Preset, Settings, Signal, Upscale,
};
use b30_core::source_state::SourceState;
use b30_media::{
    CaptureMode, Condition, Damage, DeviceInfo, DeviceKind, FrameGenEngine, MediaError, Slow,
    SoundState, SoundStats, SourceStatus, Stats, Trouble, UpscaleEngine, able, enlarges, generates,
    is_steady, plan_input,
};

use crate::feed::asked;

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
    pub display_hz: u32,
    /// The Mac's own display could do 120 Hz, but is set to less.
    pub promotion_off: bool,
    /// How many pixels there are for the picture, across and down. 0 if that is not known.
    pub room: (u32, u32),
    pub fullscreen: bool,
    pub demo: bool,
    /// `H` was pressed.
    pub hidden: bool,
    pub smooth: Smooth,
    /// What frames take from the card's stamp until this app has them, in milliseconds. `None` if the card does not say.
    pub before_app_ms: Option<f32>,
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

/// Why there are fewer images per second than chosen, if the user can do something about it.
pub fn display_limit(settings: &Settings, facts: &Facts) -> Option<&'static str> {
    let limited = facts.promotion_off && settings.output == OutputFps::F120;
    limited.then_some(if facts.display_hz == 60 {
        "Layar Mac di 60 Hz. Pilih ProMotion di Pengaturan Layar."
    } else {
        "Layar Mac tidak di 120 Hz. Pilih ProMotion di Pengaturan Layar."
    })
}

/// Why nothing is to be heard, if the user should know. A device that is not known is asked about instead.
pub fn silence(state: &SoundState) -> Option<&'static str> {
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

/// Why nobody hears what a setting for the sound does.
pub fn sound_idle(state: &SoundState) -> Option<String> {
    silence(state).map(|_| "Belum ada suara. Alasannya ada di Output suara.".to_owned())
}

/// Trouble that comes back within this time, as when trying again fails, is still the same. Longer than the longest
/// time between two tries.
const SAME_TROUBLE: Duration = Duration::from_secs(70);

/// What the user was told. A note covers a part of the video, for which macOS may have to composite the window, so
/// nothing is said twice.
#[derive(Default)]
pub struct Told {
    now: Option<&'static str>,
    before: Vec<(&'static str, Instant)>,
}

impl Told {
    /// Call it when the trouble changes, and as often as you like. Returns what to say.
    pub fn change(&mut self, to: Option<&'static str>, now: Instant) -> Option<&'static str> {
        if to == self.now {
            return None;
        }
        // All of it went on until now: one step down follows the other.
        if self.now.is_some() {
            self.before.iter_mut().for_each(|(_, seen)| *seen = now);
        }
        self.now = to;
        self.before
            .retain(|(_, seen)| now.saturating_duration_since(*seen) <= SAME_TROUBLE);
        let text = to?;
        let known = self.before.iter().any(|(told, _)| *told == text);
        if !known {
            self.before.push((text, now));
        }
        (!known).then_some(text)
    }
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
        _ if facts.demo => "Demo 1440p60".to_owned(),
        _ if !live => return ["Belum ada gambar".to_owned(), String::new(), String::new()],
        (Some(mode), size) => {
            let height = size.map_or(mode.height, |(_, h)| h);
            format!("{height}p{}", mode.nominal_fps())
        }
        (None, _) => String::new(),
    };
    let stats = &facts.stats;
    let rate = match fps(stats.content) {
        // While there are really more.
        Some(fps) if stats.factor > 1 && stats.made_fps > 0.0 => {
            format!("{fps} ke {} fps", fps * stats.factor)
        }
        Some(fps) => format!("{fps} fps"),
        None => "fps dicari".to_owned(),
    };
    let about = if stats.unsynced { "~" } else { "" };
    let delay = match delay_ms(facts) {
        None => "delay - ms".to_owned(),
        Some(ms) if facts.before_app_ms.is_some() => format!("delay {about}{ms:.0} ms"),
        Some(ms) => format!("delay app {about}{ms:.0} ms"),
    };
    [input, rate, delay]
}

/// From the card's stamp on a frame until the screen shows it. Without a stamp only what this app takes.
pub fn delay_ms(facts: &Facts) -> Option<f32> {
    let app = facts.stats.delay_ms_p50;
    (app > 0.0).then(|| app + facts.before_app_ms.unwrap_or(0.0))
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
        "Di pojok kiri atas: fps game dan fps di layar saat ini, {delay}, beban CPU dan GPU Mac. Tombol I."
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
    format!("{}{how}", signal_name(signal))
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

/// What Smooth asks the card for instead of what was chosen for it, and why.
pub fn instead(settings: &Settings, facts: &Facts) -> Option<String> {
    let (mode, signal) = asked(settings, facts.smooth.most_pixels);
    let chosen = match CaptureMode::from_text(&settings.capture_mode) {
        Some(_) if mode.is_some() => return None,
        Some(by_hand) => size(&by_hand),
        None if signal == settings.signal_now() => return None,
        // Nobody told Auto anything else.
        None => settings.signal_now().wanted().map(|(w, h, _)| (w, h))?,
    };
    let runs = signal_name(signal).trim_end_matches(" fps");
    let not_yet = size_name(chosen);
    Some(format!(
        "Smooth jalan di {runs}, karena frame buatan di {not_yet} belum bisa."
    ))
}

/// Why Smooth generates nothing between frames of this size, which come although it asks for smaller ones.
fn too_large(size: (u32, u32), facts: &Facts) -> Option<String> {
    let most = facts.smooth.most_pixels;
    if generates(size, most) {
        return None;
    }
    let mut sizes = [(3840, 2160), (2560, 1440), (1920, 1080)].into_iter();
    Some(match sizes.find(|size| generates(*size, most)) {
        Some(largest) => format!(
            "Card mengirim {}, frame buatan baru bisa sampai {}. Coba Cari ulang mode.",
            size_name(size),
            size_name(largest)
        ),
        None => "Frame buatan belum ada di versi ini. Gambar tampil apa adanya.".to_owned(),
    })
}

/// Why Smooth would do nothing with what is chosen now, as far as that is known.
pub fn smooth_idle(settings: &Settings, facts: &Facts) -> Option<String> {
    if settings.mode != FrameGenMode::Smooth {
        return None;
    }
    if let Some(why) = smooth_size(settings, facts).and_then(|size| too_large(size, facts)) {
        return Some(why);
    }
    let (rate, hz) = (facts.stats.content, facts.display_hz);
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
    let game = if by_hand {
        format!("Kamu memilih game {fps} fps")
    } else {
        format!("Game sudah {fps} fps")
    };
    Some(if plan(&faster, rate, hz, facts).factor > 1 {
        format!("{game}. Pilih Output 120 fps supaya framegen jalan.")
    } else if fps < hz && plan(&faster, rate, 120, facts).factor > 1 {
        // Images would come unevenly.
        format!("Layar {hz} Hz tidak pas untuk frame buatan. Pilih 120 Hz di Pengaturan Layar.")
    } else {
        let wrong = if by_hand {
            " Kalau salah, pilih Auto."
        } else {
            ""
        };
        format!("{game}, jadi tampil apa adanya tanpa tambahan delay.{wrong}")
    })
}

/// Of the frames that Smooth gets, or will get.
fn smooth_size(settings: &Settings, facts: &Facts) -> Option<(u32, u32)> {
    let smooth = Settings {
        mode: FrameGenMode::Smooth,
        ..settings.clone()
    };
    let (by_hand, signal) = asked(&smooth, facts.smooth.most_pixels);
    let by_hand = by_hand.filter(|mode| is_offered(mode, facts));
    if let Some(mode) = by_hand {
        return Some(size(&mode));
    }
    let (wanted, status) = (signal.wanted(), &facts.status);
    // What the card made of it, once it has.
    let answer = status.mode.as_ref().filter(|_| status.wanted == wanted);
    answer.map(size).or(wanted.map(|(w, h, _)| (w, h)))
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
        let without = if smooth && too_large(size(&mode), facts).is_some() {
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
        let broken = format!("Gambar {} rusak.", mode_name(mode));
        return match instead {
            Some(instead) => format!("{broken} Dipakai: {}.", mode_name(instead)),
            None => format!("{broken} Cek kabel HDMI dan USB, atau pilih yang lain."),
        };
    }
    if !settings.capture_mode.is_empty() {
        "Yang dipakai adalah pilihanmu di Mode capture. Pilih di sini untuk menggantinya."
    } else if settings.mode == FrameGenMode::Smooth {
        "Khusus Smooth, Direct punya pilihan sendiri. 1080p 60 paling bersih untuk frame buatan."
    } else {
        "Samakan dengan resolusi di PS5. Kalau card tidak sanggup, app memilih seperti Auto."
    }
    .to_owned()
}

/// In the order of [`Upscale::ALL`].
pub const UPSCALE: [&str; 3] = ["Mati", "Cepat", "AI (Neural)"];

/// Says which one is on, where there is no title beside it.
pub fn upscale_title(choice: Upscale) -> String {
    let at = Upscale::ALL.iter().position(|u| *u == choice);
    format!("Upscale: {}", UPSCALE[at.unwrap_or(0)])
}

/// What each choice does, and what it costs.
pub fn upscale_about(choice: Upscale) -> &'static str {
    match choice {
        Upscale::Off => "Gambar diperbesar dengan filter biasa, tanpa beban tambahan.",
        Upscale::Cepat => {
            "Filter lain, bukan AI. Di 2K sedikit membantu, di 1080p tidak ada beda yang terukur. Memakai GPU 1 sampai 2 ms per gambar."
        }
        Upscale::Neural => {
            "Tepi sedikit lebih rapi dari Cepat, tapi butuh 9 sampai 17 ms per frame. Saat kamera bergerak pelan, detail halus bisa sedikit berkedip. Pertama kali perlu beberapa detik."
        }
    }
}

/// Why nothing enlarges the picture at the moment although the user wants it, if so.
pub fn upscale_idle(settings: &Settings, facts: &Facts) -> Option<String> {
    if settings.upscale == Upscale::Off {
        return None;
    }
    let coming = coming(settings, facts).filter(|_| ![facts.room.0, facts.room.1].contains(&0));
    let nothing_with = |upscale| {
        let settings = Settings {
            upscale,
            ..settings.clone()
        };
        coming.is_some_and(|(size, fps)| enlarges(&settings, size, facts.room, fps).is_none())
    };
    let why = if settings.mode == FrameGenMode::Smooth {
        "Belum jalan di Smooth, hanya di Direct."
    } else if settings.aspect == Aspect::Pixel {
        "Tidak dipakai di Pixel asli. Pilih Fit atau Fill di Aspek."
    } else if nothing_with(Upscale::Cepat) {
        if facts.fullscreen {
            "Tidak dipakai: gambar sudah sebesar layar."
        } else {
            "Tidak dipakai: gambar sudah sebesar jendela."
        }
    } else if settings.upscale == Upscale::Neural && settings.sharpness == 0 {
        "Mati selama Ketajaman 0, karena itu porsi AI di gambar."
    } else if nothing_with(settings.upscale) {
        "Tidak sempat di sinyal 120 fps. Pilih Cepat, atau sinyal 60 fps."
    } else if facts.stats.upscale_slow {
        "Dimatikan dulu karena Mac tidak sempat. Nanti dicoba lagi."
    } else {
        return None;
    };
    Some(why.to_owned())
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
    let then = by_hand.map(|mode| (size(&mode), mode.nominal_fps()));
    if come_already {
        now
    } else {
        then.or(wanted).or(now)
    }
}

/// What the choice costs, and what it does now.
pub fn upscale_hint(settings: &Settings, facts: &Facts) -> String {
    let about = upscale_about(settings.upscale);
    if settings.upscale == Upscale::Off {
        return about.to_owned();
    }
    let stats = &facts.stats;
    let engine = match stats.upscale {
        // Without a picture there is nothing to say about now.
        _ if stats.out_fps == 0.0 => return about.to_owned(),
        Some(UpscaleEngine::Fast) => "Cepat",
        Some(UpscaleEngine::Neural) => "AI",
        None => return format!("{about} Sekarang belum jalan."),
    };
    // It takes longer than one refresh at 120 Hz, but not always, so images come unevenly without a reserve.
    let uneven = stats.upscale == Some(UpscaleEngine::Neural)
        && settings.reserve == 0
        && settings.is_synced()
        && facts.display_hz >= 120;
    let advice = if uneven {
        " Gerakan lebih rata dengan Buffer cadangan 1 frame."
    } else {
        ""
    };
    // Every frame waits for it.
    format!(
        "{about} Sekarang jalan: {engine}, delay +{:.0} ms.{advice}",
        stats.upscale_ms
    )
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
    let why = if !settings.is_synced() {
        "Tidak dipakai selama Sinkron layar mati."
    } else if !holds(settings, facts) {
        "Di Direct hanya dipakai kalau Upscale AI jalan."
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

/// Whether every frame waits until AI has enlarged it.
fn holds(settings: &Settings, facts: &Facts) -> bool {
    settings.upscale == Upscale::Neural && upscale_idle(settings, facts).is_none()
}

/// What it means for the picture and for the delay.
pub fn sync_hint(settings: &Settings) -> &'static str {
    if settings.screen_sync {
        "Kalau mati, delay lebih kecil, tapi gambar bisa terlihat sobek di gerakan cepat."
    } else {
        "Gambar bisa terlihat sobek di gerakan cepat. Delay baru turun saat kontrol tersembunyi, dan angkanya perkiraan."
    }
}

pub fn sync_idle(settings: &Settings) -> Option<String> {
    let direct = settings.mode == FrameGenMode::Direct;
    (!direct).then(|| "Hanya untuk Direct. Di Smooth selalu nyala.".to_owned())
}

/// What the settings add to the delay of Direct with nothing else on, for the content as it is.
pub fn delay_hint(settings: &Settings, facts: &Facts) -> String {
    let refreshes = match settings.mode {
        FrameGenMode::Smooth => smooth_plan(settings, facts).delay_refreshes,
        FrameGenMode::Direct if reserve_idle(settings, facts).is_none() => settings.reserve.into(),
        FrameGenMode::Direct => 0,
    };
    let [least, most] = ai_ms(settings, facts)
        .unwrap_or_default()
        .map(|ms| (ms + refreshes_ms(refreshes, facts.display_hz)).round());
    if least == most {
        format!("+{most} ms")
    } else {
        format!("+{least}-{most} ms")
    }
}

/// How long every frame waits for AI: what was measured while it runs, else what [`upscale_about`] says. `None` if none
/// does.
fn ai_ms(settings: &Settings, facts: &Facts) -> Option<[f64; 2]> {
    let stats = &facts.stats;
    let runs = stats.upscale == Some(UpscaleEngine::Neural) && stats.upscale_ms > 0.0;
    holds(settings, facts).then(|| {
        if runs {
            [stats.upscale_ms.into(); 2]
        } else {
            [9.0, 17.0]
        }
    })
}

/// The same as a sentence, which names what no mode and no preset adds.
pub fn delay_line(settings: &Settings, facts: &Facts) -> String {
    let delay = delay_hint(settings, facts);
    if ai_ms(settings, facts).is_none() {
        return format!("Tambahan delay {delay}.");
    }
    let spare = settings.reserve > 0 && reserve_idle(settings, facts).is_none();
    let what = if spare {
        "Upscale AI dan Buffer cadangan"
    } else {
        "Upscale AI"
    };
    format!("{what} menambah {}.", delay.trim_start_matches('+'))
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
    match (facts.stats.content, settings.output) {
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
    let allowed = smooth_size(settings, facts).is_none_or(|size| generates(size, most_pixels));
    let able = if allowed { able(engine) } else { Able::NOTHING };
    let holds = holds(settings, facts);
    plan_input(settings, rate, display_hz, able, holds).plan(rate)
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
    let screen = || match display_limit(settings, facts) {
        Some(why) => why.to_owned(),
        None => format!("Layar ini hanya {hz} Hz."),
    };
    // Whatever the game does.
    if hz <= 60 {
        return Some(screen());
    }
    let rate = facts.stats.content;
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

/// What the slider does, which depends on what enlarges the picture.
pub fn sharpness_hint(settings: &Settings, facts: &Facts) -> &'static str {
    let any = Settings {
        sharpness: 100,
        ..settings.clone()
    };
    match settings.upscale {
        Upscale::Neural if is_enlarging(&any, facts) => {
            "Selama AI jalan, ini porsi AI di gambar. Di 0, AI mati dan tidak menambah delay."
        }
        Upscale::Cepat if is_enlarging(&any, facts) => {
            "Selama Cepat jalan, ini kekuatan penajamnya. Terlalu tinggi bikin bintik kompresi ikut terlihat."
        }
        _ => {
            "Mengganti detail yang hilang waktu gambar disesuaikan ke layar. Terlalu tinggi bikin bintik kompresi ikut terlihat."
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
                None => signal_name(settings.signal_now()).to_owned(),
            },
            Changed::Output => format!("{} fps", settings.output.as_str()),
            Changed::Upscale => upscale_title(settings.upscale),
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
            Changed::Preset(_) | Changed::Mode => {
                smooth_idle(settings, facts).or_else(|| instead(settings, facts))
            }
            Changed::Signal => signal_idle(settings, facts),
            Changed::Output => output_idle(settings, facts),
            Changed::Upscale => upscale_idle(settings, facts),
            Changed::Rate => content_idle(settings, facts),
            Changed::Statistics => None,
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
        match self.idle(settings, facts) {
            Some(why) if why.starts_with(&name) => Some((why, true)),
            Some(why) => Some((format!("{name}. {why}"), true)),
            None => by_key.then_some((name, false)),
        }
    }
}

/// The same as [`upscale_idle`] where nothing beside it says what it is about.
pub fn upscale_note(settings: &Settings, facts: &Facts) -> Option<String> {
    // Trial: the picture is made richer at every size.
    if settings.upscale != Upscale::Off {
        return None;
    }
    let why = upscale_idle(settings, facts)?;
    let mut letters = why.chars();
    let first = letters.next()?.to_lowercase();
    Some(format!("Upscale {first}{}", letters.as_str()))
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
        let condition = |degraded, paused, trouble| Condition {
            degraded,
            paused,
            trouble,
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
        let mut texts = [
            &SoundState::Denied,
            &SoundState::NoInput,
            &SoundState::Stuck,
            &SoundState::NeedsPermission,
            &failed,
        ]
        .map(|state| silence(state).unwrap())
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
            assert_eq!(silence(&fine), None);
        }
    }

    #[test]
    fn trouble_is_told_once() {
        let start = Instant::now();
        let at = |s| start + Duration::from_secs(s);
        let mut told = Told::default();
        assert_eq!(told.change(None, at(0)), None);
        assert_eq!(told.change(Some("slower"), at(0)), Some("slower"));
        assert_eq!(told.change(Some("slower"), at(1)), None);
        assert_eq!(told.change(Some("paused"), at(2)), Some("paused"));
        // It lasts for minutes. Trying again, up to a minute later, fails: first one step down, then the next.
        for retry in [400, 430, 490, 555] {
            assert_eq!(told.change(None, at(retry - 5)), None);
            assert_eq!(told.change(Some("slower"), at(retry)), None, "{retry}");
            assert_eq!(told.change(Some("paused"), at(retry + 1)), None, "{retry}");
        }
        // After more than that without trouble it is news.
        assert_eq!(told.change(None, at(600)), None);
        assert_eq!(told.change(Some("slower"), at(700)), Some("slower"));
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
            ..with(1, true)
        };
        assert_eq!(delay_hint(&direct, ContentRate::F60), "+0 ms");
        let enlarging = Settings {
            upscale: Upscale::Neural,
            ..direct
        };
        assert_eq!(delay_hint(&enlarging, ContentRate::F60), "+17-25 ms");
    }

    /// 4K comes 13 ms later than 1080p, and no figure showed it.
    #[test]
    fn what_the_card_takes_is_in_the_delay() {
        let mut facts = Facts::default();
        facts.status.state = SourceState::Live;
        facts.before_app_ms = Some(31.2);
        assert_eq!(delay_ms(&facts), None);
        assert_eq!(status_line(&facts)[2], "delay - ms");
        facts.stats.delay_ms_p50 = 23.6;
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
        let plain = "Di PS5, pilih mode Performance atau 120 fps kalau ada.";
        s.apply_preset(Preset::Kompetitif);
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
        for (signal, says) in [
            (
                Signal::Uhd60,
                "Sinyal 1080p 60 sekitar 12 ms lebih cepat dari 4K 60.",
            ),
            (
                Signal::Qhd60,
                "Sinyal 1080p 60 sekitar 8 ms lebih cepat dari 2K 60.",
            ),
        ] {
            s.signal = signal;
            let line = line(&s, &facts);
            assert_eq!(line, format!("Di PS5, pilih mode Performance. {says}"));
        }
        s.upscale = Upscale::Neural;
        assert!(line(&s, &facts).contains("1080p 60 tanpa AI sekitar 8 ms"));
        s.signal = Signal::Fhd60;
        assert_eq!(line(&s, &facts), plain);
        // Who generates has another signal, and who sends 4K as it is does not wait for it.
        s.signal = Signal::Uhd60;
        s.apply_preset(Preset::Seimbang);
        assert!(!line(&s, &facts).contains("lebih cepat dari"));
        s.apply_preset(Preset::Fighting);
        assert!(line(&s, &facts).contains("lebih cepat dari"));
        device.modes[0].compressed = false;
        facts.status.device = Some(device);
        assert!(!line(&s, &facts).contains("lebih cepat dari"));
    }

    /// With AI on, "Kompetitif" said +0 ms while every frame waited 11, and at 4K a spare frame was announced that is not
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
        assert_eq!(
            line(&s, &facts),
            is("+9-17 ms", "Upscale AI menambah 9-17 ms.")
        );
        s.reserve = 2;
        let both = "Upscale AI dan Buffer cadangan menambah 26-34 ms.";
        assert_eq!(line(&s, &facts), is("+26-34 ms", both));
        // As measured, once it runs.
        (facts.stats.upscale, facts.stats.upscale_ms) = (Some(UpscaleEngine::Neural), 11.4);
        let both = "Upscale AI dan Buffer cadangan menambah 28 ms.";
        assert_eq!(line(&s, &facts), is("+28 ms", both));
        s.reserve = 0;
        let alone = is("+11 ms", "Upscale AI menambah 11 ms.");
        assert_eq!(line(&s, &facts), alone);
        // A preset leaves it on, and says so.
        let hint = |s: &Settings, facts: &Facts| crate::rows::preset_hint(s, facts);
        s.apply_preset(Preset::Kompetitif);
        assert_eq!(s.upscale, Upscale::Neural);
        let says = "Tanpa frame buatan, delay paling kecil. Upscale AI menambah 11 ms.\n";
        assert!(hint(&s, &facts).starts_with(says), "{}", hint(&s, &facts));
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
        // From Smooth at 1080p it goes by the signal that Direct will have.
        let smooth = Settings {
            upscale: Upscale::Neural,
            signal: Signal::Uhd60,
            ..Settings::default()
        };
        let delay = |s: &Settings| crate::rows::preset_delay(Preset::Shooter, s, &facts);
        assert_eq!(delay(&smooth), "+0 ms");
        let hd = Settings {
            signal: Signal::Fhd60,
            ..smooth
        };
        assert_eq!(delay(&hd), "+9-17 ms");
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
            (hint("Ketajaman", &s, facts), upscale_idle(&s, facts))
        };
        let plain = "Mengganti detail yang hilang waktu gambar disesuaikan ke layar. Terlalu tinggi bikin bintik kompresi ikut terlihat.";
        let ai = "Selama AI jalan, ini porsi AI di gambar. Di 0, AI mati dan tidak menambah delay.";
        let off = "Mati selama Ketajaman 0, karena itu porsi AI di gambar.";
        for sharpness in [0, 50, 100] {
            assert_eq!(
                of(Upscale::Off, sharpness, &facts),
                (plain.to_owned(), None)
            );
            let (about, idle) = of(Upscale::Neural, sharpness, &facts);
            assert_eq!(about, ai);
            assert_eq!(idle.as_deref(), (sharpness == 0).then_some(off));
            let (about, idle) = of(Upscale::Cepat, sharpness, &facts);
            assert!(about.starts_with("Selama Cepat jalan") && idle.is_none());
        }
        let zero = Settings {
            upscale: Upscale::Neural,
            sharpness: 0,
            ..enlarging()
        };
        assert_eq!(
            upscale_note(&zero, &facts).unwrap(),
            "Upscale mati selama Ketajaman 0, karena itu porsi AI di gambar."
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
            stats: Stats {
                content: ContentRate::F60,
                factor: 2,
                made_fps: 58.0,
                delay_ms_p50: 23.6,
                ..Default::default()
            },
            ..Default::default()
        };
        assert_eq!(
            status_line(&facts),
            ["1440p60", "60 ke 120 fps", "delay app 24 ms"]
        );
        // Nothing comes of it, as where all of it moves too fast.
        facts.stats.made_fps = 0.0;
        assert_eq!(status_line(&facts)[1], "60 fps");
        facts.stats.unsynced = true;
        assert_eq!(status_line(&facts)[2], "delay app ~24 ms");
        facts.stats = Stats::default();
        assert_eq!(status_line(&facts)[1..], ["fps dicari", "delay - ms"]);
        facts.status = SourceStatus::default();
        assert_eq!(status_line(&facts)[0], "Belum ada gambar");
    }

    /// What a real card offers. macOS calls its MJPEG `420v` too.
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
            ("Upscale", "Belum jalan di Smooth, hanya di Direct."),
            (
                "Buffer cadangan",
                "Khusus Direct. Di Smooth hampir semua frame buatan tepat waktu tanpa cadangan.",
            ),
            (
                "Isi frame yang hilang",
                "Tidak dipakai di Mac ini, supaya delay di Smooth tetap kecil.",
            ),
        ] {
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
        let plain = "Game sudah 60 fps, jadi tampil apa adanya tanpa tambahan delay.";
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

    #[test]
    fn a_signal_that_the_card_cannot_keep_up_with_is_told() {
        let mut settings = Settings::default();
        let smooth = hint("Resolusi", &settings, &Facts::default());
        assert!(smooth.starts_with("Khusus Smooth"), "{smooth}");
        settings.mode = FrameGenMode::Direct;
        let mut facts = Facts::default();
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
        let full = "Tidak dipakai: gambar sudah sebesar layar.";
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
        assert_eq!(
            idle(Aspect::Fit, qhd, &mut facts),
            some("Tidak dipakai: gambar sudah sebesar jendela.")
        );
        assert_eq!(idle(Aspect::Fit, hd, &mut facts), None);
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
        // In Smooth nothing runs, whatever is known about the picture.
        for upscale in [Upscale::Cepat, Upscale::Neural] {
            let smooth = Settings {
                upscale,
                ..Settings::default()
            };
            let why = "Belum jalan di Smooth, hanya di Direct.";
            assert_eq!(hint("Upscale", &smooth, &facts), why);
            assert_eq!(
                upscale_note(&smooth, &facts).unwrap(),
                "Upscale belum jalan di Smooth, hanya di Direct."
            );
            assert!(!is_enlarging(&smooth, &facts));
        }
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
            "Gambar 2560 x 1440, 120 fps rusak. Dipakai: 2560 x 1440, 60 fps."
        );
        let stays = Damage {
            instead: None,
            ..left
        };
        facts.status.damage = Some(stays);
        assert!(signal_hint(&settings, &facts).contains("Cek kabel HDMI dan USB"));
        assert_ne!(damage(Some(left)), damage(Some(stays)));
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
        assert_eq!(now(&settings, &facts), " Sekarang jalan: AI, delay +11 ms.");
        assert!(is_enlarging(&settings, &facts));
        (facts.stats.upscale, facts.stats.upscale_slow) = (None, true);
        assert_eq!(
            hint("Upscale", &settings, &facts),
            "Dimatikan dulu karena Mac tidak sempat. Nanti dicoba lagi."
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

    #[test]
    fn every_way_to_enlarge_says_what_it_costs() {
        assert_eq!(UPSCALE.len(), Upscale::ALL.len());
        let mut texts: Vec<_> = Upscale::ALL.iter().map(|u| upscale_about(*u)).collect();
        for text in &texts {
            assert!(text.ends_with('.') && !text.contains("DLSS"), "{text}");
        }
        assert!(texts[1].contains("1 sampai 2 ms") && texts[2].contains("17 ms"));
        // Only one of them is a model.
        assert!(texts[1].contains("bukan AI") && texts[1].contains("1080p"));
        let titles: Vec<_> = Upscale::ALL.iter().map(|u| upscale_title(*u)).collect();
        assert_eq!(
            titles,
            ["Upscale: Mati", "Upscale: Cepat", "Upscale: AI (Neural)"]
        );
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
