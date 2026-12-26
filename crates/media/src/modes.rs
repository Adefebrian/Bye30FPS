//! Which mode of a capture card to use. What a card lists is not what it delivers, so modes are ranked by
//! what they should give, tried, and then chosen by what they gave.

use std::cmp::Reverse;

/// Most modes that are tried on one card.
const MAX_CANDIDATES: usize = 6;
/// Fraction of its nominal rate that a steady mode reaches. The probe is short, so one late frame at
/// either end costs up to 2%.
const MIN_RATE: f64 = 0.95;
/// Fraction of the time between two frames that arrivals may be off in a steady mode. Pairs of frames that
/// arrive together are off by nearly all of it.
const MAX_JITTER: f64 = 0.5;

/// Mean luma of video black.
const BLACK: f32 = 16.0;
/// Below this distance from black, a drop in brightness cannot be told from noise.
const MIN_BRIGHTNESS: f32 = 8.0;
/// Longest dark flash, in frames. A longer one is a cut in the game.
const MAX_FLASH: u32 = 3;

/// One way a device can send video.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CaptureMode {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    /// What the system calls the format. Frames arrive as `420v` whatever this is.
    pub fourcc: u32,
    /// What the device sends is compressed, even if `fourcc` is what the system makes of it.
    pub compressed: bool,
}

impl CaptureMode {
    /// The rate as `Cadence` wants it: 60 for 59.94.
    pub fn nominal_fps(&self) -> u32 {
        self.fps.round() as u32
    }

    /// Whether both ask the device for the same thing. 59.94 and 60 differ, but not a rate that was rounded
    /// to two decimals when it was saved.
    pub fn is_same(&self, other: &CaptureMode) -> bool {
        let what = |m: &CaptureMode| (m.width, m.height, m.fourcc, m.compressed);
        what(self) == what(other) && (self.fps - other.fps).abs() < 0.015
    }

    /// For storage. [`CaptureMode::from_text`] reads it.
    pub fn to_text(&self) -> String {
        let CaptureMode {
            width,
            height,
            fps,
            fourcc,
            compressed,
        } = self;
        format!("{width} {height} {fps} {fourcc} {compressed}")
    }

    pub fn from_text(text: &str) -> Option<CaptureMode> {
        let mut parts = text.split(' ');
        let mode = CaptureMode {
            width: parts.next()?.parse().ok()?,
            height: parts.next()?.parse().ok()?,
            fps: parts.next()?.parse().ok()?,
            fourcc: parts.next()?.parse().ok()?,
            compressed: parts.next()?.parse().ok()?,
        };
        parts.next().is_none().then_some(mode)
    }
}

impl std::fmt::Display for CaptureMode {
    /// Like `2560x1440@59.94/yuvs`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let fps = (self.fps * 100.0).round() / 100.0;
        let format = self.fourcc.to_be_bytes();
        write!(
            f,
            "{}x{}@{fps}/{}",
            self.width,
            self.height,
            format.escape_ascii()
        )
    }
}

/// Width, height and frames per second that the user would like. `None` for whatever has the least delay.
pub type Wanted = Option<(u32, u32, u32)>;

/// Best first. The sizes and rates worth having come before all others, and uncompressed before
/// compressed. What is `wanted` comes before everything else, compressed or not.
pub fn rank_modes(modes: &[CaptureMode], wanted: Wanted) -> Vec<CaptureMode> {
    let mut ranked = modes.to_vec();
    ranked.sort_by_key(|m| {
        let fps = m.nominal_fps();
        let place = match (m.width, m.height, fps) {
            (2560, 1440, 120) => 0,
            (2560, 1440, 60) => 1,
            (1920, 1080, 120) => 2,
            (3840, 2160, 60) => 3,
            (1920, 1080, 60) => 4,
            _ => 5,
        };
        let is_wanted = wanted == Some((m.width, m.height, fps));
        let is_other = place == 5;
        // Only among the others, which have no fixed order: smooth, then not stretched or cropped, then large.
        let other = is_other.then(|| {
            let wide = u64::from(m.width) * 9 == u64::from(m.height) * 16;
            let pixels = u64::from(m.width) * u64::from(m.height);
            (fps < 60, m.compressed, !wide, Reverse(pixels), Reverse(fps))
        });
        (
            !is_wanted,
            is_other,
            !is_other && m.compressed,
            place,
            other,
            format_rank(m),
        )
    });
    ranked
}

/// `420v` is what the app asks macOS for, so it arrives as the card sends it. Anything else is converted first, which
/// takes time and memory for every picture. An MS2131 flickered in `420v` and was slower than in `yuvs` (measured by
/// GTAVI-FRAMEGEN-MACOS), and such a card is found out by [`is_steady`].
fn format_rank(mode: &CaptureMode) -> u8 {
    match &mode.fourcc.to_be_bytes() {
        b"420v" => 0,
        b"yuvs" | b"2vuy" => 1,
        b"420f" => 2,
        _ if !mode.compressed => 3,
        _ => 4,
    }
}

/// The modes to try, best first. The last one is 1080p60 uncompressed if the card has it, so that a card
/// which cannot keep up with anything larger still ends in a good mode. Preferably not `420v`, because on a card that
/// flickers in it the others before may all have been that.
pub fn probe_candidates(modes: &[CaptureMode], wanted: Wanted) -> Vec<CaptureMode> {
    // To a card 59.94 and 60 are the same work, so only the faster is tried.
    let what = |m: &CaptureMode| (m.width, m.height, m.nominal_fps(), m.fourcc, m.compressed);
    let mut ranked: Vec<CaptureMode> = Vec::new();
    for mode in rank_modes(modes, wanted) {
        match ranked.iter_mut().find(|known| what(known) == what(&mode)) {
            Some(known) if mode.fps > known.fps => *known = mode,
            Some(_) => {}
            None => ranked.push(mode),
        }
    }
    let find = |also: fn(&CaptureMode) -> bool| {
        let size = |m: &CaptureMode| (m.width, m.height, m.nominal_fps());
        let mut all = ranked.iter();
        all.position(|m| !m.compressed && size(m) == (1920, 1080, 60) && also(m))
    };
    let safe = find(|m| format_rank(m) == 1).or_else(|| find(|_| true));
    if let Some(safe) = safe
        && safe >= MAX_CANDIDATES
    {
        ranked.swap(safe, MAX_CANDIDATES - 1);
    }
    ranked.truncate(MAX_CANDIDATES);
    ranked
}

/// What a mode really delivered.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProbeResult {
    pub mode: CaptureMode,
    pub fps: f64,
    /// How far the time between frames is off its median, for the worst 5%.
    pub jitter_ms: f64,
    /// How often the picture went dark for a moment.
    pub flashes: u32,
    /// Median time from the timestamp the system gave a frame until it reached us. 0 if unknown.
    pub transport_ms: f64,
}

/// Whether as many frames came as the mode promised.
pub fn keeps_rate(result: &ProbeResult) -> bool {
    result.fps >= result.mode.fps * MIN_RATE
}

/// Whether the mode kept what it promised.
pub fn is_steady(result: &ProbeResult) -> bool {
    keeps_rate(result)
        && result.jitter_ms <= 1000.0 / result.mode.fps * MAX_JITTER
        && result.flashes == 0
}

/// The best mode among the steady ones. If none is, the one that came closest, and `None` if no mode sent
/// any video.
pub fn choose_probed(results: &[ProbeResult], wanted: Wanted) -> Option<CaptureMode> {
    let steady: Vec<_> = results
        .iter()
        .filter(|r| is_steady(r))
        .map(|r| r.mode)
        .collect();
    if let Some(best) = rank_modes(&steady, wanted).first() {
        return Some(*best);
    }
    let reached = |r: &ProbeResult| (r.fps / r.mode.fps).min(1.0);
    results
        .iter()
        .filter(|r| r.fps > 0.0)
        .max_by(|a, b| {
            let by_rate = reached(a).total_cmp(&reached(b));
            by_rate.then(b.flashes.cmp(&a.flashes))
        })
        .map(|r| r.mode)
}

/// Collects what [`ProbeResult`] is made of, frame by frame.
#[derive(Default)]
pub struct ProbeMeter {
    arrivals: Vec<u64>,
    transports: Vec<u64>,
    /// When it was given up on, if it did not last.
    stopped: Option<u64>,
    flashes: u32,
    /// Brightness above black of the last frame that was not in a drop.
    bright: f32,
    dark_frames: u32,
}

impl ProbeMeter {
    /// With room for this many frames, so that adding them does not allocate.
    pub fn with_capacity(frames: usize) -> Self {
        ProbeMeter {
            arrivals: Vec::with_capacity(frames),
            transports: Vec::with_capacity(frames),
            ..Default::default()
        }
    }

    /// `luma` is the mean of the picture, 16 for video black.
    pub fn add(&mut self, arrival_ns: u64, luma: f32, transport_ns: Option<u64>) {
        self.arrivals.push(arrival_ns);
        self.transports.extend(transport_ns);
        let brightness = (luma - BLACK).max(0.0);
        // Adapted from GTAVI-FRAMEGEN-MACOS (MIT), see THIRD_PARTY.md.
        if self.bright >= MIN_BRIGHTNESS && brightness < self.bright * 0.5 {
            self.dark_frames += 1;
            if self.dark_frames <= MAX_FLASH {
                return;
            }
        } else if self.dark_frames > 0 && brightness > self.bright * 0.8 {
            self.flashes += 1;
        }
        self.dark_frames = 0;
        self.bright = brightness;
    }

    pub fn frames(&self) -> usize {
        self.arrivals.len()
    }

    pub fn flashes(&self) -> u32 {
        self.flashes
    }

    /// Says that nothing came any more until `ns`, so that the silence counts in the rate.
    pub fn stopped(&mut self, ns: u64) {
        self.stopped = Some(ns);
    }

    /// Frames per second between the first and the last frame, or up to [`ProbeMeter::stopped`].
    pub fn fps(&self) -> f64 {
        match self.arrivals[..] {
            [first, .., last] if last > first => {
                let end = self.stopped.map_or(last, |stopped| stopped.max(last));
                (self.arrivals.len() - 1) as f64 * 1e9 / (end - first) as f64
            }
            _ => 0.0,
        }
    }

    /// Milliseconds between frames, sorted.
    pub fn intervals_ms(&self) -> Vec<f64> {
        sorted(self.arrivals.windows(2).map(|w| ms(w[1] - w[0])))
    }

    /// Milliseconds from system timestamp to arrival, sorted. Without the frames whose timestamp could not
    /// be placed.
    pub fn transports_ms(&self) -> Vec<f64> {
        sorted(self.transports.iter().map(|&ns| ms(ns)))
    }

    /// See [`ProbeResult::jitter_ms`].
    pub fn jitter_ms(&self) -> f64 {
        let intervals = self.intervals_ms();
        let median = percentile(&intervals, 50);
        let off = sorted(intervals.iter().map(|i| (i - median).abs()));
        percentile(&off, 95)
    }

    pub fn result(&self, mode: CaptureMode) -> ProbeResult {
        ProbeResult {
            mode,
            fps: self.fps(),
            jitter_ms: self.jitter_ms(),
            flashes: self.flashes,
            transport_ms: percentile(&self.transports_ms(), 50),
        }
    }
}

fn ms(ns: u64) -> f64 {
    ns as f64 / 1e6
}

fn sorted(values: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut values: Vec<f64> = values.collect();
    values.sort_unstable_by(f64::total_cmp);
    values
}

/// 0 for no values at all.
fn percentile(sorted: &[f64], percent: usize) -> f64 {
    match sorted.len() {
        0 => 0.0,
        n => sorted[(n * percent / 100).min(n - 1)],
    }
}
