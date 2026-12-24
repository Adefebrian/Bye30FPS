//! Keeps sound at the delay of the video: which delay to follow, and how fast to play so that it stays there
//! although the capture card and the speaker each count time in their own way.

/// Nobody hears a change of pitch this small.
const MAX_CORRECTION: f64 = 0.003;
/// How many frames of sound it takes to change the speed by 100 %. At 48 kHz a deviation goes back with a time
/// constant of 5 seconds. A lasting difference of 100 ppm between the clocks then holds the fill 0.5 ms off, and
/// timestamps that jitter by 0.1 ms change the pitch by 20 ppm.
const FRAMES_PER_UNIT: f64 = 240_000.0;

/// Holds the sound that waits to be played at a target.
#[derive(Clone, Debug)]
pub struct DriftController {
    target_frames: f64,
}

impl DriftController {
    pub fn new(target_frames: f64) -> Self {
        Self { target_frames }
    }

    pub fn set_target(&mut self, frames: f64) {
        self.target_frames = frames;
    }

    /// How many frames to take from the buffer for each one that is nominally due, within 0.3 % of 1. `fill` is
    /// how many wait now.
    pub fn ratio(&mut self, fill: f64) -> f64 {
        let correction = (fill - self.target_frames) / FRAMES_PER_UNIT;
        1.0 + correction.clamp(-MAX_CORRECTION, MAX_CORRECTION)
    }
}

/// The median of so many frames is the delay now. Half of them may be hitches. A quarter of a second at 60 fps,
/// half of one at 30.
const FRAMES: usize = 15;
/// Smaller changes are left alone. Without delay a frame waits for the next refresh, between 0 and 8.3 ms at
/// 120 Hz, and passes through all of that every 8 seconds with 59.94 fps. The lead of Smooth moves by as much. So
/// it is more than that, and half of the 20 ms that sound may be off.
const DEAD_BAND_MS: f32 = 10.0;
/// A change has to last this long, on top of the time that the median takes.
const LASTING_NS: u64 = 400_000_000;
/// After a longer gap between frames the ones before it say nothing about now.
const PAUSE_NS: u64 = 250_000_000;

/// Finds the lasting delay of the video in the delays of single frames.
#[derive(Clone, Debug, Default)]
pub struct DelayFollower {
    recent: [f32; FRAMES],
    count: usize,
    last_ns: u64,
    following: Option<f32>,
    /// Since when the delay is too long (true) or too short.
    off: Option<(bool, u64)>,
}

impl DelayFollower {
    pub fn new() -> Self {
        Self::default()
    }

    /// A real frame was shown `delay_ms` after it arrived. Returns the delay to follow from now on, if it changed.
    /// Neither allocates nor waits.
    pub fn add(&mut self, delay_ms: f32, now_ns: u64) -> Option<f32> {
        if now_ns.saturating_sub(self.last_ns) > PAUSE_NS {
            self.count = 0;
            self.off = None;
        }
        self.last_ns = now_ns;
        self.recent[self.count % FRAMES] = delay_ms;
        self.count += 1;
        if self.count < FRAMES {
            return None;
        }
        let mut sorted = self.recent;
        sorted.sort_unstable_by(f32::total_cmp);
        let median = sorted[FRAMES / 2];
        if let Some(following) = self.following {
            let change = median - following;
            if change.abs() <= DEAD_BAND_MS {
                self.off = None;
                return None;
            }
            let longer = change > 0.0;
            let (_, since) = *self.off.insert(
                self.off
                    .filter(|(l, _)| *l == longer)
                    .unwrap_or((longer, now_ns)),
            );
            if now_ns.saturating_sub(since) < LASTING_NS {
                return None;
            }
        }
        self.off = None;
        self.following = Some(median);
        self.following
    }
}
