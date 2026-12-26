//! Tells new frames from duplicates, and which frame rate the game really runs at, from how much each
//! captured frame differs from earlier ones.
//!
//! The noise floor, its margins and the back-to-back rule are adapted from GTAVI-FRAMEGEN-MACOS (MIT), see
//! THIRD_PARTY.md. A duplicate is never identical: the card adds noise that varies from scene to scene but
//! is nearly the same between neighboring duplicates. Frames are only called duplicates while new frames
//! arrive at a steady distance and everything between them sits together on that noise floor. In any doubt
//! a frame is new, because hiding a real frame freezes the picture.

use std::collections::VecDeque;

use crate::settings::ContentOverride;

/// How far a strength must exceed the floor to count as new.
const NOISE_MARGIN: f64 = 1.3;
/// How much the strongest duplicate in the window may exceed the weakest.
const DUPLICATE_SPREAD: f64 = 1.5;
/// A game running one beat early sends its next frame with about the same motion. A frame that comes in half
/// the usual time or less and below this fraction of the last one is a duplicate with unusual noise.
const EARLY_RATIO: f64 = 0.6;
/// How far above the floor that unusual noise can reach. The recordings go up to 1.9; a stronger frame is
/// real motion that is fading out.
const UNUSUAL_NOISE: f64 = 2.0;
/// Below this strength a frame is an exact repeat, on the grid the threshold was measured with.
const EXACT_REPEAT: f64 = 50.0;
const REFERENCE_GRID: f64 = 32_400.0;
/// Percentage of the distances between new frames that must agree to name a rate.
const DOMINANT_PERCENT: usize = 70;
/// Percentage of the window those distances must span, so a blip on a still image names nothing.
const SPAN_PERCENT: usize = 70;
/// Percentage of the window that must have moved for a signal without duplicates to be all new.
const ALL_NEW_PERCENT: usize = 80;
/// Fraction of changed grid points above which a frame moved. Capture noise stays below it.
const MOVED_FRACTION: f32 = 0.02;
/// Below that, a frame still moved when its changed fraction exceeds the usual one of the duplicates this many
/// times plus this much. A judgment call without recordings of the fraction: calibrate on hardware.
const CHANGED_NOISE_RATIO: f32 = 2.0;
const CHANGED_NOISE_MARGIN: f32 = 0.005;
/// Duplicates must average less than this fraction of what new frames change, or both groups are motion. A
/// judgment call as well: calibrate on hardware.
const DUPLICATE_CHANGED_RATIO: f32 = 0.5;
/// Below this mean fraction even new frames change next to no points, as in a slow fade, and the fraction
/// cannot tell the groups apart.
const CHANGED_SILENT: f32 = 0.001;
/// RMS difference in luma levels above which frames are motion rather than duplicate noise. The noise in the
/// recordings reaches 1.0 between game duplicates and 1.5 on the still menu; twice the latter leaves room for
/// other cards. Calibrate on hardware.
const MAX_DUPLICATE_RMS: f64 = 3.0;
/// RMS difference in luma levels above which a frame moved, while no duplicate noise is known.
const MOVED_RMS: f64 = 2.0;
/// The same as a multiple of the RMS noise of the last duplicates seen. Noise differs up to 1.8 times
/// between scenes in the recordings.
const MOVED_NOISE_RATIO: f64 = 2.0;
/// Longest distance between new frames that is told apart; none longer names a rate.
const MAX_DISTANCE: usize = 8;
/// With a rate set by hand it is known which frames can be new. So much stronger than the others they usually have to be. Weak and
/// strong motion in turn does not get there, as far as anybody has seen.
const ON_BEAT_RATIO: f64 = 4.0;
/// For so many seconds a rate has to be found, with no other in between, to be believed against the user.
const PROVEN_S: usize = 2;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ContentRate {
    #[default]
    Unknown,
    F30,
    F40,
    F60,
    F120,
}

impl ContentRate {
    fn from_fps(fps: usize) -> Self {
        match fps {
            30 => Self::F30,
            40 => Self::F40,
            60 => Self::F60,
            120 => Self::F120,
            _ => Self::Unknown,
        }
    }

    /// 0 if it is not known.
    fn fps(self) -> usize {
        match self {
            Self::Unknown => 0,
            Self::F30 => 30,
            Self::F40 => 40,
            Self::F60 => 60,
            Self::F120 => 120,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reading {
    /// False only for a duplicate inside an established duplicate pattern.
    pub is_new: bool,
    pub rate: ContentRate,
    /// The card sent the previous frame again without even new noise.
    pub exact_repeat: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Change {
    /// Sum of squared luma differences to the previous frame over the grid.
    pub strength: f64,
    /// Fraction of grid points, 0 to 1, more than 3 levels away from the last frame that was read as new.
    pub changed: Option<f32>,
}

/// What the window remembers of a frame.
#[derive(Clone, Copy)]
struct Seen {
    strength: f64,
    changed: Option<f32>,
    moved: bool,
}

impl Seen {
    /// Points that changed since the last new frame prove motion, however weak it is.
    fn proven(&self) -> bool {
        self.changed.is_some_and(|c| c >= MOVED_FRACTION)
    }
}

/// What separates new frames from duplicates in the current window.
#[derive(Clone, Copy)]
struct Floor {
    strength: f64,
    changed: f32,
}

/// Mean changed fraction of a group of frames.
#[derive(Clone, Copy, Default)]
struct Mean {
    sum: f32,
    count: f32,
}

impl Mean {
    fn add(&mut self, changed: Option<f32>) {
        if let Some(changed) = changed {
            self.sum += changed;
            self.count += 1.0;
        }
    }

    fn get(self) -> Option<f32> {
        (self.count > 0.0).then(|| self.sum / self.count)
    }
}

/// New frames arriving at a steady distance between duplicates.
struct Pattern {
    distance: usize,
    newest_is_new: bool,
    /// Weakest and strongest duplicate that are not exact repeats, infinite and 0 without any.
    weakest: f64,
    strongest: f64,
    new_changed: Option<f32>,
    /// Whether over a quarter of the new frames changed next to no points.
    new_often_unchanged: bool,
    /// Without exact repeats, whose 0 would hide how much the other duplicates change.
    duplicate_changed: Option<f32>,
}

pub struct Cadence {
    signal_hz: usize,
    grid_points: f64,
    /// Strength below which a frame is an exact repeat.
    exact: f64,
    forced: Option<ContentRate>,
    /// The rate found last and for how many frames, and the last one found for long enough to be believed against `forced`.
    found: (ContentRate, usize),
    proven: ContentRate,
    /// Whether the latest frames were new, and how many it are since that changed.
    run: (bool, usize),
    /// The last 0.4 s of frames.
    window: VecDeque<Seen>,
    window_len: usize,
    /// Reused to find the floor without allocating.
    sorted: Vec<f64>,
    sorted_changed: Vec<f32>,
    /// Strength of the last known duplicates.
    noise: Option<f64>,
}

impl Cadence {
    /// `signal_hz` is the nominal rate: 60 for 59.94, 120 for 119.88. `grid_points` is how many points
    /// `Change::strength` sums over.
    pub fn new(signal_hz: u32, grid_points: usize) -> Self {
        let signal_hz = signal_hz.clamp(24, 240) as usize;
        let grid_points = grid_points.max(1) as f64;
        let window_len = signal_hz * 2 / 5;
        Self {
            signal_hz,
            grid_points,
            exact: EXACT_REPEAT * grid_points / REFERENCE_GRID,
            forced: None,
            found: (ContentRate::Unknown, 0),
            proven: ContentRate::Unknown,
            run: (true, 0),
            window: VecDeque::with_capacity(window_len + 1),
            window_len,
            sorted: Vec::with_capacity(window_len + 1),
            sorted_changed: Vec::with_capacity(window_len + 1),
            noise: None,
        }
    }

    /// Forces the reported rate, unless the signal cannot carry it or the frames speak against it, see [`Self::judge`]: then
    /// it says nothing, and the rate is detected. Frames are still judged on their own.
    pub fn set_override(&mut self, o: ContentOverride) {
        let fps = match o {
            ContentOverride::Auto => None,
            ContentOverride::F30 => Some(30),
            ContentOverride::F40 => Some(40),
            ContentOverride::F60 => Some(60),
            ContentOverride::F120 => Some(120),
        };
        let possible = fps.filter(|fps| *fps <= self.signal_hz);
        self.forced = possible.map(ContentRate::from_fps);
    }

    /// Whether it has seen enough frames to tell repeats from new ones. Too few say nothing about the floor yet: 0.2 s pass
    /// through as new.
    pub fn tells_repeats(&self) -> bool {
        self.window.len() > self.window_len / 2
    }

    /// Takes the change of the frame that just arrived.
    pub fn read(&mut self, d: Change) -> Reading {
        let moved = match d.changed {
            Some(fraction) => fraction >= MOVED_FRACTION,
            None => d.strength > self.moved_strength(),
        };
        self.window.push_back(Seen {
            strength: d.strength,
            changed: d.changed,
            moved,
        });
        if self.window.len() > self.window_len {
            self.window.pop_front();
        }

        let mut new = true;
        let mut detected = ContentRate::Unknown;
        if self.tells_repeats() {
            if let Some((rate, last_is_new)) = self.duplicate_pattern() {
                (detected, new) = (rate, last_is_new);
            } else {
                detected = self.all_new();
                new = !self.is_repeated_by_hand();
            }
            let (same, frames) = (self.run.0 == new, self.run.1);
            self.run = (new, if same { frames + 1 } else { 1 });
        }
        Reading {
            is_new: new,
            rate: self.judge(detected),
            exact_repeat: d.strength < self.exact,
        }
    }

    /// The forced rate, for as long as no slower one is found steadily, and frames come twice as they have to at one below the
    /// signal's. Who goes by it without that waits for images between frames that are too close for any.
    fn judge(&mut self, detected: ContentRate) -> ContentRate {
        if detected != ContentRate::Unknown {
            let (rate, frames) = self.found;
            let frames = if rate == detected { frames + 1 } else { 1 };
            self.found = (detected, frames);
            if frames >= PROVEN_S * self.signal_hz {
                self.proven = detected;
            }
        }
        let believed = |forced: &ContentRate| {
            let slower = self.proven != ContentRate::Unknown && self.proven.fps() < forced.fps();
            let faster =
                forced.fps() < self.signal_hz && self.run.0 && self.run.1 > self.window_len / 4;
            !slower && !faster
        };
        self.forced.filter(believed).unwrap_or(detected)
    }

    /// Whether the newest frame repeats the one before if the game runs at the forced rate, where [`Self::duplicate_pattern`] does
    /// not recognize it.
    fn is_repeated_by_hand(&mut self) -> bool {
        match self.forced.map(ContentRate::fps) {
            Some(40) if self.signal_hz == 60 => self.is_third_repeated(),
            Some(fps) if fps < self.signal_hz && self.signal_hz.is_multiple_of(fps) => {
                self.is_weak_in_between(self.signal_hz / fps)
            }
            _ => false,
        }
    }

    /// Whether one in `distance` frames is much stronger than the others, at a steady distance, and the newest is one of the others.
    /// There are never more of those in a row than that, or a new one with little motion is among them.
    fn is_weak_in_between(&mut self, distance: usize) -> bool {
        if !self.run.0 && self.run.1 + 1 >= distance {
            return false;
        }
        self.sorted.clear();
        self.sorted.extend(self.window.iter().map(|f| f.strength));
        self.sorted.sort_unstable_by(f64::total_cmp);
        let repeats = self.sorted.len() - self.sorted.len() / distance;
        let weak = self.sorted[repeats / 2] + self.exact;
        let strong = self.sorted[(repeats + self.sorted.len()) / 2];
        // In the middle between the two, as `rhythm` adds a margin.
        let floor = (weak * strong).sqrt() / NOISE_MARGIN;
        let rhythm = self.rhythm(floor).filter(|_| strong > weak * ON_BEAT_RATIO);
        rhythm.is_some_and(|pattern| pattern.distance == distance && !pattern.newest_is_new)
    }

    fn moved_strength(&self) -> f64 {
        match self.noise {
            Some(noise) => noise * MOVED_NOISE_RATIO * MOVED_NOISE_RATIO,
            None => self.grid_points * MOVED_RMS * MOVED_RMS,
        }
    }

    /// The typical strength and changed fraction of the duplicates. They fill at least half of any pattern, so
    /// the 25th percentile lands among them. Exact repeats say nothing about the noise and are left out, or a
    /// card that repeats often would pull the floor to zero.
    fn floor(&mut self) -> Floor {
        let noisy = self.window.iter().filter(|f| f.strength >= self.exact);
        self.sorted.clear();
        self.sorted.extend(noisy.clone().map(|f| f.strength));
        self.sorted_changed.clear();
        self.sorted_changed.extend(noisy.filter_map(|f| f.changed));
        self.sorted.sort_unstable_by(f64::total_cmp);
        self.sorted_changed.sort_unstable_by(f32::total_cmp);
        let quarter = self.sorted.len() / 4;
        Floor {
            strength: self.sorted.get(quarter).copied().unwrap_or_default(),
            changed: self
                .sorted_changed
                .get(self.sorted_changed.len() / 4)
                .copied()
                .unwrap_or_default(),
        }
    }

    /// The rate at which new frames arrive between duplicates and whether the newest frame is new, or `None`
    /// when there is no such pattern. The whole window is judged again on every frame, so a new noise level
    /// after a scene cut applies to it at once.
    ///
    /// The rhythm is found first and then has to be believable. A rhythm that fails is not replaced by
    /// another guess, because the wrong one would name a wrong rate.
    fn duplicate_pattern(&mut self) -> Option<(ContentRate, bool)> {
        let floor = self.floor();
        let pattern = match self.rhythm(floor.strength) {
            Some(pattern) => pattern,
            None if self.is_noiseless() => self.rhythm(0.0)?,
            None => return None,
        };
        if !self.believable(&pattern) || !self.signal_hz.is_multiple_of(pattern.distance) {
            return None;
        }
        let rate = ContentRate::from_fps(self.signal_hz / pattern.distance);
        if rate == ContentRate::Unknown {
            return None;
        }
        if pattern.strongest > 0.0 {
            self.noise = Some(pattern.strongest);
        }
        // More changed points than duplicates usually have: not enough to deny the rhythm, but enough not to
        // hide the frame.
        let doubtful = self
            .window
            .back()
            .and_then(|f| f.changed)
            .is_some_and(|c| c > floor.changed * CHANGED_NOISE_RATIO + CHANGED_NOISE_MARGIN);
        Some((rate, pattern.newest_is_new || doubtful))
    }

    /// Whether the newest frame is the repeated one of 40 fps in 60 Hz, where new frames come after one and two
    /// signal frames in turn. That is no steady distance, so it is only looked for when it is known to be there.
    fn is_third_repeated(&mut self) -> bool {
        // A third of the window, so the weakest quarter holds nothing else. Exact repeats belong to it here: they
        // may be all there are.
        self.sorted.clear();
        self.sorted.extend(self.window.iter().map(|f| f.strength));
        self.sorted.sort_unstable_by(f64::total_cmp);
        let threshold = self.sorted[self.sorted.len() / 4] * NOISE_MARGIN + self.exact;
        let repeated = |f: &Seen| !f.proven() && f.strength <= threshold;
        let count = self.window.iter().filter(|f| repeated(f)).count();
        let adjacent = self.window.iter().zip(self.window.iter().skip(1));
        let mut pairs = adjacent.filter(|(a, b)| repeated(a) && repeated(b));
        // From a quarter to five twelfths, for a frame that was late.
        (3..=5).contains(&(count * 12 / self.window.len()))
            && threshold <= self.max_noise() * NOISE_MARGIN + self.exact
            && pairs.next().is_none()
            && self.window.back().is_some_and(repeated)
    }

    /// Whether exact repeats can be the only duplicates in the window, so that all other frames are new. Taking
    /// noisy duplicates for new frames would name a wrong rate, so any sign of them denies it. Relies on
    /// `sorted` from `floor`.
    fn is_noiseless(&self) -> bool {
        let (Some(weakest), Some(strongest)) = (self.sorted.first(), self.sorted.last()) else {
            return false;
        };
        let others = || self.window.iter().filter(|f| f.strength >= self.exact);
        if others().filter(|f| !f.proven()).count() <= self.sorted.len() / 4 {
            return true;
        }
        // Short of proof, the frames must be one group, changing some points if that is known, on a card
        // that has not shown noise before.
        self.noise.is_none()
            && *strongest <= weakest * DUPLICATE_SPREAD
            && others().all(|f| f.changed.is_none_or(|c| c >= CHANGED_NOISE_MARGIN))
    }

    fn max_noise(&self) -> f64 {
        self.grid_points * MAX_DUPLICATE_RMS * MAX_DUPLICATE_RMS
    }

    /// Splits the window into new frames and duplicates at `floor` and looks for new frames at a steady
    /// distance.
    fn rhythm(&self, floor: f64) -> Option<Pattern> {
        let threshold = floor * NOISE_MARGIN + self.exact;
        let unusual = floor * UNUSUAL_NOISE + self.exact;
        let mut distances = [0; MAX_DISTANCE + 1];
        let (mut gaps, mut span) = (0, 0);
        let mut last_new: Option<(usize, f64)> = None;
        let mut usual_distance = 2;
        let (mut new_frames, mut unchanged) = (0_usize, 0_usize);
        let (mut weakest, mut strongest) = (f64::INFINITY, 0.0_f64);
        let (mut new_changed, mut duplicate_changed) = (Mean::default(), Mean::default());
        for (i, frame) in self.window.iter().enumerate() {
            let proven = frame.proven();
            if !proven && frame.strength <= threshold {
                if frame.strength >= self.exact {
                    weakest = weakest.min(frame.strength);
                    strongest = strongest.max(frame.strength);
                    duplicate_changed.add(frame.changed);
                }
                continue;
            }
            if let Some((last, strength)) = last_new {
                let distance = i - last;
                if !proven
                    && distance * 2 <= usual_distance
                    && frame.strength < unusual
                    && frame.strength < strength * EARLY_RATIO
                {
                    duplicate_changed.add(frame.changed);
                    continue;
                }
                distances[distance.min(MAX_DISTANCE)] += 1;
                gaps += 1;
                span += distance;
                usual_distance = distance.max(2);
            }
            new_changed.add(frame.changed);
            new_frames += 1;
            unchanged += usize::from(frame.changed.is_some_and(|c| c < CHANGED_SILENT));
            last_new = Some((i, frame.strength));
        }
        // Long enough to be more than a blip on a still image.
        if span * 100 < self.window.len() * SPAN_PERCENT {
            return None;
        }
        let distance =
            (2..MAX_DISTANCE).find(|&d| distances[d] * 100 >= gaps * DOMINANT_PERCENT)?;
        let newest = self.window.len() - 1;
        Some(Pattern {
            distance,
            newest_is_new: last_new.is_some_and(|(i, _)| i == newest),
            weakest,
            strongest,
            new_changed: new_changed.get(),
            new_often_unchanged: unchanged * 4 > new_frames,
            duplicate_changed: duplicate_changed.get(),
        })
    }

    /// Whether the duplicates of a rhythm look like duplicates and not like the weak frames of real motion.
    fn believable(&self, p: &Pattern) -> bool {
        // Weak frames of irregular motion have scattered strengths; real duplicates sit together.
        let together = p.strongest <= p.weakest * DUPLICATE_SPREAD;
        let plausible_noise = p.strongest <= self.max_noise();
        // Weak and strong frames that change as many points are both motion, and new frames that change none
        // among others that do are noise.
        let changed_less = match (p.new_changed, p.duplicate_changed) {
            (Some(new), duplicate) => {
                new < CHANGED_SILENT
                    || !p.new_often_unchanged
                        && duplicate.is_none_or(|d| d < new * DUPLICATE_CHANGED_RATIO)
            }
            (None, _) => true,
        };
        together && plausible_noise && changed_less
    }

    /// Without duplicates there is no floor to compare with, only whether nearly every frame moved.
    fn all_new(&self) -> ContentRate {
        let moved = self.window.iter().filter(|f| f.moved).count();
        if moved * 100 >= self.window.len() * ALL_NEW_PERCENT {
            ContentRate::from_fps(self.signal_hz)
        } else {
            ContentRate::Unknown
        }
    }
}
