//! How a mode does while it is in use. Two seconds of trying say little: a card may keep up for that long and not after.

use std::collections::VecDeque;

const SECOND_NS: u64 = 1_000_000_000;
/// How many seconds a verdict needs.
const WINDOW: usize = 10;
/// After a longer silence the console or the cable was the reason, so the second it falls in does not count.
const GAP_NS: u64 = 500_000_000;
/// Damaged pictures, one in this many. Fewer than half as many are none.
const DAMAGED: u32 = 50;
/// In how many seconds of the window there must be some. A burst at a change of the signal is over sooner.
const DAMAGED_SECONDS: usize = 3;
/// The part of its rate that a mode has to deliver.
const MIN_RATE: f64 = 0.97;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Verdict {
    /// All the frames, and hardly any damaged.
    Good,
    /// Too many frames are damaged.
    Damaged,
    /// Too few frames, and not only for a moment.
    Slow,
}

struct Second {
    frames: u32,
    damaged: u32,
    length_ns: u64,
}

impl Second {
    fn rate(&self) -> f64 {
        f64::from(self.frames) * 1e9 / self.length_ns as f64
    }
}

/// The last seconds with a picture.
#[derive(Default)]
pub(super) struct Health {
    seconds: VecDeque<Second>,
    /// The second that is not over: when it began, and its frames since then.
    begun_ns: Option<u64>,
    frames: u32,
    damaged: u32,
    last_ns: u64,
}

impl Health {
    pub fn add(&mut self, arrival_ns: u64, black: bool, damaged: bool) {
        let silence = arrival_ns.saturating_sub(self.last_ns);
        self.last_ns = arrival_ns;
        if black {
            self.begun_ns = None;
            return;
        }
        let Some(begun) = self.begun_ns.filter(|_| silence < GAP_NS) else {
            (self.begun_ns, self.frames, self.damaged) = (Some(arrival_ns), 0, 0);
            return;
        };
        self.frames += 1;
        self.damaged += u32::from(damaged);
        let length_ns = arrival_ns.saturating_sub(begun);
        if length_ns < SECOND_NS {
            return;
        }
        if self.seconds.len() == WINDOW {
            self.seconds.pop_front();
        }
        self.seconds.push_back(Second {
            frames: self.frames,
            damaged: self.damaged,
            length_ns,
        });
        (self.begun_ns, self.frames, self.damaged) = (Some(arrival_ns), 0, 0);
    }

    /// `None` while there are too few seconds, or when it is neither good nor bad.
    pub fn verdict(&self, fps: f64) -> Option<Verdict> {
        if self.seconds.len() < WINDOW {
            return None;
        }
        let frames: u32 = self.seconds.iter().map(|s| s.frames).sum();
        let damaged: u32 = self.seconds.iter().map(|s| s.damaged).sum();
        let with_damage = self.seconds.iter().filter(|s| s.damaged > 0).count();
        if damaged * DAMAGED > frames && with_damage >= DAMAGED_SECONDS {
            return Some(Verdict::Damaged);
        }
        let length_ns: u64 = self.seconds.iter().map(|s| s.length_ns).sum();
        let few = fps * MIN_RATE;
        if f64::from(frames) * 1e9 / (length_ns as f64) < few {
            let slow = self.seconds.iter().filter(|s| s.rate() < few).count();
            return (slow > WINDOW / 2).then_some(Verdict::Slow);
        }
        (damaged * DAMAGED * 2 <= frames).then_some(Verdict::Good)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1_000_000;

    /// Frames at this rate for this long, with one in so many damaged.
    fn add(health: &mut Health, fps: f64, ms: u64, damaged: u64) {
        let begun = health.last_ns;
        for i in 1..=(fps * ms as f64 / 1000.0) as u64 {
            let at = begun + (i as f64 * 1e9 / fps) as u64;
            health.add(at, false, damaged != 0 && i % damaged == 0);
        }
    }

    fn after(fps: f64, ms: u64, damaged: u64) -> Option<Verdict> {
        let mut health = Health::default();
        add(&mut health, fps, ms, damaged);
        health.verdict(60.0)
    }

    #[test]
    fn it_takes_ten_seconds() {
        assert_eq!(after(60.0, 9_900, 0), None);
        assert_eq!(after(60.0, 10_100, 0), Some(Verdict::Good));
        assert_eq!(after(59.94, 10_100, 0), Some(Verdict::Good));
        assert_eq!(after(56.0, 9_900, 0), None);
        assert_eq!(after(56.0, 10_300, 0), Some(Verdict::Slow));
        assert_eq!(after(60.0, 10_100, 40), Some(Verdict::Damaged));
        // In between.
        assert_eq!(after(60.0, 10_100, 70), None);
        assert_eq!(after(60.0, 10_100, 200), Some(Verdict::Good));
    }

    #[test]
    fn one_bad_moment_is_not_slow() {
        let mut health = Health::default();
        add(&mut health, 60.0, 5_000, 0);
        // Of 600 frames 24 are missing.
        health.last_ns += 400 * MS;
        add(&mut health, 60.0, 5_000, 0);
        assert_eq!(health.verdict(60.0), None);
        add(&mut health, 60.0, 6_000, 0);
        assert_eq!(health.verdict(60.0), Some(Verdict::Good));
    }

    #[test]
    fn a_burst_of_damage_is_not_lasting() {
        let mut health = Health::default();
        add(&mut health, 60.0, 6_000, 0);
        add(&mut health, 60.0, 900, 2);
        add(&mut health, 60.0, 4_000, 0);
        assert_eq!(health.verdict(60.0), None);
        add(&mut health, 60.0, 8_000, 0);
        assert_eq!(health.verdict(60.0), Some(Verdict::Good));
    }

    #[test]
    fn silence_and_black_do_not_count() {
        let mut health = Health::default();
        for _ in 0..12 {
            add(&mut health, 60.0, 1_100, 0);
            health.last_ns += 1_500 * MS;
            health.add(health.last_ns + MS, true, false);
        }
        assert_eq!(health.verdict(60.0), Some(Verdict::Good));
    }
}
