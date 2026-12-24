//! The sound between two frames.
//!
//! The clocks of the card and the speaker differ, so what is played wanders slowly through all positions between
//! two frames. A straight line from one to the next takes away treble in the middle, 2 dB at 10 kHz and 6 dB at 16
//! kHz, so that it fades and comes back. This is the usual remedy, a windowed sinc: a few frames on both sides
//! count, each by its distance.

use std::f64::consts::PI;

use super::ring::{Ring, Sample};

/// The fewest with which a tone keeps its level at every position, within 0.1 dB up to 10 kHz and 1 dB up to 18 kHz,
/// and all else stays 60 dB below a tone of up to 10 kHz. Each two of them cost one frame of delay.
const TAPS: usize = 10;
/// A slower output cannot play the highest tones, and they would come back as lower ones. To keep 18 kHz and take
/// 50 dB away from half the rate on, the filter has to be as long as this many frames of the output,
const LOW_TAPS: f64 = 32.0;
/// and to have its middle at this share of half the rate.
const LOW_CUT: f64 = 0.88;
/// The shape of the window: a constant, a cosine and one twice as fast. Found by trying, for both lengths at once.
/// Hamming's looks much the same, and lets 15 dB more through at 5 kHz.
const WINDOW: [f64; 3] = [0.489, 0.491, 0.020];
/// With a straight line between each two of these positions, more of them make no difference.
const PHASES: usize = 64;

pub(super) struct Filter {
    /// How much each frame counts, for each phase and then for the first one of the next frame.
    rows: Box<[f32]>,
    taps: usize,
}

/// How many frames count, and what is left of the frequencies that they can hold.
fn size(in_rate: f64, out_rate: f64) -> (usize, f64) {
    if out_rate >= in_rate {
        (TAPS, 1.0)
    } else {
        let half = (LOW_TAPS / 2.0 * in_rate / out_rate).ceil() as usize;
        (2 * half, LOW_CUT * out_rate / in_rate)
    }
}

/// How many frames after a position must be there to know the sound at it.
pub(super) fn ahead(in_rate: f64, out_rate: f64) -> usize {
    size(in_rate, out_rate).0 / 2
}

impl Filter {
    /// Not for a callback: this allocates and takes a moment.
    pub(super) fn new(in_rate: f64, out_rate: f64) -> Filter {
        let (taps, cut) = size(in_rate, out_rate);
        let half = taps as f64 / 2.0;
        let mut rows = Vec::with_capacity((PHASES + 1) * taps);
        for phase in 0..=PHASES {
            let part = phase as f64 / PHASES as f64;
            let row: Vec<f64> = (0..taps)
                .map(|i| {
                    let from_it = i as f64 - (half - 1.0) - part;
                    let turn = PI * from_it / half;
                    let window =
                        WINDOW[0] + WINDOW[1] * turn.cos() + WINDOW[2] * (2.0 * turn).cos();
                    sinc(cut * from_it) * window
                })
                .collect();
            // Together they are 1, or what does not move would become louder and softer.
            let sum: f64 = row.iter().sum();
            rows.extend(row.iter().map(|share| (share / sum) as f32));
        }
        Filter {
            rows: rows.into(),
            taps,
        }
    }

    pub(super) fn ahead(&self) -> usize {
        self.taps / 2
    }

    /// How many frames before the one at a position or just before it count.
    pub(super) fn behind(&self) -> usize {
        self.taps / 2 - 1
    }

    /// The sound at a position, which is a frame if it is whole. `None` unless all frames that count are there.
    pub(super) fn read(&self, ring: &Ring, at: f64) -> Option<Sample> {
        // This is 0 before the first frame.
        let first = (at as u64).checked_sub(self.behind() as u64)?;
        if first + self.taps as u64 > ring.written() {
            return None;
        }
        let phase = at.fract() * PHASES as f64;
        let (row, part) = (phase as usize, phase.fract() as f32);
        let (this, next) = self.rows[row * self.taps..(row + 2) * self.taps].split_at(self.taps);
        let mut sum = [0.0; 2];
        for ((this, next), frame) in this.iter().zip(next).zip(first..) {
            let share = this + (next - this) * part;
            let sample = ring.get(frame).map(fit);
            sum = [0, 1].map(|c| sum[c] + sample[c] * share);
        }
        Some(sum)
    }
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        (PI * x).sin() / (PI * x)
    }
}

/// What a speaker can play. One bad number from the card would stay in the fades for good.
pub(super) fn fit(sample: f32) -> f32 {
    if sample.is_finite() {
        sample.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}
