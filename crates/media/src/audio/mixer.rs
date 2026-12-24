//! What the speaker plays when: the sound of the card, as late as the picture that belongs to it.
//!
//! Everything goes by timestamps. A frame that entered the card at a certain time is to be heard one video delay
//! later. So how much waits in the buffer just now, which goes up and down with every callback, does not matter.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};

use b30_core::drift::DriftController;

use super::filter::{Filter, fit};
use super::ring::{Anchor, Ring, Sample};
use super::spare::Spare;

/// How long the old and the new position are mixed when the delay changes.
const FADE_S: f64 = 0.020;
/// Fades in and out when sound begins and ends, and changes of volume.
const RAMP_S: f64 = 0.005;
/// Further off than this the speed cannot make up for it soon.
const MAX_OFF_S: f64 = 0.020;
/// Longer than any delay that makes sense, and far less than the buffer holds.
const MAX_DELAY_MS: f32 = 500.0;

/// An `f32` that threads share.
#[derive(Default)]
struct Shared(AtomicU32);

impl Shared {
    fn get(&self) -> f32 {
        f32::from_bits(self.0.load(Relaxed))
    }

    fn set(&self, value: f32) {
        self.0.store(value.to_bits(), Relaxed);
    }
}

/// What the sound goes by. Set from any thread at any time, and used at the next callback.
#[derive(Default)]
pub struct Controls {
    video_ms: Shared,
    offset_ms: Shared,
    volume: Shared,
}

impl Controls {
    /// The delay of the video from arrival to the screen.
    pub fn set_delay_ms(&self, ms: f32) {
        self.video_ms.set(ms);
    }

    /// What the user adds to it. It may be negative.
    pub fn set_offset_ms(&self, ms: f32) {
        self.offset_ms.set(ms);
    }

    /// 0 to 1, as a factor.
    pub fn set_volume(&self, volume: f32) {
        self.volume.set(volume.clamp(0.0, 1.0));
    }

    /// How late sound should be.
    pub fn wanted_ms(&self) -> f32 {
        (self.video_ms.get() + self.offset_ms.get()).clamp(0.0, MAX_DELAY_MS)
    }
}

/// What the mixer says about itself.
#[derive(Default)]
pub(crate) struct Report {
    pub(crate) delay_ms: AtomicU32,
    pub(crate) starved: AtomicU64,
    pub(crate) callbacks: AtomicU64,
}

/// Lets an output fall silent before it is closed.
#[derive(Default)]
pub(crate) struct Closing {
    wanted: AtomicBool,
    silent: AtomicBool,
}

impl Closing {
    pub(crate) fn begin(&self) {
        self.wanted.store(true, Relaxed);
    }

    /// A whole buffer of nothing was handed over.
    pub(crate) fn is_silent(&self) -> bool {
        self.silent.load(Relaxed)
    }
}

/// The devices at both ends.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ends {
    pub(crate) in_rate: f64,
    pub(crate) out_rate: f64,
    /// From the jack to the timestamp, and from the timestamp to the air.
    pub(crate) in_latency_ns: i64,
    pub(crate) out_latency_ns: i64,
    /// The shortest delay with which every frame is there in time.
    pub(crate) least_ns: i64,
}

pub(crate) struct Mixer {
    ring: Arc<Ring>,
    controls: Arc<Controls>,
    report: Arc<Report>,
    ends: Ends,
    filter: Filter,
    drift: DriftController,
    /// The delay in effect, up to the air.
    delay_ns: i64,
    spare: Spare,
    playing: bool,
    /// The frame to play next, in between two if the clocks differ.
    at: f64,
    /// Where it was before a change of the delay, and how much of that change is done.
    before: Option<(f64, f64)>,
    /// Goes from 0 to 1 when sound begins.
    level: f32,
    /// What is left of sound that broke off.
    tail: Sample,
    last: Sample,
    volume: f32,
    last_anchor: Anchor,
    /// Goes from 1 to 0 when the output is closed.
    open: f32,
    pub(crate) closing: Arc<Closing>,
}

impl Mixer {
    pub(crate) fn new(
        ring: Arc<Ring>,
        controls: Arc<Controls>,
        report: Arc<Report>,
        ends: Ends,
    ) -> Mixer {
        Mixer {
            ring,
            controls,
            report,
            ends,
            filter: Filter::new(ends.in_rate, ends.out_rate),
            drift: DriftController::new(0.0),
            delay_ns: 0,
            spare: Spare::new(),
            playing: false,
            at: 0.0,
            before: None,
            level: 0.0,
            tail: [0.0; 2],
            last: [0.0; 2],
            volume: 0.0,
            last_anchor: Anchor::default(),
            open: 1.0,
            closing: Arc::default(),
        }
    }

    /// Fills one buffer of the speaker, whose first frame leaves at `out_ns`. Neither allocates nor waits.
    pub(crate) fn render(
        &mut self,
        frames: usize,
        out_ns: u64,
        mut put: impl FnMut(usize, Sample),
    ) {
        let nominal = self.ends.in_rate / self.ends.out_rate;
        // Without a new anchor the last one is as good.
        let anchor = self.ring.anchor().unwrap_or(self.last_anchor);
        let coming = anchor != self.last_anchor;
        self.last_anchor = anchor;
        // The frame that enters the card while the first one here is heard.
        let ns =
            out_ns as i64 - anchor.ns as i64 + self.ends.out_latency_ns + self.ends.in_latency_ns;
        let live = anchor.frame as f64 + ns as f64 * self.ends.in_rate / 1e9;
        let step = nominal * self.follow(live);
        // One more than needed.
        let end = self.at + frames as f64 * step + self.filter.ahead() as f64 + 1.0;
        if anchor.ns != 0 {
            let written = self.ring.written();
            if !self.playing {
                let oldest = written.saturating_sub(self.ring.capacity() / 2);
                let first = self.at - self.filter.behind() as f64;
                self.playing = first >= oldest as f64 && end <= written as f64;
            }
            let left_ns = ((written as f64 - end) * 1e9 / self.ends.in_rate) as i64;
            let longer_ns = self.delay_ns - self.ends.least_ns - self.spare.raised_ns();
            let buffer_s = frames as f64 / self.ends.out_rate;
            self.spare.see(left_ns - longer_ns, coming, buffer_s);
        }

        let ramp = (1.0 / (RAMP_S * self.ends.out_rate)) as f32;
        let fade = 1.0 / (FADE_S * self.ends.out_rate);
        let volume = self.controls.volume.get();
        let closing = self.closing.wanted.load(Relaxed);
        let was_open = self.open > 0.0;
        for i in 0..frames {
            let sound = if self.playing {
                self.next(step, fade)
            } else {
                None
            };
            if self.playing && sound.is_none() {
                self.playing = false;
                self.level = 0.0;
                self.tail = self.last;
                self.report.starved.fetch_add(1, Relaxed);
            }
            self.level = (self.level + ramp).min(1.0);
            self.volume = toward(self.volume, volume, ramp);
            let sound = sound.unwrap_or_default();
            self.last = [0, 1].map(|c| sound[c] * self.level + self.tail[c]);
            self.tail = self.tail.map(|t| toward(t, 0.0, ramp));
            if closing {
                self.open = (self.open - ramp).max(0.0);
            }
            // Only now: between two frames it may be louder than 1, and the volume makes room for that.
            put(i, self.last.map(|s| fit(s * self.volume * self.open)));
        }
        if !was_open {
            self.closing.silent.store(true, Relaxed);
        }
        let delay_ms = (self.playing).then(|| self.delay_ns as f32 / 1e6);
        self.report
            .delay_ms
            .store(delay_ms.unwrap_or(0.0).to_bits(), Relaxed);
        self.report.callbacks.fetch_add(1, Relaxed);
    }

    /// Goes to the delay that sound should have now. Returns how fast to play to stay there.
    fn follow(&mut self, live: f64) -> f64 {
        let wanted_ns = (f64::from(self.controls.wanted_ms()) * 1e6) as i64;
        let delay_ns = wanted_ns.max(self.ends.least_ns + self.spare.raised_ns());
        let target = delay_ns as f64 * self.ends.in_rate / 1e9;
        let off = live - target - self.at;
        if !self.playing {
            self.level = 0.0;
            self.before = None;
        } else if self.before.is_some() {
            // One change after the other.
            return self.drift.ratio(live - self.at);
        } else if delay_ns == self.delay_ns && off.abs() <= MAX_OFF_S * self.ends.in_rate {
            return self.drift.ratio(live - self.at);
        } else {
            self.before = Some((self.at, 0.0));
        }
        self.at = live - target;
        self.delay_ns = delay_ns;
        self.drift.set_target(target);
        1.0
    }

    /// The next frame, if it is there already.
    fn next(&mut self, step: f64, fade: f64) -> Option<Sample> {
        let new = self.read(self.at)?;
        self.at += step;
        let Some((at, done)) = self.before else {
            return Some(new);
        };
        let old = self.read(at).unwrap_or(new);
        let done = done + fade;
        self.before = (done < 1.0).then_some((at + step, done));
        // Together they are always 1, so nothing gets louder than it was.
        let share = (0.5 - 0.5 * (done.min(1.0) * std::f64::consts::PI).cos()) as f32;
        Some([0, 1].map(|c| old[c] + (new[c] - old[c]) * share))
    }

    /// The sound at a position, if it is there already.
    fn read(&self, at: f64) -> Option<Sample> {
        self.filter.read(&self.ring, at)
    }
}

/// A part of the way from `from` to `to`, and all of it once that makes no difference any more.
fn toward(from: f32, to: f32, part: f32) -> f32 {
    if (to - from).abs() < 1e-5 {
        to
    } else {
        from + (to - from) * part
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tones;
