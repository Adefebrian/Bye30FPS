//! Decides how many images to generate per real frame, how long each one stays, and how much delay that
//! takes. All of it is counted in display refreshes.

use crate::cadence::ContentRate;
use crate::pacer::Slot;
use crate::settings::{FrameGenMode, OutputFps};

/// How long another content rate must last before the plan follows it.
const STABLE_NS: u64 = 1_000_000_000;
/// The detector drops out for a moment on slow games, which does not interrupt that time. After a longer
/// silence the rate has to prove itself again, or two lone readings a second apart would count as stable.
const MAX_SILENCE_NS: u64 = 500_000_000;
/// When the rate was unknown for so much longer than it was known, the plan for it ends: nothing is generated anyway, and
/// only its delay would stay. A second of it brings the plan back. With 3 s the recording of a slow game lost its plan for
/// 1.2 s; with this only while it has no steady rate for 11 s.
const LOST_NS: u64 = 4_000_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GenPlan {
    /// Images per real frame, the real one included. 1 generates nothing.
    pub factor: u32,
    /// Refreshes each image stays on screen.
    pub refreshes_per_image: u32,
    /// Refreshes between the first one after a real frame arrived and the one that shows it.
    pub delay_refreshes: u32,
    /// Show only every n-th real frame.
    pub keep_every: u32,
    /// How many of those are for making the first image.
    pub working_refreshes: u32,
    /// Whether the delay leaves room for the extra images of `stretched_phases`.
    pub stutter_guard: bool,
    /// See [`Able::only_middle`].
    pub only_middle: bool,
}

/// What a generator can do in time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Able {
    /// From the arrival of a real frame until the first image before it is finished, for nearly all pairs. Within the
    /// first refresh it costs nothing.
    pub first_ns: u64,
    /// Real frames have to be this far apart, or it cannot follow.
    pub pair_ns: u64,
    /// Images per real frame at most, the real one included.
    pub factor: u32,
    /// It makes its one image in the middle of a pair, and nowhere else. After an uneven interval the image is shown at
    /// another refresh then, and there are no extra ones.
    pub only_middle: bool,
    /// Nearly all of its images are in time as it is, so the reserve and the stutter guard would be delay for nothing and do
    /// not count for them.
    pub punctual: bool,
}

impl Able {
    /// Whatever a plan asks for.
    pub const ALL: Able = Able {
        first_ns: 0,
        pair_ns: 0,
        factor: u32::MAX,
        only_middle: false,
        punctual: false,
    };
    /// Frames are shown as they are.
    pub const NOTHING: Able = Able {
        first_ns: 0,
        pair_ns: u64::MAX,
        factor: 1,
        only_middle: false,
        punctual: false,
    };
}

impl Default for Able {
    fn default() -> Able {
        Able::ALL
    }
}

impl GenPlan {
    /// Generates only when the images can be spaced evenly on this display. `out` is honored without
    /// generation as well: 120 fps content at output 60 shows every second frame.
    pub fn new(mode: FrameGenMode, rate: ContentRate, out: OutputFps, display_hz: u32) -> GenPlan {
        let plan = |factor, refreshes_per_image, keep_every| GenPlan {
            factor,
            refreshes_per_image,
            delay_refreshes: match factor {
                1 => 0,
                // One to process, then the generated images before the real frame.
                _ => 1 + (factor - 1) * refreshes_per_image,
            },
            keep_every,
            working_refreshes: 1,
            stutter_guard: false,
            only_middle: false,
        };
        let fps = match rate {
            ContentRate::Unknown => return plan(1, 1, 1),
            ContentRate::F30 => 30,
            ContentRate::F40 => 40,
            ContentRate::F60 => 60,
            ContentRate::F120 => 120,
        };
        let out_hz = match out {
            OutputFps::F60 => 60,
            OutputFps::F120 => 120,
        };
        let display_hz = display_hz.clamp(24, 1000);
        let hold = ((display_hz + out_hz / 2) / out_hz).max(1);
        let unevenly = plan(
            1,
            multiple(display_hz, fps).unwrap_or(display_hz / fps).max(1),
            1,
        );
        if let Some(factor) = multiple(display_hz, fps * hold) {
            match mode {
                FrameGenMode::Smooth => plan(factor, hold, 1),
                FrameGenMode::Direct => unevenly,
            }
        } else if let Some(keep_every) = multiple(fps * hold, display_hz) {
            plan(1, hold, keep_every)
        } else {
            unevenly
        }
    }

    /// Asks no more of a generator than it can do. If it cannot follow at all there is nothing to wait for, so frames come
    /// without delay. Call it before the delay for anything else is added.
    pub fn within(self, able: Able, display_hz: u32) -> GenPlan {
        let period_ns = 1_000_000_000 / u64::from(display_hz.clamp(24, 1000));
        let interval_ns = u64::from(self.factor * self.refreshes_per_image) * period_ns;
        let mut plan = self;
        while plan.factor > able.factor.max(1) {
            plan = plan.reduced(1);
        }
        if self.factor == 1 {
            self
        } else if plan.factor == 1 || interval_ns < able.pair_ns {
            GenPlan {
                factor: 1,
                refreshes_per_image: self.factor * self.refreshes_per_image,
                delay_refreshes: 0,
                ..self
            }
        } else {
            let working = able.first_ns.div_ceil(period_ns).max(1) as u32;
            GenPlan {
                delay_refreshes: working + (plan.factor - 1) * plan.refreshes_per_image,
                working_refreshes: working,
                only_middle: able.only_middle,
                ..plan
            }
        }
    }

    /// Adds one refresh of delay per spare frame, which absorbs frames that arrive or finish late.
    pub fn with_reserve(self, frames: u8) -> GenPlan {
        GenPlan {
            delay_refreshes: self.delay_refreshes + u32::from(frames),
            ..self
        }
    }

    /// Adds half a content frame of delay, rounded up, so that `stretched_phases` can still fill the gap
    /// before a game frame that comes half a frame late. A single image only has to be ready for the middle of that gap,
    /// which takes less. Changes nothing when nothing is generated.
    pub fn with_stutter_guard(self) -> GenPlan {
        if self.stutter_guard || self.factor == 1 {
            return self;
        }
        let frame = self.factor * self.refreshes_per_image;
        let extra = if self.only_middle {
            frame * 3 / 4 - frame / 2
        } else {
            frame.div_ceil(2)
        };
        GenPlan {
            delay_refreshes: self.delay_refreshes + extra,
            stutter_guard: true,
            ..self
        }
    }

    /// Generates less, for a GPU that does not keep up: each step halves the images, or leaves only the real one
    /// if they cannot be halved. The delay stays, so nothing jumps, and what is left has more time.
    pub fn reduced(self, steps: u32) -> GenPlan {
        (0..steps).fold(self, |plan, _| {
            let factor = if plan.factor % 2 == 0 {
                plan.factor / 2
            } else {
                1
            };
            GenPlan {
                factor,
                refreshes_per_image: plan.refreshes_per_image * plan.factor / factor,
                ..plan
            }
        })
    }

    /// Where between the previous real frame (0) and the current one (1) the generated images lie.
    pub fn phases(&self) -> impl Iterator<Item = f32> + use<> {
        phases(self.factor)
    }

    /// Slot of a real frame, from the one `Schedule::place` gave it.
    pub fn real_slot(&self, placed: Slot) -> Slot {
        placed.moved(i64::from(self.delay_refreshes))
    }

    /// Slot of generated image `index` out of `count`, which lead up to the real frame at `real_slot`.
    pub fn generated_slot(&self, real_slot: Slot, index: u32, count: u32) -> Slot {
        let before = count.saturating_sub(index) * self.refreshes_per_image;
        real_slot.moved(-i64::from(before))
    }

    /// The images between the real frames at `before` and `real`, `images` of them with the later frame: for each its
    /// index, its slot, and which moment between the two it shows, from 0 to 1.
    ///
    /// If the frames are nearer to each other than usual there are fewer refreshes than images. Those that are left show
    /// the moment that the game was at then, or motion would go in uneven steps.
    pub fn between(
        self,
        before: u64,
        real: Slot,
        images: u32,
    ) -> impl Iterator<Item = (u32, Slot, f32)> {
        let room = real.number().saturating_sub(before);
        let usual = u64::from(self.factor * self.refreshes_per_image);
        let short = room < usual;
        let evenly = short || self.stutter_guard && room * 4 <= usual * 7;
        let count = images.saturating_sub(1);
        (0..count).filter_map(move |index| {
            let slot = if self.only_middle && evenly {
                real.moved(-((room / 2) as i64))
            } else {
                self.generated_slot(real, index, count)
            };
            let after = slot.number().saturating_sub(before);
            let phase = if short && !self.only_middle {
                after as f32 / room as f32
            } else {
                (index + 1) as f32 / images as f32
            };
            (0 < after && after < room).then_some((index, slot, phase))
        })
    }
}

/// `a / b` if that is a whole number. Displays and sources run at 59.94 as well as 60, so 2% off is fine.
fn multiple(a: u32, b: u32) -> Option<u32> {
    let n = (a + b / 2) / b;
    (n > 0 && a.abs_diff(n * b) * 50 <= a).then_some(n)
}

fn phases(images: u32) -> impl Iterator<Item = f32> + use<> {
    (1..images).map(move |i| i as f32 / images as f32)
}

/// Images for a game frame that took `interval_ns` instead of `nominal_ns`, the real one included: as many as it
/// takes to keep the usual distance between them. Beyond 1.75 times the usual interval the frames are too far
/// apart for that, and the plan's own factor applies, as it does without the stutter guard: its delay is what
/// makes room for the extra images.
///
/// `interval_ns` is the one passed to `Schedule::place`, not the time between the arrivals. Those jitter, which
/// says nothing about the motion between the frames.
pub fn stretched_images(plan: &GenPlan, interval_ns: u64, nominal_ns: u64) -> u32 {
    let in_range = u128::from(interval_ns) * 4 <= u128::from(nominal_ns) * 7;
    if plan.stutter_guard && !plan.only_middle && in_range && nominal_ns > 0 {
        let images = f64::from(plan.factor) * interval_ns as f64 / nominal_ns as f64;
        plan.factor.max(images.round() as u32)
    } else {
        plan.factor
    }
}

/// The phases of [`stretched_images`].
pub fn stretched_phases(plan: &GenPlan, interval_ns: u64, nominal_ns: u64) -> Vec<f32> {
    phases(stretched_images(plan, interval_ns, nominal_ns)).collect()
}

/// Everything the plan depends on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanInput {
    pub mode: FrameGenMode,
    /// The latest reading of the detector. The only field that is not followed at once.
    pub rate: ContentRate,
    pub output: OutputFps,
    pub display_hz: u32,
    /// Refreshes of spare delay. In `Smooth` only for images that are generated, and see [`Able::punctual`], in `Direct` for
    /// all frames.
    pub reserve: u8,
    pub stutter_guard: bool,
    pub able: Able,
}

impl PlanInput {
    /// The plan if this is the content rate, whatever `rate` reads.
    pub fn plan(&self, rate: ContentRate) -> GenPlan {
        let plan = GenPlan::new(self.mode, rate, self.output, self.display_hz);
        let plan = plan.within(self.able, self.display_hz);
        // It is for images that are finished late. Frames as they are never wait for that.
        let late = plan.factor > 1 && !self.able.punctual;
        let plan = if late || self.mode == FrameGenMode::Direct {
            plan.with_reserve(self.reserve)
        } else {
            plan
        };
        if self.stutter_guard && !self.able.punctual {
            plan.with_stutter_guard()
        } else {
            plan
        }
    }
}

/// Another content rate that has not lasted long enough yet.
struct Candidate {
    rate: ContentRate,
    since_ns: u64,
    seen_ns: u64,
}

/// Holds the plan still while the detector wavers, since every change of delay is a visible jump.
pub struct PlanSelector {
    rate: ContentRate,
    candidate: Option<Candidate>,
    /// How much longer the rate was unknown than known, up to `LOST_NS`.
    unknown_ns: u64,
    last_ns: Option<u64>,
}

impl Default for PlanSelector {
    fn default() -> Self {
        Self::new()
    }
}

impl PlanSelector {
    /// Starts without generation or delay until a rate has been stable for a second.
    pub fn new() -> Self {
        Self {
            rate: ContentRate::Unknown,
            candidate: None,
            unknown_ns: 0,
            last_ns: None,
        }
    }

    /// The content rate that the plan is for.
    pub fn rate(&self) -> ContentRate {
        self.rate
    }

    /// The plan for other settings at the same content rate.
    pub fn plan(&self, input: PlanInput) -> GenPlan {
        input.plan(self.rate)
    }

    /// The plan to use now. Call it for every captured frame. Settings and the display apply at once, a new
    /// content rate after one second. `Unknown` does not interrupt that second, and ends the plan only when it prevails
    /// for four.
    ///
    /// While the current reading is `Unknown`, the plan kept may still have a factor above 1. Do not generate
    /// for such a frame, but show it with the plan's delay, so that picture and sound do not jump.
    pub fn update(&mut self, input: PlanInput, now_ns: u64) -> GenPlan {
        let passed = now_ns.saturating_sub(self.last_ns.replace(now_ns).unwrap_or(now_ns));
        let passed = passed.min(MAX_SILENCE_NS);
        if input.rate == ContentRate::Unknown {
            // Says nothing about the rate, neither for the current one nor for the candidate.
            self.unknown_ns = (self.unknown_ns + passed).min(LOST_NS);
            if self.unknown_ns == LOST_NS {
                (self.rate, self.candidate) = (ContentRate::Unknown, None);
            }
            return input.plan(self.rate);
        }
        self.unknown_ns = self.unknown_ns.saturating_sub(passed);
        if input.rate == self.rate {
            self.candidate = None;
        } else {
            let since_ns = match &self.candidate {
                Some(c)
                    if c.rate == input.rate
                        && now_ns.saturating_sub(c.seen_ns) <= MAX_SILENCE_NS =>
                {
                    c.since_ns
                }
                _ => now_ns,
            };
            // Found now and then in a signal that has no rate, it would come and go.
            let prevails = self.unknown_ns <= LOST_NS - STABLE_NS;
            if now_ns.saturating_sub(since_ns) >= STABLE_NS && prevails {
                self.rate = input.rate;
                self.candidate = None;
            } else {
                self.candidate = Some(Candidate {
                    rate: input.rate,
                    since_ns,
                    seen_ns: now_ns,
                });
            }
        }
        input.plan(self.rate)
    }
}
