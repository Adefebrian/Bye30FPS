//! Measures how much each captured frame differs from earlier ones. Runs in the capture callback for every
//! frame, so it looks at one point in 64 and does not allocate, except when the size changes.

use b30_core::cadence::{Cadence, Change};
use objc2_core_video::CVPixelBufferLockFlags;

use crate::MediaError;
use crate::damage::DamageMeter;
use crate::frame::{Frame, Lock};

/// Distance between grid points in pixels, both ways. The cadence thresholds were measured with it.
const STEP: usize = 8;
/// Luma difference above which a point counts as changed.
const CHANGED_LEVELS: u8 = 3;
/// Video black, which is also what a picture is compared with when there is none before it.
const BLACK: u8 = 16;
/// Brightest luma of a black picture, with room for noise.
const MAX_BLACK: u8 = 24;
/// Grid points that may be brighter in a black picture, one in this many.
const BLACK_OUTLIERS: usize = 10_000;

/// What the capture callback knows about a frame besides its pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameSample {
    /// For [`Cadence::read`]. `changed` is always set.
    pub change: Change,
    /// Mean luma, 16 for video black.
    pub luma: f32,
    pub lowest: u8,
    pub highest: u8,
    /// Whether the whole picture is black.
    pub black: bool,
    /// Whether the card damaged the picture.
    pub damaged: bool,
    /// Whether the last good picture should stay instead of this one. To the measurement of the next frame this one
    /// was never there. False from the fourth damaged one in a row on.
    pub held: bool,
    /// From the timestamp the system gave the frame until it reached us, in nanoseconds. `None` when the
    /// timestamp could not be placed on our clock.
    pub transport_ns: Option<u64>,
}

/// Compares every frame with the one before it and with the last new one.
///
/// Which frame was the last new one is decided by a [`Cadence`] of its own. A cadence elsewhere that gets
/// the same changes, rate and grid agrees with it.
pub struct ChangeMeter {
    signal_hz: u32,
    size: (u32, u32),
    cadence: Cadence,
    current: Vec<u8>,
    previous: Vec<u8>,
    last_new: Vec<u8>,
    damage: DamageMeter,
}

impl ChangeMeter {
    /// `signal_hz` is the nominal rate of the signal, see [`Cadence::new`].
    pub fn new(signal_hz: u32) -> ChangeMeter {
        ChangeMeter {
            signal_hz,
            size: (0, 0),
            cadence: Cadence::new(signal_hz, 0),
            current: Vec::new(),
            previous: Vec::new(),
            last_new: Vec::new(),
            damage: DamageMeter::default(),
        }
    }

    /// How many points a frame of this size is measured at, for [`Cadence::new`].
    pub fn grid_points(w: u32, h: u32) -> usize {
        along(w) * along(h)
    }

    /// Reads the pixels on the CPU, so the frame must be complete.
    pub fn measure(&mut self, frame: &Frame) -> Result<FrameSample, MediaError> {
        let (w, h) = frame.size();
        let points = Self::grid_points(w, h);
        if self.size != (w, h) {
            self.size = (w, h);
            self.cadence = Cadence::new(self.signal_hz, points);
            for grid in [&mut self.current, &mut self.previous, &mut self.last_new] {
                grid.clear();
                grid.resize(points, BLACK);
            }
        }
        let damaged = self.sample(frame)?;

        let mut totals = Totals {
            lowest: u8::MAX,
            ..Default::default()
        };
        let columns = along(w).max(1);
        for ((row, previous), last_new) in self
            .current
            .chunks_exact(columns)
            .zip(self.previous.chunks_exact(columns))
            .zip(self.last_new.chunks_exact(columns))
        {
            totals.add(row, previous, last_new);
        }
        let share = |count: u64| count as f32 / points.max(1) as f32;
        let change = Change {
            strength: totals.squares as f64,
            changed: Some(share(totals.changed)),
        };
        let held = self.damage.holds();
        if !held {
            if self.cadence.read(change).is_new {
                self.last_new.copy_from_slice(&self.current);
            }
            std::mem::swap(&mut self.current, &mut self.previous);
        }
        Ok(FrameSample {
            change,
            luma: share(totals.sum),
            lowest: totals.lowest,
            highest: totals.highest,
            black: totals.bright as usize <= points / BLACK_OUTLIERS,
            damaged,
            held,
            transport_ns: None,
        })
    }

    /// Fills `current` with the luma at the grid points. Returns whether the picture is damaged.
    fn sample(&mut self, frame: &Frame) -> Result<bool, MediaError> {
        let (w, h) = (self.size.0 as usize, self.size.1 as usize);
        let lock = Lock::new(frame.pixel_buffer(), CVPixelBufferLockFlags::ReadOnly)?;
        for (y, points) in self
            .current
            .chunks_exact_mut(along(w as u32).max(1))
            .enumerate()
        {
            let row = lock.row(0, y * STEP + STEP / 2)?;
            // SAFETY: `grid_points` counts only rows inside the picture, and a luma row holds `w` bytes.
            // The buffer stays locked while the slice is in use, and a captured frame is not written to.
            let row = unsafe { std::slice::from_raw_parts(row, w) };
            let samples = row[STEP / 2..].iter().step_by(STEP);
            for (point, luma) in points.iter_mut().zip(samples) {
                *point = *luma;
            }
        }
        self.damage
            .is_damaged(&lock, (w, h), &self.current, along(w as u32))
    }
}

/// How many grid points fit along `pixels`: at 4, 12, 20 and so on.
fn along(pixels: u32) -> usize {
    (pixels as usize + STEP / 2 - 1) / STEP
}

#[derive(Default)]
struct Totals {
    squares: u64,
    changed: u64,
    sum: u64,
    bright: u64,
    lowest: u8,
    highest: u8,
}

impl Totals {
    /// Adds one row of the grid. Its sums fit in 32 bits, which lets the compiler do many at once.
    fn add(&mut self, row: &[u8], previous: &[u8], last_new: &[u8]) {
        let (mut squares, mut changed, mut sum, mut bright) = (0_u32, 0_u32, 0_u32, 0_u32);
        for ((&now, &previous), &last_new) in row.iter().zip(previous).zip(last_new) {
            let difference = u32::from(now.abs_diff(previous));
            squares += difference * difference;
            changed += u32::from(now.abs_diff(last_new) > CHANGED_LEVELS);
            sum += u32::from(now);
            bright += u32::from(now > MAX_BLACK);
            self.lowest = self.lowest.min(now);
            self.highest = self.highest.max(now);
        }
        self.squares += u64::from(squares);
        self.changed += u64::from(changed);
        self.sum += u64::from(sum);
        self.bright += u64::from(bright);
    }
}
