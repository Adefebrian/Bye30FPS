//! Measures how much each captured frame differs from earlier ones. Runs in the capture callback for every
//! frame and before it is shown, so it looks at one point in 64 and does not allocate, except when the size changes.

use b30_core::cadence::{Cadence, Change};
use objc2_core_video::CVPixelBufferLockFlags;

use crate::MediaError;
use crate::damage::DamageMeter;
use crate::frame::{BLOCK, Block, Frame, Lock, Mapped, Plane};
use crate::levels::Levels;

/// Distance between grid points in pixels, both ways. The cadence thresholds were measured with it.
const STEP: usize = 8;
/// Luma difference above which a point counts as changed.
const CHANGED_LEVELS: u8 = 3;
/// Video black, which is also what a picture is compared with when there is none before it.
const BLACK: u8 = 16;
/// Brightest luma of a black picture, with room for noise: as the console sends it, and squeezed as [`Levels`] says.
const MAX_BLACK: [u8; 2] = [24, 37];
/// The darkest luma of a squeezed picture that is all black, with room for noise. What has darker points is not squeezed,
/// or not black.
const SQUEEZED_BLACK: u8 = 24;
/// Grid points that may be brighter in a black picture, one in this many.
const BLACK_OUTLIERS: usize = 10_000;

/// What the capture callback knows about a frame besides its pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameSample {
    /// For [`Cadence::read`]. `changed` is always set.
    pub change: Change,
    /// Mean luma, 16 for video black whatever the [`Levels`] of the frame are.
    pub luma: f32,
    /// The darkest and the brightest point as they arrived.
    pub lowest: u8,
    pub highest: u8,
    /// Whether the whole picture is black. Goes by the [`Levels`] of the frame.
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
    mapped: Mapped,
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
            mapped: Mapped::default(),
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
            self.mapped.clear();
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
        let levels = frame.levels();
        // A compressed mode counts as squeezed until a picture shows that it is not, and a black one shows nothing. But its
        // black does: a dark scene of a card with the right levels must not pass for black.
        let squeezed = levels == Levels::Squeezed && totals.lowest >= SQUEEZED_BLACK;
        let held = self.damage.holds();
        if !held {
            if self.cadence.read(change).is_new {
                self.last_new.copy_from_slice(&self.current);
            }
            std::mem::swap(&mut self.current, &mut self.previous);
        }
        Ok(FrameSample {
            change,
            luma: as_sent(share(totals.sum), levels),
            lowest: totals.lowest,
            highest: totals.highest,
            black: totals.bright[usize::from(squeezed)] as usize <= points / BLACK_OUTLIERS,
            damaged,
            held,
            transport_ns: None,
        })
    }

    /// Fills `current` with the luma at the grid points. Returns whether the picture is damaged.
    fn sample(&mut self, frame: &Frame) -> Result<bool, MediaError> {
        let (w, h) = (self.size.0 as usize, self.size.1 as usize);
        self.mapped.keep(frame.pixel_buffer());
        let lock = Lock::new(frame.pixel_buffer(), CVPixelBufferLockFlags::ReadOnly)?;
        let planes = [lock.plane(0)?, lock.plane(1)?];
        let columns = along(self.size.0);
        if columns == 0 {
            return Ok(false);
        }
        let colours = self.damage.colours((w, h), self.current.len() / columns);
        read_grid(&planes, columns, &mut self.current, colours);
        Ok(self.damage.is_damaged(&planes))
    }
}

/// A row of the grid while it is read: the lines it is taken from, and where its points and the means of its blocks go.
struct Row<'a> {
    lines: [&'a [[u8; BLOCK]]; 2],
    points: &'a mut [u8],
    means: [&'a mut [u8]; 3],
}

/// Reads the grid: luma at every point, and the means of luma, Cb and Cr in every whole block of 64 pixels.
///
/// This is all that is read of most pictures, and what it costs is how often it goes to memory. So each block is read once, and
/// blocks of four lines in turn, because the processor can wait for several places at once.
fn read_grid(planes: &[Plane; 2], columns: usize, points: &mut [u8], means: [&mut [u8]; 3]) {
    let [luma, chroma] = planes;
    let line = |r: usize| luma.line(r * STEP + STEP / 2);
    // Pictures that are not whole blocks wide have some points more.
    let whole = means[0].len() / (points.len() / columns).max(1) * (BLOCK / STEP);
    if whole < columns {
        for (r, points) in points.chunks_exact_mut(columns).enumerate() {
            let samples = line(r)[whole * STEP + STEP / 2..].iter().step_by(STEP);
            for (point, luma) in points[whole..].iter_mut().zip(samples) {
                *point = *luma;
            }
        }
    }
    if whole == 0 {
        return;
    }
    let blocks = whole / (BLOCK / STEP);
    let [y, cb, cr] = means.map(|plane| plane.chunks_exact_mut(blocks));
    let mut rows = points
        .chunks_exact_mut(columns)
        .zip(y.zip(cb).zip(cr))
        .enumerate()
        .map(|(r, (points, ((y, cb), cr)))| Row {
            lines: [line(r), chroma.line((r * STEP + STEP / 2) / 2)]
                .map(|line| &line.as_chunks().0[..blocks]),
            points: &mut points[..whole],
            means: [y, cb, cr],
        });
    while let Some(first) = rows.next() {
        match rows.next() {
            Some(second) => read_rows(&mut [first, second]),
            None => read_rows(&mut [first]),
        }
    }
}

fn read_rows<const N: usize>(rows: &mut [Row; N]) {
    for i in 0..rows[0].means[0].len() {
        let read =
            |line: usize| std::array::from_fn::<_, N, _>(|n| Block::read(&rows[n].lines[line][i]));
        let (luma, chroma) = (read(0), read(1));
        for ((row, luma), chroma) in rows.iter_mut().zip(luma).zip(chroma) {
            let (points, mean) = luma.every_eighth();
            row.points.as_chunks_mut().0[i] = points;
            row.means[0][i] = mean;
            [row.means[1][i], row.means[2][i]] = chroma.colour();
        }
    }
}

/// Luma as the console sent it.
fn as_sent(luma: f32, levels: Levels) -> f32 {
    match levels {
        Levels::Video => luma,
        Levels::Squeezed => (luma - 16.0) * 255.0 / 219.0,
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
    /// Points that are brighter than each [`MAX_BLACK`].
    bright: [u64; 2],
    lowest: u8,
    highest: u8,
}

impl Totals {
    /// Adds one row of the grid. Its sums fit in 32 bits, which lets the compiler do many at once.
    fn add(&mut self, row: &[u8], previous: &[u8], last_new: &[u8]) {
        let (mut squares, mut changed, mut sum) = (0_u32, 0_u32, 0_u32);
        let mut bright = [0_u32; 2];
        for ((&now, &previous), &last_new) in row.iter().zip(previous).zip(last_new) {
            let difference = u32::from(now.abs_diff(previous));
            squares += difference * difference;
            changed += u32::from(now.abs_diff(last_new) > CHANGED_LEVELS);
            sum += u32::from(now);
            for (bright, black) in bright.iter_mut().zip(MAX_BLACK) {
                *bright += u32::from(now > black);
            }
            self.lowest = self.lowest.min(now);
            self.highest = self.highest.max(now);
        }
        self.squares += u64::from(squares);
        self.changed += u64::from(changed);
        self.sum += u64::from(sum);
        for (all, bright) in self.bright.iter_mut().zip(bright) {
            *all += u64::from(bright);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Any bytes.
    fn noise(count: usize) -> Vec<u8> {
        let mut x = 1_u32;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 8) as u8
        };
        (0..count).map(|_| next()).collect()
    }

    /// What is read in blocks is what the definition says, in pictures that are whole blocks wide and others, and with an odd
    /// number of rows.
    #[test]
    fn the_grid_is_read_as_it_is_defined() {
        for (w, h) in [
            (1920, 1080),
            (3024, 1702),
            (1280, 720),
            (130, 66),
            (62, 20),
            (8, 8),
            (126, 12),
        ] {
            let bytes = noise(w * h * 3 / 2);
            let frame = Frame::from_nv12(w as u32, h as u32, &bytes, 0, 0).unwrap();
            let mut meter = ChangeMeter::new(60);
            meter.measure(&frame).unwrap();
            let (luma, chroma) = bytes.split_at(w * h);
            let (columns, rows) = (along(w as u32), along(h as u32));
            // `measure` has put it there for the next frame.
            let grid = &meter.previous;
            for (i, point) in grid.iter().enumerate() {
                let (x, y) = (i % columns * 8 + 4, i / columns * 8 + 4);
                assert_eq!(*point, luma[y * w + x], "{w}x{h} at {x} {y}");
            }
            assert_eq!(grid.len(), columns * rows);
            let cells = w / 64;
            let [y, cb, cr] = meter.damage.colours((w, h), rows);
            assert_eq!(y.len(), rows * cells);
            for (i, ((y, cb), cr)) in y.iter().zip(cb).zip(cr).enumerate() {
                let (cell, row) = (i % cells, i / cells);
                let points = &grid[row * columns + cell * 8..][..8];
                let line = &chroma[(row * 8 + 4) / 2 * w + cell * 64..][..64];
                let mean = |c: usize| {
                    let samples = line.chunks(16).flat_map(|part| &part[..8]);
                    let sum: usize = samples.skip(c).step_by(2).map(|v| usize::from(*v)).sum();
                    (sum / 16) as u8
                };
                let luma: usize = points.iter().map(|v| usize::from(*v)).sum();
                let expected = ((luma / 8) as u8, mean(0), mean(1));
                assert_eq!(
                    (*y, *cb, *cr),
                    expected,
                    "{w}x{h}, cell {cell} of row {row}"
                );
            }
        }
    }

    /// What is said about a picture that is `ground` with some noise, and brighter by `light` in a corner.
    fn seen(levels: Levels, ground: u8, light: u8) -> FrameSample {
        let (w, h) = (640, 360);
        let mut bytes: Vec<u8> = noise(w * h).iter().map(|n| ground - 2 + n % 5).collect();
        for line in bytes.chunks_exact_mut(w).take(40) {
            line[..80].iter_mut().for_each(|luma| *luma += light);
        }
        bytes.resize(w * h * 3 / 2, 128);
        let frame = Frame::from_nv12(w as u32, h as u32, &bytes, 0, 0).unwrap();
        let mut meter = ChangeMeter::new(60);
        meter.measure(&frame.with_levels(levels)).unwrap()
    }

    #[test]
    fn black_is_what_the_card_makes_of_it() {
        use Levels::*;
        // (levels, ground, light, black)
        for (levels, ground, light, black) in [
            (Video, 16, 0, true),
            (Squeezed, 30, 0, true),
            // The grey behind the menus of many apps, uncompressed.
            (Video, 29, 0, false),
            // A dark game: black with something in a corner, and nowhere quite black.
            (Squeezed, 30, 20, false),
            (Squeezed, 40, 0, false),
            // A card that compresses as it should counts as squeezed at first.
            (Squeezed, 18, 0, true),
            (Squeezed, 24, 6, false),
            (Squeezed, 18, 12, false),
        ] {
            let sample = seen(levels, ground, light);
            assert_eq!(sample.black, black, "{levels:?} {ground} {light}");
        }
    }

    #[test]
    fn brightness_is_told_as_the_console_sent_it() {
        assert!((seen(Levels::Video, 100, 0).luma - 100.0).abs() < 0.2);
        for (arrived, sent) in [(30, 16.3), (100, 97.8), (216, 232.9)] {
            let luma = seen(Levels::Squeezed, arrived, 0).luma;
            assert!((luma - sent).abs() < 0.2, "{arrived}: {luma}");
        }
    }
}
