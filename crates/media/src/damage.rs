//! Finds pictures that the card damaged: from some place on they are moved sideways, with Cb and Cr exchanged or their
//! levels off, until a later line. macOS reports nothing about them.
//!
//! Such a picture has edges across the whole width, and there is a test for them that hardly anything else passes: the
//! line below the edge is the line above it, moved or in the wrong colours. A menu, a letterbox, a horizon and a cut
//! have edges as well, but something else is below them.
//!
//! First every row of a coarse grid is compared with the one above it, which finds where there is an edge that the last
//! good picture did not have. Only the strongest few of those are looked at line by line.

use crate::MediaError;
use crate::frame::Lock;

/// Lines between two rows of the grid, and pixels between two points of a row.
const STEP: usize = 8;
/// Points that are averaged to a cell of a row. Fine texture differs from row to row in any picture.
const JOIN: usize = 8;
/// Differences are kept in this fraction of a level. They are sums over luma, Cb and Cr, averaged along the line.
const LEVEL: u32 = 16;
/// How much further from the one above a row must be than in the last good picture. Of 842 pieces of damage in 54 real
/// pictures the weakest had 8 levels.
const MIN_EDGE: u32 = 6 * LEVEL;
/// Edges looked at in one picture. Damage was found at the first of them in 97 %, at the second in the rest.
const MAX_LOOKS: usize = 4;

/// Below this the colours above an edge are too grey, or the line too plain, to tell anything.
const MIN_COLOUR: u32 = 3 * LEVEL;
const MIN_DETAIL: u32 = 4 * LEVEL;
/// What may be left of the difference once the right move, or the exchange of the colours, is undone: this fraction, and
/// for colours no more than this. Of 1030 edges between different real pictures the closest had 0.51 and 0.59, but one
/// with 68 levels left came below the fraction.
const LEFT_OVER: (u32, u32) = (4, 9);
const MAX_LEFT_OVER: u32 = 24 * LEVEL;
/// How much worse every other move must be. A pattern that repeats has many that fit. Edges between different pictures
/// reached 1.10.
const CLEARER: (u32, u32) = (5, 4);
/// Moves up to this many pixels are not told from what a slanted or repeating pattern does.
const MIN_MOVE: usize = 32;

/// How many damaged pictures in a row the last good one stands in for. The next is taken for good, and what follows is
/// compared with it: damage comes and goes, so an edge that is there again and again belongs to the game.
const MAX_HELD: u32 = 3;

/// Luma, Cb and Cr along a line.
#[derive(Default)]
struct Line([Vec<u8>; 3]);

impl Line {
    fn resize(&mut self, cells: usize) {
        for plane in &mut self.0 {
            plane.clear();
            plane.resize(cells, 0);
        }
    }
}

#[derive(Default)]
pub(crate) struct DamageMeter {
    size: (usize, usize),
    /// Two rows of the grid.
    above: Line,
    here: Line,
    /// How far each row is from the one above it, in this picture and in the last good one.
    edges: Vec<u32>,
    good: Vec<u32>,
    /// Whether there was a good one.
    known: bool,
    /// Damaged ones without a good one between them.
    in_row: u32,
    /// The lines on both sides of an edge. The upper one is there twice, so that any part of it can be compared.
    upper: Line,
    lower: Line,
    twice: Line,
    /// What is left of the difference after each move.
    left: Vec<u32>,
}

impl DamageMeter {
    /// Whether the picture is damaged. `luma` has the points of the grid, with `columns` in each row. The first picture
    /// of a size counts as good.
    pub fn is_damaged(
        &mut self,
        lock: &Lock,
        size: (usize, usize),
        luma: &[u8],
        columns: usize,
    ) -> Result<bool, MediaError> {
        let cells = columns / JOIN;
        if cells == 0 {
            return Ok(false);
        }
        if self.size != size {
            self.resize(size, cells, luma.len() / columns);
        }
        for (r, points) in luma.chunks_exact(columns).enumerate() {
            std::mem::swap(&mut self.above, &mut self.here);
            self.here
                .join_grid(points, line(lock, 1, first_line(r) / 2, size.0)?);
            if r > 0 {
                let [y, cb, cr] = [0, 1, 2].map(|c| difference(&self.above.0[c], &self.here.0[c]));
                self.edges[r] = (y + cb + cr) * LEVEL / cells as u32;
            }
        }
        let damaged = self.known && self.has_moved(lock)?;
        self.in_row = if damaged { self.in_row + 1 } else { 0 };
        if !self.holds() {
            std::mem::swap(&mut self.edges, &mut self.good);
            self.known = true;
        }
        Ok(damaged)
    }

    /// Whether the last good picture should stay instead of the one that was looked at last.
    pub fn holds(&self) -> bool {
        (1..=MAX_HELD).contains(&self.in_row)
    }

    fn resize(&mut self, size: (usize, usize), cells: usize, rows: usize) {
        self.size = size;
        self.known = false;
        self.in_row = 0;
        self.above.resize(cells);
        self.here.resize(cells);
        let long = size.0 / cell(size.0);
        self.upper.resize(long);
        self.lower.resize(long);
        self.twice.resize(2 * long);
        for (values, count) in [
            (&mut self.edges, rows),
            (&mut self.good, rows),
            (&mut self.left, long),
        ] {
            values.clear();
            values.resize(count, 0);
        }
    }

    /// Looks at the strongest new edges.
    fn has_moved(&mut self, lock: &Lock) -> Result<bool, MediaError> {
        let mut looked = [0; MAX_LOOKS];
        for i in 0..MAX_LOOKS {
            // What stands still is there again, and what moves slowly at most one row away.
            let new = |r: usize| {
                let near = &self.good[r - 1..(r + 2).min(self.good.len())];
                self.edges[r].saturating_sub(near.iter().copied().max().unwrap_or(0))
            };
            let rows = (1..self.edges.len()).filter(|r| !looked[..i].contains(r));
            let Some((strength, row)) = rows.map(|r| (new(r), r)).max() else {
                break;
            };
            if strength < MIN_EDGE {
                break;
            }
            if self.is_moved_below(lock, row)? {
                return Ok(true);
            }
            looked[i] = row;
        }
        Ok(false)
    }

    /// Whether the picture goes on moved, or in the wrong colours, below the edge between this row and the one above.
    fn is_moved_below(&mut self, lock: &Lock, row: usize) -> Result<bool, MediaError> {
        let (w, h) = self.size;
        let above = strongest_edge(lock, first_line(row - 1), w)?;
        // Damage begins in the middle of a line, and the colours of two lines are one, so not the lines at the edge.
        for (y, out) in [
            (above.saturating_sub(1), &mut self.upper),
            ((above + 2).min(h - 1), &mut self.lower),
        ] {
            out.join(line(lock, 0, y, w)?, line(lock, 1, y / 2, w)?, cell(w));
        }
        Ok(self.is_recoloured() || self.is_moved(cell(w)))
    }

    /// Whether exchanging Cb and Cr explains the edge and no move does without it.
    fn is_recoloured(&mut self) -> bool {
        let [_, cb, cr] = &self.upper.0;
        let cells = cb.len() as u32;
        // An exchange changes nothing where both are the same, and at most twice their distance elsewhere.
        if 2 * difference(cb, cr) * LEVEL / cells * LEFT_OVER.1
            < MIN_COLOUR * (LEFT_OVER.1 - LEFT_OVER.0)
        {
            return false;
        }
        self.wind([0; 3]);
        let [y, cb, cr] = &self.lower.0;
        let (mut plain, mut exchanged) = (u32::MAX, u32::MAX);
        for ((y_above, cb_above), cr_above) in turns(&self.twice, y.len()) {
            let luma = difference(y_above, y);
            plain = plain.min(luma + difference(cb_above, cb) + difference(cr_above, cr));
            exchanged = exchanged.min(luma + difference(cr_above, cb) + difference(cb_above, cr));
        }
        let [plain, exchanged] = [plain, exchanged].map(|sum| sum * LEVEL / cells);
        plain >= MIN_COLOUR && explains(exchanged, plain) && exchanged <= MAX_LEFT_OVER
    }

    /// Whether one move, and only that one, explains the edge. Different levels are allowed for.
    fn is_moved(&mut self, cell: usize) -> bool {
        let off = [0, 1, 2].map(|c| mean(&self.lower.0[c]) - mean(&self.upper.0[c]));
        self.wind(off);
        let [y, cb, cr] = &self.lower.0;
        let cells = y.len();
        for (left, ((y_above, cb_above), cr_above)) in
            self.left.iter_mut().zip(turns(&self.twice, cells))
        {
            let sum = difference(y_above, y) + difference(cb_above, cb) + difference(cr_above, cr);
            *left = sum * LEVEL / cells as u32;
        }
        let unmoved = self.left[0];
        let lowest = self.left.iter().enumerate().min_by_key(|(_, left)| **left);
        let Some((at, &best)) = lowest else {
            return false;
        };
        // It is a ring.
        let apart = |a: usize, b: usize| a.abs_diff(b).min(cells - a.abs_diff(b));
        if apart(at, 0) * cell <= MIN_MOVE || unmoved < MIN_DETAIL || !explains(best, unmoved) {
            return false;
        }
        let others = self.left.iter().enumerate();
        let others = others.filter(|(s, _)| apart(*s, at) * cell > MIN_MOVE);
        let second = others.map(|(_, left)| *left).min().unwrap_or(0);
        second * CLEARER.1 >= best * CLEARER.0 + LEVEL
    }

    /// Fills `twice` with the upper line, `off` levels brighter.
    fn wind(&mut self, off: [i32; 3]) {
        for ((twice, upper), off) in self.twice.0.iter_mut().zip(&self.upper.0).zip(off) {
            let (first, second) = twice.split_at_mut(upper.len());
            for (to, from) in first.iter_mut().zip(upper) {
                *to = (i32::from(*from) + off).clamp(0, 255) as u8;
            }
            second.copy_from_slice(first);
        }
    }
}

impl Line {
    /// `luma` is a row of points, `chroma` the whole line of Cb and Cr next to it.
    fn join_grid(&mut self, luma: &[u8], chroma: &[u8]) {
        let [y, cb, cr] = &mut self.0;
        for (y, points) in y.iter_mut().zip(luma.as_chunks::<JOIN>().0) {
            *y = (points.iter().map(|p| u16::from(*p)).sum::<u16>() / JOIN as u16) as u8;
        }
        let chroma = chroma.as_chunks::<{ JOIN * STEP }>().0;
        for ((cb, cr), bytes) in cb.iter_mut().zip(cr).zip(chroma) {
            // Every second eight bytes: sixteen pairs. Four at a time with 16 bits for each sum, as this is most of what
            // a picture costs.
            const EVEN: u64 = 0x00FF_00FF_00FF_00FF;
            let (mut blue, mut red) = (0, 0);
            for eight in bytes.as_chunks::<8>().0.iter().step_by(2) {
                let pairs = u64::from_le_bytes(*eight);
                blue += pairs & EVEN;
                red += pairs >> 8 & EVEN;
            }
            let mean = |sums: u64| (sums.wrapping_mul(0x0001_0001_0001_0001) >> 48) / 16;
            (*cb, *cr) = (mean(blue) as u8, mean(red) as u8);
        }
    }

    /// Averages `cell` pixels at a time.
    fn join(&mut self, luma: &[u8], chroma: &[u8], cell: usize) {
        let [y, cb, cr] = &mut self.0;
        for (y, pixels) in y.iter_mut().zip(luma.chunks_exact(cell)) {
            *y = (pixels.iter().map(|p| u32::from(*p)).sum::<u32>() / cell as u32) as u8;
        }
        for ((cb, cr), bytes) in cb.iter_mut().zip(cr).zip(chroma.chunks_exact(cell)) {
            let mean = |skip: usize| {
                let samples = bytes.iter().skip(skip).step_by(2);
                (samples.map(|c| u32::from(*c)).sum::<u32>() * 2 / cell as u32) as u8
            };
            (*cb, *cr) = (mean(0), mean(1));
        }
    }
}

/// The picture line of a row of the grid.
fn first_line(row: usize) -> usize {
    row * STEP + STEP / 2
}

/// How many pixels are one cell when lines are compared: fewer than 320 cells, because each is compared with each.
fn cell(w: usize) -> usize {
    8 * w.div_ceil(2560)
}

/// The line from `top` on, before the next row of the grid, that differs most from the one below it.
fn strongest_edge(lock: &Lock, top: usize, w: usize) -> Result<usize, MediaError> {
    let mut strongest = (0, top);
    for y in top..top + STEP {
        let mut edge = difference(line(lock, 0, y, w)?, line(lock, 0, y + 1, w)?);
        if y % 2 == 1 {
            let chroma = [y / 2, y / 2 + 1].map(|y| line(lock, 1, y, w));
            let [upper, lower] = chroma;
            // Half as many samples in all, but both count.
            edge += 2 * difference(upper?, lower?);
        }
        if edge > strongest.0 {
            strongest = (edge, y);
        }
    }
    Ok(strongest.1)
}

/// The ring from every place on.
fn turns(twice: &Line, cells: usize) -> impl Iterator<Item = ((&[u8], &[u8]), &[u8])> {
    let [y, cb, cr] = &twice.0;
    let turns = |plane| <[u8]>::windows(plane, cells).take(cells);
    turns(y).zip(turns(cb)).zip(turns(cr))
}

fn explains(left: u32, whole: u32) -> bool {
    left * LEFT_OVER.1 <= whole * LEFT_OVER.0
}

fn difference(a: &[u8], b: &[u8]) -> u32 {
    let pairs = a.iter().zip(b);
    pairs.map(|(a, b)| u32::from(a.abs_diff(*b))).sum()
}

fn mean(values: &[u8]) -> i32 {
    let sum: u32 = values.iter().map(|v| u32::from(*v)).sum();
    (sum / values.len().max(1) as u32) as i32
}

/// A line of one plane, which must be inside the picture.
fn line<'a>(lock: &'a Lock, plane: usize, y: usize, w: usize) -> Result<&'a [u8], MediaError> {
    let start = lock.row(plane, y)?;
    // SAFETY: lines hold `w` bytes in both planes. The buffer stays locked while the slice is in use, and a captured
    // frame is not written to.
    Ok(unsafe { std::slice::from_raw_parts(start, w) })
}
