//! Cuts a picture into overlapping tiles that Apple's scaler accepts, and says how they are joined again.

/// The most tiles across or down. The shader has this many places.
pub(super) const MAX_COUNT: usize = 4;
/// Sides have to be multiples of this. For others the scaler wants more memory around the picture.
const WHOLE: u32 = 16;
/// Tiles whose sides are multiples of this are done faster than slightly smaller ones.
const STEP: u32 = 32;

/// How one side of a picture is covered: `count` tiles of `tile` pixels, evenly spread, the first at one edge and
/// the last at the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Axis {
    side: u32,
    tile: u32,
    count: u32,
}

impl Axis {
    /// The fewest tiles of at most `most` pixels that overlap by at least `overlap`. `None` if that takes too many.
    pub(super) fn new(side: u32, most: u32, overlap: u32) -> Option<Axis> {
        if side <= most && side.is_multiple_of(WHOLE) {
            return Some(Axis::whole(side));
        }
        (2..=MAX_COUNT as u32).find_map(|count| {
            let tile = (side + (count - 1) * overlap).div_ceil(count);
            let tile = tile.next_multiple_of(STEP);
            (tile <= most).then_some(Axis { side, tile, count })
        })
    }

    /// One tile for all of it, of any size.
    pub(super) fn whole(side: u32) -> Axis {
        Axis {
            side,
            tile: side,
            count: 1,
        }
    }

    pub(super) fn tile(&self) -> u32 {
        self.tile
    }

    pub(super) fn count(&self) -> u32 {
        self.count
    }

    /// Where each tile starts. Even, because two pixels share their colour.
    pub(super) fn starts(&self) -> impl Iterator<Item = u32> {
        let (room, gaps) = (self.side - self.tile, (self.count - 1).max(1));
        (0..self.count).map(move |i| i * room / gaps / 2 * 2)
    }

    /// The middle of each overlap, one fewer than there are tiles.
    pub(super) fn seams(&self) -> impl Iterator<Item = f32> {
        let tile = self.tile;
        let next = self.starts().skip(1);
        let ends = self.starts().map(move |start| start + tile);
        next.zip(ends)
            .map(|(start, end)| (start + end) as f32 / 2.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn starts(axis: Axis) -> Vec<u32> {
        axis.starts().collect()
    }

    #[test]
    fn a_small_side_is_one_tile() {
        let axis = Axis::new(720, 960, 16).unwrap();
        assert_eq!((axis.tile(), axis.count()), (720, 1));
        assert_eq!(starts(axis), [0]);
        assert_eq!(axis.seams().count(), 0);
    }

    #[test]
    fn a_console_picture_takes_three_by_two() {
        let across = Axis::new(2560, 960, 16).unwrap();
        assert_eq!((across.tile(), across.count()), (864, 3));
        assert_eq!(starts(across), [0, 848, 1696]);
        assert_eq!(across.seams().collect::<Vec<_>>(), [856.0, 1704.0]);
        let down = Axis::new(1440, 960, 16).unwrap();
        assert_eq!((down.tile(), down.count()), (736, 2));
        assert_eq!(starts(down), [0, 704]);
        assert_eq!(down.seams().collect::<Vec<_>>(), [720.0]);
    }

    #[test]
    fn tiles_cover_every_side_and_overlap_enough() {
        for overlap in [16, 32, 64] {
            for side in (256..3600).step_by(2) {
                let Some(axis) = Axis::new(side, 960, overlap) else {
                    panic!("{side} is not covered");
                };
                let starts = starts(axis);
                assert_eq!(starts[0], 0);
                assert_eq!(starts.last().unwrap() + axis.tile(), side);
                assert!(axis.tile() <= 960 && axis.tile() % 16 == 0);
                for pair in starts.windows(2) {
                    assert_eq!(pair[1] % 2, 0);
                    // Rounding to an even start costs up to two pixels.
                    let shared = pair[0] + axis.tile() - pair[1];
                    assert!(shared + 2 >= overlap, "{side}: {starts:?} share {shared}");
                }
            }
        }
        assert_eq!(Axis::new(4000, 960, 16), None);
    }
}
