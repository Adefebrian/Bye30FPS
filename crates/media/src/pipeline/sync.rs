//! Whether images wait for a refresh of the display, where the user leaves that to the app.
//!
//! Without waiting they are seen a refresh sooner. As long as macOS puts the picture together with something else, as in a
//! window or with the control bar over it, they are whole all the same. In fullscreen with nothing over it they go straight
//! to the display, and there a quarter of them was seen in the middle of a refresh (December 2026): the upper
//! part of the screen then still has the image before.

use crate::governor::Backoff;
use crate::meter::Totals;

/// So many torn ones among the last `u128::BITS` images are enough. While macOS puts the picture together there is none.
const ENOUGH: u32 = 3;
/// How long until it is tried without waiting again, and longer each time that images are torn again: every try costs those
/// few, and an image that stays for a refresh longer.
const AGAIN_NS: u64 = 60_000_000_000;
const MAX_AGAIN_NS: u64 = 3_840_000_000_000;

/// Whether the image that was seen between these two counts was torn. `None` if none was.
///
/// It came straight to the display if that took less than 4 ms, for macOS needs longer to put a picture together. That it
/// was seen between two refreshes says nothing by itself: the display may have come half a refresh later.
pub(super) fn is_torn(before: &Totals, after: &Totals) -> Option<bool> {
    let more = |of: fn(&Totals) -> &[u64]| {
        let mut counts = of(before).iter().zip(of(after));
        counts.position(|(before, after)| after > before)
    };
    let taken = more(|totals| &totals.taken_ms)?;
    let straight = taken < 3;
    Some(straight && more(|totals| &totals.seen_at).is_some_and(|eighth| eighth > 0))
}

/// What Auto goes by.
pub(super) struct Auto {
    waits: bool,
    /// The last images that did not wait, 1 for one that was torn.
    torn: u128,
    /// When it began to wait or stopped, 0 if it never did.
    changed_ns: u64,
    again: Backoff,
}

impl Auto {
    pub(super) const fn new() -> Auto {
        Auto {
            waits: false,
            torn: 0,
            changed_ns: 0,
            again: Backoff::new(AGAIN_NS, MAX_AGAIN_NS),
        }
    }

    pub(super) fn waits(&self) -> bool {
        self.waits
    }

    /// An image was seen, and `torn` or not.
    pub(super) fn seen(&mut self, torn: bool, now_ns: u64) {
        let lasted_ns = now_ns.saturating_sub(self.changed_ns);
        if self.waits {
            if lasted_ns >= self.again.wait_ns {
                (self.waits, self.torn, self.changed_ns) = (false, 0, now_ns);
            }
            return;
        }
        self.torn = self.torn << 1 | u128::from(torn);
        if self.torn.count_ones() < ENOUGH {
            return;
        }
        // It was worth it if it lasted longer than it took until it was tried.
        if self.changed_ns > 0 && lasted_ns < self.again.wait_ns {
            self.again.failed();
        } else {
            self.again.reset();
        }
        (self.waits, self.changed_ns) = (true, now_ns);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: u64 = 1_000_000_000;
    const FRAME: u64 = S / 60;

    /// The seconds at which it changed what it does, for images of which each `torn`-th is torn, if any is.
    fn changes(auto: &mut Auto, from_s: u64, to_s: u64, torn: Option<u64>) -> Vec<u64> {
        let mut changes = Vec::new();
        for i in 0..(to_s - from_s) * 60 {
            let now_ns = from_s * S + i * FRAME;
            let before = auto.waits();
            auto.seen(torn.is_some_and(|n| i % n == 0) && !before, now_ns);
            if auto.waits() != before {
                changes.push(now_ns / S);
            }
        }
        changes
    }

    /// To the second, for a frame may lie on either side of it.
    fn assert_near(got: &[u64], want: &[u64]) {
        let near = got.iter().zip(want).all(|(a, b)| a.abs_diff(*b) <= 1);
        assert!(got.len() == want.len() && near, "{got:?}, not {want:?}");
    }

    #[test]
    fn whole_images_never_wait() {
        let mut auto = Auto::new();
        assert_near(&changes(&mut auto, 1, 3_600, None), &[]);
        assert!(!auto.waits());
        // Nor for a torn one every ten seconds, but for one in each second.
        assert_near(&changes(&mut auto, 3_600, 7_200, Some(600)), &[]);
        assert_near(&changes(&mut auto, 7_200, 7_230, Some(60)), &[7_202]);
    }

    #[test]
    fn torn_images_make_it_wait_and_each_try_costs_three() {
        let mut auto = Auto::new();
        // A quarter, as measured.
        let got = changes(&mut auto, 100, 100 + 7_200, Some(4));
        let want = [
            100, 160, 160, 280, 280, 520, 520, 1000, 1000, 1960, 1960, 3880, 3880,
        ];
        assert_near(&got, &want);
        assert!(auto.waits());
        // At the longest once in about an hour.
        let got = changes(&mut auto, 7_300, 7_300 + 3_500, Some(4));
        assert_near(&got, &[7_720, 7_720]);
    }

    #[test]
    fn what_lasted_is_tried_again_as_soon_as_at_first() {
        let mut auto = Auto::new();
        let got = changes(&mut auto, 100, 300, Some(4));
        assert_near(&got, &[100, 160, 160, 280, 280]);
        // Something lies over the picture for a while, from before the next try until long after it.
        assert_near(&changes(&mut auto, 300, 1_000, None), &[520]);
        let got = changes(&mut auto, 1_000, 1_100, Some(4));
        assert_near(&got, &[1_000, 1_060, 1_060]);
    }

    #[test]
    fn an_image_is_torn_if_it_came_straight_and_between_two_refreshes() {
        let before = Totals {
            shown: 7,
            taken_ms: [1, 2, 3, 4, 5],
            seen_at: [9, 1, 1, 1, 1, 1, 1, 1],
            ..Totals::default()
        };
        assert_eq!(is_torn(&before, &before), None);
        for taken in 0..5 {
            for eighth in 0..8 {
                let mut after = before;
                after.taken_ms[taken] += 1;
                after.seen_at[eighth] += 1;
                let want = taken < 3 && eighth > 0;
                assert_eq!(is_torn(&before, &after), Some(want), "{taken}, {eighth}");
            }
        }
        // Where it was seen is not known before the first refresh.
        let mut after = before;
        after.taken_ms[0] += 1;
        assert_eq!(is_torn(&before, &after), Some(false));
    }
}
