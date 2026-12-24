//! How long images take from the display thread to the screen, and whether one of them still waits for its turn.
//! Counted in refreshes, from the last moment to draw for a refresh until the image is seen.

use crate::governor::Backoff;

/// In a window, and in fullscreen with something over the picture, macOS takes an image at one refresh and shows it at
/// the next.
const USUAL: u32 = 1;
/// The longest that is told apart.
pub(crate) const MAX_WAY: u32 = 3;
/// The display tells a little later that an image was seen.
const SLACK_NS: u64 = 1_000_000;
/// So many of the last images count.
const VOTES: usize = 5;

/// How many refreshes later images are seen.
///
/// An image that has to wait behind another one takes longer, and that is not the way. So a longer way only counts if
/// the screen had to do without a new image just before, and only if it is the same for all of the last ones: a display
/// that leaves out refreshes shows images now after two of them, now after three.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Way {
    votes: [u32; VOTES],
    next: usize,
    refreshes: u32,
}

impl Way {
    pub(crate) fn new() -> Way {
        Way {
            votes: [USUAL; VOTES],
            next: 0,
            refreshes: USUAL,
        }
    }

    pub(crate) fn refreshes(&self) -> u32 {
        self.refreshes
    }

    /// An image was seen after so many refreshes, `alone` if the refresh before it had nothing new.
    pub(crate) fn seen(&mut self, refreshes: u64, alone: bool) {
        let refreshes = refreshes.min(u64::from(MAX_WAY)) as u32;
        if refreshes > self.refreshes && !alone {
            return;
        }
        self.votes[self.next] = refreshes;
        self.next = (self.next + 1) % VOTES;
        // Nothing can be faster than its way.
        if refreshes < self.refreshes || self.votes == [refreshes; VOTES] {
            self.refreshes = refreshes;
        }
    }
}

/// Images on their way to the display. The layer can have no more drawables than these, and one of them is on the
/// screen until the next is seen, so for the third `nextDrawable` may wait, usually until the coming refresh.
///
/// It is worth it. With two at most, one that macOS takes a refresh late leaves no room for the next. That is a gap,
/// and with gaps macOS takes a refresh longer for each image, so there is never room for all: 60 to 80 images per second
/// of 120. With three there were 119, and each was seen a refresh sooner (measured in December 2026).
pub(crate) const MAX_ON_THE_WAY: usize = 3;
/// If the screen does not keep up all the same, a third image would only be later.
pub(crate) const FEWER_ON_THE_WAY: usize = 2;

/// Refreshes that are judged together.
const WINDOW: u64 = 30;
/// How long until three images are tried again, and longer each time that fails.
const AGAIN_NS: u64 = 4_000_000_000;
const MAX_AGAIN_NS: u64 = 256_000_000_000;
/// If the screen does not keep up again this soon, it has not become better.
const FAILED_NS: u64 = 10_000_000_000;
/// With two images on the way, a way that is too long for so long.
const LONG_NS: u64 = 400_000_000;
/// If it was too long before three were tried as well, it takes less to be sure.
const STILL_LONG_NS: u64 = 100_000_000;
/// And if it is short again for so long, three are tried sooner.
const SHORT_NS: u64 = 2_000_000_000;

/// How many images may be on their way, and whether they can come at every refresh.
///
/// If the screen does not keep up with three, there are two again. If the way is long then, they come after one and after
/// two refreshes in turn, and every second refresh looks better.
pub(crate) struct Pace {
    refreshes: u64,
    without: u64,
    /// One window in which many had no image is a hiccup.
    bad: bool,
    fewer: bool,
    every_second: bool,
    /// It was every second refresh when three were tried last.
    was_every_second: bool,
    /// Since when the way has been wrong for `every_second`.
    since_ns: Option<u64>,
    changed_ns: u64,
    again: Backoff,
}

impl Pace {
    pub(crate) const fn new() -> Pace {
        Pace {
            refreshes: 0,
            without: 0,
            bad: false,
            fewer: false,
            every_second: false,
            was_every_second: false,
            since_ns: None,
            changed_ns: 0,
            again: Backoff::new(AGAIN_NS, MAX_AGAIN_NS),
        }
    }

    pub(crate) fn on_the_way(&self) -> usize {
        if self.fewer {
            FEWER_ON_THE_WAY
        } else {
            MAX_ON_THE_WAY
        }
    }

    pub(crate) fn every_second(&self) -> bool {
        self.every_second
    }

    /// There were so many refreshes, and `without` of them got no image because the ones before were still on their
    /// way: there was no room, or the display thread stood still until there was a drawable. True if from now on the pace is
    /// another.
    pub(crate) fn refreshed(&mut self, refreshes: u64, without: u64, now_ns: u64) -> bool {
        if self.fewer {
            return false;
        }
        self.refreshes += refreshes;
        self.without += without;
        if self.refreshes < WINDOW {
            return false;
        }
        let bad = self.without * 5 >= self.refreshes;
        (self.refreshes, self.without) = (0, 0);
        if !std::mem::replace(&mut self.bad, bad) || !bad {
            return false;
        }
        if self.changed_ns > 0 && now_ns.saturating_sub(self.changed_ns) < FAILED_NS {
            self.again.failed();
        } else {
            self.again.reset();
            self.was_every_second = false;
        }
        self.fewer = true;
        self.changed_ns = now_ns;
        true
    }

    /// Call it each time the display thread is done, also without a schedule. True if from now on the pace is another.
    pub(crate) fn follow(&mut self, way: &Way, now_ns: u64) -> bool {
        if !self.fewer {
            return false;
        }
        let lasted_ns = if (way.refreshes() > USUAL) == self.every_second {
            self.since_ns = None;
            0
        } else {
            now_ns.saturating_sub(*self.since_ns.get_or_insert(now_ns))
        };
        let short = self.every_second && lasted_ns >= SHORT_NS;
        let long_ns = if self.was_every_second {
            STILL_LONG_NS
        } else {
            LONG_NS
        };
        let wait_ns = self.again.wait_ns / if short { 4 } else { 1 };
        if now_ns.saturating_sub(self.changed_ns) >= wait_ns {
            self.was_every_second = std::mem::take(&mut self.every_second);
            (self.fewer, self.bad) = (false, false);
            self.since_ns = None;
            self.changed_ns = now_ns;
        } else if !self.every_second && lasted_ns >= long_ns {
            self.every_second = true;
            self.since_ns = None;
        } else {
            return false;
        }
        true
    }
}

/// After an image was left out nothing more is for so long, and longer each time that images still wait then.
const CALM_NS: u64 = 500_000_000;
const MAX_CALM_NS: u64 = 64_000_000_000;
/// It did not help if images wait again this soon.
const LASTED_NS: u64 = 1_000_000_000;
/// And that is remembered for so long.
const REMEMBERED_NS: u64 = 120_000_000_000;

/// Images that wait behind each other are a refresh late, and stay so until one is left out. But with a gap macOS takes a
/// refresh longer for some images after it, and then they seem to wait again: leaving out one after the other would never
/// end. Left alone macOS becomes faster by itself.
pub(crate) struct Cushion {
    since_ns: Option<u64>,
    left_out_ns: u64,
    failed_ns: u64,
    calm: Backoff,
}

impl Cushion {
    pub(crate) const fn new() -> Cushion {
        Cushion {
            since_ns: None,
            left_out_ns: 0,
            failed_ns: 0,
            calm: Backoff::new(CALM_NS, MAX_CALM_NS),
        }
    }

    /// Call it at each refresh with whether another image would wait. Whether to leave it out.
    pub(crate) fn is_enough(&mut self, waits: bool, now_ns: u64) -> bool {
        if !waits {
            self.since_ns = None;
            return false;
        }
        let ago = |ns: u64| {
            if ns > 0 {
                now_ns.saturating_sub(ns)
            } else {
                u64::MAX
            }
        };
        let since_ns = *self.since_ns.get_or_insert(now_ns);
        if ago(self.failed_ns) > REMEMBERED_NS {
            self.calm.reset();
            self.failed_ns = 0;
        }
        let patient = self.failed_ns > 0 && ago(since_ns) < self.calm.wait_ns;
        if patient || ago(self.left_out_ns) < self.calm.wait_ns {
            return false;
        }
        if self.left_out_ns > 0 && since_ns.saturating_sub(self.left_out_ns) < LASTED_NS {
            self.failed_ns = now_ns;
            self.calm.failed();
        }
        self.since_ns = None;
        self.left_out_ns = now_ns;
        true
    }
}

/// What is between the display thread and the screen when it wants to draw.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Line {
    /// Images that were handed over and not seen yet.
    pub(crate) on_the_way: usize,
    /// One of them still waits for its turn, so another one would have to wait behind it.
    pub(crate) waits: bool,
    /// The last moment to draw for the next refresh. `None` while the display thread is not called for each.
    pub(crate) latch_ns: Option<u64>,
}

/// Whether an image for the refresh of `latch_ns` would come behind another one. `drawn_for_ns` are the last moments to
/// draw for the refreshes that the images on their way were drawn for, the oldest first, and `seen_ns` is when the one
/// before them was seen. The display's time for a refresh is `ahead_ns` after the last moment to draw for it.
pub(crate) fn waits(
    drawn_for_ns: impl Iterator<Item = u64>,
    mut seen_ns: u64,
    (latch_ns, now_ns): (u64, u64),
    way: &Way,
    period_ns: u64,
    ahead_ns: u64,
) -> bool {
    let way_ns = ahead_ns + u64::from(way.refreshes()) * period_ns;
    // An image that should have been seen by now is seen at the next refresh, if it is not only that it is not told yet.
    let missed = (latch_ns + ahead_ns).saturating_sub(now_ns.saturating_sub(SLACK_NS)) / period_ns;
    let next_ns = latch_ns + ahead_ns - missed * period_ns;
    let mut waits = false;
    for drawn_for_ns in drawn_for_ns {
        // One at each refresh.
        seen_ns = (drawn_for_ns + way_ns)
            .max(seen_ns + period_ns)
            .max(next_ns);
        waits = seen_ns + period_ns / 2 > latch_ns + way_ns;
    }
    waits
}

/// The first moment at or after `now_ns` that is the last one to draw for a refresh.
pub(crate) fn latch_after(latch_ns: u64, now_ns: u64, period_ns: u64) -> u64 {
    latch_ns + now_ns.saturating_sub(latch_ns).div_ceil(period_ns) * period_ns
}

/// The last moment to draw for the refresh that an image drawn at `now_ns` can make. That is a later one than it was meant
/// for if the display thread stood still until there was a drawable.
pub(crate) fn made(latch_ns: u64, now_ns: u64, period_ns: u64, ahead_ns: u64) -> u64 {
    if latch_ns > 0 && now_ns > latch_ns + ahead_ns {
        latch_after(latch_ns, now_ns, period_ns)
    } else {
        latch_ns
    }
}

/// Whether an image drawn at `now_ns` for the refresh of `latch_ns` may still have made the one before.
pub(crate) fn may_be_early(now_ns: u64, latch_ns: u64, period_ns: u64, ahead_ns: u64) -> bool {
    now_ns + period_ns < latch_ns + ahead_ns
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::LATCH_NS;

    #[test]
    fn the_way_follows_what_the_display_does_and_not_what_waits() {
        let mut way = Way::new();
        assert_eq!(way.refreshes(), 1);
        for _ in 0..50 {
            way.seen(2, false);
        }
        assert_eq!(way.refreshes(), 1, "they wait behind each other");
        for _ in 0..20 {
            way.seen(2, true);
            way.seen(2, true);
            way.seen(1, false);
        }
        assert_eq!(way.refreshes(), 1, "late now and then");
        for _ in 0..20 {
            way.seen(2, true);
            way.seen(3, true);
            way.seen(2, true);
        }
        assert_eq!(way.refreshes(), 1, "refreshes are lost");
        for _ in 0..4 {
            assert_eq!(way.refreshes(), 1);
            way.seen(2, true);
        }
        assert_eq!(way.refreshes(), 2);
        way.seen(1, false);
        assert_eq!(way.refreshes(), 1);
        way.seen(0, true);
        assert_eq!(way.refreshes(), 0, "without a compositor");
        for _ in 0..5 {
            way.seen(9, true);
        }
        assert_eq!(way.refreshes(), MAX_WAY);
    }

    #[test]
    fn a_screen_that_does_not_keep_up_gets_two_images_and_is_tried_again() {
        const S: u64 = 1_000_000_000;
        let (mut pace, mut now) = (Pace::new(), 1_000 * S);
        let usual = Way::new();
        let mut long = Way::new();
        for _ in 0..VOTES {
            long.seen(2, true);
        }
        // Refreshes until the number changes. One of `one_of` has no image.
        let mut lasts = |pace: &mut Pace, one_of: u64, way: &Way| {
            let before = pace.on_the_way();
            (1..400 * 120).find(|i| {
                now += S / 120;
                pace.refreshed(1, u64::from(i % one_of == 0), now);
                pace.follow(way, now);
                pace.on_the_way() != before
            })
        };
        assert_eq!(pace.on_the_way(), 3);
        assert_eq!(lasts(&mut pace, 9, &long), None, "late now and then");
        let mut waits = Vec::new();
        for _ in 0..4 {
            let took = lasts(&mut pace, 3, &usual).unwrap();
            assert!((60..=90).contains(&took), "{took}");
            waits.push((lasts(&mut pace, 3, &usual).unwrap() + 60) / 120);
            assert!(!pace.every_second(), "the way is as usual");
        }
        assert_eq!(waits, [4, 8, 16, 32]);
        // Much later, and with a long way.
        assert_eq!(lasts(&mut pace, 9, &long), None);
        assert!(lasts(&mut pace, 3, &long).is_some());
        assert!(!pace.every_second());
        pace.follow(&long, now + S / 10);
        pace.follow(&long, now + S * 6 / 10);
        assert!(pace.every_second());
        pace.follow(&long, now + 4 * S);
        assert_eq!((pace.every_second(), pace.on_the_way()), (false, 3));
        // When that fails and the way is as long as before, it is clear sooner.
        let mut fails = |pace: &mut Pace, after: u64| {
            let start = now + after;
            let failed =
                (1..120).find(|i| pace.refreshed(1, u64::from(i % 3 == 0), start + i * S / 120));
            now = start + failed.unwrap() * S / 120;
            now
        };
        let failed = fails(&mut pace, 4 * S);
        assert_eq!((pace.every_second(), pace.on_the_way()), (false, 2));
        assert!(!pace.follow(&long, failed + S / 120));
        assert!(pace.follow(&long, failed + S * 14 / 120));
        assert!(pace.every_second());
        // If it has become short meanwhile, that ends as always.
        pace.follow(&usual, failed + S / 2);
        assert!(pace.follow(&usual, failed + S * 5 / 2));
        assert_eq!((pace.every_second(), pace.on_the_way()), (false, 3));
        // And long after a try that worked nothing is known any more.
        let failed = fails(&mut pace, 60 * S);
        assert!(!pace.follow(&long, failed + S / 120));
        assert!(!pace.follow(&long, failed + S * 14 / 120));
    }

    #[test]
    fn what_waits_is_made_up_for_at_once_unless_that_does_not_help() {
        const S: u64 = 1_000_000_000;
        let (mut cushion, mut now) = (Cushion::new(), 1_000 * S);
        let mut lasts = |cushion: &mut Cushion, waits: bool, seconds: u64| {
            (0..seconds * 120).find(|_| {
                now += S / 120;
                cushion.is_enough(waits, now)
            })
        };
        for _ in 0..5 {
            assert_eq!(lasts(&mut cushion, false, 2), None);
            assert_eq!(lasts(&mut cushion, true, 1), Some(0));
        }
        // It waits again at once.
        let tries = [1, 2, 4, 8].map(|_| (lasts(&mut cushion, true, 100).unwrap() + 30) / 60);
        assert_eq!(tries, [1, 2, 4, 8]);
        assert_eq!(lasts(&mut cushion, false, 30), None);
        assert!(
            lasts(&mut cushion, true, 100).unwrap() > 200,
            "that is remembered"
        );
        assert_eq!(lasts(&mut cushion, false, 130), None);
        assert_eq!(lasts(&mut cushion, true, 1), Some(0));
    }

    #[test]
    fn an_image_waits_until_the_display_took_it() {
        const P: u64 = 8_333_333;
        let mut way = Way::new();
        const START: u64 = 1_000 * P;
        // Drawn for the refreshes of `images`, after the one before was seen a refresh after `seen`.
        let waits = |images: &[u64], seen: u64, after_ns: u64, way: &Way| {
            let now = START + after_ns;
            let images = images.iter().map(|i| START + i * P);
            let seen = START + (seen + 1) * P + LATCH_NS;
            waits(
                images,
                seen,
                (latch_after(START, now, P), now),
                way,
                P,
                LATCH_NS,
            )
        };
        assert!(!waits(&[], 0, 0, &way));
        assert!(waits(&[1], 0, 1, &way), "for the same refresh");
        assert!(waits(&[1], 0, P, &way), "still");
        assert!(!waits(&[1], 0, P + 1, &way), "it is taken");
        assert!(!waits(&[1], 0, 2 * P, &way));
        assert!(!waits(&[1], 0, 2 * P + LATCH_NS, &way), "seen now");
        // The display did not take it, or not at once. So the next one is taken a refresh later than usual.
        assert!(!waits(&[1], 0, 3 * P, &way), "taken by now");
        assert!(waits(&[1, 2], 0, 3 * P, &way), "taken for this refresh");
        assert!(!waits(&[2], 2, 3 * P + 1, &way));
        for _ in 0..5 {
            way.seen(2, true);
        }
        assert!(!waits(&[1, 2], 0, 3 * P, &way), "all as usual");
        assert!(waits(&[1, 2, 3], 0, 4 * P + LATCH_NS + 2 * SLACK_NS, &way));
        assert_eq!(latch_after(100, 100, 10), 100);
        assert_eq!(latch_after(100, 101, 10), 110);
        assert_eq!(latch_after(100, 90, 10), 100);
    }
}
