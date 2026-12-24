//! How much later than the devices say sound has to be, so that every frame is there in time.
//!
//! What a device reports may be wrong, and a busy Mac runs the callbacks late. Both show in one number: how much
//! sound is left after a buffer of the speaker is filled. It says how much more delay is needed when that runs
//! out, and how much was too much when it never came near to it. So nothing has to be tried at the cost of a gap.

/// What should always be left.
const MARGIN_NS: i64 = 1_000_000;
/// More than this is not late, but gone.
const MAX_RAISE_NS: i64 = 60_000_000;
/// Shortages with less than this between them are one.
const EPISODE_S: f64 = 0.25;
/// Once in this time a shortage is let pass, because a delay for the whole session is worse than that one gap. It
/// is also how long nothing may be short before the delay goes down, so that the two do not take turns.
const MEMORY_S: f64 = 30.0;

pub(super) struct Spare {
    /// Added to the shortest delay.
    raised_ns: i64,
    now_s: f64,
    /// How much is missing since the last sound came.
    missing_ns: i64,
    episode_began_s: f64,
    last_short_s: f64,
    /// This episode came soon after another one.
    again: bool,
    /// The least that was left in this half of [`MEMORY_S`] and in the one before.
    least_ns: [Option<i64>; 2],
    half_ends_s: f64,
}

impl Spare {
    pub(super) fn new() -> Spare {
        Spare {
            raised_ns: 0,
            now_s: 0.0,
            missing_ns: 0,
            episode_began_s: f64::NEG_INFINITY,
            last_short_s: f64::NEG_INFINITY,
            again: false,
            least_ns: [None; 2],
            half_ends_s: MEMORY_S / 2.0,
        }
    }

    pub(super) fn raised_ns(&self) -> i64 {
        self.raised_ns
    }

    /// Call it for every buffer, which lasts `buffer_s`. `left_ns` would be left after it at the shortest delay
    /// with [`raised_ns`](Self::raised_ns), and is negative if that is not enough. `coming`: sound has come since
    /// the last call.
    pub(super) fn see(&mut self, left_ns: i64, coming: bool, buffer_s: f64) {
        self.now_s += buffer_s;
        let raised_ns = self.raised_ns;
        if coming {
            // Only now it is certain that it was late, and did not just end.
            let missing_ns = std::mem::take(&mut self.missing_ns);
            if (1..=MAX_RAISE_NS).contains(&missing_ns) {
                self.short(missing_ns);
            }
        }
        let left_ns = left_ns + self.raised_ns - raised_ns;
        self.missing_ns = self.missing_ns.max(-left_ns);
        let least = &mut self.least_ns[0];
        *least = Some(least.map_or(left_ns, |least| least.min(left_ns)));
        if self.now_s >= self.half_ends_s {
            self.lower();
            self.half_ends_s = self.now_s + MEMORY_S / 2.0;
        }
    }

    fn short(&mut self, missing_ns: i64) {
        if self.now_s - self.last_short_s > EPISODE_S {
            self.again = self.now_s - self.last_short_s < MEMORY_S;
            self.episode_began_s = self.now_s;
        }
        self.last_short_s = self.now_s;
        // One that does not end is not a spike.
        if self.again || self.now_s - self.episode_began_s > EPISODE_S {
            self.raised_ns = (self.raised_ns + missing_ns + MARGIN_NS).min(MAX_RAISE_NS);
        }
    }

    /// Takes back what nothing needed for the whole of [`MEMORY_S`].
    fn lower(&mut self) {
        let mut by_ns = 0;
        if let [Some(a), Some(b)] = self.least_ns {
            by_ns = (a.min(b) - MARGIN_NS).clamp(0, self.raised_ns);
        }
        // Each change is a short fade, so not for next to nothing.
        if by_ns < MARGIN_NS / 2 {
            by_ns = 0;
        }
        self.raised_ns -= by_ns;
        self.least_ns = [None, self.least_ns[0].map(|least| least - by_ns)];
    }
}
