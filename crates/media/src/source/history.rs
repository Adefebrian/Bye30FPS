//! What a device did in each of its modes since it was plugged in.

use b30_core::source_state::LASTING_NS;

use crate::modes::CaptureMode;

/// Stalls further apart than this have nothing to do with each other.
const WINDOW_NS: u64 = 300_000_000_000;
/// How many stalls within that time a mode may have before it counts as failed, and how many of those may
/// come within `LASTING_NS` of the first picture.
const MAX_STALLS: usize = 2;
const MAX_SHORT: usize = 1;
/// When a failed mode may be tried again, and how often it may fail before that ends.
const SECOND_CHANCE_NS: u64 = 300_000_000_000;
const MAX_FAILURES: u32 = 2;

struct Stall {
    at_ns: u64,
    lasted_ns: u64,
}

struct Record {
    mode: CaptureMode,
    stalls: Vec<Stall>,
    longest_ns: u64,
    /// Since when it counts as failed.
    failed_ns: Option<u64>,
    failures: u32,
    refused: bool,
}

impl Record {
    fn fail(&mut self, now_ns: u64) {
        if self.failed_ns.is_none() {
            self.failed_ns = Some(now_ns);
            self.failures += 1;
        }
    }

    fn stalls_too_often(&self) -> bool {
        let Some(newest) = self.stalls.last() else {
            return false;
        };
        let recent = || {
            let stalls = self.stalls.iter();
            stalls.filter(|s| newest.at_ns.saturating_sub(s.at_ns) < WINDOW_NS)
        };
        let short = recent().filter(|s| s.lasted_ns < LASTING_NS).count();
        recent().count() > MAX_STALLS || short > MAX_SHORT
    }
}

#[derive(Default)]
pub(super) struct History {
    records: Vec<Record>,
    /// The mode of the stall that was noted last, and whether it failed by that, until it is known whether the
    /// mode was to blame.
    doubtful: Option<(CaptureMode, bool)>,
}

impl History {
    fn record(&mut self, mode: &CaptureMode) -> &mut Record {
        let at = self.records.iter().position(|r| r.mode.is_same(mode));
        let at = at.unwrap_or_else(|| {
            self.records.push(Record {
                mode: *mode,
                stalls: Vec::new(),
                longest_ns: 0,
                failed_ns: None,
                failures: 0,
                refused: false,
            });
            self.records.len() - 1
        });
        &mut self.records[at]
    }

    fn known(&self, mode: &CaptureMode) -> Option<&Record> {
        self.records.iter().find(|r| r.mode.is_same(mode))
    }

    /// The picture ended at `at_ns` in silence, after `lasted_ns`.
    pub fn stalled(&mut self, mode: &CaptureMode, at_ns: u64, lasted_ns: u64) {
        let record = self.record(mode);
        record.stalls.push(Stall { at_ns, lasted_ns });
        // Older ones never count again.
        let extra = record.stalls.len().saturating_sub(MAX_STALLS + 1);
        record.stalls.drain(..extra);
        record.longest_ns = record.longest_ns.max(lasted_ns);
        let fails = record.failed_ns.is_none() && record.stalls_too_often();
        if fails {
            record.fail(at_ns);
        }
        self.doubtful = Some((*mode, fails));
    }

    /// Opening again brought no picture either, so the console went off and the mode was not to blame.
    pub fn no_picture(&mut self) {
        if let Some((mode, failed)) = self.doubtful.take() {
            let record = self.record(&mode);
            record.stalls.pop();
            if failed {
                record.failed_ns = None;
                record.failures -= 1;
            }
        }
    }

    /// Another mode proved better than this one.
    pub fn failed(&mut self, mode: &CaptureMode, now_ns: u64) {
        self.record(mode).fail(now_ns);
    }

    /// The same, but it gets no second chance until it is plugged in again.
    pub fn failed_for_good(&mut self, mode: &CaptureMode, now_ns: u64) {
        let record = self.record(mode);
        record.fail(now_ns);
        record.failures = MAX_FAILURES;
    }

    /// Lets a failed mode count as good again if its time has come. Returns whether it did.
    pub fn second_chance(&mut self, mode: &CaptureMode, now_ns: u64) -> bool {
        let record = self.record(mode);
        let due = record.failures < MAX_FAILURES
            && record
                .failed_ns
                .is_some_and(|since| now_ns.saturating_sub(since) >= SECOND_CHANCE_NS);
        if due {
            record.failed_ns = None;
            record.refused = false;
            record.stalls.clear();
        }
        due
    }

    /// Whether the mode had pictures that did not last.
    pub fn has_failed(&self, mode: &CaptureMode) -> bool {
        self.known(mode).is_some_and(|r| r.failed_ns.is_some())
    }

    /// The device ran in another mode than this one when asked for it.
    pub fn refused(&mut self, mode: &CaptureMode) {
        self.record(mode).refused = true;
    }

    pub fn has_refused(&self, mode: &CaptureMode) -> bool {
        self.known(mode).is_some_and(|r| r.refused)
    }

    pub fn any_refused(&self) -> bool {
        self.records.iter().any(|r| r.refused)
    }

    pub fn forgive_refusals(&mut self) {
        for record in &mut self.records {
            record.refused = false;
        }
    }

    /// The failed mode whose picture lasted longest.
    pub fn least_bad(&self) -> Option<CaptureMode> {
        let failed = self.records.iter().filter(|r| r.failed_ns.is_some());
        failed.max_by_key(|r| r.longest_ns).map(|r| r.mode)
    }
}
