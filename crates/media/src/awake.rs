//! Keeps one core of the processor awake while work for the Neural Engine is out.
//!
//! Apple's frame processors run on the Neural Engine, and so do networks of our own. If all performance cores sleep when it is given
//! work, it runs at less than half of its speed for the first 12 ms, which is most of the work there is: an image took 12.4 ms
//! instead of 8.4 and the motion 5.7 instead of 2.8. One core that is awake from the hand-over to the answer prevents that. A quarter
//! of that time is not enough, and neither is a core for efficiency.
//!
//! There is one thread for the whole app, however many engines there are, and it sleeps while nothing is out. Frames that are shown
//! without delay and as they are give the engine nothing to do, so then it never wakes.

use std::sync::atomic::{AtomicU64, Ordering::*};
use std::sync::{Condvar, Mutex, MutexGuard, Once, PoisonError};
use std::time::Duration;

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::AnyObject;
use objc2::{class, msg_send};
use objc2_foundation::{NSArray, NSDictionary, NSNumber, NSString, ns_string};

use crate::capture::now_ns;
use crate::display::raise_priority;

static AWAKE: Awake = Awake::new(Supply::now);

/// To be taken when work is handed to the Neural Engine, and dropped at its answer.
#[must_use]
pub(crate) fn hold() -> Hold {
    AWAKE.hold()
}

/// For measuring: `false` lets it sleep, whatever is out.
pub fn keep_awake(yes: bool) {
    AWAKE.change(|out| out.off = !yes);
}

/// For how long a core has been kept awake since the start.
pub fn kept_awake() -> Duration {
    Duration::from_nanos(AWAKE.spent_ns.load(Relaxed))
}

/// See [`hold`].
#[derive(Debug)]
pub(crate) struct Hold {
    awake: &'static Awake,
    piece: u64,
}

impl Drop for Hold {
    fn drop(&mut self) {
        self.awake.change(|out| out.end(self.piece));
    }
}

#[derive(Debug)]
struct Awake {
    out: Mutex<Out>,
    changed: Condvar,
    /// How often `out` was changed, for the thread while it holds no lock.
    changes: AtomicU64,
    thread: Once,
    spent_ns: AtomicU64,
    supply: fn() -> Supply,
}

impl Awake {
    const fn new(supply: fn() -> Supply) -> Awake {
        Awake {
            out: Mutex::new(Out::new()),
            changed: Condvar::new(),
            changes: AtomicU64::new(0),
            thread: Once::new(),
            spent_ns: AtomicU64::new(0),
            supply,
        }
    }

    fn hold(&'static self) -> Hold {
        self.thread.call_once(|| {
            let thread = std::thread::Builder::new().name("bye30fps.awake".to_owned());
            // Without it everything works as well, only more slowly.
            _ = thread.spawn(|| self.run());
        });
        let piece = self.change(|out| out.begin(now_ns()));
        Hold { awake: self, piece }
    }

    fn out(&self) -> MutexGuard<'_, Out> {
        self.out.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn change<R>(&self, change: impl FnOnce(&mut Out) -> R) -> R {
        let mut out = self.out();
        let result = change(&mut out);
        self.changes.fetch_add(1, Release);
        drop(out);
        self.changed.notify_one();
        result
    }

    fn run(&self) {
        // Otherwise it may be given a core for efficiency.
        raise_priority();
        let mut out = self.out();
        loop {
            let now = now_ns();
            match out.step(now) {
                Step::Sleep => {
                    let woken = self.changed.wait(out);
                    out = woken.unwrap_or_else(PoisonError::into_inner);
                }
                Step::Look => {
                    drop(out);
                    let supply = (self.supply)();
                    out = self.out();
                    out.saw(supply, now);
                }
                Step::Awake(until) => {
                    let seen = self.changes.load(Acquire);
                    drop(out);
                    let mut at = now;
                    while at < until && self.changes.load(Acquire) == seen {
                        for _ in 0..50 {
                            std::hint::spin_loop();
                        }
                        at = now_ns();
                    }
                    self.spent_ns.fetch_add(at - now, Relaxed);
                    out = self.out();
                }
            }
        }
    }
}

/// What is out, and whether a core is to stay awake for it. Knows no clock and no thread.
#[derive(Debug)]
struct Out {
    /// Number of each piece of work, and when it was handed over.
    pieces: Vec<(u64, u64)>,
    /// How many there have been.
    count: u64,
    /// For measuring.
    off: bool,
    supply: Supply,
    /// When that was looked at.
    looked: Option<u64>,
}

/// What the thread does next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    /// Until something changes.
    Sleep,
    /// To see what the Mac has to give, see [`Out::saw`].
    Look,
    /// Until this moment, or until something changes.
    Awake(u64),
}

impl Out {
    /// No piece takes this long and is still of use. Apple's sessions do not answer for seconds at times.
    const LIMIT_NS: u64 = 50_000_000;
    /// The supply changes slowly.
    const LOOK_NS: u64 = 5_000_000_000;

    const fn new() -> Out {
        Out {
            pieces: Vec::new(),
            count: 0,
            off: false,
            supply: Supply::FULL,
            looked: None,
        }
    }

    /// Something was handed over. Returns its number for [`Out::end`].
    fn begin(&mut self, now: u64) -> u64 {
        self.count += 1;
        self.pieces.push((self.count, now));
        self.count
    }

    /// There is an answer to it.
    fn end(&mut self, piece: u64) {
        self.pieces.retain(|(number, _)| *number != piece);
    }

    fn saw(&mut self, supply: Supply, now: u64) {
        (self.supply, self.looked) = (supply, Some(now));
    }

    fn step(&self, now: u64) -> Step {
        let latest = self.pieces.iter().map(|(_, since)| since).max();
        let until = latest.map_or(0, |since| since + Self::LIMIT_NS);
        let is_out = now < until;
        if self.off {
            return Step::Sleep;
        }
        // Rather in a pause, because that takes a moment.
        let old = Self::LOOK_NS * if is_out { 2 } else { 1 };
        if self.looked.is_none_or(|at| now >= at + old) {
            return Step::Look;
        }
        if is_out && self.supply.is_enough() {
            Step::Awake(until)
        } else {
            Step::Sleep
        }
    }
}

/// What the Mac has to give.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Supply {
    /// In percent, while it runs on its battery.
    battery: Option<u8>,
    /// As macOS counts it: 0 is usual, 1 fair, 2 serious, 3 critical.
    heat: u8,
}

impl Supply {
    const FULL: Supply = Supply {
        battery: None,
        heat: 0,
    };

    fn is_enough(self) -> bool {
        self.battery.is_none_or(|percent| percent >= 20) && self.heat < 2
    }

    fn now() -> Supply {
        autoreleasepool(|_| Supply {
            battery: battery(),
            heat: heat(),
        })
    }
}

#[link(name = "IOKit", kind = "framework")]
unsafe extern "C" {
    fn IOPSCopyPowerSourcesInfo() -> *mut AnyObject;
    fn IOPSCopyPowerSourcesList(info: &AnyObject) -> *mut AnyObject;
    fn IOPSGetPowerSourceDescription(info: &AnyObject, source: &AnyObject) -> *mut AnyObject;
}

/// In percent, while the Mac runs on it.
fn battery() -> Option<u8> {
    // SAFETY: the caller owns what the first two return. The rest belongs to `info`, and the retain keeps it.
    let sources: Vec<Retained<AnyObject>> = unsafe {
        let info = Retained::from_raw(IOPSCopyPowerSourcesInfo())?;
        let list = Retained::from_raw(IOPSCopyPowerSourcesList(&info))?;
        let list = list.downcast::<NSArray>().ok()?;
        let about = |source: Retained<AnyObject>| {
            Retained::retain(IOPSGetPowerSourceDescription(&info, &source))
        };
        list.iter().filter_map(about).collect()
    };
    sources.into_iter().find_map(|source| {
        let source = source.downcast::<NSDictionary>().ok()?;
        // SAFETY: the keys of these are strings.
        let source = unsafe { source.cast_unchecked::<NSString, AnyObject>() };
        let state = source.objectForKey(ns_string!("Power Source State"))?;
        let state = state.downcast::<NSString>().ok()?;
        let percent = source.objectForKey(ns_string!("Current Capacity"))?;
        let percent = percent.downcast::<NSNumber>().ok()?;
        (&*state == ns_string!("Battery Power")).then(|| percent.as_u32().min(100) as u8)
    })
}

fn heat() -> u8 {
    // SAFETY: both exist in every macOS that this runs on, and take nothing. The state is a number.
    let state: isize = unsafe {
        let process: Retained<AnyObject> = msg_send![class!(NSProcessInfo), processInfo];
        msg_send![&process, thermalState]
    };
    state.clamp(0, 3) as u8
}

#[cfg(test)]
mod tests {
    use std::process::Command;
    use std::time::Instant;

    use super::*;

    const MS: u64 = 1_000_000;

    /// One that has looked at its supply.
    fn out() -> Out {
        let mut out = Out::new();
        out.saw(Supply::FULL, 0);
        out
    }

    fn is_awake(out: &Out, ms: u64) -> bool {
        matches!(out.step(ms * MS), Step::Awake(_))
    }

    #[test]
    fn a_core_is_awake_from_the_hand_over_to_the_answer() {
        let mut out = out();
        assert!(!is_awake(&out, 0));
        let motion = out.begin(10 * MS);
        assert!(is_awake(&out, 10));
        assert!(is_awake(&out, 18));
        out.end(motion);
        assert_eq!(out.step(18 * MS), Step::Sleep);
        let image = out.begin(19 * MS);
        assert!(is_awake(&out, 27));
        out.end(image);
        assert_eq!(out.step(27 * MS), Step::Sleep);
    }

    #[test]
    fn it_stays_awake_until_the_last_of_several_answers() {
        let mut out = out();
        let pair = out.begin(0);
        let network = out.begin(3 * MS);
        out.end(pair);
        assert!(is_awake(&out, 9));
        let next = out.begin(9 * MS);
        out.end(network);
        assert!(is_awake(&out, 12));
        out.end(next);
        assert!(!is_awake(&out, 12));
        // Once more, or one that there never was: nothing happens.
        out.end(next);
        out.end(77);
        assert!(!is_awake(&out, 13));
    }

    #[test]
    fn work_without_an_answer_keeps_it_awake_no_longer_than_any_other_takes() {
        let mut out = out();
        let lost = out.begin(0);
        assert_eq!(out.step(20 * MS), Step::Awake(50 * MS));
        assert_eq!(out.step(50 * MS), Step::Sleep);
        // It does not count for those after it either.
        let next = out.begin(100 * MS);
        assert_eq!(out.step(100 * MS), Step::Awake(150 * MS));
        out.end(next);
        assert_eq!(out.step(110 * MS), Step::Sleep);
        out.end(lost);
        assert!(out.pieces.is_empty());
    }

    #[test]
    fn it_sleeps_while_it_is_switched_off() {
        let mut out = out();
        out.begin(0);
        assert!(is_awake(&out, 2));
        out.off = true;
        assert!(!is_awake(&out, 3));
        out.off = false;
        assert!(is_awake(&out, 4));
    }

    #[test]
    fn a_weak_battery_and_heat_matter_more() {
        let supply = |battery, heat| Supply { battery, heat };
        for (supply, enough) in [
            (supply(None, 0), true),
            (supply(None, 1), true),
            (supply(None, 2), false),
            (supply(None, 3), false),
            (supply(Some(100), 0), true),
            (supply(Some(20), 1), true),
            (supply(Some(19), 0), false),
            (supply(Some(0), 0), false),
            (supply(Some(80), 2), false),
        ] {
            let mut out = Out::new();
            out.begin(0);
            out.saw(supply, 0);
            assert_eq!(is_awake(&out, 1), enough, "{supply:?}");
        }
    }

    #[test]
    fn the_supply_is_looked_at_before_the_first_work_and_then_in_pauses() {
        let mut out = Out::new();
        let first = out.begin(0);
        assert_eq!(out.step(0), Step::Look);
        let empty = Supply {
            battery: Some(3),
            heat: 0,
        };
        out.saw(empty, 0);
        assert_eq!(out.step(0), Step::Sleep);
        out.end(first);
        assert_eq!(out.step(4999 * MS), Step::Sleep);
        // Not while something is out, if there is a pause soon.
        let next = out.begin(5001 * MS);
        assert_eq!(out.step(5001 * MS), Step::Sleep);
        out.end(next);
        assert_eq!(out.step(5010 * MS), Step::Look);
        // The charger is in.
        out.saw(Supply::FULL, 5010 * MS);
        assert_eq!(out.step(5010 * MS), Step::Sleep);
        out.begin(15_000 * MS);
        assert_eq!(out.step(15_000 * MS), Step::Awake(15_050 * MS));
        // There was no pause for long.
        assert_eq!(out.step(15_010 * MS), Step::Look);
        // In vain while it is off anyway.
        out.off = true;
        assert_eq!(out.step(15_010 * MS), Step::Sleep);
    }

    /// What `pmset` tells is the same for everybody.
    #[test]
    fn the_supply_of_this_mac_is_what_it_says() {
        let said = Command::new("pmset").args(["-g", "batt"]).output().unwrap();
        let said = String::from_utf8(said.stdout).unwrap();
        let supply = Supply::now();
        let on_battery = said.contains("'Battery Power'");
        assert_eq!(supply.battery.is_some(), on_battery, "{said}");
        if let Some(battery) = supply.battery {
            let percent = said.split('%').next().unwrap();
            let percent = percent.rsplit(char::is_whitespace).next().unwrap();
            let percent: u8 = percent.parse().unwrap();
            assert!(battery.abs_diff(percent) <= 1, "{battery} and {percent}");
        }
        assert!(supply.heat <= 3);
    }

    fn one(supply: fn() -> Supply) -> &'static Awake {
        Box::leak(Box::new(Awake::new(supply)))
    }

    fn spent(awake: &Awake) -> Duration {
        Duration::from_nanos(awake.spent_ns.load(Relaxed))
    }

    #[test]
    fn it_works_while_something_is_out_and_sleeps_after_that() {
        let awake = one(|| Supply::FULL);
        let mut whole = Duration::ZERO;
        for _ in 0..5 {
            let work = awake.hold();
            let from = Instant::now();
            std::thread::sleep(Duration::from_millis(10));
            drop(work);
            whole += from.elapsed();
            std::thread::sleep(Duration::from_millis(10));
        }
        let spent_now = spent(awake);
        // Other programs may have all cores for a moment.
        assert!(spent_now > whole / 3, "{spent_now:?} of {whole:?}");
        assert!(spent_now < whole * 5 / 4, "{spent_now:?} of {whole:?}");
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(spent(awake), spent_now);
    }

    #[test]
    fn it_does_nothing_on_a_weak_battery() {
        let awake = one(|| Supply {
            battery: Some(10),
            heat: 0,
        });
        let work = awake.hold();
        std::thread::sleep(Duration::from_millis(20));
        drop(work);
        assert_eq!(spent(awake), Duration::ZERO);
    }

    #[test]
    fn several_engines_have_one_thread() {
        let awake = one(|| Supply::FULL);
        let from = Instant::now();
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..5 {
                        let _work = awake.hold();
                        std::thread::sleep(Duration::from_millis(4));
                    }
                });
            }
        });
        // Two threads would have spent up to twice as much.
        assert!(spent(awake) <= from.elapsed());
        assert!(awake.out().pieces.is_empty());
    }
}
