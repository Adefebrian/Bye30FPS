//! Which threads of this app use the processor. Only for measuring: it asks the kernel about this process itself, once in a while,
//! which needs no permission.

use std::cell::Cell;
use std::collections::HashMap;
use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, PoisonError};
use std::time::Instant;

/// Threads that have no name of their own, by number: those that a queue of ours borrows from the system.
static KNOWN: Mutex<Vec<(u64, &'static str)>> = Mutex::new(Vec::new());
/// What the look at captured frames and all that follows it on the capture's thread took, in nanoseconds. The rest of that
/// thread is AVFoundation's.
static CAPTURED_NS: AtomicU64 = AtomicU64::new(0);

/// Of the threads, so many are told one by one.
const TOLD: usize = 10;

const THREAD_BASIC_INFO: u32 = 3;
const THREAD_IDENTIFIER_INFO: u32 = 4;
const THREAD_EXTENDED_INFO: u32 = 5;
const CLOCK_THREAD_CPUTIME_ID: u32 = 16;
const CLOCK_PROCESS_CPUTIME_ID: u32 = 12;

unsafe extern "C" {
    static mach_task_self_: u32;
    fn task_threads(task: u32, list: *mut *mut u32, count: *mut u32) -> i32;
    fn thread_info(thread: u32, flavor: u32, info: *mut u32, count: *mut u32) -> i32;
    fn mach_port_deallocate(task: u32, name: u32) -> i32;
    fn mach_vm_deallocate(task: u32, address: u64, size: u64) -> i32;
    fn pthread_threadid_np(thread: *const std::ffi::c_void, id: *mut u64) -> i32;
    fn pthread_main_np() -> i32;
    safe fn clock_gettime_nsec_np(clock: u32) -> u64;
}

/// Gives this thread a name in what [`Threads`] tells.
fn this_is(name: &'static str) {
    thread_local!(static SAID: Cell<bool> = const { Cell::new(false) });
    if SAID.replace(true) {
        return;
    }
    let mut id = 0;
    // SAFETY: without a thread it is about this one, and it writes one number.
    unsafe { pthread_threadid_np(std::ptr::null(), &mut id) };
    let mut known = KNOWN.lock().unwrap_or_else(PoisonError::into_inner);
    known.push((id, name));
}

/// Counts what `f` takes on the thread of the capture.
pub(crate) fn capturing<R>(f: impl FnOnce() -> R) -> R {
    this_is("capture");
    let now = || clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
    let before = now();
    let result = f();
    CAPTURED_NS.fetch_add(now() - before, Relaxed);
    result
}

struct Thread {
    id: u64,
    name: String,
    /// What it has used since it began, in microseconds.
    used_us: u64,
}

fn threads() -> Vec<Thread> {
    let (mut list, mut count) = (std::ptr::null_mut(), 0);
    // SAFETY: valid places for the results. The list and the rights in it are ours, and are given back below.
    let ports = unsafe {
        if task_threads(mach_task_self_, &mut list, &mut count) != 0 {
            return Vec::new();
        }
        std::slice::from_raw_parts(list, count as usize)
    };
    let known = KNOWN.lock().unwrap_or_else(PoisonError::into_inner);
    let read = |port: u32| {
        let ask = |flavor: u32| {
            let mut info = [0_u32; 32];
            let mut count = info.len() as u32;
            // SAFETY: the kernel writes at most `count` words.
            let done = unsafe { thread_info(port, flavor, info.as_mut_ptr(), &mut count) };
            (done == 0).then_some(info)
        };
        let (basic, number, more) = (
            ask(THREAD_BASIC_INFO)?,
            ask(THREAD_IDENTIFIER_INFO)?,
            ask(THREAD_EXTENDED_INFO)?,
        );
        // Seconds and microseconds, as user and in the kernel.
        let time = |at: usize| u64::from(basic[at]) * 1_000_000 + u64::from(basic[at + 1]);
        let id = u64::from(number[0]) | u64::from(number[1]) << 32;
        let name: Vec<u8> = more[12..28].iter().flat_map(|w| w.to_ne_bytes()).collect();
        let name = name.split(|byte| *byte == 0).next().unwrap_or_default();
        let known = known.iter().rev().find(|(known, _)| *known == id);
        let name = match (known, name) {
            (Some((_, name)), _) => (*name).to_owned(),
            // The priority tells whose it may be: 47 is that of the interface and of the capture, 31 is usual.
            (None, []) => format!("unnamed at priority {}", more[9]),
            (None, name) => String::from_utf8_lossy(name).into_owned(),
        };
        Some(Thread {
            id,
            name,
            used_us: time(0) + time(2),
        })
    };
    let threads = ports.iter().filter_map(|port| read(*port)).collect();
    // SAFETY: see above. Nothing uses them after this.
    unsafe {
        for port in ports {
            mach_port_deallocate(mach_task_self_, *port);
        }
        mach_vm_deallocate(mach_task_self_, list as u64, u64::from(count) * 4);
    }
    threads
}

/// Tells how much of a core each thread has used from one look to the next.
pub struct Threads {
    looked: Instant,
    used_us: HashMap<u64, u64>,
    all_ns: u64,
    captured_ns: u64,
}

impl Default for Threads {
    fn default() -> Threads {
        let mut threads = Threads {
            looked: Instant::now(),
            used_us: HashMap::new(),
            all_ns: 0,
            captured_ns: 0,
        };
        threads.look();
        threads
    }
}

impl Threads {
    /// In percent of a core since the last look, the busiest first.
    pub fn look(&mut self) -> String {
        let Shares { all, ours, threads } = self.shares();
        let mut text = format!("threads {all:.1} %");
        for (share, name) in threads
            .iter()
            .take(TOLD)
            .filter(|(share, _)| *share >= 0.05)
        {
            _ = write!(text, ", {name} {share:.1}");
            if name == "capture" {
                _ = write!(text, " (ours {ours:.1})");
            }
        }
        // Those that ended in between, and all that are too idle to be told.
        let told: f64 = threads.iter().take(TOLD).map(|(share, _)| share).sum();
        _ = write!(text, ", others {:.1}", (all - told).max(0.0));
        text
    }

    fn shares(&mut self) -> Shares {
        // SAFETY: it only returns a number.
        if unsafe { pthread_main_np() } != 0 {
            this_is("main");
        }
        let all_ns = clock_gettime_nsec_np(CLOCK_PROCESS_CPUTIME_ID);
        let (now, seen) = (Instant::now(), threads());
        let captured_ns = CAPTURED_NS.load(Relaxed);
        let passed_ns = (now - self.looked).as_secs_f64() * 1e9;
        let share = |now_ns: u64, before_ns: u64| {
            100.0 * now_ns.saturating_sub(before_ns) as f64 / passed_ns.max(1.0)
        };
        let used_us: HashMap<_, _> = seen.iter().map(|t| (t.id, t.used_us)).collect();
        let mut threads: Vec<_> = seen
            .into_iter()
            .map(|thread| {
                let before = self.used_us.get(&thread.id).copied().unwrap_or_default();
                (share(thread.used_us * 1000, before * 1000), thread.name)
            })
            .collect();
        threads.sort_by(|a, b| b.0.total_cmp(&a.0));
        let shares = Shares {
            all: share(all_ns, self.all_ns),
            ours: share(captured_ns, self.captured_ns),
            threads,
        };
        *self = Threads {
            looked: now,
            used_us,
            all_ns,
            captured_ns,
        };
        shares
    }
}

/// In percent of a core.
struct Shares {
    all: f64,
    /// Of the capture's thread, see [`capturing`].
    ours: f64,
    /// The busiest first.
    threads: Vec<(f64, String)>,
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    fn work(ms: u64) {
        let begun = Instant::now();
        while begun.elapsed() < Duration::from_millis(ms) {
            std::hint::spin_loop();
        }
    }

    #[test]
    fn a_busy_thread_is_told_by_its_name() {
        let mut threads = Threads::default();
        let named = |name: &str, ms| {
            let thread = std::thread::Builder::new().name(name.to_owned());
            // It has to be there still when it is looked at.
            let (done, end) = std::sync::mpsc::channel::<()>();
            let thread = thread.spawn(move || {
                match ms {
                    0 => capturing(|| work(60)),
                    ms => work(ms),
                }
                _ = end.recv();
            });
            (done, thread.unwrap())
        };
        let begun = [
            named("b30-busy", 120),
            named("b30-idle", 1),
            named("b30-lent", 0),
        ];
        std::thread::sleep(Duration::from_millis(250));
        let shares = threads.shares();
        let used = |shares: &Shares, name: &str| {
            let mut all = shares.threads.iter();
            all.find(|(_, other)| other == name)
                .map(|(share, _)| *share)
        };
        let (busy, idle) = (used(&shares, "b30-busy"), used(&shares, "b30-idle"));
        assert!(busy > idle && idle.is_some(), "{busy:?} {idle:?}");
        // Other tests may run beside this one, so there may be more in all.
        assert!(shares.all >= busy.unwrap() * 0.9 && shares.ours > 1.0);
        assert!(used(&shares, "capture").is_some());
        assert_eq!(used(&shares, "b30-lent"), None, "it has a name here");
        for (done, thread) in begun {
            drop(done);
            thread.join().unwrap();
        }
        // The kernel may take a moment longer to end a thread than `join`.
        let gone = (0..200).any(|_| {
            std::thread::sleep(Duration::from_millis(5));
            used(&threads.shares(), "b30-busy").is_none()
        });
        assert!(gone);
        assert!(threads.look().starts_with("threads "));
    }
}
