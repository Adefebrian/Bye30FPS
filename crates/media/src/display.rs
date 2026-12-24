//! A thread that does nothing but put images on the display. It runs when woken, and once per refresh of the
//! display when asked to.
//!
//! `CAMetalDisplayLink` is not used although it is made for this, because it is slower. From arrival to the
//! display it took 20.5 ms (p50) and 24.3 ms (p95) at best, which is with the newest frame taken just before its
//! `targetTimestamp`, not when it calls. A `CADisplayLink` used in the same way took 15.1 and 18.3 ms, and
//! drawing on arrival 11 to 12.5 and 16.7 to 21.9 ms. All through the compositor, with macOS 27.3 on an M4 Pro at
//! 120 Hz. Nobody has measured them with the image going straight to the display.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc::channel;
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{JoinHandle, Thread};
use std::time::Duration;

use objc2::rc::{Allocated, Retained, autoreleasepool};
use objc2::runtime::{AnyObject, Sel};
use objc2::{AnyThread, DefinedClass, define_class, msg_send, sel};
use objc2_core_foundation::{
    CFRetained, CFRunLoop, CFRunLoopSource, CFRunLoopSourceContext, kCFRunLoopDefaultMode,
};
use objc2_foundation::{NSDefaultRunLoopMode, NSObject, NSRunLoop};
use objc2_quartz_core::{CADisplayLink, CAFrameRateRange};

use crate::capture::now_ns;
use crate::{MediaError, guard};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Event {
    /// By [`Waker::wake`].
    Woken,
    /// The display refreshes. `next_ns` is the link's `targetTimestamp`, before which the next image has to be
    /// handed over. It is seen about 7 ms after that at 120 Hz.
    Refresh { next_ns: u64 },
}

/// Returns whether to come back at every refresh, until it returns otherwise.
type OnEvent = Box<dyn FnMut(Event) -> bool + Send>;

struct Shared {
    /// Only locked on the display thread, so nobody waits.
    on_event: Mutex<OnEvent>,
    /// A link that the display thread has not taken over yet.
    new_link: Mutex<Option<Link>>,
    stop: AtomicBool,
}

impl Shared {
    fn handle(&self, event: Event) -> bool {
        let result = guard(|| {
            let mut on_event = self.on_event.lock().unwrap_or_else(PoisonError::into_inner);
            autoreleasepool(|_| on_event(event))
        });
        // After a panic the next refresh asks again: if this paused the link, nobody might wake the thread.
        result.unwrap_or(true)
    }
}

/// Dropping it ends the thread.
pub(crate) struct DisplayLoop {
    shared: Arc<Shared>,
    waker: Waker,
    thread: Option<JoinHandle<()>>,
}

/// Wakes the display thread. Never blocks.
#[derive(Clone)]
pub(crate) struct Waker {
    run_loop: CFRetained<CFRunLoop>,
    source: CFRetained<CFRunLoopSource>,
    thread: Thread,
}

// SAFETY: signalling a source, and waking a run loop, are what CoreFoundation makes thread-safe for this very
// purpose. Nothing else is done with them here.
unsafe impl Send for Waker {}
// SAFETY: as above.
unsafe impl Sync for Waker {}

impl Waker {
    pub(crate) fn wake(&self) {
        // A signal stays until the loop has handled it, so none is lost.
        self.source.signal();
        self.run_loop.wake_up();
        // It may be in `wait_until`.
        self.thread.unpark();
    }
}

unsafe extern "C-unwind" fn leave_run_loop(_: *mut c_void) {
    if let Some(run_loop) = CFRunLoop::current() {
        run_loop.stop();
    }
}

impl Waker {
    fn for_this_thread() -> Option<Waker> {
        let mut context = CFRunLoopSourceContext {
            version: 0,
            info: std::ptr::null_mut(),
            retain: None,
            release: None,
            copyDescription: None,
            equal: None,
            hash: None,
            schedule: None,
            cancel: None,
            perform: Some(leave_run_loop),
        };
        // SAFETY: the context is valid and copied by the call; it has no info to keep alive.
        let source = unsafe { CFRunLoopSource::new(None, 0, &mut context) }?;
        let run_loop = CFRunLoop::current()?;
        // SAFETY: a constant that CoreFoundation defines.
        run_loop.add_source(Some(&source), unsafe { kCFRunLoopDefaultMode });
        Some(Waker {
            run_loop,
            source,
            thread: std::thread::current(),
        })
    }
}

/// A display link, on its way to the display thread or in use there. It keeps its target alive.
struct Link(Retained<CADisplayLink>);
// SAFETY: it is made on the main thread, handed over once, and then only used on the display thread.
unsafe impl Send for Link {}

impl Drop for Link {
    fn drop(&mut self) {
        // It holds its target, which holds what this thread works with.
        self.0.invalidate();
    }
}

impl DisplayLoop {
    pub(crate) fn start(on_event: OnEvent) -> Result<DisplayLoop, MediaError> {
        let shared = Arc::new(Shared {
            on_event: Mutex::new(on_event),
            new_link: Mutex::new(None),
            stop: AtomicBool::new(false),
        });
        let (started, start) = channel();
        let of_thread = shared.clone();
        let thread = std::thread::Builder::new()
            .name("bye30fps.display".to_owned())
            .spawn(move || {
                if !run_in_real_time() {
                    raise_priority();
                }
                if let Some(waker) = Waker::for_this_thread()
                    && started.send(waker).is_ok()
                {
                    run(&of_thread);
                }
            })
            .map_err(|_| MediaError::Create("display thread"))?;
        let waker = start
            .recv()
            .map_err(|_| MediaError::Create("display run loop"))?;
        Ok(DisplayLoop {
            shared,
            waker,
            thread: Some(thread),
        })
    }

    pub(crate) fn waker(&self) -> Waker {
        self.waker.clone()
    }

    /// Takes refreshes from the link that `make` creates for this target and selector. It replaces an earlier
    /// one.
    pub(crate) fn follow(&self, make: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>) {
        let target = Target::new(self.shared.clone());
        let link = make(&target, sel!(refresh:));
        link.setPaused(true);
        // A display with a lower maximum runs at that.
        link.setPreferredFrameRateRange(CAFrameRateRange {
            minimum: 120.0,
            maximum: 120.0,
            preferred: 120.0,
        });
        let mut new_link = self
            .shared
            .new_link
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *new_link = Some(Link(link));
        drop(new_link);
        self.waker.wake();
    }
}

impl Drop for DisplayLoop {
    fn drop(&mut self) {
        self.shared.stop.store(true, Relaxed);
        self.waker.wake();
        if let Some(thread) = self.thread.take() {
            _ = thread.join();
        }
    }
}

fn run(shared: &Shared) {
    let mut link: Option<Link> = None;
    // SAFETY: a constant that CoreFoundation defines.
    let mode = unsafe { kCFRunLoopDefaultMode };
    loop {
        autoreleasepool(|_| {
            // Returns when woken. Refreshes are handled inside.
            CFRunLoop::run_in_mode(mode, f64::MAX, false);
        });
        // Also before stopping: one that is left there would keep all of this alive.
        let new_link = shared
            .new_link
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if shared.stop.load(Relaxed) {
            return;
        }
        if let Some(new_link) = new_link {
            // SAFETY: the run loop of this thread, and a constant that Foundation defines.
            unsafe {
                let run_loop = NSRunLoop::currentRunLoop();
                new_link
                    .0
                    .addToRunLoop_forMode(&run_loop, NSDefaultRunLoopMode);
            }
            link = Some(new_link);
        }
        let refreshing = shared.handle(Event::Woken);
        if let Some(Link(link)) = &link
            && link.isPaused() == refreshing
        {
            link.setPaused(!refreshing);
        }
    }
}

define_class!(
    /// What a display link calls.
    // SAFETY: NSObject has no rules for subclasses, and this class has no Drop.
    #[unsafe(super(NSObject))]
    #[name = "Bye30FPSRefresh"]
    #[ivars = Arc<Shared>]
    struct Target;

    impl Target {
        #[unsafe(method(refresh:))]
        fn refresh(&self, link: &CADisplayLink) {
            let next_ns = ns(link.targetTimestamp());
            if !self.ivars().handle(Event::Refresh { next_ns }) {
                link.setPaused(true);
            }
        }
    }
);

impl Target {
    fn new(shared: Arc<Shared>) -> Retained<Self> {
        let this: Allocated<Self> = Self::alloc();
        let this = this.set_ivars(shared);
        // SAFETY: NSObject's init has this signature.
        unsafe { msg_send![super(this), init] }
    }
}

/// Waits on the display thread until `until_ns`, and calls `woken` each time that a [`Waker`] wakes it before that.
pub(crate) fn wait_until(until_ns: u64, mut woken: impl FnMut()) {
    loop {
        let left_ns = until_ns.saturating_sub(now_ns());
        if left_ns == 0 {
            return;
        }
        std::thread::park_timeout(Duration::from_nanos(left_ns));
        if now_ns() < until_ns {
            woken();
        }
    }
}

/// Core Animation's time on the clock of [`now_ns`]. 0 stays 0.
pub(crate) fn ns(seconds: f64) -> u64 {
    (seconds * 1e9) as u64
}

/// Puts this thread before everything that is not as urgent.
pub(crate) fn raise_priority() {
    unsafe extern "C" {
        safe fn pthread_set_qos_class_self_np(class: u32, relative: i32) -> i32;
    }
    const USER_INTERACTIVE: u32 = 0x21;
    // Without it the thread is only slower to wake.
    _ = pthread_set_qos_class_self_np(USER_INTERACTIVE, 0);
}

/// Lets this thread run at the moment it asks for. At the highest ordinary priority it wakes from a sleep
/// about 2 ms late, which is most of the time there is to draw an image; so it is within 0.05 ms.
fn run_in_real_time() -> bool {
    #[repr(C)]
    struct TimeConstraint {
        period: u32,
        computation: u32,
        constraint: u32,
        preemptible: i32,
    }
    #[repr(C)]
    struct Timebase {
        numer: u32,
        denom: u32,
    }
    unsafe extern "C" {
        fn mach_timebase_info(info: *mut Timebase) -> i32;
        safe fn pthread_self() -> *mut c_void;
        fn pthread_mach_thread_np(thread: *mut c_void) -> u32;
        fn thread_policy_set(
            thread: u32,
            flavor: u32,
            policy: *const TimeConstraint,
            n: u32,
        ) -> i32;
    }
    const TIME_CONSTRAINT: u32 = 2;
    let mut base = Timebase { numer: 0, denom: 0 };
    // SAFETY: the pointer is valid for the call.
    if unsafe { mach_timebase_info(&mut base) } != 0 || base.numer == 0 {
        return false;
    }
    let ticks = |us: u64| (us * 1000 * u64::from(base.denom) / u64::from(base.numer)) as u32;
    let policy = TimeConstraint {
        // It does not run at even intervals.
        period: 0,
        // Drawing takes about 0.2 ms. macOS raises this to half of `constraint`, so 1.5 ms is what it says when
        // asked.
        computation: ticks(1000),
        constraint: ticks(3000),
        preemptible: 1,
    };
    // SAFETY: the policy is valid and has the size given, in integers; the thread is this one.
    unsafe {
        let thread = pthread_mach_thread_np(pthread_self());
        thread_policy_set(thread, TIME_CONSTRAINT, &policy, 4) == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_waker_interrupts_the_wait_for_a_refresh() {
        let waker = Waker::for_this_thread().unwrap();
        let start = now_ns();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(30));
            waker.wake();
        });
        let mut woken = Vec::new();
        wait_until(start + 400_000_000, || woken.push(now_ns() - start));
        let took = now_ns() - start;
        // It may be woken without a reason as well.
        assert!(woken.iter().any(|ns| *ns >= 30_000_000), "{woken:?}");
        assert!(took >= 400_000_000, "{took}");
        wait_until(start, || panic!("that is over"));
    }

    #[test]
    fn a_panic_costs_one_image_only() {
        let mut calls = 0;
        let shared = Shared {
            on_event: Mutex::new(Box::new(move |_| {
                calls += 1;
                assert!(calls != 1, "the first image fails");
                calls == 2
            })),
            new_link: Mutex::new(None),
            stop: AtomicBool::new(false),
        };
        let refresh = Event::Refresh { next_ns: 1 };
        assert!(shared.handle(refresh), "comes back after the panic");
        assert!(shared.handle(refresh));
        assert!(!shared.handle(refresh), "and sleeps when told to");
    }

    #[test]
    fn a_thread_can_run_in_real_time() {
        let thread = std::thread::spawn(run_in_real_time);
        assert!(thread.join().unwrap());
    }
}
