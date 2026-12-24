//! What this process uses, and how busy the whole Mac is.

use std::ffi::c_char;
use std::mem::MaybeUninit;
use std::time::Duration;

use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2_foundation::{NSDictionary, NSNumber, NSString, ns_string};

/// `task_vm_info` up to and including `phys_footprint`, which is what Activity Monitor shows as memory.
#[repr(C)]
struct VmInfo {
    virtual_size: u64,
    region_count: i32,
    page_size: i32,
    resident: [u64; 2],
    device: [u64; 2],
    internal: [u64; 2],
    external: [u64; 2],
    reusable: [u64; 2],
    purgeable: [u64; 3],
    compressed: [u64; 3],
    phys_footprint: u64,
}

/// `rusage`: the times, then 14 counters.
#[repr(C)]
struct Usage {
    user: [i64; 2],
    system: [i64; 2],
    counters: [i64; 14],
}

pub const TASK_VM_INFO: u32 = 22;

unsafe extern "C" {
    pub static mach_task_self_: u32;
    pub fn task_info(task: u32, flavor: u32, info: *mut u32, count: *mut u32) -> i32;
    #[cfg(feature = "measure")]
    fn clock_gettime_nsec_np(clock: u32) -> u64;
    fn getrusage(who: i32, usage: *mut Usage) -> i32;
    fn mach_host_self() -> u32;
    fn host_statistics(host: u32, flavor: i32, info: *mut Ticks, count: *mut u32) -> i32;
}

/// Spent as user, in the kernel, idle and as user with low priority, by all cores since the start of the Mac.
type Ticks = [u32; 4];

const HOST_CPU_LOAD_INFO: i32 = 3;

#[link(name = "IOKit", kind = "framework")]
unsafe extern "C" {
    fn IOServiceMatching(name: *const c_char) -> *mut AnyObject;
    fn IOServiceGetMatchingService(port: u32, matching: *mut AnyObject) -> u32;
    fn IORegistryEntryCreateCFProperty(
        entry: u32,
        key: &NSString,
        allocator: *const AnyObject,
        options: u32,
    ) -> *mut AnyObject;
    fn IOObjectRelease(object: u32) -> i32;
}

/// In percent of all there is. `None` if the system does not say.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MacLoad {
    pub cpu: Option<u32>,
    pub gpu: Option<u32>,
}

/// Measures the whole Mac, this app and all others.
pub struct Mac {
    host: u32,
    /// Its driver, 0 if there is none.
    gpu: u32,
    cpu: Cpu,
}

/// How busy all cores were from one look to the next.
#[derive(Default)]
struct Cpu {
    ticks: Option<Ticks>,
    share: Option<u32>,
}

impl Cpu {
    fn share(&mut self, now: Option<Ticks>) -> Option<u32> {
        let before = std::mem::replace(&mut self.ticks, now);
        self.share = match (before, now) {
            // If several programs ask often, the kernel says the same again for some tenths of a second.
            (Some(before), Some(now)) => busy(before, now).or(self.share),
            _ => None,
        };
        self.share
    }
}

impl Mac {
    pub fn new() -> Mac {
        // SAFETY: the name is a C string, and the second call takes over the dictionary of the first.
        unsafe {
            let matching = IOServiceMatching(c"IOAccelerator".as_ptr());
            Mac {
                host: mach_host_self(),
                gpu: IOServiceGetMatchingService(0, matching),
                cpu: Cpu::default(),
            }
        }
    }

    /// The CPU since the call before this one, so the first one has none, and the GPU as its driver has it. Takes
    /// 0.2 ms.
    pub fn load(&mut self) -> MacLoad {
        let ticks = self.ticks();
        MacLoad {
            cpu: self.cpu.share(ticks),
            gpu: self.gpu(),
        }
    }

    fn ticks(&self) -> Option<Ticks> {
        let mut ticks = Ticks::default();
        let mut count = ticks.len() as u32;
        // SAFETY: the kernel writes at most `count` words.
        let result =
            unsafe { host_statistics(self.host, HOST_CPU_LOAD_INFO, &mut ticks, &mut count) };
        (result == 0).then_some(ticks)
    }

    fn gpu(&self) -> Option<u32> {
        let key = ns_string!("PerformanceStatistics");
        // SAFETY: the caller owns what is returned.
        let all = unsafe {
            let all = IORegistryEntryCreateCFProperty(self.gpu, key, std::ptr::null(), 0);
            Retained::from_raw(all)?
        };
        let all = all.downcast::<NSDictionary>().ok()?;
        // SAFETY: a dictionary of the registry has strings as keys.
        let all = unsafe { all.cast_unchecked::<NSString, AnyObject>() };
        let share = all.objectForKey(ns_string!("Device Utilization %"))?;
        let share = share.downcast::<NSNumber>().ok()?;
        Some(share.as_u32().min(100))
    }
}

impl Drop for Mac {
    fn drop(&mut self) {
        // SAFETY: it is ours, and not used any more. The port of the host is one per process.
        _ = unsafe { IOObjectRelease(self.gpu) };
    }
}

/// How much of the time in between was not idle. The counters start anew after 2^32.
fn busy(before: Ticks, after: Ticks) -> Option<u32> {
    let spent = |i: usize| u64::from(after[i].wrapping_sub(before[i]));
    let (idle, all) = (spent(2), (0..4).map(spent).sum::<u64>());
    (all > 0).then(|| ((100 * (all - idle) + all / 2) / all) as u32)
}

/// Memory in bytes, 0 if the kernel does not say.
pub fn memory() -> u64 {
    let mut info = MaybeUninit::<VmInfo>::zeroed();
    let mut count = (size_of::<VmInfo>() / 4) as u32;
    // SAFETY: the kernel writes at most `count` words. All zeros is a valid value.
    unsafe {
        let words = info.as_mut_ptr().cast();
        if task_info(mach_task_self_, TASK_VM_INFO, words, &mut count) == 0 {
            info.assume_init().phys_footprint
        } else {
            0
        }
    }
}

/// CPU time of all threads so far.
pub fn cpu() -> Duration {
    let mut usage = MaybeUninit::<Usage>::zeroed();
    // SAFETY: 0 is this process, and the struct has the size of `rusage`. All zeros is a valid value.
    let usage = unsafe {
        getrusage(0, usage.as_mut_ptr());
        usage.assume_init()
    };
    // The second word is a 32 bit count of microseconds with padding after it.
    let time = |[s, us]: [i64; 2]| {
        Duration::from_secs(s as u64) + Duration::from_micros((us & 0xFFFF_FFFF) as u64)
    };
    time(usage.user) + time(usage.system)
}

/// CPU time of the thread that asks.
#[cfg(feature = "measure")]
pub fn thread_cpu() -> Duration {
    const CLOCK_THREAD_CPUTIME_ID: u32 = 16;
    // SAFETY: it only returns a number.
    Duration::from_nanos(unsafe { clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_share_that_was_not_idle() {
        assert_eq!(busy([0; 4], [10, 4, 86, 0]), Some(14));
        assert_eq!(busy([5; 4], [5, 5, 15, 5]), Some(0));
        assert_eq!(busy([5; 4], [5, 5, 5, 15]), Some(100));
        // Nothing went by.
        assert_eq!(busy([5; 4], [5; 4]), None);
        assert_eq!(busy([u32::MAX, 0, u32::MAX, 0], [0, 0, 0, 0]), Some(50));
    }

    #[test]
    fn a_figure_that_the_kernel_repeats_changes_nothing() {
        let mut cpu = Cpu::default();
        assert_eq!(cpu.share(Some([0; 4])), None);
        assert_eq!(cpu.share(Some([0; 4])), None);
        assert_eq!(cpu.share(Some([10, 4, 86, 0])), Some(14));
        assert_eq!(cpu.share(Some([10, 4, 86, 0])), Some(14));
        assert_eq!(cpu.share(Some([60, 4, 136, 0])), Some(50));
        assert_eq!(cpu.share(None), None);
        assert_eq!(cpu.share(Some([60, 4, 236, 0])), None);
    }

    #[test]
    fn the_whole_mac_is_measured() {
        let mut mac = Mac::new();
        assert_eq!(mac.load().cpu, None);
        // While other programs ask as well, the kernel says the same for some time.
        let looks = (0..10).map(|_| {
            std::thread::sleep(Duration::from_millis(300));
            mac.load()
        });
        let load = looks.into_iter().find(|load| load.cpu.is_some());
        let load = load.unwrap_or_default();
        assert!(load.cpu.is_some_and(|cpu| cpu <= 100), "{load:?}");
        assert!(load.gpu.is_some_and(|gpu| gpu <= 100), "{load:?}");
    }

    #[test]
    fn it_grows_with_use() {
        let before = (memory(), cpu());
        let mut used = vec![1u8; 64 << 20];
        for i in 0..4 {
            used.iter_mut().for_each(|b| *b = b.wrapping_mul(3) ^ i);
        }
        std::hint::black_box(&used);
        assert!(
            memory() > before.0 + (48 << 20),
            "{} to {}",
            before.0,
            memory()
        );
        assert!(
            cpu() > before.1 && cpu() < Duration::from_secs(600),
            "{:?}",
            cpu()
        );
    }
}
