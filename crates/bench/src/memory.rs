//! What a capture alone does to the memory of a process, without an app around it.

use std::ffi::{CStr, c_char, c_void};
use std::fmt;

use objc2::runtime::{AnyClass, AnyObject, Bool};
use objc2::{class, msg_send, sel};

/// Up to and including `phys_footprint` of `task_vm_info`, in 32 bit words.
const VM_INFO_WORDS: usize = 38;
const TASK_VM_INFO: u32 = 22;

#[repr(C)]
#[derive(Default)]
struct Heap {
    blocks: u32,
    used: usize,
    max_used: usize,
    allocated: usize,
}

unsafe extern "C" {
    static mach_task_self_: u32;
    fn task_info(task: u32, flavor: u32, info: *mut u32, count: *mut u32) -> i32;
    fn mach_vm_region_recurse(
        task: u32,
        address: *mut u64,
        size: *mut u64,
        depth: *mut u32,
        info: *mut u32,
        count: *mut u32,
    ) -> i32;
    fn malloc_zone_statistics(zone: *mut c_void, heap: *mut Heap);
    safe fn _dyld_image_count() -> u32;
    safe fn _dyld_get_image_name(at: u32) -> *const c_char;
}

pub struct Memory {
    /// What Activity Monitor shows, in bytes.
    all: u64,
    heap: usize,
    blocks: u32,
    /// Parts of macOS in this process.
    libraries: u32,
    /// The one that draws the balloons.
    has_scene_kit: bool,
    /// Pieces of memory with pictures, and the size of each, whoever made them.
    pictures: Vec<(u32, u64)>,
}

impl Memory {
    pub fn now() -> Memory {
        let mut info = [0_u32; VM_INFO_WORDS];
        let mut count = VM_INFO_WORDS as u32;
        let mut heap = Heap::default();
        // SAFETY: the kernel writes at most `count` words, and without a zone all of them are counted.
        unsafe {
            task_info(mach_task_self_, TASK_VM_INFO, info.as_mut_ptr(), &mut count);
            malloc_zone_statistics(std::ptr::null_mut(), &mut heap);
        }
        let libraries = _dyld_image_count();
        let is_scene_kit = |at| {
            let name = _dyld_get_image_name(at);
            // SAFETY: a name of the system, which stays, or nothing.
            !name.is_null()
                && unsafe { CStr::from_ptr(name) }
                    .to_bytes()
                    .ends_with(b"/SceneKit")
        };
        Memory {
            all: u64::from(info[VM_INFO_WORDS - 2]) | u64::from(info[VM_INFO_WORDS - 1]) << 32,
            heap: heap.used,
            blocks: heap.blocks,
            libraries,
            has_scene_kit: (0..libraries).any(is_scene_kit),
            pictures: pictures(),
        }
    }
}

impl Memory {
    pub fn all_mb(&self) -> f64 {
        self.all as f64 / f64::from(1 << 20)
    }
}

impl fmt::Display for Memory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:.1} MB, heap {:.1} MB in {} blocks, {} libraries, SceneKit {}",
            self.all_mb(),
            self.heap as f64 / f64::from(1 << 20),
            self.blocks,
            self.libraries,
            if self.has_scene_kit {
                "loaded"
            } else {
                "not loaded"
            }
        )?;
        write!(f, ", pictures")?;
        for (count, size) in &self.pictures {
            write!(f, " {count}x {:.2}", *size as f64 / f64::from(1 << 20))?;
        }
        if self.pictures.is_empty() {
            write!(f, " none")?;
        }
        Ok(())
    }
}

/// Whether macOS may draw into the pictures of cameras. Not a documented call, so for an experiment only.
trait Switch {
    fn get(&self) -> bool;
    fn set(&self, allowed: bool);
}

struct System;

impl Switch for System {
    fn get(&self) -> bool {
        // SAFETY: a plain property of the class.
        let enabled: Bool = unsafe { msg_send![class!(AVCaptureDevice), reactionEffectsEnabled] };
        enabled.as_bool()
    }

    fn set(&self, allowed: bool) {
        let device: &AnyClass = class!(AVCaptureDevice);
        // SAFETY: it is only sent if it is there, and takes and returns what its name says.
        unsafe {
            let there: Bool =
                msg_send![device, respondsToSelector: sel!(setReactionEffectsEnabled:)];
            if there.as_bool() {
                let device: *const AnyObject = std::ptr::from_ref(device).cast();
                let () = msg_send![device, setReactionEffectsEnabled: Bool::new(allowed)];
            }
        }
    }
}

/// Reactions are off while this lives. Then they are as they were.
pub struct Reactions(Off<System>);

impl Reactions {
    pub fn forbid() -> Reactions {
        Reactions(Off::new(System))
    }
}

impl fmt::Display for Reactions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let say = |allowed| if allowed { "allowed" } else { "off" };
        let (before, now) = (say(self.0.before), say(self.0.switch.get()));
        write!(f, "Reactions: {before} before, {now} now")
    }
}

struct Off<S: Switch> {
    switch: S,
    before: bool,
}

impl<S: Switch> Off<S> {
    fn new(switch: S) -> Off<S> {
        let before = switch.get();
        if before {
            switch.set(false);
        }
        Off { switch, before }
    }
}

impl<S: Switch> Drop for Off<S> {
    fn drop(&mut self) {
        if self.before {
            self.switch.set(true);
        }
    }
}

/// How many pieces of memory with pictures of each size this process has mapped, the most first. By `mach/vm_statistics.h` those
/// of IOSurface have the tag 88. Pictures under a megabyte are left out.
fn pictures() -> Vec<(u32, u64)> {
    const TAG: usize = 5;
    const IS_SUBMAP: usize = 12;
    let mut found: Vec<(u32, u64)> = Vec::new();
    let (mut address, mut depth) = (0_u64, 0_u32);
    loop {
        let (mut size, mut info) = (0_u64, [0_u32; 19]);
        let mut words = info.len() as u32;
        // SAFETY: the kernel writes at most `words` words, about this process.
        let done = unsafe {
            mach_vm_region_recurse(
                mach_task_self_,
                &mut address,
                &mut size,
                &mut depth,
                info.as_mut_ptr(),
                &mut words,
            )
        };
        if done != 0 {
            found.sort_unstable_by_key(|(count, size)| std::cmp::Reverse((*count, *size)));
            return found;
        }
        if info[IS_SUBMAP] != 0 {
            depth += 1;
            continue;
        }
        if info[TAG] == 88 && size >= 1 << 20 {
            match found.iter_mut().find(|(_, other)| *other == size) {
                Some((count, _)) => *count += 1,
                None => found.push((1, size)),
            }
        }
        address += size;
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    #[test]
    fn memory_that_is_written_to_is_seen() {
        let before = Memory::now();
        assert!(before.all > 1 << 20 && before.all < 1 << 30, "{before}");
        let much = std::hint::black_box(vec![1_u8; 64 << 20]);
        let after = Memory::now();
        assert!(after.all > before.all + (60 << 20), "{before} {after}");
        assert!(after.heap > before.heap + (60 << 20));
        assert!(after.libraries > 10 && !after.has_scene_kit);
        drop(much);
    }

    #[test]
    fn pictures_that_are_held_are_counted() {
        // A size that no other test has.
        let made = || crate::change::usual(2560, 1200).unwrap();
        let size = |count| {
            let mut all = pictures().into_iter();
            all.find(|(_, size)| (4_600_000..4_800_000).contains(size))
                .map_or(0, |(count, _)| count)
                == count
        };
        let three = [made(), made(), made()];
        assert!(size(3), "{:?}", pictures());
        drop(three);
        assert!(size(0), "{:?}", pictures());
    }

    impl Switch for &Cell<bool> {
        fn get(&self) -> bool {
            Cell::get(self)
        }

        fn set(&self, allowed: bool) {
            Cell::set(self, allowed);
        }
    }

    #[test]
    fn what_the_user_chose_is_put_back() {
        for chosen in [true, false] {
            let switch = Cell::new(chosen);
            let off = Off::new(&switch);
            assert!(!switch.get());
            drop(off);
            assert_eq!(switch.get(), chosen);
        }
    }
}
