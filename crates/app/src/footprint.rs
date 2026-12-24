//! What the memory of this process is used for. For developers only: it asks the kernel about this process itself, which
//! needs no permission, unlike `vmmap` and `footprint`.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fmt;
use std::mem::MaybeUninit;

use crate::load::{TASK_VM_INFO, mach_task_self_, memory, task_info};

/// `task_vm_info` up to the ledgers of revision 3. In 32 bit words, as the kernel packs it.
const VM_INFO_WORDS: usize = 86;
/// Where the ledgers begin that are printed: media, graphics and neural, two words each, with the compressed part
/// behind it and as much again for what does not count.
const MEDIA: usize = 60;
const GRAPHICS: usize = 68;
const NEURAL: usize = 76;

/// `vm_region_submap_info_64` in 32 bit words.
const REGION_WORDS: usize = 19;
const TAG: usize = 5;
const SWAPPED: usize = 8;
const DIRTIED: usize = 9;
const IS_SUBMAP: usize = 12;

#[repr(C)]
struct HeapInfo {
    blocks: u32,
    used: usize,
    _max_used: usize,
    allocated: usize,
}

unsafe extern "C" {
    static vm_page_size: usize;
    fn mach_vm_region_recurse(
        task: u32,
        address: *mut u64,
        size: *mut u64,
        depth: *mut u32,
        info: *mut u32,
        count: *mut u32,
    ) -> i32;
    fn malloc_zone_statistics(zone: *mut c_void, info: *mut HeapInfo);
}

/// What it costs to know this is nothing, so it can be asked every second.
#[derive(Clone, Copy, Debug, Default)]
pub struct Shares {
    /// Of the heap, in bytes: what is in use, and what the system gave for it.
    heap: [u64; 2],
    blocks: u32,
    /// Pictures and textures by what they were made for, whether or not they are mapped. In bytes.
    media: u64,
    graphics: u64,
    neural: u64,
}

impl Shares {
    pub fn now() -> Shares {
        let mut info = [0_u32; VM_INFO_WORDS];
        let mut count = VM_INFO_WORDS as u32;
        let mut heap = MaybeUninit::<HeapInfo>::zeroed();
        // SAFETY: the kernel writes at most `count` words. Without a zone all of them are counted, and all zeros is a
        // valid value.
        let heap = unsafe {
            task_info(mach_task_self_, TASK_VM_INFO, info.as_mut_ptr(), &mut count);
            malloc_zone_statistics(std::ptr::null_mut(), heap.as_mut_ptr());
            heap.assume_init()
        };
        let long = |at: usize| u64::from(info[at]) | u64::from(info[at + 1]) << 32;
        // Each with the part that is compressed.
        let ledger = |at: usize| long(at) + long(at + 2);
        Shares {
            heap: [heap.used as u64, heap.allocated as u64],
            blocks: heap.blocks,
            media: ledger(MEDIA),
            graphics: ledger(GRAPHICS),
            neural: ledger(NEURAL),
        }
    }
}

impl fmt::Display for Shares {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "heap {:.2} of {:.1} MB in {} blocks, media {:.1} MB, graphics {:.1} MB, neural {:.1} MB",
            mb(self.heap[0]),
            mb(self.heap[1]),
            self.blocks,
            mb(self.media),
            mb(self.graphics),
            mb(self.neural)
        )
    }
}

/// How much this process has written to, by what the memory is for, and how many pieces of which size there are. Takes
/// some milliseconds.
#[derive(Debug, Default)]
pub struct Regions {
    /// What counts for this process in all, in bytes.
    all: u64,
    /// By tag, and by the size of the piece.
    pieces: BTreeMap<(u32, u64), Piece>,
}

#[derive(Clone, Copy, Debug, Default)]
struct Piece {
    count: u32,
    written: u64,
}

impl Regions {
    pub fn now() -> Regions {
        let mut regions = Regions {
            all: memory(),
            ..Default::default()
        };
        // SAFETY: a constant of the system.
        let page = unsafe { vm_page_size } as u64;
        let (mut address, mut depth) = (0_u64, 0_u32);
        loop {
            let (mut size, mut info) = (0_u64, [0_u32; REGION_WORDS]);
            let mut count = REGION_WORDS as u32;
            // SAFETY: the kernel writes at most `count` words, about this process.
            let done = unsafe {
                mach_vm_region_recurse(
                    mach_task_self_,
                    &mut address,
                    &mut size,
                    &mut depth,
                    info.as_mut_ptr(),
                    &mut count,
                )
            };
            if done != 0 {
                return regions;
            }
            if info[IS_SUBMAP] != 0 {
                depth += 1;
                continue;
            }
            let written = page * (u64::from(info[DIRTIED]) + u64::from(info[SWAPPED]));
            if written > 0 {
                let piece = regions.pieces.entry((info[TAG], size)).or_default();
                piece.count += 1;
                piece.written += written;
            }
            address += size;
        }
    }

    fn by_tag(&self) -> BTreeMap<u32, u64> {
        let mut tags = BTreeMap::new();
        for ((tag, _), piece) in &self.pieces {
            *tags.entry(*tag).or_default() += piece.written;
        }
        tags
    }
}

/// The largest first, down to a tenth of a megabyte, and then the pieces of the pictures by their size.
impl fmt::Display for Regions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut tags: Vec<_> = self.by_tag().into_iter().collect();
        tags.sort_by_key(|(_, written)| std::cmp::Reverse(*written));
        for (tag, written) in tags.iter().filter(|(_, written)| *written > 100_000) {
            write!(f, "{} {:.1}, ", name(*tag), mb(*written))?;
        }
        // Such as pictures that only the GPU sees.
        let mapped: u64 = tags.iter().map(|(_, written)| written).sum();
        write!(f, "not mapped {:.1}", mb(self.all) - mb(mapped))?;
        let mut pieces: Vec<_> = self.pieces.iter().collect();
        pieces.retain(|((tag, _), _)| has_pictures(*tag));
        pieces.sort_by_key(|(_, piece)| std::cmp::Reverse(piece.written));
        for ((tag, size), piece) in pieces.iter().take(16) {
            write!(f, ", {}x {} {:.2}", piece.count, name(*tag), mb(*size))?;
        }
        Ok(())
    }
}

fn mb(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1 << 20)
}

fn has_pictures(tag: u32) -> bool {
    matches!(tag, 21 | 42 | 51..=58 | 88 | 91 | 94 | 100 | 103)
}

/// From `mach/vm_statistics.h`.
fn name(tag: u32) -> String {
    let name = match tag {
        0 => "untagged",
        2 => "malloc small",
        3 => "malloc large",
        7 => "malloc tiny",
        11 => "malloc nano",
        12 => "malloc medium",
        21 => "IOKit",
        30 => "stack",
        33 => "library",
        42 => "CoreGraphics",
        51 => "CoreAnimation",
        52 => "CGImage",
        57 => "CG backing",
        73 => "once",
        88 => "IOSurface",
        90 => "audio",
        91 => "video bits",
        94 => "CoreMedia pool",
        100 => "IOAccelerator",
        103 => "CoreUI image",
        _ => return format!("tag {tag}"),
    };
    name.to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Other tests use the heap at the same time, so only much counts.
    #[test]
    fn what_is_written_to_the_heap_is_seen_there() {
        const SIZE: usize = 96 << 20;
        let heap = |regions: &Regions| -> u64 {
            let tags = regions.by_tag().into_iter();
            tags.filter(|(tag, _)| (1..=13).contains(tag))
                .map(|(_, n)| n)
                .sum()
        };
        let before = (Shares::now(), Regions::now());
        let used = std::hint::black_box(vec![7_u8; SIZE]);
        let after = (Shares::now(), Regions::now());
        let grown = after.0.heap[0].saturating_sub(before.0.heap[0]);
        assert!(grown > SIZE as u64 / 2, "{} to {}", before.0, after.0);
        let grown = heap(&after.1).saturating_sub(heap(&before.1));
        assert!(grown > SIZE as u64 / 2, "{} to {}", before.1, after.1);
        drop(used);
    }

    #[test]
    fn all_of_it_is_about_what_the_kernel_counts() {
        let sum: u64 = Regions::now().by_tag().values().sum();
        let all = memory();
        assert!(sum > all / 3 && sum < 3 * all, "{} of {}", mb(sum), mb(all));
    }
}
