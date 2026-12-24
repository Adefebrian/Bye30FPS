//! Sound on its way from the card to the speaker. The callback of the card writes and that of the speaker reads,
//! each on a real-time thread, so neither ever waits for the other.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::*, fence};

/// Left and right.
pub(crate) type Sample = [f32; 2];

/// Holds the latest frames, played or not: when the delay of the video grows, some are played again.
pub(crate) struct Ring {
    /// Both channels as bits. As one number, no frame is ever half old.
    frames: Box<[AtomicU64]>,
    /// Frames written so far.
    written: AtomicU64,
    clock: Clock,
}

/// Says when a frame came. Written as a whole or not at all, as seen by the reader.
#[derive(Default)]
struct Clock {
    /// Odd while it is being written, 0 before the first time.
    version: AtomicU32,
    frame: AtomicU64,
    ns: AtomicU64,
}

/// Frame number `frame` came at `ns`, and the others at the nominal rate before and after it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Anchor {
    pub(crate) frame: u64,
    pub(crate) ns: u64,
}

impl Ring {
    /// Room for at least `frames`.
    pub(crate) fn new(frames: usize) -> Ring {
        Ring {
            frames: (0..frames.next_power_of_two())
                .map(|_| AtomicU64::new(0))
                .collect(),
            written: AtomicU64::new(0),
            clock: Clock::default(),
        }
    }

    pub(crate) fn capacity(&self) -> u64 {
        self.frames.len() as u64
    }

    /// Adds frames, of which the first came at `ns`. Only one thread may do this.
    pub(crate) fn write(&self, ns: u64, frames: impl Iterator<Item = Sample>) {
        let start = self.written.load(Relaxed);
        let mut at = start;
        for [left, right] in frames {
            let bits = u64::from(left.to_bits()) << 32 | u64::from(right.to_bits());
            self.slot(at).store(bits, Relaxed);
            at += 1;
        }
        self.written.store(at, Release);
        self.clock.set(Anchor { frame: start, ns });
    }

    pub(crate) fn written(&self) -> u64 {
        self.written.load(Acquire)
    }

    /// When frames came. `None` before the first ones, or if the writer is at it just now.
    pub(crate) fn anchor(&self) -> Option<Anchor> {
        self.clock.get()
    }

    /// The frame must be among the last [`Ring::capacity`] ones that were written.
    pub(crate) fn get(&self, frame: u64) -> Sample {
        let bits = self.slot(frame).load(Relaxed);
        [
            f32::from_bits((bits >> 32) as u32),
            f32::from_bits(bits as u32),
        ]
    }

    fn slot(&self, frame: u64) -> &AtomicU64 {
        // The length is a power of two.
        &self.frames[(frame & (self.capacity() - 1)) as usize]
    }
}

impl Clock {
    fn set(&self, anchor: Anchor) {
        let version = self.version.load(Relaxed);
        self.version.store(version.wrapping_add(1), Relaxed);
        fence(Release);
        self.frame.store(anchor.frame, Relaxed);
        self.ns.store(anchor.ns, Relaxed);
        // Skips 0 when it wraps around.
        self.version.store(version.wrapping_add(2).max(2), Release);
    }

    fn get(&self) -> Option<Anchor> {
        // Twice: writing takes nanoseconds, and the reader must not wait for longer.
        (0..2).find_map(|_| {
            let version = self.version.load(Acquire);
            let anchor = Anchor {
                frame: self.frame.load(Relaxed),
                ns: self.ns.load(Relaxed),
            };
            fence(Acquire);
            let whole =
                version != 0 && version.is_multiple_of(2) && self.version.load(Relaxed) == version;
            whole.then_some(anchor)
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    #[test]
    fn keeps_the_latest_frames_and_their_time() {
        let ring = Ring::new(6);
        assert_eq!((ring.capacity(), ring.anchor()), (8, None));
        for block in 0..5u64 {
            let frames = (0..3).map(|i| [(block * 3 + i) as f32, -0.5]);
            ring.write(1000 + block, frames);
            let anchor = Anchor {
                frame: block * 3,
                ns: 1000 + block,
            };
            assert_eq!(ring.anchor(), Some(anchor));
        }
        assert_eq!(ring.written(), 15);
        for frame in 7..15 {
            assert_eq!(ring.get(frame), [frame as f32, -0.5]);
        }
    }

    #[test]
    fn time_and_frame_belong_together() {
        let ring = Arc::new(Ring::new(64));
        let writer = ring.clone();
        let thread = std::thread::spawn(move || {
            for i in 0..200_000u64 {
                writer.write(i * 7, std::iter::once([0.0; 2]));
            }
        });
        let mut seen = 0;
        while !thread.is_finished() {
            if let Some(anchor) = ring.anchor() {
                assert_eq!(anchor.ns, anchor.frame * 7);
                seen += 1;
            }
        }
        thread.join().unwrap();
        assert!(seen > 0);
    }
}
