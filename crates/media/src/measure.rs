//! For measurements only: what was shown, and copies of generated images. Not in the app that is given to users.

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, PoisonError};

use crate::meter::{Captured, Presented};
use crate::{Frame, Pipeline};

/// How many more generated images to keep, and those kept.
#[derive(Default)]
pub(crate) struct Keep {
    wanted: AtomicUsize,
    kept: Mutex<Vec<(f64, Frame)>>,
    /// The same for frames of the game itself.
    real_wanted: AtomicUsize,
    real: Mutex<Vec<RealFrame>>,
}

/// A frame of the game as raw NV12, to try other ways of generating on it later.
pub struct RealFrame {
    pub arrival_ns: u64,
    /// When the source says that it was made.
    pub pts_ns: u64,
    pub size: (u32, u32),
    pub pixels: Vec<u8>,
}

impl Keep {
    /// Copies the later frame of a pair if it is wanted.
    pub(crate) fn keep_real(&self, frame: &Frame) {
        let wanted = |n: usize| n.checked_sub(1);
        if self
            .real_wanted
            .try_update(Relaxed, Relaxed, wanted)
            .is_err()
        {
            return;
        }
        if let Ok(pixels) = frame.read_nv12() {
            let mut real = self.real.lock().unwrap_or_else(PoisonError::into_inner);
            real.push(RealFrame {
                arrival_ns: frame.arrival_ns(),
                pts_ns: frame.pts_ns(),
                size: frame.size(),
                pixels,
            });
        }
    }

    /// Copies a finished image if it is wanted.
    pub(crate) fn keep(&self, moment: f64, frame: &Frame) {
        let wanted = |n: usize| n.checked_sub(1);
        if self.wanted.try_update(Relaxed, Relaxed, wanted).is_err() {
            return;
        }
        let (w, h) = frame.size();
        let copy = frame
            .read_nv12()
            .and_then(|pixels| Frame::from_nv12(w, h, &pixels, 0, 0));
        if let Ok(copy) = copy {
            let mut kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
            kept.push((moment, copy));
        }
    }
}

impl Pipeline {
    /// Remembers the next `count` images that are shown and as many frames that come, until [`Pipeline::recorded`]
    /// and [`Pipeline::captured`] take them.
    pub fn record(&self, count: usize) {
        let mut meter = self.shared.meter();
        meter.record = Vec::with_capacity(count);
        meter.captured = Vec::with_capacity(count);
    }

    pub fn captured(&self) -> Vec<Captured> {
        std::mem::take(&mut self.shared.meter().captured)
    }

    pub fn recorded(&self) -> Vec<Presented> {
        std::mem::take(&mut self.shared.meter().record)
    }

    /// Keeps the next `count` generated images, copied so that they do not take the generator's buffers.
    pub fn keep_generated(&self, count: usize) {
        self.shared.keep.wanted.store(count, Relaxed);
    }

    /// Keeps the next `count` different frames of the game.
    pub fn keep_real(&self, count: usize) {
        self.shared.keep.real_wanted.store(count, Relaxed);
    }

    pub fn kept_real(&self) -> Vec<RealFrame> {
        let real = &self.shared.keep.real;
        std::mem::take(&mut real.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// The images kept, with the moment that each shows.
    pub fn kept(&self) -> Vec<(f64, Frame)> {
        let kept = &self.shared.keep.kept;
        std::mem::take(&mut kept.lock().unwrap_or_else(PoisonError::into_inner))
    }
}
