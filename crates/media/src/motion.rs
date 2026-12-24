//! Hardware motion estimation between two frames, through VideoToolbox.

use std::ptr::NonNull;
use std::sync::{Mutex, PoisonError};

use b30_core::settings::MotionQuality;
use block2::RcBlock;
use objc2::rc::autoreleasepool;
use objc2_core_foundation::{CFBoolean, CFDictionary, CFNumber, CFRetained, CFString, CFType};
use objc2_core_video::*;
use objc2_video_toolbox::*;

use crate::frame::{Lock, checked_size};
use crate::guard;
use crate::{Frame, MediaError};

/// Width and height of a block in pixels.
pub(crate) const BLOCK: u32 = 16;

/// Finds how blocks of one frame moved since another, on the video hardware.
///
/// One estimator does one direction at a time. Estimates run in the background and in order.
pub struct MotionEstimator {
    session: CFRetained<VTMotionEstimationSession>,
    w: u32,
    h: u32,
    flags: VTMotionEstimationFrameFlags,
}

// SAFETY: a VideoToolbox session may be called from any thread as long as calls do not overlap, and
// every call here needs `&mut self` or ownership. Callbacks do not touch the session, and `drop` waits
// for them.
unsafe impl Send for MotionEstimator {}

/// One motion vector per block of the current frame.
///
/// Vectors point back: `current(p) = reference(p + v)`, in pixels, y down.
#[derive(Clone)]
pub struct MotionField {
    buffer: CFRetained<CVPixelBuffer>,
    w: u32,
    h: u32,
}

// SAFETY: CoreVideo buffers have atomic reference counts and may be used from any thread. The vectors
// are complete before the field exists, and nothing here writes them. The buffer does not need the
// session it came from.
unsafe impl Send for MotionField {}
// SAFETY: as above.
unsafe impl Sync for MotionField {}

impl MotionEstimator {
    /// Prepares the hardware for frames of this size. Slow; keep the estimator.
    ///
    /// The hardware also offers blocks of 4 pixels, but took 25 ms for one direction at 1080p (M4 Pro,
    /// macOS 27.3), so `Tinggi` uses the same search as `Seimbang` and refines the result more.
    pub fn new(w: u32, h: u32, quality: MotionQuality) -> Result<Self, MediaError> {
        checked_size(w as usize, h as usize)?;
        let multi_pass = quality != MotionQuality::Hemat;
        // SAFETY: these are constant strings that VideoToolbox defines.
        let (size_key, passes_key) = unsafe {
            (
                kVTMotionEstimationSessionCreationOption_MotionVectorSize,
                kVTMotionEstimationSessionCreationOption_UseMultiPassSearch,
            )
        };
        let (Some(size_key), Some(passes_key)) = (size_key, passes_key) else {
            return Err(MediaError::Create("motion estimation options"));
        };
        let block_size = CFNumber::new_i32(BLOCK as i32);
        let options = CFDictionary::<CFString, CFType>::from_slices(
            &[size_key, passes_key],
            &[block_size.as_ref(), CFBoolean::new(multi_pass)],
        );
        let mut out = std::ptr::null_mut();
        // SAFETY: the options hold the types VideoToolbox documents, and `out` is a valid out-pointer.
        let code = autoreleasepool(|_| unsafe {
            VTMotionEstimationSession::create(
                None,
                Some(options.as_opaque()),
                w,
                h,
                NonNull::from(&mut out),
            )
        });
        let session = match NonNull::new(out) {
            // SAFETY: on success the call hands us one reference to a new session.
            Some(session) if code == 0 => unsafe { CFRetained::from_raw(session) },
            _ => {
                return Err(MediaError::VideoToolbox {
                    call: "VTMotionEstimationSessionCreate",
                    code,
                });
            }
        };
        Ok(Self {
            session,
            w,
            h,
            flags: VTMotionEstimationFrameFlags(0),
        })
    }

    /// Says that from now on each `current` frame is the `reference` of the next estimate, which lets
    /// the hardware reuse work.
    pub fn expect_sequence(&mut self, expected: bool) {
        self.flags.set(
            VTMotionEstimationFrameFlags::CurrentBufferWillBeNextReferenceBuffer,
            expected,
        );
    }

    /// Starts an estimate and returns. `done` gets the result, on a VideoToolbox thread, or at once on
    /// this one if the estimate could not start.
    ///
    /// The GPU work that fills both frames must have completed.
    pub fn estimate(
        &mut self,
        reference: &Frame,
        current: &Frame,
        done: impl FnOnce(Result<MotionField, MediaError>) + Send + 'static,
    ) {
        for frame in [reference, current] {
            if frame.size() != (self.w, self.h) {
                return done(Err(MediaError::SizeMismatch {
                    a: frame.size(),
                    b: (self.w, self.h),
                }));
            }
        }
        let (w, h) = (self.w, self.h);
        // The frames stay with the callback, so no pool reuses them while the hardware reads.
        let once = Mutex::new(Some((done, reference.clone(), current.clone())));
        let call = move |result| {
            let taken = once.lock().unwrap_or_else(PoisonError::into_inner).take();
            if let Some((done, ..)) = taken {
                done(result);
            }
        };
        let call = std::sync::Arc::new(call);
        let in_block = call.clone();
        let handler = RcBlock::new(
            move |code: i32,
                  _: VTMotionEstimationInfoFlags,
                  _: *const CFDictionary,
                  vectors: *mut CVPixelBuffer| {
                guard(|| {
                    in_block(match NonNull::new(vectors) {
                        Some(vectors) if code == 0 => {
                            // SAFETY: the buffer is valid during the call; we take our own reference.
                            let buffer = unsafe { CFRetained::retain(vectors) };
                            MotionField::new(buffer, w, h)
                        }
                        _ => Err(failed(code)),
                    })
                });
            },
        );
        // SAFETY: the buffers are valid 420v frames of the session's size, and VideoToolbox copies the
        // block. The block runs on another thread; all it owns is Send, and it keeps its frames itself, so
        // it does not matter what else is dropped before it runs.
        let code = autoreleasepool(|_| unsafe {
            self.session.estimate_motion_vectors(
                reference.pixel_buffer(),
                current.pixel_buffer(),
                self.flags,
                None,
                RcBlock::as_ptr(&handler),
            )
        });
        // On an error the block never runs.
        if code != 0 {
            call(Err(failed(code)));
        }
    }
}

impl Drop for MotionEstimator {
    fn drop(&mut self) {
        // SAFETY: the session is valid, and this is its last use. Waiting first lets every callback run.
        unsafe {
            self.session.complete_frames();
            self.session.invalidate();
        }
    }
}

fn failed(code: i32) -> MediaError {
    MediaError::VideoToolbox {
        call: "VTMotionEstimationSessionEstimateMotionVectors",
        code,
    }
}

impl MotionField {
    fn new(buffer: CFRetained<CVPixelBuffer>, w: u32, h: u32) -> Result<Self, MediaError> {
        let format = CVPixelBufferGetPixelFormatType(&buffer);
        if format != kCVPixelFormatType_TwoComponent16Half {
            return Err(MediaError::PixelFormat(format));
        }
        let field = Self { buffer, w, h };
        let got = (
            CVPixelBufferGetWidth(&field.buffer) as u32,
            CVPixelBufferGetHeight(&field.buffer) as u32,
        );
        if got != field.grid() {
            return Err(MediaError::SizeMismatch {
                a: got,
                b: field.grid(),
            });
        }
        Ok(field)
    }

    /// Size of the frames in pixels.
    pub fn size(&self) -> (u32, u32) {
        (self.w, self.h)
    }

    /// Width and height of a block in pixels.
    pub fn block(&self) -> u32 {
        BLOCK
    }

    /// Blocks across and down. The hardware rounds the frame up to whole blocks, so the last
    /// blocks can lie partly outside the picture.
    pub fn grid(&self) -> (u32, u32) {
        (self.w.div_ceil(BLOCK), self.h.div_ceil(BLOCK))
    }

    /// The vector of the block that holds this pixel.
    pub fn at(&self, x: u32, y: u32) -> Result<[f32; 2], MediaError> {
        let (columns, rows) = self.grid();
        let column = (x / BLOCK).min(columns - 1);
        let row = (y / BLOCK).min(rows - 1);
        Ok(self.vectors()?[(row * columns + column) as usize])
    }

    /// All vectors, row by row.
    pub fn vectors(&self) -> Result<Vec<[f32; 2]>, MediaError> {
        let (columns, rows) = self.grid();
        let mut out = Vec::with_capacity(columns as usize * rows as usize);
        let lock = Lock::new(&self.buffer, CVPixelBufferLockFlags::ReadOnly)?;
        let start = CVPixelBufferGetBaseAddress(&self.buffer).cast::<u8>();
        if start.is_null() {
            return Err(MediaError::Create("motion vector address"));
        }
        let stride = CVPixelBufferGetBytesPerRow(&self.buffer);
        for row in 0..rows as usize {
            // SAFETY: the buffer is mapped while `lock` lives, has `rows` rows of `stride` bytes, and
            // each row holds `columns` pairs of 16-bit values, which its format and size say.
            let row = unsafe {
                std::slice::from_raw_parts(
                    start.add(row * stride).cast::<[u16; 2]>(),
                    columns as usize,
                )
            };
            out.extend(row.iter().map(|v| v.map(half)));
        }
        drop(lock);
        Ok(out)
    }
}

/// Widens a 16-bit float.
pub(crate) fn half(bits: u16) -> f32 {
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exponent = i32::from(bits >> 10 & 31);
    let fraction = f32::from(bits & 1023) / 1024.0;
    sign * match exponent {
        0 => fraction * 2f32.powi(-14),
        31 if fraction == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + fraction) * 2f32.powi(exponent - 15),
    }
}

#[cfg(test)]
mod tests {
    use super::half;

    #[test]
    fn half_floats_are_widened() {
        for (bits, value) in [
            (0x0000, 0.0),
            (0x3C00, 1.0),
            (0xCE00, -24.0),
            (0x4800, 8.0),
            (0x3400, 0.25),
            (0x7BFF, 65504.0),
            (0x0001, 2f32.powi(-24)),
        ] {
            assert_eq!(half(bits), value, "{bits:#06x}");
        }
    }
}
