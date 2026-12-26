//! What Apple's frame processors have in common: sessions, pictures in half floats, and waiting for them.

use std::mem::ManuallyDrop;
use std::ptr::NonNull;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering::{AcqRel, Acquire, Release};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use block2::RcBlock;
use objc2::AnyThread;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_core_foundation::CFRetained;
use objc2_core_media::CMTime;
use objc2_core_video::*;
use objc2_foundation::NSError;
use objc2_metal::{MTLPixelFormat, MTLTexture};
use objc2_video_toolbox::*;

use crate::frame::{new_buffer, new_pool};
use crate::{Gpu, MediaError, Texture, awake, guard};

/// A buffer of half floats: a picture for one of Apple's processors, or the motion that one of them found.
///
/// Cloning is cheap and shares the pixels. VideoToolbox knows nothing of the GPU work of this app, so work that fills
/// one must have completed before it is handed over, and the other way round.
#[derive(Clone)]
pub(crate) struct Surface {
    buffer: CFRetained<CVPixelBuffer>,
    texture: Texture,
}

// SAFETY: CoreVideo buffers have atomic reference counts and may be used from any thread, see `Frame`.
unsafe impl Send for Surface {}
// SAFETY: as above.
unsafe impl Sync for Surface {}

impl Surface {
    pub(crate) fn metal(&self) -> &ProtocolObject<dyn MTLTexture> {
        self.texture.metal()
    }

    pub(crate) fn buffer(&self) -> &CVPixelBuffer {
        &self.buffer
    }

    /// For VideoToolbox, as the picture of this moment. Only the order of the moments counts.
    pub(crate) fn at(&self, moment: Moment) -> Result<Retained<VTFrameProcessorFrame>, MediaError> {
        frame_at(&self.buffer, moment)
    }
}

/// A buffer for VideoToolbox, as the picture of this moment. Only the order of the moments counts.
pub(crate) fn frame_at(
    buffer: &CVPixelBuffer,
    moment: Moment,
) -> Result<Retained<VTFrameProcessorFrame>, MediaError> {
    // SAFETY: the buffer is backed by an IOSurface, as the pools here make them. Without one there is no frame.
    unsafe {
        VTFrameProcessorFrame::initWithBuffer_presentationTimeStamp(
            VTFrameProcessorFrame::alloc(),
            buffer,
            CMTime::new(moment.0, Moment::PER_FRAME as i32 * 30),
        )
    }
    .ok_or(MediaError::Create("frame for VideoToolbox"))
}

/// A place in the sequence that a processor sees.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Moment(i64);

impl Moment {
    const PER_FRAME: i64 = 1000;

    /// The next real frame.
    pub(crate) fn next(self) -> Moment {
        Moment(self.0 + Self::PER_FRAME)
    }

    /// Between this real frame and the next.
    pub(crate) fn between(self, phase: f32) -> Moment {
        Moment(self.0 + (phase * Self::PER_FRAME as f32) as i64)
    }
}

/// Reuses the memory of [`Surface`]s of one size and format.
pub(crate) struct SurfacePool {
    gpu: Gpu,
    pool: CFRetained<CVPixelBufferPool>,
    format: MTLPixelFormat,
}

// SAFETY: as for `FramePool`.
unsafe impl Send for SurfacePool {}

impl SurfacePool {
    /// Red, green and blue, which all of Apple's processors for motion want.
    pub(crate) fn pictures(gpu: &Gpu, (w, h): (u32, u32)) -> Result<SurfacePool, MediaError> {
        Self::new(
            gpu,
            (w, h),
            kCVPixelFormatType_64RGBAHalf,
            MTLPixelFormat::RGBA16Float,
        )
    }

    /// Vectors: across in red, down in green.
    pub(crate) fn vectors(gpu: &Gpu, (w, h): (u32, u32)) -> Result<SurfacePool, MediaError> {
        Self::new(
            gpu,
            (w, h),
            kCVPixelFormatType_TwoComponent16Half,
            MTLPixelFormat::RG16Float,
        )
    }

    fn new(
        gpu: &Gpu,
        (w, h): (u32, u32),
        video: u32,
        format: MTLPixelFormat,
    ) -> Result<SurfacePool, MediaError> {
        Ok(SurfacePool {
            gpu: gpu.clone(),
            pool: new_pool(w, h, video)?,
            format,
        })
    }

    /// One that nobody uses. It holds old pixels.
    pub(crate) fn surface(&self) -> Result<Surface, MediaError> {
        let buffer = new_buffer(&self.pool)?;
        let texture = Texture::of(&self.gpu, &buffer, 0, self.format, true)?;
        Ok(Surface { buffer, texture })
    }
}

/// A running session of a frame processor.
pub(crate) struct Session {
    processor: Retained<VTFrameProcessor>,
    /// Whether it still has work. The processors stop for seconds at times.
    busy: Arc<AtomicBool>,
}

// SAFETY: VideoToolbox's frame processors may be called from any thread as long as calls do not overlap. A session is
// not Sync, so they do not.
unsafe impl Send for Session {}

impl Session {
    /// Takes 0.3 seconds, and up to 9 the first time that this Mac sees a size.
    pub(crate) fn start(
        configuration: &ProtocolObject<dyn VTFrameProcessorConfiguration>,
    ) -> Result<Session, MediaError> {
        autoreleasepool(|_| {
            // SAFETY: a new object, and a configuration that VideoToolbox made.
            unsafe {
                let session = VTFrameProcessor::new();
                session
                    .startSessionWithConfiguration_error(configuration)
                    .map_err(|error| failed(&error))?;
                Ok(Session {
                    processor: session,
                    busy: Arc::default(),
                })
            }
        })
    }

    /// Hands over one piece of work. The pictures in it must be complete, and nobody may touch those that it fills
    /// until [`Pending::wait`] has returned. Refused while there was no answer to the last one, for which nobody waits any
    /// more: all of them would pile up, with their pictures.
    pub(crate) fn process(
        &self,
        parameters: &ProtocolObject<dyn VTFrameProcessorParameters>,
    ) -> Result<Pending, MediaError> {
        if self.busy.swap(true, AcqRel) {
            return Err(MediaError::Timeout("VTFrameProcessor"));
        }
        let pending = Pending::default();
        let (answer, busy) = (pending.0.clone(), self.busy.clone());
        let work = Mutex::new(Some(awake::hold()));
        let handler = RcBlock::new(
            move |_: NonNull<ProtocolObject<dyn VTFrameProcessorParameters>>,
                  error: *mut NSError| {
                guard(|| {
                    // SAFETY: the error, if there is one, is valid during the call.
                    let error = unsafe { error.as_ref() };
                    let result = error.map_or(Ok(()), |error| Err(failed(error)));
                    drop(work.lock().unwrap_or_else(PoisonError::into_inner).take());
                    busy.store(false, Release);
                    let (place, arrived) = &*answer;
                    *place.lock().unwrap_or_else(PoisonError::into_inner) = Some(result);
                    arrived.notify_all();
                });
            },
        );
        // SAFETY: the parameters are for this kind of session. VideoToolbox keeps them, and the buffers in them, until
        // it is done. It copies the block, which owns the place for the answer and what keeps a core awake until then.
        unsafe {
            self.processor
                .processWithParameters_completionHandler(parameters, &handler);
        }
        Ok(pending)
    }
}

impl Drop for Session {
    /// Returns at once, whatever the session still does, see [`Ending`].
    fn drop(&mut self) {
        let ending = Ending {
            processor: ManuallyDrop::new(self.processor.clone()),
            busy: self.busy.clone(),
        };
        let thread = std::thread::Builder::new().name("end of an engine".into());
        // Without a thread it is never ended, as if it did not answer.
        let _ = thread.spawn(move || ending.end());
    }
}

/// A session that nobody needs any more. VideoToolbox crashes when one ends while it has work, and also while its own code
/// around the answer still runs. One that never answers is left as it is, with its memory.
struct Ending {
    processor: ManuallyDrop<Retained<VTFrameProcessor>>,
    busy: Arc<AtomicBool>,
}

// SAFETY: as for the session itself, which has given it up.
unsafe impl Send for Ending {}

impl Ending {
    /// The longest that it is waited for.
    const LIMIT: Duration = Duration::from_secs(20);
    /// Between two looks.
    const LOOK: Duration = Duration::from_millis(5);
    /// From its answer until nothing of its work runs any more. Microseconds were seen.
    const REST: Duration = Duration::from_millis(50);

    fn end(self) {
        let from = Instant::now();
        while self.busy.load(Acquire) {
            if from.elapsed() > Self::LIMIT {
                return;
            }
            std::thread::sleep(Self::LOOK);
        }
        std::thread::sleep(Self::REST);
        autoreleasepool(|_| {
            // SAFETY: the session was started, nobody else has it, and it has no work.
            unsafe { self.processor.endSession() };
            drop(ManuallyDrop::into_inner(self.processor));
        });
    }
}

/// What came of it, as soon as it has.
type Outcome = Mutex<Option<Result<(), MediaError>>>;

/// Work that a session has.
#[derive(Default)]
#[must_use]
pub(crate) struct Pending(Arc<(Outcome, Condvar)>);

impl Pending {
    /// The longest a pair can take. Beyond it the answer will not come: the usual time is 5 to 30 ms.
    const LIMIT: Duration = Duration::from_millis(250);
    /// The first work of a session loads its model.
    const FIRST: Duration = Duration::from_secs(20);

    pub(crate) fn wait(self) -> Result<(), MediaError> {
        self.wait_for(Self::LIMIT)
    }

    /// For the first work of a session, never while pictures wait for it.
    pub(crate) fn wait_long(self) -> Result<(), MediaError> {
        self.wait_for(Self::FIRST)
    }

    fn wait_for(self, limit: Duration) -> Result<(), MediaError> {
        let (place, arrived) = &*self.0;
        let answer = place.lock().unwrap_or_else(PoisonError::into_inner);
        let (mut answer, _) = arrived
            .wait_timeout_while(answer, limit, |answer| answer.is_none())
            .unwrap_or_else(PoisonError::into_inner);
        answer
            .take()
            .unwrap_or(Err(MediaError::Timeout("VTFrameProcessor")))
    }
}

fn failed(error: &NSError) -> MediaError {
    MediaError::VideoToolbox {
        call: "VTFrameProcessor",
        code: error.code() as i32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Gpu;
    use crate::appleflow::Flow;

    /// When the size or the mode changes, engines go while pictures run. VideoToolbox crashes if a session ends while it still
    /// has work, or just after its answer.
    #[test]
    fn sessions_may_go_while_they_work() {
        if !Flow::is_supported() {
            println!("this Mac does not have Apple's optical flow");
            return;
        }
        let gpu = Gpu::new().unwrap();
        for round in 0..40 {
            let mut flow = Flow::new(&gpu, (640, 360)).unwrap();
            let (a, b) = (flow.picture().unwrap(), flow.picture().unwrap());
            flow.start(&a, &b, false).unwrap().wait_long().unwrap();
            let pending = flow.start(&b, &a, true).unwrap();
            // At any time of the work, which takes about 6 ms, and around its end.
            std::thread::sleep(Duration::from_micros(round * 250));
            let started = Instant::now();
            drop(flow);
            let took = started.elapsed();
            assert!(took < Duration::from_millis(10), "waited {took:?} for it");
            pending.wait().unwrap();
        }
    }
}
