//! Apple's low latency super resolution. It takes no picture wider or higher than 1280 pixels when it enlarges by 1.5,
//! so the frame goes through in overlapping tiles, which the GPU cuts out and joins again.
//!
//! It can also double the size, with tiles of up to 960 pixels and in two thirds of the time. That is another model. It
//! was further from the original than this one in every picture tried, and about as good as MetalFX.

use std::ptr::NonNull;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use block2::RcBlock;
use objc2::AnyThread;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_core_media::CMTime;
use objc2_foundation::NSError;
use objc2_metal::*;
use objc2_video_toolbox::*;

use super::{Axis, Fitter, Started, Tiles, Upscaled};
use crate::{Frame, FramePool, Gpu, MediaError, guard};

const FACTOR: f32 = 1.5;
/// The longest side of a picture that it enlarges by this factor.
const MOST: u32 = 1280;
/// Pixels of the source that tiles share at least.
const OVERLAP: u32 = 16;
/// Pixels of the source over which one tile fades into the next. The rest of the overlap is not used: the model sees
/// nothing beyond the edge of a tile, so what it makes there is worse.
const FADE: f32 = 4.0;
/// How much of what the model makes is used at full sharpness. Half of this was closest to the original on real frames of
/// a game. From about this on the edges are harder than in the original.
const MOST_SHARE: f32 = 0.6;
/// A session takes one tile at a time and waits in between. With two, the next tile is there already.
const SESSIONS: usize = 2;

pub(super) struct Neural {
    shared: Arc<Shared>,
    output: FramePool,
}

struct Shared {
    gpu: Gpu,
    fitter: Fitter,
    places: [Axis; 2],
    layout: Tiles,
    sources: Vec<Frame>,
    results: Vec<Frame>,
    sessions: Vec<Retained<VTFrameProcessor>>,
    /// What to do with each tile: always the same, as the tiles stay in place.
    requests: Vec<Retained<VTLowLatencySuperResolutionScalerParameters>>,
    work: Mutex<Option<Work>>,
    idle: Condvar,
}

// SAFETY: VideoToolbox's frame processors may be called from any thread as long as calls do not overlap. Only the
// thread that has the one `Work` there is calls them, and `drop` waits for it. Requests are never changed. Everything
// else is Send and Sync.
unsafe impl Send for Shared {}
// SAFETY: as above.
unsafe impl Sync for Shared {}

/// The frame that is being enlarged.
struct Work {
    frame: Frame,
    share: f32,
    made: Frame,
    done: Box<dyn FnOnce(Result<Upscaled, MediaError>) + Send>,
    tiles_left: usize,
    error: Option<MediaError>,
    started: Instant,
    neural: Duration,
    gpu: Duration,
}

pub(super) fn is_supported() -> bool {
    // SAFETY: only asks whether the class works here.
    unsafe { VTLowLatencySuperResolutionScalerConfiguration::isSupported() }
}

impl Neural {
    pub(super) fn new(
        gpu: &Gpu,
        source: (u32, u32),
        target: (u32, u32),
    ) -> Result<Neural, MediaError> {
        const REFUSED: MediaError = MediaError::Create("AI Upscale for this size");
        let sides = [source.0, source.1].map(|side| Axis::new(side, MOST, OVERLAP));
        let [Some(across), Some(down)] = sides else {
            return Err(REFUSED);
        };
        let (w, h) = (across.tile(), down.tile());
        // SAFETY: only asks. An unsupported size gets an empty list.
        let factors = unsafe {
            VTLowLatencySuperResolutionScalerConfiguration::supportedScaleFactorsForFrameWidth_frameHeight(
                w as isize, h as isize,
            )
        };
        if !is_supported() || !factors.iter().any(|f| f.as_f32() == FACTOR) {
            return Err(REFUSED);
        }
        let places = [across, down];
        let frames = |factor: f32| -> Result<Vec<Frame>, MediaError> {
            let [w, h] = [w, h].map(|side| (side as f32 * factor) as u32);
            let pool = FramePool::new(w, h)?;
            let count = across.count() * down.count();
            (0..count).map(|_| pool.frame(0, 0)).collect()
        };
        let (sources, results) = (frames(1.0)?, frames(FACTOR)?);
        let requests = sources.iter().zip(&results);
        let requests = requests
            .map(|(source, result)| request(source, result))
            .collect::<Result<_, _>>()?;
        let sessions = (0..SESSIONS)
            .map(|_| session(w, h))
            .collect::<Result<_, _>>()?;
        Ok(Neural {
            shared: Arc::new(Shared {
                gpu: gpu.clone(),
                fitter: Fitter::new(gpu, "fit_luma")?,
                places,
                layout: Tiles::new(places, [FACTOR; 2], FADE, source, target),
                sources,
                results,
                sessions,
                requests,
                work: Mutex::new(None),
                idle: Condvar::new(),
            }),
            output: FramePool::new(target.0, target.1)?,
        })
    }

    pub(super) fn seams(&self) -> [Vec<u32>; 2] {
        let scale = self.shared.layout.source_scale;
        [0, 1].map(|side| {
            let seams = self.shared.places[side].seams();
            seams.map(|at| (at / scale[side]).round() as u32).collect()
        })
    }

    pub(super) fn upscale(
        &mut self,
        frame: &Frame,
        share: f32,
        done: impl FnOnce(Result<Upscaled, MediaError>) + Send + 'static,
    ) -> Started {
        let shared = &self.shared;
        if shared.work().is_some() {
            return Started::Busy;
        }
        let made = match self.output.frame(frame.pts_ns(), frame.arrival_ns()) {
            Ok(made) => made,
            Err(error) => {
                done(Err(error));
                return Started::Later;
            }
        };
        frame.copy_tags(&made);
        *shared.work() = Some(Work {
            frame: frame.clone(),
            share,
            made,
            done: Box::new(done),
            tiles_left: shared.requests.len(),
            error: None,
            started: Instant::now(),
            neural: Duration::ZERO,
            gpu: Duration::ZERO,
        });
        if let Err(error) = shared.cut(frame) {
            shared.finish(Err(error));
        }
        Started::Later
    }
}

impl Drop for Neural {
    fn drop(&mut self) {
        let work = self.shared.work();
        // A frame takes about 0.01 seconds. If it never ends, waiting for ever does not help.
        let time = Duration::from_secs(1);
        drop(
            self.shared
                .idle
                .wait_timeout_while(work, time, |w| w.is_some()),
        );
        for session in &self.shared.sessions {
            // SAFETY: the session is valid and has nothing to do any more.
            unsafe { session.endSession() };
        }
    }
}

impl Shared {
    fn work(&self) -> MutexGuard<'_, Option<Work>> {
        self.work.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Copies the tiles out of the frame, and goes on from there.
    fn cut(self: &Arc<Self>, frame: &Frame) -> Result<(), MediaError> {
        let gpu = &self.gpu;
        let commands = gpu.command_buffer()?;
        let encoder = commands
            .blitCommandEncoder()
            .ok_or(MediaError::Create("blit encoder"))?;
        let encoded = self.copy_tiles(frame, &encoder);
        encoder.endEncoding();
        encoded?;
        let shared = self.clone();
        gpu.commit_then(&commands, frame.clone(), move |result| match result {
            Ok(time) => shared.scale(time),
            Err(error) => shared.finish(Err(error)),
        });
        Ok(())
    }

    fn copy_tiles(
        &self,
        frame: &Frame,
        encoder: &ProtocolObject<dyn MTLBlitCommandEncoder>,
    ) -> Result<(), MediaError> {
        let [across, down] = self.places;
        let places = down
            .starts()
            .flat_map(|top| across.starts().map(move |left| (left, top)));
        for (tile, (left, top)) in self.sources.iter().zip(places) {
            let planes = [
                (frame.luma(&self.gpu)?, tile.luma(&self.gpu)?, 1),
                // A pixel of colour stands for two by two of the picture.
                (frame.chroma(&self.gpu)?, tile.chroma(&self.gpu)?, 2),
            ];
            for (from, to, shrink) in planes {
                let origin = MTLOrigin {
                    x: (left / shrink) as usize,
                    y: (top / shrink) as usize,
                    z: 0,
                };
                let size = MTLSize {
                    width: to.metal().width(),
                    height: to.metal().height(),
                    depth: 1,
                };
                // SAFETY: the tile lies inside the frame and fills its own texture, both have the same format, and
                // the frame is kept until the GPU is done.
                unsafe {
                    encoder.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                        from.metal(), 0, 0, origin, size, to.metal(), 0, 0, MTLOrigin { x: 0, y: 0, z: 0 },
                    );
                }
            }
        }
        Ok(())
    }

    /// Hands all tiles to the Neural Engine, which does one after the other.
    fn scale(self: &Arc<Self>, gpu_time: Duration) {
        if let Some(work) = &mut *self.work() {
            work.started = Instant::now();
            work.gpu = gpu_time;
        }
        for (index, request) in self.requests.iter().enumerate() {
            let shared = self.clone();
            let handler = RcBlock::new(
                move |_: NonNull<ProtocolObject<dyn VTFrameProcessorParameters>>,
                      error: *mut NSError| {
                    guard(|| {
                        // SAFETY: the error, if there is one, is valid during the call.
                        let error = unsafe { error.as_ref() };
                        autoreleasepool(|_| shared.scaled(error.map(failed)));
                    });
                },
            );
            let session = &self.sessions[index % self.sessions.len()];
            // SAFETY: the request is for this kind of session and for tiles of its size, whose pixels are complete.
            // Nobody touches them before the last handler has run. VideoToolbox copies the block, and all that the
            // block owns is Send.
            unsafe {
                session.processWithParameters_completionHandler(
                    ProtocolObject::from_ref(&**request),
                    &handler,
                );
            }
        }
    }

    /// One tile is finished.
    fn scaled(self: &Arc<Self>, error: Option<MediaError>) {
        let made = {
            let mut work = self.work();
            let Some(work) = &mut *work else { return };
            work.error = work.error.take().or(error);
            work.tiles_left -= 1;
            if work.tiles_left > 0 {
                return;
            }
            work.neural = work.started.elapsed();
            match work.error.take() {
                Some(error) => Err(error),
                None => Ok((work.frame.clone(), work.made.clone(), work.share)),
            }
        };
        if let Err(error) = made.and_then(|(frame, made, share)| self.join(frame, &made, share)) {
            self.finish(Err(error));
        }
    }

    /// Fits the enlarged tiles to the target.
    fn join(self: &Arc<Self>, frame: Frame, made: &Frame, share: f32) -> Result<(), MediaError> {
        let gpu = &self.gpu;
        let commands = gpu.command_buffer()?;
        let tiles = self.results.iter().map(|tile| tile.luma(gpu));
        let tiles = tiles.collect::<Result<Vec<_>, _>>()?;
        let layout = Tiles {
            share: MOST_SHARE * share,
            ..self.layout
        };
        let enlarged = tiles.iter().map(|tile| tile.metal());
        self.fitter
            .draw(gpu, &commands, &frame, enlarged, &layout, made)?;
        let shared = self.clone();
        gpu.commit_filling(&commands, made, frame, move |result| shared.finish(result));
        Ok(())
    }

    /// Ends the work, with the GPU time of the last step or with what went wrong.
    fn finish(&self, result: Result<Duration, MediaError>) {
        let work = self.work().take();
        self.idle.notify_all();
        if let Some(work) = work {
            (work.done)(result.map(|time| Upscaled {
                frame: work.made,
                gpu: work.gpu + time,
                neural: work.neural,
            }));
        }
    }
}

fn session(w: u32, h: u32) -> Result<Retained<VTFrameProcessor>, MediaError> {
    // SAFETY: the size and the factor are supported, which `Neural::new` has asked.
    unsafe {
        let configuration = VTLowLatencySuperResolutionScalerConfiguration::initWithFrameWidth_frameHeight_scaleFactor(
            VTLowLatencySuperResolutionScalerConfiguration::alloc(),
            w as isize,
            h as isize,
            FACTOR,
        );
        let session = VTFrameProcessor::new();
        session
            .startSessionWithConfiguration_error(ProtocolObject::from_ref(&*configuration))
            .map_err(|error| failed(&error))?;
        Ok(session)
    }
}

fn request(
    source: &Frame,
    result: &Frame,
) -> Result<Retained<VTLowLatencySuperResolutionScalerParameters>, MediaError> {
    let wrap = |frame: &Frame| {
        // SAFETY: the buffer is backed by an IOSurface, as every frame is.
        unsafe {
            VTFrameProcessorFrame::initWithBuffer_presentationTimeStamp(
                VTFrameProcessorFrame::alloc(),
                frame.pixel_buffer(),
                CMTime::new(0, 60),
            )
        }
        .ok_or(MediaError::Create("tile for AI Upscale"))
    };
    let (source, result) = (wrap(source)?, wrap(result)?);
    // SAFETY: both frames are valid.
    Ok(unsafe {
        VTLowLatencySuperResolutionScalerParameters::initWithSourceFrame_destinationFrame(
            VTLowLatencySuperResolutionScalerParameters::alloc(),
            &source,
            &result,
        )
    })
}

fn failed(error: &NSError) -> MediaError {
    MediaError::VideoToolbox {
        call: "VTFrameProcessor",
        code: error.code() as i32,
    }
}
