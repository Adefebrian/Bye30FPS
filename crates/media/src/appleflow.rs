//! Motion between two pictures, found by Apple's optical flow. The one place that has a session for it.

use objc2::AnyThread;
use objc2::runtime::ProtocolObject;
use objc2_core_video::{kCVPixelBufferHeightKey, kCVPixelBufferWidthKey};
use objc2_foundation::{NSNumber, NSString};
use objc2_video_toolbox::*;

use crate::processor::{Moment, Pending, Session, Surface, SurfacePool};
use crate::{Gpu, MediaError};

/// Finds where everything in one picture is in the next, and the reverse.
///
/// Meant for one worker thread, like the generator that uses it.
pub(crate) struct Flow {
    session: Session,
    grid: (u32, u32),
    pictures: SurfacePool,
    /// From the first picture to the second, and back.
    vectors: [Surface; 2],
    into: objc2::rc::Retained<VTFrameProcessorOpticalFlow>,
    moment: Moment,
}

// SAFETY: `into` only wraps the two buffers of `vectors` and is never changed. Everything else is Send.
unsafe impl Send for Flow {}

impl Flow {
    pub(crate) fn is_supported() -> bool {
        // SAFETY: only asks whether the class works here.
        unsafe { VTOpticalFlowConfiguration::isSupported() }
    }

    /// Slow: it starts a session, see [`Session::start`].
    pub(crate) fn new(gpu: &Gpu, size: (u32, u32)) -> Result<Flow, MediaError> {
        let configuration = configuration(size)?;
        let session = Session::start(ProtocolObject::from_ref(&*configuration))?;
        let grid = grid(size)?;
        let vectors = SurfacePool::vectors(gpu, grid)?;
        let vectors = [vectors.surface()?, vectors.surface()?];
        // SAFETY: both buffers are backed by IOSurfaces of the size and format that the configuration asks for.
        let into = unsafe {
            VTFrameProcessorOpticalFlow::initWithForwardFlow_backwardFlow(
                VTFrameProcessorOpticalFlow::alloc(),
                vectors[0].buffer(),
                vectors[1].buffer(),
            )
        }
        .ok_or(MediaError::Create("buffers for optical flow"))?;
        Ok(Flow {
            session,
            grid,
            pictures: SurfacePool::pictures(gpu, size)?,
            vectors,
            into,
            moment: Moment::default(),
        })
    }

    /// A place for a picture to compare, of the size of this flow, which may be much smaller than what is shown. Fill it with red, green and blue as they are shown, 0 to 1.
    pub(crate) fn picture(&self) -> Result<Surface, MediaError> {
        self.pictures.surface()
    }

    /// Looks for the motion from `a` to `b`, both of which must be complete. `follows` says that `a` was `b` the last
    /// time, which saves work. The vectors are there when what it returns has been waited for.
    pub(crate) fn start(
        &mut self,
        a: &Surface,
        b: &Surface,
        follows: bool,
    ) -> Result<Pending, MediaError> {
        let from = self.moment;
        self.moment = from.next();
        let mode = if follows {
            VTOpticalFlowParametersSubmissionMode::Sequential
        } else {
            VTOpticalFlowParametersSubmissionMode::Random
        };
        // SAFETY: the pictures have the size and format of the session, and so do the buffers for the vectors.
        let parameters = unsafe {
            VTOpticalFlowParameters::initWithSourceFrame_nextFrame_submissionMode_destinationOpticalFlow(
                VTOpticalFlowParameters::alloc(),
                &*a.at(from)?,
                &*b.at(self.moment)?,
                mode,
                &self.into,
            )
        }
        .ok_or(MediaError::Create("work for optical flow"))?;
        self.session.process(ProtocolObject::from_ref(&*parameters))
    }

    /// The vectors of the last pair, from A to B, in cells of the grid. They stay until the next [`Flow::start`].
    pub(crate) fn forward(&self) -> &Surface {
        &self.vectors[0]
    }

    /// The same from B to A.
    pub(crate) fn backward(&self) -> &Surface {
        &self.vectors[1]
    }

    /// Both together, as frame rate conversion takes them.
    pub(crate) fn vectors(&self) -> &VTFrameProcessorOpticalFlow {
        &self.into
    }

    /// Vectors across and down.
    pub(crate) fn grid(&self) -> (u32, u32) {
        self.grid
    }
}

fn configuration(
    (w, h): (u32, u32),
) -> Result<objc2::rc::Retained<VTOpticalFlowConfiguration>, MediaError> {
    // SAFETY: an unsupported size gives nothing.
    unsafe {
        VTOpticalFlowConfiguration::initWithFrameWidth_frameHeight_qualityPrioritization_revision(
            VTOpticalFlowConfiguration::alloc(),
            w as isize,
            h as isize,
            VTOpticalFlowConfigurationQualityPrioritization::Normal,
            VTOpticalFlowConfiguration::defaultRevision(),
        )
    }
    .ok_or(MediaError::Create("optical flow for this size"))
}

/// How many vectors there are across and down for pictures of this size.
pub(crate) fn grid(size: (u32, u32)) -> Result<(u32, u32), MediaError> {
    const REFUSED: MediaError = MediaError::Create("grid of optical flow");
    // SAFETY: only reads, and the keys are constant strings that CoreVideo defines.
    let (attributes, keys) = unsafe {
        (
            configuration(size)?.destinationPixelBufferAttributes(),
            [kCVPixelBufferWidthKey, kCVPixelBufferHeightKey],
        )
    };
    let [w, h] = keys.map(|key| {
        let value = attributes.objectForKey(&NSString::from_str(&key.to_string()))?;
        Some(value.downcast_ref::<NSNumber>()?.as_u32())
    });
    Ok((w.ok_or(REFUSED)?, h.ok_or(REFUSED)?))
}
