//! Images anywhere between two real frames, by Apple's frame rate conversion.
//!
//! The conversion gets motion that [`Flow`] found on a small copy. It could look for it itself, on the whole picture, but then
//! even one image does not come in time. That of the generator is there sooner and costs no session, but images came out worse
//! with it (30.95 instead of 32.21 dB on recorded play, and an arm in shreds), and the memory was the same.

use objc2::AnyThread;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSNumber};
use objc2_metal::{MTLCommandEncoder, MTLComputeCommandEncoder, MTLTexture};
use objc2_video_toolbox::*;

use crate::appleflow::{self, Flow};
use crate::framegen::{dispatch, encoder, textures, value, wait};
use crate::processor::{Moment, Pending, Session, Surface, SurfacePool};
use crate::still::Unseen;
use crate::{ComputePipeline, Frame, Gpu, MediaError};

/// How wide the small copies are.
const FLOW_WIDTH: u32 = 640;

/// The sessions for one size, and what they saw last. Loading them takes from 0.3 to 9 seconds.
pub(crate) struct Conversion {
    gpu: Gpu,
    session: Session,
    to_picture: ComputePipeline,
    to_small: ComputePipeline,
    to_vectors: ComputePipeline,
    flow: Flow,
    /// The same for the grid that the conversion wants, if that of `flow` is another.
    vectors: Option<Vectors>,
    /// What is being looked for. There can only be one at a time.
    finding: Option<Pending>,
    /// Real and generated ones. One pool for both, because each keeps what it once handed out, 17 MB apiece.
    pictures: SurfacePool,
    /// B of the latest pair, which is usually A of the next.
    last: Option<Picture>,
    moment: Moment,
    /// The moment of the first frame of the pair that the session saw last.
    converted: Option<Moment>,
}

pub(crate) struct ConversionPair {
    a: Picture,
    b: Picture,
    moment: Moment,
}

/// A real frame and its copies.
#[derive(Clone)]
struct Picture {
    frame: Frame,
    full: Surface,
    /// Only to look for motion.
    small: Surface,
}

struct Vectors {
    both: [Surface; 2],
    into: Retained<VTFrameProcessorOpticalFlow>,
}

// SAFETY: `into` only wraps the two buffers of `both` and is never changed.
unsafe impl Send for Vectors {}

impl Conversion {
    pub(crate) fn is_supported() -> bool {
        // SAFETY: only asks whether the class works here.
        Flow::is_supported() && unsafe { VTFrameRateConversionConfiguration::isSupported() }
    }

    pub(crate) fn new(gpu: &Gpu, size: (u32, u32)) -> Result<Conversion, MediaError> {
        let (w, h) = size;
        // SAFETY: an unsupported size gives nothing.
        let configuration = unsafe {
            VTFrameRateConversionConfiguration::initWithFrameWidth_frameHeight_usePrecomputedFlow_qualityPrioritization_revision(
                VTFrameRateConversionConfiguration::alloc(),
                w as isize,
                h as isize,
                true,
                VTFrameRateConversionConfigurationQualityPrioritization::Normal,
                VTFrameRateConversionConfiguration::defaultRevision(),
            )
        }
        .ok_or(MediaError::Create("frame rate conversion for this size"))?;
        let small = FLOW_WIDTH.min(w);
        let flow = Flow::new(gpu, (small, (small * h / w).next_multiple_of(2)))?;
        let wanted = appleflow::grid(size)?;
        let vectors = if wanted == flow.grid() {
            None
        } else {
            Some(Vectors::new(gpu, wanted)?)
        };
        let mut new = Conversion {
            gpu: gpu.clone(),
            session: Session::start(ProtocolObject::from_ref(&*configuration))?,
            to_picture: gpu.pipeline("apple_picture")?,
            to_small: gpu.pipeline("apple_small_picture")?,
            to_vectors: gpu.pipeline("apple_vectors")?,
            flow,
            vectors,
            finding: None,
            pictures: SurfacePool::pictures(gpu, size)?,
            last: None,
            moment: Moment::default(),
            converted: None,
        };
        new.warm_up()?;
        Ok(new)
    }

    /// Both sessions load their models with the first work they get, for some hundred milliseconds. Here nobody waits.
    fn warm_up(&mut self) -> Result<(), MediaError> {
        let small = self.flow.picture()?;
        self.flow.start(&small, &small, false)?.wait_long()?;
        let picture = self.pictures.surface()?;
        let moment = self.moment;
        let (_image, pending) = self.start([&picture, &picture], moment, 0.5)?;
        pending.wait_long()?;
        // A gap, so that nothing takes the blank picture for the frame before.
        self.moment = moment.next().next();
        self.converted = None;
        Ok(())
    }

    /// Copies what it has not seen yet and lets it look for motion, which is there after [`Conversion::finish`].
    pub(crate) fn begin(
        &mut self,
        a: &Frame,
        b: &Frame,
        unseen: &Unseen,
    ) -> Result<ConversionPair, MediaError> {
        // A pair that was a cut may have left its search running.
        if let Some(finding) = self.finding.take() {
            finding.wait()?;
        }
        let last = self.last.take().filter(|last| last.frame.is_same(a));
        let follows = last.is_some();
        let commands = self.gpu.command_buffer()?;
        let pictures = {
            let encoder = encoder(&commands)?;
            let a = match last {
                Some(last) => Ok(last),
                None => self.copy(a, unseen, &encoder),
            };
            let pictures = a.and_then(|a| Ok((a, self.copy(b, unseen, &encoder)?)));
            encoder.endEncoding();
            pictures
        };
        let (a, b) = pictures?;
        self.gpu.commit(&commands, (a.clone(), b.clone()));
        wait(&commands)?;
        self.finding = Some(self.flow.start(&a.small, &b.small, follows)?);
        // After a gap in the sequence there is one in the moments too, by which the session knows.
        let moment = if follows {
            self.moment
        } else {
            self.moment.next()
        };
        self.moment = moment.next();
        self.last = Some(b.clone());
        Ok(ConversionPair { a, b, moment })
    }

    fn copy(
        &self,
        frame: &Frame,
        unseen: &Unseen,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    ) -> Result<Picture, MediaError> {
        let picture = Picture {
            frame: frame.clone(),
            full: self.pictures.surface()?,
            small: self.flow.picture()?,
        };
        let (luma, chroma) = (frame.luma(&self.gpu)?, frame.chroma(&self.gpu)?);
        value(encoder, 0, &unseen.inside);
        let copy = |to: &Surface, pipeline: &ComputePipeline| {
            let to = to.metal();
            textures(encoder, &[luma.metal(), chroma.metal(), unseen.still, to]);
            dispatch(encoder, pipeline, to.width(), to.height());
        };
        copy(&picture.full, &self.to_picture);
        copy(&picture.small, &self.to_small);
        Ok(picture)
    }

    /// Waits for the motion of the pair that was begun last.
    pub(crate) fn finish(&mut self) -> Result<(), MediaError> {
        const GONE: MediaError = MediaError::Create("motion for this pair");
        self.finding.take().ok_or(GONE)?.wait()?;
        if let Some(vectors) = &self.vectors {
            let commands = self.gpu.command_buffer()?;
            let encoder = encoder(&commands)?;
            let found = self.motion();
            for (from, to) in found.into_iter().zip(&vectors.both) {
                textures(&encoder, &[from.metal(), to.metal()]);
                let (w, h) = (to.metal().width(), to.metal().height());
                dispatch(&encoder, &self.to_vectors, w, h);
            }
            encoder.endEncoding();
            let keep = (found.map(Surface::clone), vectors.both.clone());
            self.gpu.commit(&commands, keep);
            wait(&commands)?;
        }
        Ok(())
    }

    /// Motion from A to B and back, in cells of its own grid, after [`Conversion::finish`].
    pub(crate) fn motion(&self) -> [&Surface; 2] {
        [self.flow.forward(), self.flow.backward()]
    }

    /// The image at this phase, when it is complete. Those of one pair have to come before the next pair is begun.
    pub(crate) fn image(
        &mut self,
        pair: &ConversionPair,
        phase: f32,
    ) -> Result<Surface, MediaError> {
        let (image, pending) = self.start([&pair.a.full, &pair.b.full], pair.moment, phase)?;
        let made = pending.wait();
        if made.is_err() {
            // Whatever it remembers is not to be trusted.
            self.converted = None;
        }
        made.map(|()| image)
    }

    fn start(
        &mut self,
        [a, b]: [&Surface; 2],
        moment: Moment,
        phase: f32,
    ) -> Result<(Surface, Pending), MediaError> {
        let made = self.pictures.surface()?;
        let mode = if self.converted == Some(moment) {
            VTFrameRateConversionParametersSubmissionMode::SequentialReferencesUnchanged
        } else if self.converted.map(Moment::next) == Some(moment) {
            VTFrameRateConversionParametersSubmissionMode::Sequential
        } else {
            VTFrameRateConversionParametersSubmissionMode::Random
        };
        // Until it has taken this work.
        self.converted = None;
        let vectors = match &self.vectors {
            Some(vectors) => &*vectors.into,
            None => self.flow.vectors(),
        };
        let to = made.at(moment.between(phase))?;
        // SAFETY: all pictures have the size and format of the session, the vectors are for its grid, and there is one
        // phase for the one image.
        let parameters = unsafe {
            VTFrameRateConversionParameters::initWithSourceFrame_nextFrame_opticalFlow_interpolationPhase_submissionMode_destinationFrames(
                VTFrameRateConversionParameters::alloc(),
                &*a.at(moment)?,
                &*b.at(moment.next())?,
                Some(vectors),
                &NSArray::from_retained_slice(&[NSNumber::new_f32(phase)]),
                mode,
                &NSArray::from_retained_slice(&[to]),
            )
        }
        .ok_or(MediaError::Create("work for frame rate conversion"))?;
        let pending = self
            .session
            .process(ProtocolObject::from_ref(&*parameters))?;
        self.converted = Some(moment);
        Ok((made, pending))
    }
}

impl Vectors {
    fn new(gpu: &Gpu, grid: (u32, u32)) -> Result<Vectors, MediaError> {
        let pool = SurfacePool::vectors(gpu, grid)?;
        let both = [pool.surface()?, pool.surface()?];
        // SAFETY: both buffers are backed by IOSurfaces of the size and format that the conversion asks for.
        let into = unsafe {
            VTFrameProcessorOpticalFlow::initWithForwardFlow_backwardFlow(
                VTFrameProcessorOpticalFlow::alloc(),
                both[0].buffer(),
                both[1].buffer(),
            )
        }
        .ok_or(MediaError::Create("buffers for optical flow"))?;
        Ok(Vectors { both, into })
    }
}
