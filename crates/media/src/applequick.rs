//! One image in the middle of two real frames, by Apple's low latency interpolation.
//!
//! It works on luma and chroma as the frames have them, and every pair stands for itself. The image is always in the middle,
//! so it is started as soon as both frames are there, while the rest still looks for a cut.

use objc2::AnyThread;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSNumber};
use objc2_metal::{MTLCommandEncoder, MTLComputeCommandEncoder};
use objc2_video_toolbox::*;

use crate::framegen::{dispatch, encoder, textures, value, wait};
use crate::processor::{Moment, Pending, Session, frame_at};
use crate::still::Unseen;
use crate::{ComputePipeline, Frame, FramePool, Gpu, MediaError};

pub(crate) struct Quick {
    gpu: Gpu,
    session: Session,
    to_copy: ComputePipeline,
    /// Copies of real frames, and images.
    pictures: FramePool,
    moment: Moment,
    /// The image of the pair that was begun last.
    making: Option<(Moment, Frame, Pending)>,
}

/// The copies of a pair.
pub(crate) struct QuickPair {
    a: Frame,
    b: Frame,
    moment: Moment,
}

impl Quick {
    pub(crate) fn is_supported() -> bool {
        // SAFETY: only asks whether the class works here.
        unsafe { VTLowLatencyFrameInterpolationConfiguration::isSupported() }
    }

    /// Takes a moment, because it has loaded its model when it returns.
    pub(crate) fn new(gpu: &Gpu, (w, h): (u32, u32)) -> Result<Quick, MediaError> {
        // SAFETY: an unsupported size gives nothing.
        let configuration = unsafe {
            VTLowLatencyFrameInterpolationConfiguration::initWithFrameWidth_frameHeight_numberOfInterpolatedFrames(
                VTLowLatencyFrameInterpolationConfiguration::alloc(),
                w as isize,
                h as isize,
                1,
            )
        }
        .ok_or(MediaError::Create("frame interpolation for this size"))?;
        let mut new = Quick {
            gpu: gpu.clone(),
            session: Session::start(ProtocolObject::from_ref(&*configuration))?,
            to_copy: gpu.pipeline("apple_copy")?,
            pictures: FramePool::new(w, h)?,
            moment: Moment::default(),
            making: None,
        };
        let blank = new.pictures.frame(0, 0)?;
        let (_image, pending) = new.start(&blank, &blank, new.moment)?;
        pending.wait_long()?;
        new.moment = new.moment.next().next();
        Ok(new)
    }

    /// Copies both frames and starts the image. A as well, though it was B of the last pair: by now more may be known about
    /// what it must not see.
    pub(crate) fn begin(
        &mut self,
        a: &Frame,
        b: &Frame,
        unseen: &Unseen,
    ) -> Result<QuickPair, MediaError> {
        // That of a cut was not asked for.
        if let Some((.., pending)) = self.making.take() {
            pending.wait()?;
        }
        let commands = self.gpu.command_buffer()?;
        let copies = {
            let encoder = encoder(&commands)?;
            let of_a = self.copy(a, unseen, &encoder);
            let copies = of_a.and_then(|of_a| Ok((of_a, self.copy(b, unseen, &encoder)?)));
            encoder.endEncoding();
            copies
        };
        let (of_a, of_b) = copies?;
        let keep = (a.clone(), b.clone(), of_a.clone(), of_b.clone());
        self.gpu.commit(&commands, keep);
        wait(&commands)?;
        let moment = self.moment;
        self.moment = moment.next();
        let (image, pending) = self.start(&of_a, &of_b, moment)?;
        self.making = Some((moment, image, pending));
        Ok(QuickPair {
            a: of_a,
            b: of_b,
            moment,
        })
    }

    fn copy(
        &self,
        frame: &Frame,
        unseen: &Unseen,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    ) -> Result<Frame, MediaError> {
        let copy = self.pictures.frame(frame.pts_ns(), frame.arrival_ns())?;
        frame.copy_tags(&copy);
        let (luma, chroma) = (frame.luma(&self.gpu)?, frame.chroma(&self.gpu)?);
        let (to_luma, to_chroma) = (copy.luma(&self.gpu)?, copy.chroma(&self.gpu)?);
        textures(
            encoder,
            &[
                luma.metal(),
                chroma.metal(),
                unseen.still,
                to_luma.metal(),
                to_chroma.metal(),
            ],
        );
        value(encoder, 0, &unseen.inside);
        let (w, h) = frame.size();
        dispatch(encoder, &self.to_copy, w as usize / 2, h as usize / 2);
        Ok(copy)
    }

    /// The image, when it is complete.
    pub(crate) fn image(&mut self, pair: &QuickPair) -> Result<Frame, MediaError> {
        let making = match self.making.take() {
            Some((moment, image, pending)) if moment == pair.moment => Some((image, pending)),
            Some((.., pending)) => {
                pending.wait()?;
                None
            }
            None => None,
        };
        let (image, pending) = match making {
            Some(making) => making,
            None => self.start(&pair.a, &pair.b, pair.moment)?,
        };
        pending.wait()?;
        Ok(image)
    }

    fn start(&self, a: &Frame, b: &Frame, moment: Moment) -> Result<(Frame, Pending), MediaError> {
        let made = self.pictures.frame(0, 0)?;
        let to = frame_at(made.pixel_buffer(), moment.between(0.5))?;
        // SAFETY: all pictures have the size and format of the session, and there is one phase for the one image.
        let parameters = unsafe {
            VTLowLatencyFrameInterpolationParameters::initWithSourceFrame_previousFrame_interpolationPhase_destinationFrames(
                VTLowLatencyFrameInterpolationParameters::alloc(),
                &*frame_at(b.pixel_buffer(), moment.next())?,
                &*frame_at(a.pixel_buffer(), moment)?,
                &NSArray::from_retained_slice(&[NSNumber::new_f32(0.5)]),
                &NSArray::from_retained_slice(&[to]),
            )
        }
        .ok_or(MediaError::Create("work for frame interpolation"))?;
        let pending = self
            .session
            .process(ProtocolObject::from_ref(&*parameters))?;
        Ok((made, pending))
    }
}
