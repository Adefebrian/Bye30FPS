//! Pictures between real frames by Apple's engines.
//!
//! This is what both have in common: what they must not see, the way back to a frame, and loading.

use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::time::{Duration, Instant};

use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLCommandBuffer, MTLCommandEncoder, MTLPixelFormat, MTLStorageMode, MTLTexture,
};

use crate::applechoice::AppleWay;
use crate::appleconvert::{Conversion, ConversionPair};
use crate::applequick::{Quick, QuickPair};
use crate::detail::{Between, Detail};
use crate::framegen::{Encoder, dispatch, encoder, textures, wait};
use crate::margin::{self, Inside, Margin};
use crate::processor::Surface;
use crate::still::{Moved, Still, Unseen};
use crate::{ComputePipeline, Frame, FramePool, Gpu, MediaError};

/// How far from the middle an image can be and still count as in the middle.
const MIDDLE: f32 = 0.01;
/// Frames that came closer than this belong to the same scene, unless it was seen that they do not. The pipeline leaves out pairs
/// when time is short.
pub(crate) const NEAR_NS: u64 = 250_000_000;

/// How long the parts of a pair took, as this app sees it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AppleTimings {
    /// Copying the real frame for Apple's engine.
    pub copy: Duration,
    /// Waiting for the motion, after everything else that a pair needs was done.
    pub motion: Duration,
    /// Waiting for the latest image, without the way back to a frame.
    pub image: Duration,
    pub way: AppleWay,
}

pub(crate) struct AppleGen {
    gpu: Gpu,
    size: (u32, u32),
    margin: Margin,
    /// The bars of a film in the latest frame that was looked at.
    bars: Option<(Frame, u32)>,
    still: Still,
    way: AppleWay,
    engine: Option<Engine>,
    /// The engine on its way.
    loading: Option<Receiver<Result<Engine, MediaError>>>,
    /// Of the latest pair.
    pub(crate) timings: AppleTimings,
    /// B of the latest pair that was finished.
    last: Option<Frame>,
    output: FramePool,
    detail: Detail,
    /// Work that reads the motion that the engine found, which the next pair overwrites.
    reading: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    to_planes: ComputePipeline,
    /// Luma and chroma of what the conversion made.
    planes: [Retained<ProtocolObject<dyn MTLTexture>>; 2],
}

enum Engine {
    Quick(Quick),
    Conversion(Box<Conversion>),
}

/// What Apple's engine knows about one pair.
pub(crate) struct ApplePair {
    a: Frame,
    b: Frame,
    inside: Inside,
    /// None until the motion is known, if the pair is the first one of a scene.
    copies: Option<Copies>,
}

impl ApplePair {
    /// The part of the frames that the engine was given. What it makes around that is not theirs.
    pub(crate) fn inside(&self) -> Inside {
        self.inside
    }

    /// Whether it is the first pair of a scene, or the first after a gap.
    pub(crate) fn is_first(&self) -> bool {
        self.copies.is_none()
    }
}

/// What an engine made.
pub(crate) enum Made {
    Planes(Frame),
    Picture(Surface),
}

enum Copies {
    Quick(QuickPair),
    Conversion(ConversionPair),
}

impl AppleGen {
    pub(crate) fn is_supported() -> bool {
        Quick::is_supported() && Conversion::is_supported()
    }

    /// For frames of this size. Returns at once, the engine is loaded in the background.
    pub(crate) fn new(gpu: &Gpu, size: (u32, u32)) -> Result<AppleGen, MediaError> {
        let plane = |format, by: u32| {
            gpu.scratch_texture(format, size.0 / by, size.1 / by, MTLStorageMode::Private)
        };
        let mut new = AppleGen {
            gpu: gpu.clone(),
            size,
            margin: Margin::default(),
            bars: None,
            still: Still::new(gpu, size)?,
            way: AppleWay::default(),
            engine: None,
            loading: None,
            timings: AppleTimings::default(),
            last: None,
            output: FramePool::new(size.0, size.1)?,
            detail: Detail::new(gpu, size)?,
            reading: None,
            to_planes: gpu.pipeline("apple_planes")?,
            planes: [
                plane(MTLPixelFormat::R8Unorm, 1)?,
                plane(MTLPixelFormat::RG8Unorm, 2)?,
            ],
        };
        new.load()?;
        Ok(new)
    }

    /// Takes this engine once it is loaded.
    pub(crate) fn only(&mut self, way: AppleWay) -> Result<(), MediaError> {
        self.way = way;
        self.engine = None;
        self.load()
    }

    /// Lets the engine begin, so that it works while the rest still looks for motion and cuts. `None` while there is no
    /// engine.
    ///
    /// What stands still is known from the pair before, also if frames were left out since then. The first pair of a scene waits
    /// until [`AppleGen::finish`], otherwise its image would show text twice.
    pub(crate) fn begin(&mut self, a: &Frame, b: &Frame) -> Result<Option<ApplePair>, MediaError> {
        let started = Instant::now();
        self.take_loaded()?;
        // Also without an engine, because it needs some frames until it is sure.
        let inside = self.margin.watch(b)?;
        if self.engine.is_none() {
            return Ok(None);
        }
        // While they slide, the higher ones: what one frame has black, the engine would pull into the picture.
        let before = self.bars.take().filter(|(frame, _)| frame.is_same(a));
        let before = before.map_or_else(|| margin::bars(a, inside), |(_, lines)| Ok(lines))?;
        let lines = margin::bars(b, inside)?;
        self.bars = Some((b.clone(), lines));
        let inside = inside.between_bars(lines.max(before));

        let last = self.last.take();
        let near = |last: &Frame| a.pts_ns().abs_diff(last.pts_ns()) < NEAR_NS;
        self.timings = AppleTimings::default();
        let copies = if last.as_ref().is_some_and(near) {
            if last.is_some_and(|last| !last.is_same(a)) {
                self.still.jump();
            }
            Some(self.start(a, b, inside)?)
        } else {
            self.still.forget();
            None
        };
        self.timings.copy = started.elapsed();
        Ok(Some(ApplePair {
            a: a.clone(),
            b: b.clone(),
            inside,
            copies,
        }))
    }

    fn start(&mut self, a: &Frame, b: &Frame, inside: Inside) -> Result<Copies, MediaError> {
        if let Some(reading) = self.reading.take() {
            wait(&reading)?;
        }
        let unseen = Unseen {
            inside,
            still: self.still.hide(),
        };
        let copies = match &mut self.engine {
            Some(Engine::Quick(quick)) => Copies::Quick(quick.begin(a, b, &unseen)?),
            Some(Engine::Conversion(conversion)) => {
                Copies::Conversion(conversion.begin(a, b, &unseen)?)
            }
            None => return Err(MediaError::Create("engine for this pair")),
        };
        self.timings.way = self.way;
        Ok(copies)
    }

    /// After the motion of the pair that was begun last is known, and that it is no cut.
    pub(crate) fn finish(
        &mut self,
        pair: &mut ApplePair,
        moved: Moved,
        most: bool,
    ) -> Result<(), MediaError> {
        let started = Instant::now();
        self.still
            .watch(&self.gpu, &pair.a, &pair.b, pair.inside, moved, most)?;
        if pair.copies.is_none() {
            pair.copies = Some(self.start(&pair.a, &pair.b, pair.inside)?);
        }
        self.last = Some(pair.b.clone());
        if let Some(Engine::Conversion(conversion)) = &mut self.engine {
            conversion.finish()?;
        }
        self.timings.motion = started.elapsed();
        Ok(())
    }

    /// Instead of [`AppleGen::finish`], for a pair of the same scene that gets no images. What stands still stays known, so
    /// the next pair can begin at once.
    pub(crate) fn pass(
        &mut self,
        pair: &ApplePair,
        moved: Moved,
        most: bool,
    ) -> Result<(), MediaError> {
        self.last = Some(pair.b.clone());
        self.still
            .watch(&self.gpu, &pair.a, &pair.b, pair.inside, moved, most)
    }

    /// Motion from A to B and back, in cells of its own grid, after [`AppleGen::finish`]. Only the conversion has it.
    pub(crate) fn motion(&self) -> Option<[&Surface; 2]> {
        match &self.engine {
            Some(Engine::Conversion(conversion)) => Some(conversion.motion()),
            _ => None,
        }
    }

    /// How much of the real frame to take, at half the size of the frame, for the pair that was finished last.
    pub(crate) fn keep(&self) -> &ProtocolObject<dyn MTLTexture> {
        self.still.keep()
    }

    /// Makes one image. Blocks until the engine has it, and returns before the GPU has made a frame of it, which calls
    /// `done`. The images of one pair have to come one after the other, before the next pair is begun.
    pub(crate) fn image(
        &mut self,
        pair: &ApplePair,
        moved: Moved,
        phase: f32,
        strength: f32,
        done: impl FnOnce(Frame, Result<Duration, MediaError>) + Send + 'static,
    ) -> Result<Frame, MediaError> {
        let made = self.made(pair, phase)?;
        let gpu = &self.gpu;
        let (from, to) = (pair.a.pts_ns(), pair.b.pts_ns());
        let pts = from + (to.saturating_sub(from) as f64 * f64::from(phase)) as u64;
        let frame = self.output.frame(pts, pair.b.arrival_ns())?;
        pair.a.copy_tags(&frame);
        let planes = |frame: &Frame| Ok::<_, MediaError>([frame.luma(gpu)?, frame.chroma(gpu)?]);
        let (a, b, to) = (planes(&pair.a)?, planes(&pair.b)?, planes(&frame)?);
        let commands = gpu.command_buffer()?;
        let encoder = encoder(&commands)?;
        // The motion that the engine found fits its image best. That of the hardware goes here and there on weak texture, and what it
        // carries comes out in curls.
        let found = self.motion().map(|[_, back]| back.clone());
        let moved = found.as_ref().map_or(moved, |found| {
            let cell = self.size.0 as f32 / found.metal().width() as f32;
            Moved {
                field: found.metal(),
                cell,
                unit: cell,
            }
        });
        let between = Between {
            a: [a[0].metal(), a[1].metal()],
            b: [b[0].metal(), b[1].metal()],
            keep: self.still.keep(),
            moved,
            inside: pair.inside,
            phase,
            strength,
        };
        let to = [to[0].metal(), to[1].metal()];
        let [luma, chroma] = self.planes(&made, &encoder)?;
        self.detail.encode(&encoder, [&luma, &chroma], &between, to);
        encoder.endEncoding();
        let finished = frame.clone();
        let keep = (made, found, pair.a.clone(), pair.b.clone(), frame.clone());
        gpu.commit_filling(&commands, &frame, keep, move |time| done(finished, time));
        self.reading = Some(commands);
        Ok(frame)
    }

    /// What the engine itself makes of a pair, without the margin, what stands still, and the detail of the real frames. Blocks
    /// until it has it.
    pub(crate) fn made(&mut self, pair: &ApplePair, phase: f32) -> Result<Made, MediaError> {
        let started = Instant::now();
        let made = match (&mut self.engine, &pair.copies) {
            (Some(Engine::Quick(_)), _) if (phase - 0.5).abs() > MIDDLE => {
                return Err(MediaError::Create("an image away from the middle"));
            }
            (Some(Engine::Quick(quick)), Some(Copies::Quick(copies))) => {
                Made::Planes(quick.image(copies)?)
            }
            (Some(Engine::Conversion(conversion)), Some(Copies::Conversion(copies))) => {
                Made::Picture(conversion.image(copies, phase)?)
            }
            _ => return Err(MediaError::Create("engine for this pair")),
        };
        self.timings.image = started.elapsed();
        Ok(made)
    }

    /// Luma and chroma of that, for what `encoder` does next. The next image overwrites them.
    pub(crate) fn planes(
        &self,
        made: &Made,
        encoder: &Encoder,
    ) -> Result<[Retained<ProtocolObject<dyn MTLTexture>>; 2], MediaError> {
        Ok(match made {
            Made::Planes(made) => {
                let (luma, chroma) = (made.luma(&self.gpu)?, made.chroma(&self.gpu)?);
                [luma.metal().retain(), chroma.metal().retain()]
            }
            Made::Picture(made) => {
                let [luma, chroma] = &self.planes;
                textures(encoder, &[made.metal(), luma, chroma]);
                dispatch(encoder, &self.to_planes, chroma.width(), chroma.height());
                self.planes.clone()
            }
        })
    }

    /// Takes the engine if it has finished loading.
    fn take_loaded(&mut self) -> Result<(), MediaError> {
        if let Some(loading) = &self.loading {
            let engine = match loading.try_recv() {
                Err(TryRecvError::Empty) => return Ok(()),
                Err(TryRecvError::Disconnected) => Err(MediaError::Create("Apple's engine")),
                Ok(engine) => engine,
            };
            self.loading = None;
            self.engine = Some(engine?);
        }
        if self.engine.is_none() {
            // The last attempt failed.
            self.load()?;
        }
        Ok(())
    }

    fn load(&mut self) -> Result<(), MediaError> {
        let (send, receive) = channel();
        let (gpu, size, way) = (self.gpu.clone(), self.size, self.way);
        let make = move || match way {
            AppleWay::Quick => Quick::new(&gpu, size).map(Engine::Quick),
            AppleWay::Conversion => {
                Conversion::new(&gpu, size).map(|new| Engine::Conversion(Box::new(new)))
            }
        };
        // Not waited for: it may take seconds. If nobody wants the engine any more, it goes with the message.
        std::thread::Builder::new()
            .name("bye30fps.engine".to_owned())
            .spawn(move || _ = send.send(make()))
            .map_err(|_| MediaError::Create("thread for Apple's engine"))?;
        self.loading = Some(receive);
        Ok(())
    }
}
