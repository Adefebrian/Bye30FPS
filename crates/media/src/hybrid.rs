//! Images for frames that are too large, or follow each other too quickly, for Apple's engines to make them.
//!
//! Large ones: their image of 1080p copies is the base. Where the real frames, carried along the motion, look like it, they
//! take its place at their full size. Quick ones: the real frames are only carried. See `hybrid.metal`.

use std::time::{Duration, Instant};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;

use crate::applechoice::AppleWay;
use crate::applegen::{AppleGen, ApplePair, AppleTimings};
use crate::framegen::{Encoder, dispatch, encoder, textures, value, wait};
use crate::margin::{Inside, Margin};
use crate::processor::Surface;
use crate::still::{Moved, Still};
use crate::{ComputePipeline, Frame, FramePool, Gpu, MediaError, Texture};

/// The widest picture that Apple's engines make in time for a game of 30 frames per second.
pub(crate) const MOST_WIDTH: u32 = 1920;
/// Motion is worked on at the small size divided by a whole number that leaves at least this width.
const GUIDE_WIDTH: u32 = 640;
/// Apple's engines refuse some heights that are no multiple of this. A copy may be a little higher than the frame.
const EVEN: u32 = 8;
/// Bytes per place of the field: `HYBRID_SUMS` in `hybrid.metal`.
const SUMS: usize = 5 * size_of::<f32>();

const GONE: MediaError = MediaError::Create("engine for this pair");

type Metal = Retained<ProtocolObject<dyn MTLTexture>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Way {
    /// Apple's image is the base.
    Detail,
    /// Nothing is Apple's.
    Carry,
}

pub(crate) struct Hybrid {
    gpu: Gpu,
    /// Of the frames that a pair begins with.
    source: (u32, u32),
    /// Of the images. If it is another one, somebody else enlarges the real frames, see [`HybridPair::enlarge`].
    size: (u32, u32),
    /// The size of the small copies of what is inside the margin, on which all places and motion are counted.
    small: (u32, u32),
    /// How many of its pixels a place of the motion is wide.
    step: u32,
    margin: Margin,
    /// The margin that the two latest copies were made with.
    inside: Option<Inside>,
    way: Making,
    pool: FramePool,
    /// Luma and chroma of a frame that is only as wide as its copy yet. `None` if there are no copies.
    halfway: Option<[Metal; 2]>,
    /// The two latest frames, in turn, and what motion is worked on with.
    real: [Option<Real>; 2],
    guide: [Metal; 2],
    /// Where B of the latest pair is.
    latest: usize,
    /// B of the latest pair of one scene, for [`Way::Carry`]. Apple's engine sees to it by itself.
    last: Option<Frame>,
    /// From A to B, and back.
    vectors: [Metal; 2],
    /// Work that reads what Apple's engine writes for the next pair.
    reading: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    sums: Retained<ProtocolObject<dyn MTLBuffer>>,
    field: Metal,
    /// Of the latest pair.
    pub(crate) timings: AppleTimings,
    output: FramePool,
    pipelines: Pipelines,
}

// SAFETY: Metal textures and buffers may be used from any thread, and everything else is Send.
unsafe impl Send for Hybrid {}

enum Making {
    Detail {
        apple: Box<AppleGen>,
        /// How far the carried frames can be believed and what light they lack, before and after it was softened.
        trust: [Metal; 2],
    },
    Carry(Still),
}

pub(crate) struct HybridPair {
    apple: Option<ApplePair>,
    /// The real frames, at the size of the images.
    frames: [Frame; 2],
    small: [Frame; 2],
    inside: Inside,
    /// In which of the two places A is.
    a: usize,
}

impl HybridPair {
    /// Both real frames at the size of the images. Nothing before the first image needs them.
    pub(crate) fn enlarge(&mut self, frames: [Frame; 2]) {
        self.frames = frames;
    }
}

#[derive(Clone)]
struct Real {
    frame: Frame,
    small: Frame,
}

struct Pipelines {
    across: ComputePipeline,
    down: ComputePipeline,
    guide: ComputePipeline,
    refine: ComputePipeline,
    turn: ComputePipeline,
    clear: ComputePipeline,
    carry: ComputePipeline,
    field: ComputePipeline,
    margin: ComputePipeline,
    believe: ComputePipeline,
    soften: ComputePipeline,
    compose: ComputePipeline,
    carried: ComputePipeline,
}

/// `Hybrid` in `hybrid.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Info {
    full: [f32; 2],
    from: [f32; 2],
    size: [f32; 2],
    small: [f32; 2],
    phase: f32,
    strength: f32,
}

/// `HybridCells` in `hybrid.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Cells {
    from: [f32; 2],
    cell: [f32; 2],
    unit: [f32; 2],
}

impl Hybrid {
    /// Returns at once: Apple's engines are loaded in the background.
    pub(crate) fn new(gpu: &Gpu, size: (u32, u32), way: Way) -> Result<Hybrid, MediaError> {
        Hybrid::with_base(gpu, size, size, MOST_WIDTH, way)
    }

    /// For images of `size` out of frames of `source`, on copies that are at most `base` wide.
    pub(crate) fn with_base(
        gpu: &Gpu,
        source: (u32, u32),
        size: (u32, u32),
        base: u32,
        way: Way,
    ) -> Result<Hybrid, MediaError> {
        let (w, h) = source;
        let across = w.min(base).next_multiple_of(EVEN);
        let small = (across, (h * across / w).next_multiple_of(EVEN));
        // Without copies the margin is not cut off, and only Apple's engine can see to it by itself.
        let copies = small != source || way == Way::Carry;
        let step = (small.0 / GUIDE_WIDTH).max(1);
        let guide = (small.0.div_ceil(step), small.1.div_ceil(step));
        let texture = |format, (w, h)| gpu.scratch_texture(format, w, h, MTLStorageMode::Private);
        let guides = || texture(MTLPixelFormat::R16Float, guide);
        let vectors = || texture(MTLPixelFormat::RG16Float, guide);
        let trust = || texture(MTLPixelFormat::RGBA16Float, (small.0 / 2, small.1 / 2));
        let bytes = (guide.0 * guide.1) as usize * SUMS;
        Ok(Hybrid {
            gpu: gpu.clone(),
            source,
            size,
            small,
            step,
            margin: Margin::default(),
            inside: None,
            way: match way {
                Way::Detail => Making::Detail {
                    apple: Box::new(AppleGen::new(gpu, small)?),
                    trust: [trust()?, trust()?],
                },
                Way::Carry => Making::Carry(Still::new(gpu, small)?),
            },
            pool: FramePool::new(small.0, small.1)?,
            halfway: if copies {
                Some([
                    texture(MTLPixelFormat::R8Unorm, (small.0, source.1))?,
                    texture(MTLPixelFormat::RG8Unorm, (small.0 / 2, source.1 / 2))?,
                ])
            } else {
                None
            },
            real: [None, None],
            guide: [guides()?, guides()?],
            latest: 0,
            last: None,
            vectors: [vectors()?, vectors()?],
            reading: None,
            sums: gpu
                .device()
                .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModePrivate)
                .ok_or(MediaError::Create("Metal buffer"))?,
            field: texture(MTLPixelFormat::RGBA16Float, guide)?,
            timings: AppleTimings::default(),
            output: FramePool::new(size.0, size.1)?,
            pipelines: Pipelines::new(gpu)?,
        })
    }

    /// See [`AppleGen::only`].
    pub(crate) fn only(&mut self, way: AppleWay) -> Result<(), MediaError> {
        match &mut self.way {
            Making::Detail { apple, .. } => apple.only(way),
            Making::Carry(_) => Ok(()),
        }
    }

    /// Makes what is needed of the frames that are new, and lets Apple's engine begin. `None` while there is none that can make
    /// what the last pairs were asked for.
    pub(crate) fn begin(&mut self, a: &Frame, b: &Frame) -> Result<Option<HybridPair>, MediaError> {
        let started = Instant::now();
        // Frames that are not copied are taken whole.
        let inside = if self.halfway.is_some() {
            self.margin.watch(b)?
        } else {
            Inside {
                from: [0, 0],
                size: [self.source.0, self.source.1],
            }
        };
        let latest = self.real[self.latest].as_ref();
        let follows = self.inside.replace(inside) == Some(inside)
            && latest.is_some_and(|real| real.frame.is_same(a));
        if !follows {
            self.real = [None, None];
        }
        let known = self.last.take().is_some_and(|last| last.is_same(a));
        if let (false, Making::Carry(still)) = (known, &mut self.way) {
            still.forget();
        }
        let place = [self.latest, 1 - self.latest];
        let info = self.info(&inside);
        let mut new = vec![(place[1], b)];
        if !follows {
            new.push((place[0], a));
        }

        // The small copies come first, because the engines wait for them.
        let commands = self.gpu.command_buffer()?;
        let encoder = encoder(&commands)?;
        let copied = new.iter().try_for_each(|&(place, frame)| {
            let mut real = Real {
                frame: frame.clone(),
                small: frame.clone(),
            };
            if let Some(halfway) = &self.halfway {
                real.small = self.pool.frame(frame.pts_ns(), frame.arrival_ns())?;
                frame.copy_tags(&real.small);
                self.pipelines
                    .copy(&self.gpu, &encoder, &info, &real, halfway)?;
            }
            self.real[place] = Some(real);
            Ok(())
        });
        encoder.endEncoding();
        copied?;
        if self.halfway.is_some() {
            self.gpu.commit(&commands, self.real.clone());
            wait(&commands)?;
        }
        self.latest = place[1];

        let real = place.map(|place| self.real[place].clone());
        let [Some(of_a), Some(of_b)] = real else {
            return Err(GONE);
        };
        let small = [of_a.small, of_b.small];
        if let Some(reading) = self.reading.take() {
            reading.waitUntilCompleted();
        }
        let mut way = AppleWay::default();
        let apple = match &mut self.way {
            Making::Detail { apple, .. } => {
                let Some(pair) = apple.begin(&small[0], &small[1])? else {
                    return Ok(None);
                };
                way = apple.timings.way;
                Some(pair)
            }
            Making::Carry(_) => None,
        };
        self.timings = AppleTimings {
            copy: started.elapsed(),
            way,
            ..AppleTimings::default()
        };

        // This is only needed when the engine is done.
        let commands = self.gpu.command_buffer()?;
        let encoder = crate::framegen::encoder(&commands)?;
        let looked = new.iter().try_for_each(|&(place, _)| {
            let real = self.real[place].as_ref().ok_or(GONE)?;
            let luma = real.small.luma(&self.gpu)?;
            textures(&encoder, &[luma.metal(), &self.guide[place]]);
            over(&encoder, &self.pipelines.guide, &self.guide[place]);
            Ok(())
        });
        encoder.endEncoding();
        looked?;
        self.gpu.commit(&commands, self.real.clone());
        Ok(Some(HybridPair {
            apple,
            frames: [a.clone(), b.clone()],
            small,
            inside,
            a: place[0],
        }))
    }

    /// After the motion of the pair that was begun last is known, and that it is no cut.
    pub(crate) fn finish(
        &mut self,
        pair: &mut HybridPair,
        moved: Moved,
        most: bool,
    ) -> Result<(), MediaError> {
        self.find_back(pair, moved)?;
        // The still places are looked for on the small copies.
        let started = Instant::now();
        let moved = Moved {
            field: &self.vectors[1],
            cell: self.step as f32,
            unit: 1.0,
        };
        let inside = self.whole();
        match (&mut self.way, &mut pair.apple) {
            (Making::Detail { apple, .. }, Some(of_pair)) => apple.finish(of_pair, moved, most)?,
            (Making::Carry(still), _) => {
                still.watch(
                    &self.gpu,
                    &pair.small[0],
                    &pair.small[1],
                    inside,
                    moved,
                    most,
                )?;
                self.last = self.real[1 - pair.a]
                    .as_ref()
                    .map(|real| real.frame.clone());
            }
            _ => return Err(GONE),
        }

        // What carries the real frames is the motion that Apple's engine found for itself, if it has any: on weak texture the
        // hardware's vectors point here and there, and what they carry comes out in curls.
        let found = match &self.way {
            Making::Detail { apple, .. } => apple.motion(),
            Making::Carry(_) => None,
        };
        let commands = self.gpu.command_buffer()?;
        let encoder = encoder(&commands)?;
        if let Some(found) = found {
            for (to, vectors) in [false, true].into_iter().zip(found) {
                let vectors = vectors.metal();
                let grid = [vectors.width() as f32, vectors.height() as f32];
                let cell = [0, 1].map(|i| [self.small.0, self.small.1][i] as f32 / grid[i]);
                let cells = Cells {
                    from: [0.0; 2],
                    cell,
                    unit: cell,
                };
                self.refine(&encoder, pair, vectors, cells, to);
            }
        } else {
            let (a, b) = (&self.guide[pair.a], &self.guide[1 - pair.a]);
            let [forward, backward] = &self.vectors;
            value(&encoder, 0, &self.info(&pair.inside));
            textures(&encoder, &[backward, a, b, forward]);
            over(&encoder, &self.pipelines.turn, forward);
        }
        encoder.endEncoding();
        self.gpu
            .commit(&commands, found.map(|both| both.map(Surface::clone)));
        self.reading = found.is_some().then_some(commands);
        self.timings.motion = started.elapsed();
        Ok(())
    }

    /// Instead of [`Hybrid::finish`], for a pair of the same scene that gets no images, see [`AppleGen::pass`].
    pub(crate) fn pass(
        &mut self,
        pair: &HybridPair,
        moved: Moved,
        most: bool,
    ) -> Result<(), MediaError> {
        self.find_back(pair, moved)?;
        let moved = Moved {
            field: &self.vectors[1],
            cell: self.step as f32,
            unit: 1.0,
        };
        let inside = self.whole();
        match (&mut self.way, &pair.apple) {
            (Making::Detail { apple, .. }, Some(of_pair)) => apple.pass(of_pair, moved, most),
            (Making::Carry(still), _) => {
                self.last = self.real[1 - pair.a]
                    .as_ref()
                    .map(|real| real.frame.clone());
                still.watch(
                    &self.gpu,
                    &pair.small[0],
                    &pair.small[1],
                    inside,
                    moved,
                    most,
                )
            }
            _ => Err(GONE),
        }
    }

    /// The motion of the generator for places of B on the small copies, not waited for.
    fn find_back(&self, pair: &HybridPair, moved: Moved) -> Result<(), MediaError> {
        let Inside { from, size } = pair.inside;
        let up = [
            size[0] as f32 / self.small.0 as f32,
            size[1] as f32 / self.small.1 as f32,
        ];
        let cells = Cells {
            from: [0, 1].map(|i| -(from[i] as f32) / up[i]),
            cell: up.map(|up| moved.cell / up),
            unit: up.map(|up| moved.unit / up),
        };
        let commands = self.gpu.command_buffer()?;
        let encoder = encoder(&commands)?;
        self.refine(&encoder, pair, moved.field, cells, true);
        encoder.endEncoding();
        // The commands keep the field, and later pairs only write to it after them.
        self.gpu.commit(&commands, ());
        Ok(())
    }

    /// Finer vectors for the places of B, or of A, which is compared with the other frame.
    fn refine(
        &self,
        encoder: &Encoder,
        pair: &HybridPair,
        from: &ProtocolObject<dyn MTLTexture>,
        cells: Cells,
        of_b: bool,
    ) {
        let (a, b) = (&self.guide[pair.a], &self.guide[1 - pair.a]);
        let [forward, backward] = &self.vectors;
        let (own, other, out) = if of_b {
            (b, a, backward)
        } else {
            (a, b, forward)
        };
        value(encoder, 0, &self.info(&pair.inside));
        value(encoder, 1, &cells);
        textures(encoder, &[from, own, other, out]);
        over(encoder, &self.pipelines.refine, out);
    }

    /// All of a small copy.
    fn whole(&self) -> Inside {
        Inside {
            from: [0, 0],
            size: [self.small.0, self.small.1],
        }
    }

    /// Makes one image. Blocks until Apple's engine has its part, and returns before the GPU has made a frame of it, which
    /// calls `done`. The images of one pair have to come one after the other, before the next pair is begun.
    pub(crate) fn image(
        &mut self,
        pair: &HybridPair,
        phase: f32,
        strength: f32,
        done: impl FnOnce(Frame, Result<Duration, MediaError>) + Send + 'static,
    ) -> Result<Frame, MediaError> {
        if let Some(frame) = pair.frames.iter().find(|frame| frame.size() != self.size) {
            return Err(MediaError::SizeMismatch {
                a: frame.size(),
                b: self.size,
            });
        }
        let started = Instant::now();
        let mut info = self.info(&pair.inside);
        (info.phase, info.strength) = (phase, strength);

        // The motion at this time does not need Apple's image, so the GPU works on it meanwhile.
        let commands = self.gpu.command_buffer()?;
        let motion = encoder(&commands)?;
        self.move_to(&motion, &info, pair.a);
        motion.endEncoding();
        self.gpu.commit(&commands, ());
        let made = match (&mut self.way, &pair.apple) {
            (Making::Detail { apple, .. }, Some(pair)) => Some(apple.made(pair, phase)?),
            _ => None,
        };
        self.timings.image = started.elapsed();

        let (from, to) = (pair.frames[0].pts_ns(), pair.frames[1].pts_ns());
        let pts = from + (to.saturating_sub(from) as f64 * f64::from(phase)) as u64;
        let frame = self.output.frame(pts, pair.frames[1].arrival_ns())?;
        pair.frames[0].copy_tags(&frame);
        let gpu = &self.gpu;
        let [a, b] = &pair.frames;
        let real = [a.luma(gpu)?, a.chroma(gpu)?, b.luma(gpu)?, b.chroma(gpu)?];
        let [a, b] = &pair.small;
        let small = [a.luma(gpu)?, a.chroma(gpu)?, b.luma(gpu)?, b.chroma(gpu)?];
        let to = [frame.luma(gpu)?, frame.chroma(gpu)?];

        let commands = gpu.command_buffer()?;
        let encoder = encoder(&commands)?;
        let [luma, chroma] = to.each_ref().map(Texture::metal);
        let hud = self.keep();
        match (&self.way, &made, &pair.apple) {
            (Making::Detail { apple, trust }, Some(made), Some(of_apple)) => {
                let [raw, soft] = trust;
                let [base, colour] = apple.planes(made, &encoder)?;
                value(&encoder, 0, &of_apple.inside());
                textures(
                    &encoder,
                    &[small[2].metal(), small[3].metal(), &base, &colour],
                );
                over(&encoder, &self.pipelines.margin, &colour);
                value(&encoder, 0, &info);
                textures(
                    &encoder,
                    &all(&small, &[&base, &colour, &self.field, hud, raw]),
                );
                over(&encoder, &self.pipelines.believe, raw);
                textures(&encoder, &[raw, soft]);
                over(&encoder, &self.pipelines.soften, soft);
                textures(
                    &encoder,
                    &all(
                        &real,
                        &[&base, &colour, &self.field, soft, hud, luma, chroma],
                    ),
                );
                over(&encoder, &self.pipelines.compose, chroma);
            }
            _ => {
                value(&encoder, 0, &info);
                textures(&encoder, &all(&real, &[&self.field, hud, luma, chroma]));
                over(&encoder, &self.pipelines.carried, chroma);
            }
        }
        encoder.endEncoding();
        let finished = frame.clone();
        let keep = (small, real, to, made);
        gpu.commit_filling(&commands, &frame, keep, move |time| done(finished, time));
        Ok(frame)
    }

    /// How much of the real frames to take, because it stands still there.
    fn keep(&self) -> &ProtocolObject<dyn MTLTexture> {
        match &self.way {
            Making::Detail { apple, .. } => apple.keep(),
            Making::Carry(still) => still.keep(),
        }
    }

    fn info(&self, inside: &Inside) -> Info {
        let pair = |[a, b]: [u32; 2]| [a as f32, b as f32];
        let (full, source) = (
            pair([self.size.0, self.size.1]),
            pair([self.source.0, self.source.1]),
        );
        let enlarged = |v: [u32; 2]| [0, 1].map(|i| v[i] as f32 * full[i] / source[i]);
        Info {
            full,
            from: enlarged(inside.from),
            size: enlarged(inside.size),
            small: pair([self.small.0, self.small.1]),
            phase: 0.0,
            strength: 1.0,
        }
    }

    /// The motion at the time of an image. `a` is where the first frame is.
    fn move_to(&self, encoder: &Encoder, info: &Info, a: usize) {
        // SAFETY: the shaders below read and write the buffer as floats within its size, one after the other.
        unsafe { encoder.setBuffer_offset_atIndex(Some(&self.sums), 0, 1) };
        value(encoder, 0, info);
        let ([forward, backward], field) = (&self.vectors, &self.field);
        textures(encoder, &[forward]);
        over(encoder, &self.pipelines.clear, field);
        let guides = [&self.guide[a], &self.guide[1 - a]];
        textures(
            encoder,
            &[forward, backward, guides[0], guides[1], self.keep()],
        );
        over(encoder, &self.pipelines.carry, field);
        textures(encoder, &[field]);
        over(encoder, &self.pipelines.field, field);
    }
}

impl Pipelines {
    fn new(gpu: &Gpu) -> Result<Pipelines, MediaError> {
        Ok(Pipelines {
            across: gpu.pipeline("hybrid_across")?,
            down: gpu.pipeline("hybrid_down")?,
            guide: gpu.pipeline("hybrid_guide")?,
            refine: gpu.pipeline("hybrid_refine")?,
            turn: gpu.pipeline("hybrid_turn")?,
            clear: gpu.pipeline("hybrid_clear")?,
            carry: gpu.pipeline("hybrid_carry")?,
            field: gpu.pipeline("hybrid_field")?,
            margin: gpu.pipeline("hybrid_margin")?,
            believe: gpu.pipeline("hybrid_believe")?,
            soften: gpu.pipeline("hybrid_soften")?,
            compose: gpu.pipeline("hybrid_compose")?,
            carried: gpu.pipeline("hybrid_carried")?,
        })
    }

    /// The small copies of a new frame.
    fn copy(
        &self,
        gpu: &Gpu,
        encoder: &Encoder,
        info: &Info,
        real: &Real,
        halfway: &[Metal; 2],
    ) -> Result<(), MediaError> {
        let (frame, small) = (&real.frame, &real.small);
        value(encoder, 0, info);
        let (luma, chroma) = (small.luma(gpu)?, small.chroma(gpu)?);
        let planes = [(frame.luma(gpu)?, &luma), (frame.chroma(gpu)?, &chroma)];
        for ((from, to), halfway) in planes.iter().zip(halfway) {
            textures(encoder, &[from.metal(), halfway]);
            over(encoder, &self.across, halfway);
            textures(encoder, &[halfway, to.metal()]);
            over(encoder, &self.down, to.metal());
        }
        Ok(())
    }
}

/// Runs a shader once per pixel of this texture.
fn over(encoder: &Encoder, pipeline: &ComputePipeline, to: &ProtocolObject<dyn MTLTexture>) {
    dispatch(encoder, pipeline, to.width(), to.height());
}

/// The textures of a shader, in order.
fn all<'a>(
    frames: &'a [Texture],
    rest: &[&'a ProtocolObject<dyn MTLTexture>],
) -> Vec<&'a ProtocolObject<dyn MTLTexture>> {
    let planes = frames.iter().map(Texture::metal);
    planes.chain(rest.iter().copied()).collect()
}
