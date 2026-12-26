//! The images of Apple's engine, and those that it could not make in time.
//!
//! Of frames larger than 1080p its image of small copies is the base: what it shows is looked for in the real frames, and they
//! take its place at their full size. If the frames follow each other too quickly for the engine, the nearer one is only carried
//! along the motion. See `hybrid.metal`.

use std::time::{Duration, Instant};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;

use crate::applechoice::AppleWay;
use crate::applegen::{AppleGen, ApplePair, AppleTimings, NEAR_NS};
use crate::framegen::{Encoder, dispatch, encoder, textures, value, wait};
use crate::margin::{self, Inside, Margin};
use crate::processor::Surface;
use crate::still::{Moved, Still};
use crate::{ComputePipeline, Frame, FramePool, Gpu, MediaError, Texture};

/// The widest picture that Apple's engines make in time for a game of 30 frames per second.
pub(crate) const MOST_WIDTH: u32 = 1920;
/// How wide the copies are if Apple's engines have nothing to do with them: enough for motion and for what stands still.
const CARRY_WIDTH: u32 = 1280;
/// Into how many cells across the vectors of the hardware are put, and how often each looks at those around it.
const CALM_CELLS: usize = 80;
const CALM_STEPS: usize = 4;
/// Motion is worked on at the small size divided by a whole number that leaves at least this width, and this one without Apple's
/// engine: twice as fine looks no better there and takes longer.
const GUIDE_WIDTH: u32 = 640;
const CARRY_GUIDE_WIDTH: u32 = 320;
/// How finely it is known how the picture moves as a whole.
const COARSE: (u32, u32) = (40, 24);
/// Pixels of the small size that a cell of Apple's image is wide when it is looked for in the real frames, and by how many the
/// place is moved in each step of that.
const FOUND_CELL: u32 = 8;
const FOUND_STEPS: [f32; 3] = [3.0, 1.0, 0.5];
/// How much of the places around has to be believed for some of the real frame, and for all of it.
const SHARE_FOUND: [f32; 2] = [0.4, 0.8];
const SHARE_CARRIED: [f32; 2] = [0.75, 1.0];
/// Images that are further than this from the middle of a pair are beside it, see [`Hybrid::carry_beside`].
const BESIDE: f32 = 0.15;
/// Apple's engines refuse some heights that are no multiple of this. A copy may be a little higher than the frame.
const EVEN: u32 = 8;
/// How sharp the filter is that moves a real frame by parts of a pixel: -0.5 is Catmull-Rom, which loses up to 9 % of the finest detail,
/// and less is sharper. Measured so that an image has as much detail as the frames around it. Up to 1080p the card sends them
/// as they are, with detail down to the last pixel, and larger ones compressed, without it.
const SHARP_1080P: f32 = -1.3;
const SHARP_LARGER: f32 = -0.85;
const SHARP_ENLARGED: f32 = -1.0;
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
    /// See [`Hybrid::carry_beside`].
    carries_beside: bool,
    pool: FramePool,
    /// Luma and chroma of a frame that is only as wide as its copy yet. `None` if there are no copies.
    halfway: Option<[Metal; 2]>,
    /// The two latest frames, in turn, and what motion is worked on with.
    real: [Option<Real>; 2],
    guide: [Metal; 2],
    /// Where B of the latest pair is.
    latest: usize,
    /// Whether the motion that carries the frames of the latest pair is known.
    looked: bool,
    /// B of the latest pair of one scene, for [`Way::Carry`]. Apple's engine sees to it by itself.
    last: Option<Frame>,
    /// The same frame, also if the pair was a cut, and how high the bars of a film are in it.
    bars: Option<(Frame, u32)>,
    /// From A to B, and back.
    vectors: [Metal; 2],
    /// Work that reads what Apple's engine writes for the next pair.
    reading: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    sums: Retained<ProtocolObject<dyn MTLBuffer>>,
    field: Metal,
    /// How the picture moves as a whole around each place, and whether a place rather stays as it is.
    coarse: Metal,
    stays: Metal,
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
        /// How far the carried frames can be believed and what light they lack, in turn before and after a step.
        trust: [Metal; 2],
        /// Where the cells of Apple's image are in A and in B, before and after a step.
        found: [Metal; 2],
        /// The same for every place, and which of the two frames is taken there.
        ways: Metal,
        which: Metal,
    },
    Carry {
        still: Still,
        /// How far the carried frames can be believed and how their light differs, before and after it was softened.
        trust: [Metal; 2],
        /// The motion of the generator, before and after a step. `None` until its size is known.
        calm: Option<[Metal; 2]>,
    },
}

pub(crate) struct HybridPair {
    apple: Option<ApplePair>,
    /// The real frames, at the size of the images.
    frames: [Frame; 2],
    small: [Frame; 2],
    inside: Inside,
    /// What of the small copies is picture: not the bars of a film, nor a margin that they still have.
    picture: Inside,
    /// In which of the two places A is.
    a: usize,
    is_first: bool,
}

impl HybridPair {
    /// See [`ApplePair::is_first`].
    pub(crate) fn is_first(&self) -> bool {
        self.is_first
    }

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
    weigh: ComputePipeline,
    calm: ComputePipeline,
    clear: ComputePipeline,
    carry: ComputePipeline,
    field: ComputePipeline,
    coarse: ComputePipeline,
    margin: ComputePipeline,
    meet: ComputePipeline,
    closer: ComputePipeline,
    believe: ComputePipeline,
    whole: ComputePipeline,
    soften: ComputePipeline,
    compose: ComputePipeline,
    agree: ComputePipeline,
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
    first: [f32; 2],
    last: [f32; 2],
    phase: f32,
    strength: f32,
    sharp: f32,
    rest: f32,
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
    pub(crate) fn new(gpu: &Gpu, size: (u32, u32)) -> Result<Hybrid, MediaError> {
        Hybrid::with_base(gpu, size, size, MOST_WIDTH)
    }

    /// For images of `size` out of frames of `source`, on copies that are at most `base` wide.
    pub(crate) fn with_base(
        gpu: &Gpu,
        source: (u32, u32),
        size: (u32, u32),
        base: u32,
    ) -> Result<Hybrid, MediaError> {
        Hybrid::made(gpu, source, size, base, source, Way::Detail)
    }

    /// Without Apple's engines. The copies are made of pictures of the size `looked`, see [`Hybrid::begin`].
    pub(crate) fn carrying(
        gpu: &Gpu,
        size: (u32, u32),
        looked: (u32, u32),
    ) -> Result<Hybrid, MediaError> {
        Hybrid::made(gpu, size, size, CARRY_WIDTH, looked, Way::Carry)
    }

    fn made(
        gpu: &Gpu,
        source: (u32, u32),
        size: (u32, u32),
        base: u32,
        copied: (u32, u32),
        way: Way,
    ) -> Result<Hybrid, MediaError> {
        let (w, h) = source;
        let across = w.min(base).next_multiple_of(EVEN);
        let small = (across, (h * across / w).next_multiple_of(EVEN));
        // Without copies the margin is not cut off, and only Apple's engine can see to it by itself.
        let copies = small != source || way == Way::Carry;
        let widest = match way {
            Way::Detail => GUIDE_WIDTH,
            Way::Carry => CARRY_GUIDE_WIDTH,
        };
        let step = (small.0 / widest).max(1);
        let guide = (small.0.div_ceil(step), small.1.div_ceil(step));
        let texture = |format, (w, h)| gpu.scratch_texture(format, w, h, MTLStorageMode::Private);
        let guides = || texture(MTLPixelFormat::R16Float, guide);
        let vectors = || texture(MTLPixelFormat::RG16Float, guide);
        let half = (small.0 / 2, small.1 / 2);
        let trust = || texture(MTLPixelFormat::RGBA16Float, half);
        let cells = (small.0.div_ceil(FOUND_CELL), small.1.div_ceil(FOUND_CELL));
        let found = || texture(MTLPixelFormat::RGBA16Float, cells);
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
                    found: [found()?, found()?],
                    ways: trust()?,
                    which: texture(MTLPixelFormat::R8Unorm, half)?,
                },
                Way::Carry => Making::Carry {
                    still: Still::new(gpu, small)?,
                    trust: [trust()?, trust()?],
                    calm: None,
                },
            },
            carries_beside: false,
            pool: FramePool::new(small.0, small.1)?,
            halfway: if copies {
                Some([
                    texture(MTLPixelFormat::R8Unorm, (small.0, copied.1))?,
                    texture(MTLPixelFormat::RG8Unorm, (small.0 / 2, copied.1 / 2))?,
                ])
            } else {
                None
            },
            real: [None, None],
            guide: [guides()?, guides()?],
            latest: 0,
            looked: false,
            last: None,
            bars: None,
            vectors: [vectors()?, vectors()?],
            reading: None,
            sums: gpu
                .device()
                .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModePrivate)
                .ok_or(MediaError::Create("Metal buffer"))?,
            field: texture(MTLPixelFormat::RGBA16Float, guide)?,
            coarse: texture(MTLPixelFormat::RG16Float, COARSE)?,
            stays: texture(MTLPixelFormat::R8Unorm, half)?,
            timings: AppleTimings::default(),
            output: FramePool::new(size.0, size.1)?,
            pipelines: Pipelines::new(gpu)?,
        })
    }

    /// See [`AppleGen::only`].
    pub(crate) fn only(&mut self, way: AppleWay) -> Result<(), MediaError> {
        match &mut self.way {
            Making::Detail { apple, .. } => apple.only(way),
            Making::Carry { .. } => Ok(()),
        }
    }

    /// Whether Apple's engine gets the frames themselves and makes images of their size, so that nothing has to be added to those.
    fn is_whole(&self) -> bool {
        self.halfway.is_none() && self.size == self.source
    }

    /// Makes images of another size from the next pair on, see [`HybridPair::enlarge`]. Everything else goes by the small size, so
    /// Apple's engine goes on, and what stands still stays known.
    pub(crate) fn resize(&mut self, size: (u32, u32)) -> Result<(), MediaError> {
        if size != self.size {
            self.output = FramePool::new(size.0, size.1)?;
            self.size = size;
            // The motion may not have been worked on until now, and then a part of the latest frame is missing.
            self.real = [None, None];
        }
        Ok(())
    }

    /// For measurements: images beside the middle do not wait for Apple's engine, a real frame is so near that it is carried
    /// there. The first image of three is there 12 ms earlier, and fast things in front are torn at their edges.
    pub(crate) fn carry_beside(&mut self) {
        self.carries_beside = true;
    }

    /// Makes what is needed of the frames that are new, and lets Apple's engine begin. `None` while there is none that can make
    /// what the last pairs were asked for. The copies are made of `looks`: the frames, or smaller pictures of them.
    pub(crate) fn begin(
        &mut self,
        a: &Frame,
        b: &Frame,
        looks: [&Frame; 2],
    ) -> Result<Option<HybridPair>, MediaError> {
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
        // As in [`AppleGen::begin`], which does it itself.
        let last = self.last.take();
        let near = |last: &Frame| a.pts_ns().abs_diff(last.pts_ns()) < NEAR_NS;
        let mut is_first = !last.as_ref().is_some_and(near);
        if let Making::Carry { still, .. } = &mut self.way {
            if is_first {
                still.forget();
            } else if last.is_some_and(|last| !last.is_same(a)) {
                still.jump();
            }
        }
        let place = [self.latest, 1 - self.latest];
        let info = self.info(&inside, &self.whole());
        let mut new = vec![(place[1], b, looks[1])];
        if !follows {
            new.push((place[0], a, looks[0]));
        }

        // The small copies come first, because the engines wait for them.
        let commands = self.gpu.command_buffer()?;
        let encoder = encoder(&commands)?;
        let copied = new.iter().try_for_each(|&(place, frame, look)| {
            let mut real = Real {
                frame: frame.clone(),
                small: frame.clone(),
            };
            if let Some(halfway) = &self.halfway {
                real.small = self.pool.frame(frame.pts_ns(), frame.arrival_ns())?;
                frame.copy_tags(&real.small);
                self.pipelines
                    .copy(&self.gpu, &encoder, &info, look, &real.small, halfway)?;
            }
            self.real[place] = Some(real);
            Ok(())
        });
        encoder.endEncoding();
        copied?;
        if self.halfway.is_some() {
            let looks = looks.map(Frame::clone);
            self.gpu.commit(&commands, (self.real.clone(), looks));
            // Without them only the GPU reads the copies, and it does one after the other.
            if matches!(self.way, Making::Detail { .. }) {
                wait(&commands)?;
            }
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
        let (apple, picture) = match &mut self.way {
            Making::Detail { apple, .. } => {
                let pair = match apple.begin(&small[0], &small[1]) {
                    Ok(Some(pair)) => pair,
                    none => {
                        // The motion is not worked on, so the next pair must not count on what that takes of these frames.
                        self.real = [None, None];
                        return none.map(|_| None);
                    }
                };
                way = apple.timings.way;
                is_first = pair.is_first();
                let picture = pair.inside();
                (Some(pair), picture)
            }
            Making::Carry { .. } => (None, self.between_bars(a, b, inside)?),
        };
        self.timings = AppleTimings {
            copy: started.elapsed(),
            way,
            ..AppleTimings::default()
        };

        // This is only needed when the engine is done, and not at all if every image is whole.
        self.looked = false;
        if !self.is_whole() {
            let places: Vec<usize> = new.iter().map(|(place, ..)| *place).collect();
            self.make_guides(&places)?;
        }
        Ok(Some(HybridPair {
            apple,
            frames: [a.clone(), b.clone()],
            small,
            inside,
            picture,
            a: place[0],
            is_first,
        }))
    }

    /// What motion is worked on with, of the frames in these places, not waited for.
    fn make_guides(&self, places: &[usize]) -> Result<(), MediaError> {
        let commands = self.gpu.command_buffer()?;
        let encoder = encoder(&commands)?;
        let made = places.iter().try_for_each(|&place| {
            let real = self.real[place].as_ref().ok_or(GONE)?;
            let luma = real.small.luma(&self.gpu)?;
            textures(&encoder, &[luma.metal(), &self.guide[place]]);
            over(&encoder, &self.pipelines.guide, &self.guide[place]);
            Ok(())
        });
        encoder.endEncoding();
        made?;
        self.gpu.commit(&commands, self.real.clone());
        Ok(())
    }

    /// What of the small copies is picture in both frames. Apple's engine sees to it by itself.
    fn between_bars(&mut self, a: &Frame, b: &Frame, inside: Inside) -> Result<Inside, MediaError> {
        // While they slide, the higher ones, as in [`AppleGen::begin`].
        let before = self.bars.take().filter(|(frame, _)| frame.is_same(a));
        let before = before.map_or_else(|| margin::bars(a, inside), |(_, lines)| Ok(lines))?;
        let lines = margin::bars(b, inside)?;
        self.bars = Some((b.clone(), lines));
        let small = (lines.max(before) * self.small.1).div_ceil(inside.size[1]);
        Ok(self.whole().between_bars(small.next_multiple_of(2)))
    }

    /// After the motion of the pair that was begun last is known, and that it is no cut.
    pub(crate) fn finish(
        &mut self,
        pair: &mut HybridPair,
        moved: Moved,
        most: bool,
    ) -> Result<(), MediaError> {
        if self.is_whole() {
            let (Making::Detail { apple, .. }, Some(of_pair)) = (&mut self.way, &mut pair.apple)
            else {
                return Err(GONE);
            };
            apple.finish(of_pair, moved, most)?;
            self.timings.motion = apple.timings.motion;
            self.timings.way = apple.timings.way;
            return Ok(());
        }
        self.find_back(pair, moved)?;
        // The still places are looked for on the small copies.
        let started = Instant::now();
        let moved = Moved {
            field: &self.vectors[1],
            cell: self.step as f32,
            unit: 1.0,
        };
        match (&mut self.way, &mut pair.apple) {
            (Making::Detail { apple, .. }, Some(of_pair)) => apple.finish(of_pair, moved, most)?,
            (Making::Carry { still, .. }, _) => {
                still.watch(
                    &self.gpu,
                    &pair.small[0],
                    &pair.small[1],
                    pair.picture,
                    moved,
                    most,
                )?;
                self.last = self.real[1 - pair.a]
                    .as_ref()
                    .map(|real| real.frame.clone());
            }
            _ => return Err(GONE),
        }
        self.look(pair)?;
        self.timings.motion = started.elapsed();
        Ok(())
    }

    /// Finds the motion that carries the frames of the latest pair, both ways, not waited for. It is what Apple's engine found
    /// for itself, if it has any: on weak texture the hardware's vectors point here and there, and what they carry comes out in
    /// curls. Else it goes by what [`Hybrid::find_back`] found.
    fn look(&mut self, pair: &HybridPair) -> Result<(), MediaError> {
        let found = match &self.way {
            Making::Detail { apple, .. } => apple.motion(),
            Making::Carry { .. } => None,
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
            value(&encoder, 0, &self.info(&pair.inside, &pair.picture));
            textures(&encoder, &[backward, a, b, forward]);
            over(&encoder, &self.pipelines.turn, forward);
        }
        encoder.endEncoding();
        self.gpu
            .commit(&commands, found.map(|both| both.map(Surface::clone)));
        self.reading = found.is_some().then_some(commands);
        self.looked = true;
        Ok(())
    }

    /// Instead of [`Hybrid::finish`], for a pair of the same scene that gets no images, see [`AppleGen::pass`].
    pub(crate) fn pass(
        &mut self,
        pair: &HybridPair,
        moved: Moved,
        most: bool,
    ) -> Result<(), MediaError> {
        if self.is_whole() {
            return match (&mut self.way, &pair.apple) {
                (Making::Detail { apple, .. }, Some(of_pair)) => apple.pass(of_pair, moved, most),
                _ => Err(GONE),
            };
        }
        self.find_back(pair, moved)?;
        let moved = Moved {
            field: &self.vectors[1],
            cell: self.step as f32,
            unit: 1.0,
        };
        match (&mut self.way, &pair.apple) {
            (Making::Detail { apple, .. }, Some(of_pair)) => apple.pass(of_pair, moved, most),
            (Making::Carry { still, .. }, _) => {
                self.last = self.real[1 - pair.a]
                    .as_ref()
                    .map(|real| real.frame.clone());
                still.watch(
                    &self.gpu,
                    &pair.small[0],
                    &pair.small[1],
                    pair.picture,
                    moved,
                    most,
                )
            }
            _ => Err(GONE),
        }
    }

    /// The motion of the generator for places of B on the small copies, not waited for.
    fn find_back(&mut self, pair: &HybridPair, moved: Moved) -> Result<(), MediaError> {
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
        if let Making::Carry {
            calm: calm @ None, ..
        } = &mut self.way
        {
            let many = cells_in_one(moved.field);
            let [w, h] = [moved.field.width(), moved.field.height()].map(|n| n.div_ceil(many));
            let texture = || {
                let (format, private) = (MTLPixelFormat::RGBA16Float, MTLStorageMode::Private);
                self.gpu
                    .scratch_texture(format, w as u32, h as u32, private)
            };
            *calm = Some([texture()?, texture()?]);
        }
        let commands = self.gpu.command_buffer()?;
        let encoder = encoder(&commands)?;
        if let Making::Carry {
            calm: Some(calm), ..
        } = &self.way
        {
            let cells = self.calm(&encoder, pair, moved.field, cells, calm);
            self.refine(&encoder, pair, &calm[CALM_STEPS % 2], cells, true);
        } else {
            self.refine(&encoder, pair, moved.field, cells, true);
        }
        encoder.endEncoding();
        // The commands keep the field, and later pairs only write to it after them.
        self.gpu.commit(&commands, ());
        Ok(())
    }

    /// Lets cells in which there is little to see move with those around them. The result is in the first or the second of
    /// `calm`, whichever the last step wrote to, with the cells that are returned.
    fn calm(
        &self,
        encoder: &Encoder,
        pair: &HybridPair,
        from: &ProtocolObject<dyn MTLTexture>,
        cells: Cells,
        calm: &[Metal; 2],
    ) -> Cells {
        let (a, b) = (&self.guide[pair.a], &self.guide[1 - pair.a]);
        value(encoder, 0, &self.info(&pair.inside, &pair.picture));
        value(encoder, 1, &cells);
        textures(encoder, &[from, b, a, &calm[0]]);
        over(encoder, &self.pipelines.weigh, &calm[0]);
        let many = cells_in_one(from) as f32;
        let cells = Cells {
            from: cells.from,
            cell: cells.cell.map(|side| side * many),
            unit: [1.0; 2],
        };
        value(encoder, 1, &cells);
        for step in 0..CALM_STEPS {
            let (from, to) = (&calm[step % 2], &calm[1 - step % 2]);
            textures(encoder, &[from, b, a, to]);
            over(encoder, &self.pipelines.calm, to);
        }
        cells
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
        value(encoder, 0, &self.info(&pair.inside, &pair.picture));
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
    /// calls `done`. The images of one pair have to come one after the other, before the next pair is begun. `moved` is the
    /// motion of the generator once more.
    pub(crate) fn image(
        &mut self,
        pair: &HybridPair,
        moved: Moved,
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
        let based = !self.carries_beside || (phase - 0.5).abs() <= BESIDE;
        if based && self.is_whole() {
            let (Making::Detail { apple, .. }, Some(of_pair)) = (&mut self.way, &pair.apple) else {
                return Err(GONE);
            };
            let frame = apple.image(of_pair, moved, phase, strength, done)?;
            self.timings.image = apple.timings.image;
            return Ok(frame);
        }
        if !self.looked {
            self.make_guides(&[pair.a, 1 - pair.a])?;
            self.find_back(pair, moved)?;
            self.look(pair)?;
        }
        let mut info = self.info(&pair.inside, &pair.picture);
        (info.phase, info.strength) = (phase, strength);

        // The motion at this time does not need Apple's image, so the GPU works on it meanwhile.
        let commands = self.gpu.command_buffer()?;
        let motion = encoder(&commands)?;
        self.move_to(&motion, &info, pair.a);
        motion.endEncoding();
        self.gpu.commit(&commands, ());
        let made = match (&mut self.way, &pair.apple) {
            (Making::Detail { apple, .. }, Some(pair)) if based => Some(apple.made(pair, phase)?),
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
            (
                Making::Detail {
                    apple,
                    trust: [raw, soft],
                    found,
                    ways,
                    which,
                },
                Some(made),
                Some(of_apple),
            ) => {
                let [base, colour] = apple.planes(made, &encoder)?;
                value(&encoder, 0, &of_apple.inside());
                textures(
                    &encoder,
                    &[small[2].metal(), small[3].metal(), &base, &colour],
                );
                over(&encoder, &self.pipelines.margin, &colour);
                self.look_wide(&encoder);
                value(&encoder, 0, &info);
                let (a, b) = (small[0].metal(), small[2].metal());
                let [mut last, mut next] = found.each_ref();
                textures(&encoder, &[a, b, &base, &self.field, &self.coarse, last]);
                over(&encoder, &self.pipelines.meet, last);
                for step in FOUND_STEPS {
                    value(&encoder, 1, &step);
                    textures(&encoder, &[a, b, &base, last, next]);
                    over(&encoder, &self.pipelines.closer, next);
                    (last, next) = (next, last);
                }
                let believed = [&base, &colour, &self.field, hud, last, raw, ways, which];
                textures(&encoder, &all(&small, &believed));
                over(&encoder, &self.pipelines.believe, raw);
                textures(&encoder, &[raw, ways, which, soft]);
                over(&encoder, &self.pipelines.whole, soft);
                value(&encoder, 0, &SHARE_FOUND);
                textures(&encoder, &[soft, raw]);
                over(&encoder, &self.pipelines.soften, raw);
                value(&encoder, 0, &info);
                let composed = [&base, &colour, raw, hud, ways, which, luma, chroma];
                textures(&encoder, &all(&real, &composed));
                over(&encoder, &self.pipelines.compose, chroma);
            }
            (Making::Carry { trust, .. } | Making::Detail { trust, .. }, None, _) => {
                let [raw, soft] = trust;
                value(&encoder, 0, &info);
                let (coarse, stays) = (&self.coarse, &self.stays);
                self.look_wide(&encoder);
                textures(
                    &encoder,
                    &all(&small, &[&self.field, hud, coarse, raw, stays]),
                );
                over(&encoder, &self.pipelines.agree, raw);
                value(&encoder, 0, &SHARE_CARRIED);
                textures(&encoder, &[raw, soft]);
                over(&encoder, &self.pipelines.soften, soft);
                value(&encoder, 0, &info);
                textures(
                    &encoder,
                    &all(
                        &real,
                        &[&self.field, soft, hud, coarse, stays, luma, chroma],
                    ),
                );
                over(&encoder, &self.pipelines.carried, chroma);
            }
            _ => {
                encoder.endEncoding();
                return Err(GONE);
            }
        }
        encoder.endEncoding();
        let finished = frame.clone();
        let keep = (small, real, to, made);
        gpu.commit_filling(&commands, &frame, keep, move |time| done(finished, time));
        Ok(frame)
    }

    /// The coarse motion at the time of an image, after [`Hybrid::move_to`].
    fn look_wide(&self, encoder: &Encoder) {
        // SAFETY: the shader reads the buffer as floats within its size, after those that wrote it.
        unsafe { encoder.setBuffer_offset_atIndex(Some(&self.sums), 0, 1) };
        let field = [self.field.width() as u32, self.field.height() as u32];
        value(encoder, 2, &field);
        textures(encoder, &[&self.coarse]);
        over(encoder, &self.pipelines.coarse, &self.coarse);
    }

    /// How much of the real frames to take, because it stands still there.
    fn keep(&self) -> &ProtocolObject<dyn MTLTexture> {
        match &self.way {
            Making::Detail { apple, .. } => apple.keep(),
            Making::Carry { still, .. } => still.keep(),
        }
    }

    /// `inside` is the part of a frame that its small copy shows, and `picture` what of that is no bar.
    fn info(&self, inside: &Inside, picture: &Inside) -> Info {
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
            first: pair(picture.from),
            last: pair([0, 1].map(|i| picture.from[i] + picture.size[i])),
            phase: 0.0,
            strength: 1.0,
            sharp: if self.size != self.source {
                SHARP_ENLARGED
            } else if self.source.0 <= MOST_WIDTH {
                SHARP_1080P
            } else {
                SHARP_LARGER
            },
            rest: 0.0,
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
            weigh: gpu.pipeline("hybrid_weigh")?,
            calm: gpu.pipeline("hybrid_calm")?,
            clear: gpu.pipeline("hybrid_clear")?,
            carry: gpu.pipeline("hybrid_carry")?,
            field: gpu.pipeline("hybrid_field")?,
            coarse: gpu.pipeline("hybrid_coarse")?,
            margin: gpu.pipeline("hybrid_margin")?,
            meet: gpu.pipeline("hybrid_meet")?,
            closer: gpu.pipeline("hybrid_closer")?,
            believe: gpu.pipeline("hybrid_believe")?,
            whole: gpu.pipeline("hybrid_whole")?,
            soften: gpu.pipeline("hybrid_soften")?,
            compose: gpu.pipeline("hybrid_compose")?,
            agree: gpu.pipeline("hybrid_agree")?,
            carried: gpu.pipeline("hybrid_carried")?,
        })
    }

    /// The small copy of a new frame.
    fn copy(
        &self,
        gpu: &Gpu,
        encoder: &Encoder,
        info: &Info,
        frame: &Frame,
        small: &Frame,
        halfway: &[Metal; 2],
    ) -> Result<(), MediaError> {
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

/// How many cells of this motion, across and down, make one of about [`CALM_CELLS`].
fn cells_in_one(motion: &ProtocolObject<dyn MTLTexture>) -> usize {
    ((motion.width() + CALM_CELLS / 2) / CALM_CELLS).max(1)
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
