//! Makes pictures between two real frames: hardware motion estimation, then a Metal warp.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, mpsc};
use std::time::{Duration, Instant};

use b30_core::settings::{HudProtection, MotionLimit, MotionQuality};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_metal::*;

use crate::applechoice::AppleWay;
use crate::applegen::{AppleGen, AppleTimings};
use crate::hybrid::{self, Hybrid, HybridPair};
use crate::motion::{BLOCK, MotionField};
use crate::still::Moved;
use crate::{
    CommandBuffer, ComputePipeline, Frame, FramePool, Gpu, MediaError, MotionEstimator, Texture,
};

/// Motion is refined for cells of this many pixels. `framegen.metal` has the same number.
const CELL: u32 = 8;
/// Wider pictures get their motion from a copy of this width, because the hardware needs 5.7 ms for one
/// direction at 4K.
const MOTION_WIDTH: u32 = 2560;
/// The same when Apple's engine makes the images of frames above 1080p, and motion only has to tell a cut or a fade.
const LOOK_WIDTH: u32 = 1280;
/// A block that is faster than this many pixels of the frame per pair moves, and with this share of them most of the picture.
const MOVING: f32 = 2.0;
const MOST: f32 = 0.4;
/// HUD can only be told from scenery while the scenery moves, by this many pixels of the motion picture per
/// frame. Slower, the difference between showing HUD and moving it is a quarter of a pixel at most.
const HUD_MOTION: f32 = 0.5;
/// Below this share of blocks found again in the other frame, the two show different scenes.
const CUT_BELOW: f32 = 0.55;

/// The share of the picture that gets clearly lighter, or clearly darker, before the whole is fading. A
/// share and not an average, because one bright thing moves the average while the rest matches as ever.
/// Fades of 4 levels per frame, still well worth smoothing, reach 0.27; those of 6, which come out no
/// better than a repeat, start at 0.53.
const FADE_FROM: f32 = 0.45;
/// Once fading, a sequence is only smoothed again below this, so it does not switch back and forth.
const FADE_UNTIL: f32 = 0.3;
/// The share of the picture that may gain or lose detail at once, beyond what the pair before did, before
/// the pair shows an event and not motion. Motion alone reached 0.023, for a thing of 300 pixels that leaves
/// the picture at 100 pixels per frame, and the dark end of a fade during a pan 0.064. A window of 600 by
/// 1300 pixels that opens or closes gives 0.16 to 0.21.
const SUDDEN_DETAIL: f32 = 0.08;
/// Cells where detail vanished count against a match only beyond this many per cell found again. What
/// moves by its own size or more over a flat ground uncovers as many cells as it fills.
const VANISHED_PER_MATCH: u32 = 2;
/// An estimate that takes longer than this will not come. The usual time is 4 ms, and the longest seen
/// under load 28.
const ESTIMATE_LIMIT: Duration = Duration::from_millis(250);
/// A picture is flat if fewer than one in this many cells have detail. A line of text has more.
const FLAT: u32 = 1000;

/// Settings that may change from one pair to the next.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameGenParams {
    /// 1 shows generated pictures as they are, 0 shows the nearest real frame.
    pub strength: f32,
    pub hud: HudProtection,
    pub limit: MotionLimit,
}

impl Default for FrameGenParams {
    fn default() -> Self {
        Self {
            strength: 1.0,
            hud: HudProtection::Normal,
            limit: MotionLimit::Normal,
        }
    }
}

/// What makes the images.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameGenEngine {
    /// VideoToolbox's frame rate conversion. Where that is too slow, which are frames of more than 1080p and games of more
    /// than 50 frames per second, it does a part and shaders of this app the rest.
    Apple,
    /// The shaders of this app.
    Own,
}

impl FrameGenEngine {
    /// The one place that decides. The shaders of this app tear at the edges of what moves in real games, so they are
    /// only for a Mac without Apple's engine, never for one where that is too slow: there fewer images are made, or
    /// none.
    pub fn best() -> FrameGenEngine {
        if AppleGen::is_supported() {
            FrameGenEngine::Apple
        } else {
            FrameGenEngine::Own
        }
    }
}

/// Whether pictures can be made between two frames, and if not, why.
#[derive(Clone, Debug, PartialEq)]
pub enum Verdict {
    Ready,
    /// The engine is not there yet: it takes about a second to know the margin of the picture, and then from 0.3 to 9
    /// seconds to load. Until then there are only real frames.
    Loading,
    /// The frames show different scenes.
    SceneCut,
    /// The whole picture gets lighter or darker, too fast to tell places by their brightness. Exposure
    /// changes and slow fades are `Ready`.
    Fade,
    /// A large part of the picture appeared or went away on the spot, as when a window opens or closes.
    /// There is no motion to follow there. Or it is the first pair of a scene that moves: nobody knows yet what stands still
    /// in front of it, and text would be torn. The pairs before and after are not affected.
    PartCut,
    /// The picture moves further than the motion limit allows.
    TooFast,
    Failed(MediaError),
}

/// How long the stages of one pair took. GPU stages stay zero until the GPU has finished them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PairTimings {
    /// Finding the HUD. Runs while the video hardware estimates, so it adds no delay by itself.
    pub hud: Duration,
    /// Both directions of motion estimation, as seen by the caller.
    pub estimate: Duration,
    /// Refining the forward vectors. Overlaps with the backward estimate.
    pub refine_forward: Duration,
    /// Refining the backward vectors.
    pub refine_backward: Duration,
    /// Cleaning up the vectors and finding where the picture would be torn.
    pub torn: Duration,
    /// Apple's engine. Zero with the other one.
    pub apple: AppleTimings,
}

/// Two real frames and the motion between them, ready for [`FrameGen::render`].
///
/// It keeps both frames alive. Dropping it hands its textures to a later pair.
pub struct Pair {
    a: Frame,
    b: Frame,
    slot: Option<Arc<Slot>>,
    /// What Apple's engine knows about it, if that makes the images.
    apple: Option<WithApplePair>,
    /// Everything the GPU does for the pair before a picture is drawn, in order.
    work: Work,
    info: PairInfo,
    strength: f32,
    verdict: Verdict,
    confidence: f32,
    brightness_change: f32,
    detail_change: f32,
    speed: f32,
    timings: Arc<Mutex<PairTimings>>,
}

/// Turns two real frames into any number of pictures between them.
///
/// Meant for one worker thread. All shader work is on the queue of the `Gpu` it was made with.
pub struct FrameGen {
    gpu: Gpu,
    w: u32,
    h: u32,
    quality: MotionQuality,
    motion_size: (u32, u32),
    /// Makes the images, if there is one. The rest here then only looks for cuts, fades and motion beyond the limit.
    apple: Option<WithApple>,
    /// Motion pictures, when the real frames are too large to be used as they are.
    motion_pool: Option<FramePool>,
    half_pool: FramePool,
    /// The latest B, which is usually A of the next pair.
    last: Option<Scaled>,
    /// Whether the latest pair was fading.
    fading: bool,
    /// How much detail the latest pair gained or lost.
    detail_change: f32,
    forward: MotionEstimator,
    /// Only for our own images.
    backward: Option<MotionEstimator>,
    output: FramePool,
    slots: Vec<Arc<Slot>>,
    shrink: ComputePipeline,
    find_still_cells: ComputePipeline,
    grow_hud: ComputePipeline,
    widen_hud: ComputePipeline,
    mark_hud: ComputePipeline,
    refine: ComputePipeline,
    mend: ComputePipeline,
    choose_sources: ComputePipeline,
    find_torn: ComputePipeline,
    spread_torn: ComputePipeline,
    soften_torn: ComputePipeline,
    render_between: ComputePipeline,
    last_error: Option<MediaError>,
}

/// A real frame and its smaller copies.
#[derive(Clone)]
struct Scaled {
    frame: Frame,
    /// The motion picture: the frame itself, or a copy that is at most [`MOTION_WIDTH`] or [`LOOK_WIDTH`] wide.
    motion: Frame,
    /// Half the motion picture.
    half: Frame,
    /// The work that fills `half`.
    filled: CommandBuffer,
}

/// The textures and buffers of one pair. In use as long as anything else holds the `Arc`.
struct Slot {
    /// Cells with HUD, and the output of `widen_hud`. Both also hold steps on the way there.
    hud_cells: [Metal; 2],
    mask: Metal,
    fields: [Metal; 2],
    /// `fields` without stray vectors, for drawing.
    mended: [Metal; 2],
    /// What each cell is drawn from. Then holds a step on the way to `torn`.
    chosen: Metal,
    /// Where the pieces do not fit together, and the motion there. The second is the result.
    torn: [Metal; 2],
    vectors: [Retained<ProtocolObject<dyn MTLBuffer>>; 2],
    /// `Matches` in `framegen.metal`, for the forward direction.
    matches: Retained<ProtocolObject<dyn MTLBuffer>>,
}

/// Forward vectors belong to the blocks of B, backward vectors to those of A.
#[derive(Clone, Copy, PartialEq)]
enum Direction {
    Forward,
    Backward,
}

type Metal = Retained<ProtocolObject<dyn MTLTexture>>;

/// Committed command buffers.
#[derive(Clone, Default)]
struct Work(Vec<CommandBuffer>);

// SAFETY: a committed command buffer may be waited for, asked for its error, and released from any
// thread. It keeps its queue alive.
unsafe impl Send for Work {}

impl Work {
    /// Why one of those that have completed failed.
    fn failure(&self) -> Option<MediaError> {
        self.0.iter().find_map(|commands| failure(commands))
    }
}

// SAFETY: Metal textures and buffers may be used from any thread. The CPU writes the vector buffers only
// while nothing else holds the slot, and the completion handlers hold it as long as the GPU uses it. None
// of these come from a texture cache, so they need nothing else to stay alive.
unsafe impl Send for Slot {}
// SAFETY: as above.
unsafe impl Sync for Slot {}
// SAFETY: as for `Work`; everything else is Send.
unsafe impl Send for Scaled {}

/// `PairInfo` in `framegen.metal`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PairInfo {
    size: [f32; 2],
    cells: [u32; 2],
    global: [f32; 2],
    hud_radius: u32,
    hud_active: u32,
}

/// `RefineInfo` in `framegen.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct RefineInfo {
    direction: f32,
    block: f32,
    unit: f32,
    has_guess: u32,
    blocks: [u32; 2],
}

/// `RenderInfo` in `framegen.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct RenderInfo {
    full: [f32; 2],
    phase: f32,
    strength: f32,
}

impl Pair {
    /// Both real frames at the size that [`FrameGen::enlarge_to`] was told.
    pub fn enlarge(&mut self, frames: [Frame; 2]) {
        if let Some(WithApplePair::Whole(pair) | WithApplePair::Carried(pair)) = &mut self.apple {
            pair.enlarge(frames);
        }
    }

    pub fn verdict(&self) -> &Verdict {
        &self.verdict
    }

    /// The share of the picture that was found again in the other frame, 0 to 1. Known as soon as the
    /// pair exists.
    pub fn confidence(&self) -> f32 {
        self.confidence
    }

    /// The share of the picture that clearly gets lighter, or darker if negative, -1 to 1. Decides on
    /// [`Verdict::Fade`]. Known as soon as the pair exists.
    pub fn brightness_change(&self) -> f32 {
        self.brightness_change
    }

    /// The share of the picture that gained detail where there was none, less the share that lost it,
    /// -1 to 1. Known as soon as the pair exists.
    pub fn detail_change(&self) -> f32 {
        self.detail_change
    }

    /// How far the picture as a whole moved, as a share of the motion limit. Above 1 it is
    /// [`Verdict::TooFast`]. Known as soon as the pair exists.
    pub fn speed(&self) -> f32 {
        self.speed
    }

    /// How the picture as a whole moved, in pixels of the frame: `b(p) = a(p + v)`.
    pub fn global_motion(&self) -> [f32; 2] {
        let scale = self.scale();
        self.info.global.map(|v| v * scale)
    }

    /// Size of the pictures that motion was estimated on.
    pub fn motion_size(&self) -> (u32, u32) {
        (self.info.size[0] as u32, self.info.size[1] as u32)
    }

    pub fn timings(&self) -> PairTimings {
        *lock(&self.timings)
    }

    /// The refined vector of B at this pixel of the frame, in pixels: `b(p) = a(p + v)`. Waits for the
    /// GPU; for tests and measurements only. `None` if the pair has no motion.
    pub fn motion_at(&self, x: u32, y: u32) -> Option<[f32; 2]> {
        let (slot, refined) = (self.slot.as_ref()?, self.work.0.last()?);
        autoreleasepool(|_| refined.waitUntilCompleted());
        let scale = self.scale();
        let cell = |at: u32, count: u32| ((at as f32 / scale) as u32 / CELL).min(count - 1);
        let region = MTLRegion {
            origin: MTLOrigin {
                x: cell(x, self.info.cells[0]) as usize,
                y: cell(y, self.info.cells[1]) as usize,
                z: 0,
            },
            size: size(1, 1),
        };
        let mut texel = [0u16; 4];
        // SAFETY: the texture is shared, complete, and has 8 bytes per texel; the region is one texel
        // inside it.
        unsafe {
            slot.fields[1].getBytes_bytesPerRow_fromRegion_mipmapLevel(
                NonNull::from(&mut texel).cast(),
                size_of_val(&texel),
                region,
                0,
            );
        }
        Some([texel[0], texel[1]].map(|bits| crate::motion::half(bits) * scale))
    }

    fn scale(&self) -> f32 {
        self.a.size().0 as f32 / self.info.size[0]
    }
}

impl FrameGen {
    /// Prepares everything for frames of this size. Slow; keep it until the size changes.
    pub fn new(gpu: &Gpu, w: u32, h: u32, quality: MotionQuality) -> Result<Self, MediaError> {
        Self::with_engine(gpu, w, h, quality, FrameGenEngine::best())
    }

    /// For measurements: this one of Apple's engines instead of the one that the app uses.
    pub fn only_way(&mut self, way: AppleWay) -> Result<(), MediaError> {
        match &mut self.apple {
            Some(apple) => apple.only(way),
            None => Ok(()),
        }
    }

    /// The same: only the image in the middle of a pair is Apple's, and the others are real frames, moved along the motion. After
    /// [`FrameGen::only_base`].
    pub fn carry_beside(&mut self) {
        if let Some(apple) = &mut self.apple
            && let Some(engine) = &mut apple.whole
        {
            engine.carry_beside();
        }
    }

    /// The same: every image is made of the real frames alone, moved along Apple's motion, as for games of 50 frames per
    /// second and more.
    pub fn only_carried(&mut self) -> Result<(), MediaError> {
        if let Some(apple) = &mut self.apple {
            *apple = WithApple::carrying(&self.gpu, (self.w, self.h), self.motion_size)?;
        }
        Ok(())
    }

    /// Makes images of this size from the next pair on, with the detail of enlarged frames: [`Pair::enlarge`] has to bring those
    /// before the first image of each pair. With the size of the frames themselves it is as it was. Quick, because the engine goes
    /// on. Only for Apple's, whose image of the frames as they are is the base.
    pub fn enlarge_to(&mut self, size: (u32, u32)) -> Result<(), MediaError> {
        match &mut self.apple {
            Some(apple) => apple.resize(size),
            None if size == (self.w, self.h) => Ok(()),
            None => Err(MediaError::Create("images larger than the frames")),
        }
    }

    /// For tests and measurements: images of `size` out of the real frames and an image of Apple's that is at most `base`
    /// wide, whatever the size of the frames is.
    pub fn only_base(&mut self, size: (u32, u32), base: u32) -> Result<(), MediaError> {
        if let Some(apple) = &mut self.apple {
            let frames = (self.w, self.h);
            *apple = WithApple::on_base(&self.gpu, frames, self.motion_size, size, base)?;
        }
        Ok(())
    }

    /// Like [`FrameGen::new`], with this engine.
    pub fn with_engine(
        gpu: &Gpu,
        w: u32,
        h: u32,
        quality: MotionQuality,
        engine: FrameGenEngine,
    ) -> Result<Self, MediaError> {
        let output = FramePool::new(w, h)?;
        let across = match engine {
            FrameGenEngine::Own => MOTION_WIDTH,
            _ if w > hybrid::MOST_WIDTH => LOOK_WIDTH,
            _ => w,
        };
        let motion_size = if w > across {
            let scaled = u64::from(h) * u64::from(across) / u64::from(w);
            (across, (scaled as u32).next_multiple_of(2))
        } else {
            (w, h)
        };
        let apple = match engine {
            FrameGenEngine::Apple => Some(WithApple::new(gpu, (w, h), motion_size)?),
            FrameGenEngine::Own => None,
        };
        let half_size = (
            (motion_size.0 / 2).next_multiple_of(2),
            (motion_size.1 / 2).next_multiple_of(2),
        );
        let motion_pool = if motion_size == (w, h) {
            None
        } else {
            Some(FramePool::new(motion_size.0, motion_size.1)?)
        };
        let mut forward = MotionEstimator::new(motion_size.0, motion_size.1, quality)?;
        // B of one pair is A of the next, except after a dropped frame, which only costs time.
        forward.expect_sequence(true);
        Ok(Self {
            gpu: gpu.clone(),
            w,
            h,
            quality,
            motion_size,
            apple,
            motion_pool,
            half_pool: FramePool::new(half_size.0, half_size.1)?,
            last: None,
            fading: false,
            detail_change: 0.0,
            forward,
            backward: match engine {
                FrameGenEngine::Apple => None,
                FrameGenEngine::Own => {
                    Some(MotionEstimator::new(half_size.0, half_size.1, quality)?)
                }
            },
            output,
            slots: Vec::new(),
            shrink: gpu.pipeline("shrink_plane")?,
            find_still_cells: gpu.pipeline("find_still_cells")?,
            grow_hud: gpu.pipeline("grow_hud")?,
            widen_hud: gpu.pipeline("widen_hud")?,
            mark_hud: gpu.pipeline("mark_hud")?,
            refine: gpu.pipeline("refine")?,
            mend: gpu.pipeline("mend")?,
            choose_sources: gpu.pipeline("choose_sources")?,
            find_torn: gpu.pipeline("find_torn")?,
            spread_torn: gpu.pipeline("spread_torn")?,
            soften_torn: gpu.pipeline("soften_torn")?,
            render_between: gpu.pipeline(match quality {
                MotionQuality::Tinggi => "render_between_sharp",
                MotionQuality::Hemat | MotionQuality::Seimbang => "render_between",
            })?,
            last_error: None,
        })
    }

    /// Finds the motion between two frames. Blocks while the hardware estimates, then leaves the
    /// refinement to the GPU and returns.
    ///
    /// The GPU work that fills both frames must have completed. Failures do not stop playback: the pair
    /// then renders nothing, and [`Pair::verdict`] says why.
    pub fn begin_pair(&mut self, a: &Frame, b: &Frame, params: &FrameGenParams) -> Pair {
        autoreleasepool(|_| {
            let mut pair = Pair {
                a: a.clone(),
                b: b.clone(),
                slot: None,
                apple: None,
                work: Work::default(),
                info: self.pair_info(params),
                strength: params.strength.clamp(0.0, 1.0),
                verdict: Verdict::Ready,
                confidence: 0.0,
                brightness_change: 0.0,
                detail_change: 0.0,
                speed: 0.0,
                timings: Arc::default(),
            };
            if let Err(error) = self.find_motion(&mut pair, params) {
                pair.verdict = Verdict::Failed(error);
            }
            pair
        })
    }

    /// Makes the picture at `phase` between the two frames: 0 is A, 1 is B. Returns before the GPU has
    /// drawn it, see [`Gpu`]. `None` if the pair's verdict is not `Ready`, or if a framework fails, see
    /// [`FrameGen::last_error`].
    pub fn render(&mut self, pair: &Pair, phase: f32) -> Option<Frame> {
        self.render_then(pair, phase, |_, _| ())
    }

    /// Like [`FrameGen::render`], and calls `done` with the picture when it is complete, and the GPU time it
    /// took, or the GPU's error in this or in the work for the pair that it builds on. `done` runs on a
    /// Metal thread and must be quick. It is not called when the result is `None`.
    pub fn render_then(
        &mut self,
        pair: &Pair,
        phase: f32,
        done: impl FnOnce(Frame, Result<Duration, MediaError>) + Send + 'static,
    ) -> Option<Frame> {
        if pair.verdict != Verdict::Ready {
            return None;
        }
        match autoreleasepool(|_| self.draw(pair, phase.clamp(0.0, 1.0), done)) {
            Ok(frame) => {
                self.last_error = None;
                Some(frame)
            }
            Err(error) => {
                self.last_error = Some(error);
                None
            }
        }
    }

    /// Why the latest `render` of a ready pair returned `None`, or `None` if it did not.
    pub fn last_error(&self) -> Option<&MediaError> {
        self.last_error.as_ref()
    }

    fn pair_info(&self, params: &FrameGenParams) -> PairInfo {
        let (w, h) = self.motion_size;
        PairInfo {
            size: [w as f32, h as f32],
            // Two cells per hardware block, so the grids line up also where they pass the edge.
            cells: [w, h].map(|side| side.div_ceil(BLOCK) * (BLOCK / CELL)),
            global: [0.0; 2],
            hud_radius: match params.hud {
                HudProtection::Kuat => 3,
                HudProtection::Off | HudProtection::Normal => 1,
            },
            hud_active: 0,
        }
    }

    fn find_motion(&mut self, pair: &mut Pair, params: &FrameGenParams) -> Result<(), MediaError> {
        for frame in [&pair.a, &pair.b] {
            if frame.size() != (self.w, self.h) {
                return Err(MediaError::SizeMismatch {
                    a: frame.size(),
                    b: (self.w, self.h),
                });
            }
        }
        let carries = match &mut self.apple {
            Some(apple) => apple.carries(&pair.a, &pair.b)?,
            None => false,
        };
        if let (Some(apple), false) = (&mut self.apple, carries) {
            pair.apple = apple.begin(&pair.a, &pair.b)?;
            if pair.apple.is_none() {
                pair.verdict = Verdict::Loading;
                return Ok(());
            }
        }
        let started = Instant::now();
        let follows = matches!(&self.last, Some(last) if last.frame.is_same(&pair.a));
        let was_fading = std::mem::take(&mut self.fading) && follows;
        let detail_before = std::mem::take(&mut self.detail_change);
        let a = self.scaled(&pair.a)?;
        let b = self.scaled(&pair.b)?;
        self.last = Some(b.clone());
        let slot = self.free_slot(&pair.info)?;
        // Apple's engine keeps text and symbols that stand still by itself.
        let hud = params.hud != HudProtection::Off && self.apple.is_none();
        if hud {
            let commands = self.find_hud(pair, &slot, [&a.motion, &b.motion])?;
            pair.work.0.push(commands);
        }

        // Forward runs at full size, because it decides the picture. Backward only has to tell what is
        // covered, so half size will do, for a third of the time. The hardware does one after the other.
        let forward = Estimate::start(&mut self.forward, &a.motion, &b.motion);
        // Without Apple's engine nothing is as urgent as the motion, and the GPU makes the copies meanwhile.
        if let (Some(apple), true) = (&mut self.apple, carries) {
            pair.apple = apple.carry([&pair.a, &pair.b], [&a.motion, &b.motion])?;
        }
        for half in [&a, &b] {
            half.wait()?;
        }
        let backward = self.backward.as_mut();
        let backward = backward.map(|backward| Estimate::start(backward, &b.half, &a.half));

        let vectors = forward.wait(ESTIMATE_LIMIT)?;
        pair.info.global = median(&vectors);
        let scale = pair.scale();
        let moving = vectors.iter().filter(|v| v[0].hypot(v[1]) * scale > MOVING);
        let most = moving.count() as f32 > MOST * vectors.len() as f32;
        let length = pair.info.global[0].hypot(pair.info.global[1]);
        pair.speed = length * pair.scale() / pixels(params.limit);
        pair.info.hud_active = u32::from(hud && moves(pair.info.global));
        slot.upload(Direction::Forward, &vectors)?;
        // The GPU starts on this direction while the hardware still works on the other.
        let forward_refined = self.refine(pair, &slot, [&a, &b], Direction::Forward, false)?;
        pair.work.0.push(forward_refined.clone());
        if let Some(backward) = backward {
            let vectors = backward.wait(ESTIMATE_LIMIT)?;
            // Handed over before the wait below, so the GPU never idles. After a cut it is wasted.
            slot.upload(Direction::Backward, &vectors)?;
            let both = [&a, &b];
            let refined = self.refine(pair, &slot, both, Direction::Backward, true)?;
            pair.work.0.push(refined);
            if self.quality == MotionQuality::Tinggi {
                // Once more, now that the other direction can point out what the first pass missed.
                let refined = self.refine(pair, &slot, both, Direction::Forward, true)?;
                pair.work.0.push(refined);
            }
        }
        lock(&pair.timings).estimate = started.elapsed();
        wait(&forward_refined)?;
        let matches = slot.read_matches();
        pair.confidence = matches.share(pair.info.cells);
        pair.brightness_change = matches.brightness_change(pair.info.cells);
        pair.detail_change = matches.detail_change(pair.info.cells);
        self.detail_change = pair.detail_change;
        let limit = if was_fading { FADE_UNTIL } else { FADE_FROM };
        self.fading = pair.brightness_change.abs() > limit;
        pair.info.global = matches.finer(pair.info.global);
        // The hardware rounds slow motion to nothing. The refined motion still protects the picture then,
        // only the vectors were found without it.
        pair.info.hud_active = u32::from(hud && moves(pair.info.global));
        if pair.confidence < CUT_BELOW {
            // What a cut changed is no motion that could go on.
            self.detail_change = 0.0;
            pair.verdict = Verdict::SceneCut;
            return Ok(());
        }
        if self.fading {
            pair.verdict = Verdict::Fade;
            return Ok(());
        }
        // What moves covers and uncovers as much in every pair, also when it comes in at the edge or goes
        // behind something. A window that opens or closes does it once. So only a jump is an event.
        let same_way = follows && detail_before * pair.detail_change > 0.0;
        let steady = if same_way { detail_before.abs() } else { 0.0 };
        let first = pair.apple.as_ref().is_some_and(WithApplePair::is_first);
        if pair.detail_change.abs() - steady > SUDDEN_DETAIL || (first && most) {
            pair.verdict = Verdict::PartCut;
        } else if pair.speed > 1.0 {
            pair.verdict = Verdict::TooFast;
        }
        if pair.verdict != Verdict::Ready {
            if let (Some(apple), Some(of_pair)) = (&mut self.apple, &pair.apple) {
                apple.pass(of_pair, slot.moved(scale), most)?;
            }
            return Ok(());
        }
        // Apple's engine only takes the motion as it was found.
        if self.apple.is_none() {
            pair.work.0.push(self.find_torn(pair, &slot)?);
        }
        if let (Some(apple), Some(of_pair)) = (&mut self.apple, &mut pair.apple) {
            lock(&pair.timings).apple = apple.finish(of_pair, slot.moved(scale), most)?;
        }
        pair.slot = Some(slot);
        Ok(())
    }

    /// Makes the smaller copies of a frame, or finds them from the previous pair.
    fn scaled(&self, frame: &Frame) -> Result<Scaled, MediaError> {
        if let Some(last) = &self.last
            && last.frame.is_same(frame)
        {
            return Ok(last.clone());
        }
        let motion = match &self.motion_pool {
            None => frame.clone(),
            Some(pool) => {
                let motion = pool.frame(frame.pts_ns(), frame.arrival_ns())?;
                let commands = self.shrink(frame, &motion)?;
                wait(&commands)?;
                motion
            }
        };
        let half = self.half_pool.frame(frame.pts_ns(), frame.arrival_ns())?;
        let filled = self.shrink(&motion, &half)?;
        Ok(Scaled {
            frame: frame.clone(),
            motion,
            half,
            filled,
        })
    }

    fn shrink(&self, from: &Frame, to: &Frame) -> Result<CommandBuffer, MediaError> {
        let commands = self.gpu.command_buffer()?;
        let encoder = encoder(&commands)?;
        for (from, to) in [
            (from.luma(&self.gpu)?, to.luma(&self.gpu)?),
            (from.chroma(&self.gpu)?, to.chroma(&self.gpu)?),
        ] {
            textures(&encoder, &[from.metal(), to.metal()]);
            dispatch(
                &encoder,
                &self.shrink,
                to.metal().width(),
                to.metal().height(),
            );
        }
        encoder.endEncoding();
        self.gpu.commit(&commands, (from.clone(), to.clone()));
        Ok(commands)
    }

    /// A slot that neither a pair nor the GPU uses.
    fn free_slot(&mut self, info: &PairInfo) -> Result<Arc<Slot>, MediaError> {
        if let Some(slot) = self.slots.iter().find(|slot| Arc::strong_count(slot) == 1) {
            return Ok(slot.clone());
        }
        // Without looking for HUD its mask is not read.
        let mask = if self.apple.is_some() {
            (1, 1)
        } else {
            (self.w, self.h)
        };
        let slot = Arc::new(Slot::new(&self.gpu, info, mask)?);
        self.slots.push(slot.clone());
        Ok(slot)
    }

    fn find_hud(
        &self,
        pair: &Pair,
        slot: &Arc<Slot>,
        small: [&Frame; 2],
    ) -> Result<CommandBuffer, MediaError> {
        let (a, b) = (small[0].luma(&self.gpu)?, small[1].luma(&self.gpu)?);
        let full = (pair.a.luma(&self.gpu)?, pair.b.luma(&self.gpu)?);
        let commands = self.gpu.command_buffer()?;
        let encoder = encoder(&commands)?;
        let cells = pair.info.cells.map(|count| count as usize);
        textures(&encoder, &[a.metal(), b.metal(), &slot.hud_cells[0]]);
        dispatch(&encoder, &self.find_still_cells, cells[0], cells[1]);
        // An even number of passes, so the result is back in the first texture.
        for pass in 0..4 {
            let (from, to) = (pass % 2, 1 - pass % 2);
            textures(&encoder, &[&slot.hud_cells[from], &slot.hud_cells[to]]);
            dispatch(&encoder, &self.grow_hud, cells[0], cells[1]);
        }
        textures(&encoder, &[&slot.hud_cells[0], &slot.hud_cells[1]]);
        dispatch(&encoder, &self.widen_hud, cells[0], cells[1]);
        textures(
            &encoder,
            &[full.0.metal(), full.1.metal(), slot.near_hud(), &slot.mask],
        );
        value(&encoder, 0, &pair.info);
        dispatch(&encoder, &self.mark_hud, self.w as usize, self.h as usize);
        encoder.endEncoding();
        let keep = (a, b, full, slot.clone());
        let timings = pair.timings.clone();
        self.gpu.commit_then(&commands, keep, move |time| {
            lock(&timings).hud = time.unwrap_or_default();
        });
        Ok(commands)
    }

    fn refine(
        &self,
        pair: &Pair,
        slot: &Arc<Slot>,
        frames: [&Scaled; 2],
        direction: Direction,
        has_guess: bool,
    ) -> Result<CommandBuffer, MediaError> {
        let luma = |frame: &Frame| frame.luma(&self.gpu);
        let (a, b) = (luma(&frames[0].motion)?, luma(&frames[1].motion)?);
        let (half_a, half_b) = (luma(&frames[0].half)?, luma(&frames[1].half)?);
        let forward = direction == Direction::Forward;
        let (from, to) = if forward { (&b, &a) } else { (&a, &b) };
        let (half_from, half_to) = if forward {
            (&half_b, &half_a)
        } else {
            (&half_a, &half_b)
        };
        let (guess, field) = (&slot.fields[0], &slot.fields[1]);
        let (guess, field) = if forward {
            (guess, field)
        } else {
            (field, guess)
        };
        // The backward vectors come from half the picture, so each stands for twice as much.
        let unit = if forward { 1 } else { 2 };
        let blocks = motion_blocks(self.motion_size, unit);
        let info = RefineInfo {
            direction: if forward { 1.0 } else { -1.0 },
            block: (BLOCK * unit) as f32,
            unit: unit as f32,
            has_guess: u32::from(has_guess),
            blocks,
        };
        let commands = self.gpu.command_buffer()?;
        let encoder = encoder(&commands)?;
        textures(
            &encoder,
            &[
                from.metal(),
                to.metal(),
                &slot.mask,
                slot.near_hud(),
                guess,
                field,
                half_from.metal(),
                half_to.metal(),
            ],
        );
        value(&encoder, 0, &pair.info);
        // SAFETY: the buffer holds one vector per block, which is what the shader reads.
        unsafe { encoder.setBuffer_offset_atIndex(Some(&slot.vectors[direction as usize]), 0, 1) };
        value(&encoder, 2, &info);
        if !has_guess {
            // SAFETY: the slot was free, so nothing else uses the counters yet.
            unsafe {
                slot.matches
                    .contents()
                    .cast::<Matches>()
                    .write(Matches::default())
            };
        }
        // SAFETY: the buffer holds the counters that the shader declares.
        unsafe { encoder.setBuffer_offset_atIndex(Some(&slot.matches), 0, 3) };
        dispatch(
            &encoder,
            &self.refine,
            pair.info.cells[0] as usize,
            pair.info.cells[1] as usize,
        );
        encoder.endEncoding();
        let timings = pair.timings.clone();
        self.gpu.commit_then(
            &commands,
            (a, b, half_a, half_b, slot.clone()),
            move |time| {
                let mut timings = lock(&timings);
                let stage = match direction {
                    Direction::Forward => &mut timings.refine_forward,
                    Direction::Backward => &mut timings.refine_backward,
                };
                *stage += time.unwrap_or_default();
            },
        );
        Ok(commands)
    }

    /// Cleans up the vectors and marks where the picture would be torn, once both directions are final.
    fn find_torn(&self, pair: &Pair, slot: &Arc<Slot>) -> Result<CommandBuffer, MediaError> {
        let [w, h] = pair.info.cells.map(|count| count as usize);
        let (a, b) = (pair.a.luma(&self.gpu)?, pair.b.luma(&self.gpu)?);
        let commands = self.gpu.command_buffer()?;
        let encoder = encoder(&commands)?;
        value(&encoder, 0, &pair.info);
        for (field, mended) in slot.fields.iter().zip(&slot.mended) {
            textures(&encoder, &[field, mended]);
            dispatch(&encoder, &self.mend, w, h);
        }
        let (mask, chosen) = (&slot.mask, &slot.chosen);
        let [field_a, field_b] = &slot.mended;
        textures(
            &encoder,
            &[a.metal(), b.metal(), mask, field_a, field_b, chosen],
        );
        dispatch(&encoder, &self.choose_sources, w, h);
        textures(&encoder, &[a.metal(), b.metal(), chosen, &slot.torn[0]]);
        dispatch(&encoder, &self.find_torn, w, h);
        textures(&encoder, &[&slot.torn[0], chosen, &slot.torn[1]]);
        dispatch(&encoder, &self.spread_torn, w, h);
        // `chosen` is not needed any more.
        for (from, to, along) in [
            (&slot.torn[1], chosen, [1i32, 0]),
            (chosen, &slot.torn[1], [0, 1]),
        ] {
            textures(&encoder, &[from, to]);
            value(&encoder, 1, &along);
            dispatch(&encoder, &self.soften_torn, w, h);
        }
        encoder.endEncoding();
        let timings = pair.timings.clone();
        self.gpu
            .commit_then(&commands, (a, b, slot.clone()), move |time| {
                lock(&timings).torn = time.unwrap_or_default();
            });
        Ok(commands)
    }

    fn draw(
        &mut self,
        pair: &Pair,
        phase: f32,
        done: impl FnOnce(Frame, Result<Duration, MediaError>) + Send + 'static,
    ) -> Result<Frame, MediaError> {
        if let (Some(apple), Some(of_pair)) = (&mut self.apple, &pair.apple) {
            let slot = pair.slot.as_ref().ok_or(MediaError::Create("motion"))?;
            let moved = slot.moved(pair.scale());
            let (frame, timings) = apple.image(of_pair, moved, phase, pair.strength, done)?;
            lock(&pair.timings).apple = timings;
            return Ok(frame);
        }
        let slot = pair.slot.as_ref().ok_or(MediaError::Create("motion"))?;
        let (from, to) = (pair.a.pts_ns(), pair.b.pts_ns());
        let pts = from + (to.saturating_sub(from) as f64 * f64::from(phase)) as u64;
        let frame = self.output.frame(pts, pair.b.arrival_ns())?;
        pair.a.copy_tags(&frame);
        let planes: [Texture; 6] = [
            pair.a.luma(&self.gpu)?,
            pair.b.luma(&self.gpu)?,
            pair.a.chroma(&self.gpu)?,
            pair.b.chroma(&self.gpu)?,
            frame.luma(&self.gpu)?,
            frame.chroma(&self.gpu)?,
        ];
        let commands = self.gpu.command_buffer()?;
        let encoder = encoder(&commands)?;
        textures(
            &encoder,
            &[
                planes[0].metal(),
                planes[1].metal(),
                planes[2].metal(),
                planes[3].metal(),
                &slot.mask,
                &slot.mended[0],
                &slot.mended[1],
                planes[4].metal(),
                planes[5].metal(),
                slot.near_hud(),
                &slot.torn[1],
            ],
        );
        value(&encoder, 0, &pair.info);
        let render = RenderInfo {
            full: [self.w as f32, self.h as f32],
            phase,
            strength: pair.strength,
        };
        value(&encoder, 1, &render);
        dispatch(
            &encoder,
            &self.render_between,
            self.w as usize / 2,
            self.h as usize / 2,
        );
        encoder.endEncoding();
        // The work before this one has completed by the time this one does, because this one reads what
        // it wrote. If it failed, this picture was drawn from leftovers.
        let (work, made) = (pair.work.clone(), frame.clone());
        self.gpu
            .commit_filling(&commands, &frame, (planes, slot.clone()), move |time| {
                done(made, work.failure().map_or(time, Err));
            });
        Ok(frame)
    }
}

/// Pairs shorter than this leave no time for an image of Apple's engine.
const SHORT: Duration = Duration::from_millis(20);
/// So many short pairs in a row are a game of 50 frames per second or more. Fewer are frames that came unevenly.
const QUICK: u32 = 8;

/// The ways to make images with Apple's engine.
struct WithApple {
    gpu: Gpu,
    size: (u32, u32),
    /// Of the images, if somebody enlarges the frames for them.
    images: (u32, u32),
    /// Of the pictures that the hardware finds the motion on.
    looked: (u32, u32),
    /// For pairs that leave it the time. `None` if it is never wanted.
    whole: Option<Box<Hybrid>>,
    /// For short pairs, once there were enough of them.
    carried: Option<Box<Hybrid>>,
    short: u32,
}

/// Whether two frames follow each other as those of a game of 50 frames per second and more do. A frame and itself do not: that is
/// how the app shows the engine one frame at a time while it loads.
fn is_short(a: &Frame, b: &Frame) -> bool {
    !a.is_same(b) && b.pts_ns().abs_diff(a.pts_ns()) < SHORT.as_nanos() as u64
}

enum WithApplePair {
    Whole(HybridPair),
    Carried(HybridPair),
}

impl WithApplePair {
    /// See [`HybridPair::is_first`].
    fn is_first(&self) -> bool {
        let (WithApplePair::Whole(pair) | WithApplePair::Carried(pair)) = self;
        pair.is_first()
    }
}

impl WithApple {
    fn new(gpu: &Gpu, size: (u32, u32), looked: (u32, u32)) -> Result<WithApple, MediaError> {
        let whole = Box::new(Hybrid::new(gpu, size)?);
        Ok(WithApple {
            gpu: gpu.clone(),
            size,
            images: size,
            looked,
            whole: Some(whole),
            carried: None,
            short: 0,
        })
    }

    /// See [`AppleGen::only`].
    fn only(&mut self, way: AppleWay) -> Result<(), MediaError> {
        match &mut self.whole {
            Some(engine) => engine.only(way),
            None => Ok(()),
        }
    }

    fn on_base(
        gpu: &Gpu,
        source: (u32, u32),
        looked: (u32, u32),
        size: (u32, u32),
        base: u32,
    ) -> Result<WithApple, MediaError> {
        let whole = Hybrid::with_base(gpu, source, size, base)?;
        Ok(WithApple {
            gpu: gpu.clone(),
            size: source,
            images: size,
            looked,
            whole: Some(Box::new(whole)),
            carried: None,
            short: 0,
        })
    }

    fn carrying(gpu: &Gpu, size: (u32, u32), looked: (u32, u32)) -> Result<WithApple, MediaError> {
        Ok(WithApple {
            gpu: gpu.clone(),
            size,
            images: size,
            looked,
            whole: None,
            carried: Some(Box::new(Hybrid::carrying(gpu, size, looked)?)),
            short: 0,
        })
    }

    /// See [`FrameGen::enlarge_to`].
    fn resize(&mut self, images: (u32, u32)) -> Result<(), MediaError> {
        self.images = images;
        let engines = self.whole.iter_mut().chain(&mut self.carried);
        engines
            .into_iter()
            .try_for_each(|engine| engine.resize(images))
    }

    /// Whether this pair gets its images without Apple's engine. To be asked once for each.
    fn carries(&mut self, a: &Frame, b: &Frame) -> Result<bool, MediaError> {
        let short = is_short(a, b);
        self.short = if short { self.short + 1 } else { 0 };
        if self.short == QUICK && self.carried.is_none() {
            let mut new = Hybrid::carrying(&self.gpu, self.size, self.looked)?;
            new.resize(self.images)?;
            self.carried = Some(Box::new(new));
        }
        Ok((short || self.whole.is_none()) && self.carried.is_some())
    }

    /// See [`WithApple::carries`]. With the pictures that the hardware finds the motion on: small copies of them cost less than
    /// those of the frames.
    fn carry(
        &mut self,
        [a, b]: [&Frame; 2],
        looks: [&Frame; 2],
    ) -> Result<Option<WithApplePair>, MediaError> {
        let engine = self.carried.as_mut();
        let engine = engine.ok_or(MediaError::Create("engine for this pair"))?;
        Ok(engine.begin(a, b, looks)?.map(WithApplePair::Carried))
    }

    fn begin(&mut self, a: &Frame, b: &Frame) -> Result<Option<WithApplePair>, MediaError> {
        Ok(match &mut self.whole {
            Some(engine) => engine.begin(a, b, [a, b])?.map(WithApplePair::Whole),
            None => None,
        })
    }

    fn finish(
        &mut self,
        pair: &mut WithApplePair,
        moved: Moved,
        most: bool,
    ) -> Result<AppleTimings, MediaError> {
        match (pair, &mut self.whole, &mut self.carried) {
            (WithApplePair::Whole(pair), Some(engine), _)
            | (WithApplePair::Carried(pair), _, Some(engine)) => {
                engine.finish(pair, moved, most)?;
                Ok(engine.timings)
            }
            _ => Err(MediaError::Create("engine for this pair")),
        }
    }

    /// See [`AppleGen::pass`].
    fn pass(&mut self, pair: &WithApplePair, moved: Moved, most: bool) -> Result<(), MediaError> {
        match (pair, &mut self.whole, &mut self.carried) {
            (WithApplePair::Whole(pair), Some(engine), _)
            | (WithApplePair::Carried(pair), _, Some(engine)) => engine.pass(pair, moved, most),
            _ => Err(MediaError::Create("engine for this pair")),
        }
    }

    fn image(
        &mut self,
        pair: &WithApplePair,
        moved: Moved,
        phase: f32,
        strength: f32,
        done: impl FnOnce(Frame, Result<Duration, MediaError>) + Send + 'static,
    ) -> Result<(Frame, AppleTimings), MediaError> {
        match (pair, &mut self.whole, &mut self.carried) {
            (WithApplePair::Whole(pair), Some(engine), _)
            | (WithApplePair::Carried(pair), _, Some(engine)) => {
                let frame = engine.image(pair, moved, phase, strength, done)?;
                Ok((frame, engine.timings))
            }
            _ => Err(MediaError::Create("engine for this pair")),
        }
    }
}

impl Slot {
    /// The motion from B to A, for frames this much larger than the motion picture.
    fn moved(&self, scale: f32) -> Moved<'_> {
        Moved {
            field: &self.fields[1],
            cell: CELL as f32 * scale,
            unit: scale,
        }
    }

    fn new(gpu: &Gpu, info: &PairInfo, full: (u32, u32)) -> Result<Self, MediaError> {
        let [w, h] = info.cells;
        let cells = |format, storage| gpu.scratch_texture(format, w, h, storage);
        // One per hardware block of the larger direction. Cells are half as wide as those.
        let bytes = (w / 2 * h / 2) as usize * size_of::<[f32; 2]>();
        let buffer = |bytes| {
            let options = MTLResourceOptions::StorageModeShared;
            gpu.device()
                .newBufferWithLength_options(bytes, options)
                .ok_or(MediaError::Create("Metal buffer"))
        };
        let (flags, field) = (MTLPixelFormat::RG8Unorm, MTLPixelFormat::RGBA16Float);
        let (private, shared) = (MTLStorageMode::Private, MTLStorageMode::Shared);
        Ok(Self {
            hud_cells: [cells(flags, private)?, cells(flags, private)?],
            mask: gpu.scratch_texture(MTLPixelFormat::R8Unorm, full.0, full.1, private)?,
            // Shared, so `Pair::motion_at` can read them.
            fields: [cells(field, shared)?, cells(field, shared)?],
            mended: [cells(field, private)?, cells(field, private)?],
            chosen: cells(field, private)?,
            torn: [cells(flags, private)?, cells(field, private)?],
            vectors: [buffer(bytes)?, buffer(bytes)?],
            matches: buffer(size_of::<Matches>())?,
        })
    }

    /// The cells that can hold HUD pixels.
    fn near_hud(&self) -> &ProtocolObject<dyn MTLTexture> {
        &self.hud_cells[1]
    }

    /// Hands hardware vectors to the GPU, once for each direction of a slot that was free.
    fn upload(&self, direction: Direction, vectors: &[[f32; 2]]) -> Result<(), MediaError> {
        let buffer = &self.vectors[direction as usize];
        if size_of_val(vectors) > buffer.length() {
            return Err(MediaError::Create("room for the motion vectors"));
        }
        // SAFETY: the buffer is shared memory with room for all vectors, as checked. The GPU
        // reads this direction only in work that is committed later.
        unsafe {
            let to = buffer.contents().cast::<[f32; 2]>().as_ptr();
            to.copy_from_nonoverlapping(vectors.as_ptr(), vectors.len());
        }
        Ok(())
    }

    /// What the forward refinement counted. The GPU must be done with it.
    fn read_matches(&self) -> Matches {
        // SAFETY: the buffer holds one `Matches`, and the GPU has finished writing it.
        unsafe { self.matches.contents().cast::<Matches>().read() }
    }
}

/// `Matches` in `framegen.metal`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Matches {
    judged: u32,
    matched: u32,
    vanished: u32,
    compared: u32,
    lighter: i32,
    camera: u32,
    camera_x: i32,
    camera_y: i32,
    more_detail: u32,
    less_detail: u32,
}

impl Matches {
    /// The share of cells with a counterpart in the other frame, of those with detail in either.
    fn share(&self, cells: [u32; 2]) -> f32 {
        // Two flat pictures: nothing to tell a cut by, and nothing that could look wrong.
        if self.judged + self.vanished < cells[0] * cells[1] / FLAT {
            return 1.0;
        }
        let expected = VANISHED_PER_MATCH * self.matched;
        let lost = self.vanished.saturating_sub(expected);
        self.matched as f32 / (self.judged + lost).max(1) as f32
    }

    /// The share of the picture that became clearly lighter, less the share that became darker. Zero for
    /// flat pictures.
    fn brightness_change(&self, cells: [u32; 2]) -> f32 {
        if self.compared < cells[0] * cells[1] / FLAT {
            return 0.0;
        }
        self.lighter as f32 / self.compared as f32
    }

    /// The share of the picture that gained detail, less the share that lost it.
    fn detail_change(&self, cells: [u32; 2]) -> f32 {
        (self.more_detail as f32 - self.less_detail as f32) / (cells[0] * cells[1]) as f32
    }

    /// The camera motion with the precision of the refined vectors.
    fn finer(&self, global: [f32; 2]) -> [f32; 2] {
        let scale = 256.0 * self.camera.max(1) as f32;
        [
            global[0] + self.camera_x as f32 / scale,
            global[1] + self.camera_y as f32 / scale,
        ]
    }
}

/// A motion estimate on its way.
struct Estimate(mpsc::Receiver<Result<MotionField, MediaError>>);

impl Estimate {
    fn start(estimator: &mut MotionEstimator, reference: &Frame, current: &Frame) -> Self {
        let (send, receive) = mpsc::channel();
        estimator.estimate(reference, current, move |field| {
            // Nobody listens any more if the pair was given up.
            let _ = send.send(field);
        });
        Self(receive)
    }

    /// Gives up after `limit`. A result that comes later is dropped, and the frames stay alive for the
    /// hardware until then.
    fn wait(self, limit: Duration) -> Result<Vec<[f32; 2]>, MediaError> {
        self.0
            .recv_timeout(limit)
            .map_err(|_| MediaError::Timeout("motion estimation"))??
            .vectors()
    }
}

impl Scaled {
    /// The video hardware does not wait for our queue, so we have to.
    fn wait(&self) -> Result<(), MediaError> {
        wait(&self.filled)
    }
}

pub(crate) fn wait(commands: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<(), MediaError> {
    commands.waitUntilCompleted();
    failure(commands).map_or(Ok(()), Err)
}

fn failure(commands: &ProtocolObject<dyn MTLCommandBuffer>) -> Option<MediaError> {
    let error = commands.error()?;
    Some(MediaError::Gpu(error.localizedDescription().to_string()))
}

/// Hardware blocks across and down, for a motion picture made `unit` times smaller.
fn motion_blocks((w, h): (u32, u32), unit: u32) -> [u32; 2] {
    [w, h].map(|side| (side / unit).next_multiple_of(2).div_ceil(BLOCK))
}

/// How far the picture may move from one frame to the next.
fn pixels(limit: MotionLimit) -> f32 {
    match limit {
        MotionLimit::Rendah => 64.0,
        MotionLimit::Normal => 128.0,
        MotionLimit::Tinggi => 256.0,
        MotionLimit::TanpaBatas => f32::INFINITY,
    }
}

/// Whether the scenery moves enough to tell it from HUD.
fn moves(global: [f32; 2]) -> bool {
    global[0].hypot(global[1]) >= HUD_MOTION
}

/// The middle value of each axis.
fn median(vectors: &[[f32; 2]]) -> [f32; 2] {
    [0, 1].map(|axis| {
        let mut values: Vec<f32> = vectors.iter().map(|v| v[axis]).collect();
        let middle = values.len() / 2;
        *values.select_nth_unstable_by(middle, f32::total_cmp).1
    })
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

pub(crate) type Encoder = Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>;

pub(crate) fn encoder(
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
) -> Result<Encoder, MediaError> {
    commands
        .computeCommandEncoder()
        .ok_or(MediaError::Create("compute encoder"))
}

/// Binds textures to indices 0, 1, 2 and so on.
pub(crate) fn textures(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    list: &[&ProtocolObject<dyn MTLTexture>],
) {
    for (index, texture) in list.iter().enumerate() {
        // SAFETY: every caller passes the textures its shader declares, in order, and keeps what is
        // behind them alive through `Gpu::commit`.
        unsafe { encoder.setTexture_atIndex(Some(texture), index) };
    }
}

/// Binds a small constant. `T` must be laid out as the shader declares it.
pub(crate) fn value<T: Copy>(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    index: usize,
    value: &T,
) {
    let bytes = NonNull::from(value).cast::<c_void>();
    // SAFETY: Metal copies the bytes during the call.
    unsafe { encoder.setBytes_length_atIndex(bytes, size_of::<T>(), index) };
}

/// Runs a shader once per grid point, on what is bound.
pub(crate) fn dispatch(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    w: usize,
    h: usize,
) {
    encoder.setComputePipelineState(pipeline);
    // Large shaders allow fewer threads in a group than small ones.
    let most = pipeline.maxTotalThreadsPerThreadgroup();
    let across = most.min(16);
    let group = size(across, (most / across).min(16));
    encoder.dispatchThreads_threadsPerThreadgroup(size(w, h), group);
}

fn size(width: usize, height: usize) -> MTLSize {
    MTLSize {
        width,
        height,
        depth: 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SyntheticScene;

    fn pair(gpu: &Gpu) -> (FrameGen, Pair) {
        let scene = SyntheticScene::new(640, 360, 1);
        let (a, b) = (scene.frame(0.6).unwrap(), scene.frame(0.62).unwrap());
        let mut framegen =
            FrameGen::with_engine(gpu, 640, 360, MotionQuality::Seimbang, FrameGenEngine::Own)
                .unwrap();
        let pair = framegen.begin_pair(&a, &b, &FrameGenParams::default());
        assert_eq!(pair.verdict(), &Verdict::Ready);
        (framegen, pair)
    }

    #[test]
    fn a_picture_built_on_failed_work_reports_it() {
        let gpu = Gpu::new().unwrap();
        let (mut framegen, mut pair) = pair(&gpu);
        // Nobody opens this gate, so Metal gives up on the command buffer after a few seconds.
        let gate = gpu.device().newSharedEvent().unwrap();
        let commands = gpu.command_buffer().unwrap();
        commands.encodeWaitForEvent_value(ProtocolObject::from_ref(&*gate), 1);
        gpu.commit(&commands, ());
        commands.waitUntilCompleted();

        let mut result = |pair: &Pair| {
            let (send, receive) = mpsc::channel();
            let sent = move |_, result| send.send(result).unwrap();
            assert!(framegen.render_then(pair, 0.5, sent).is_some());
            receive.recv().unwrap()
        };
        assert!(result(&pair).is_ok());
        pair.work.0.insert(0, commands);
        assert!(matches!(result(&pair), Err(MediaError::Gpu(_))));
    }

    #[test]
    fn a_frame_with_itself_is_no_pair_of_a_quick_game() {
        let at =
            |ms: u64| Frame::from_nv12(64, 64, &[128; 64 * 64 * 3 / 2], ms * 1_000_000, 0).unwrap();
        let first = at(0);
        assert!(!is_short(&first, &first.clone()));
        assert!(is_short(&first, &at(16)));
        assert!(!is_short(&first, &at(33)));
    }

    #[test]
    fn a_silent_estimate_is_given_up() {
        let (send, receive) = mpsc::channel();
        let error = Estimate(receive)
            .wait(Duration::from_millis(5))
            .unwrap_err();
        assert_eq!(error, MediaError::Timeout("motion estimation"));
        // The answer that comes after all finds nobody, which is what `Estimate::start` ignores.
        assert!(send.send(Err(MediaError::Create("late"))).is_err());
    }

    #[test]
    fn last_error_is_about_the_latest_render() {
        let gpu = Gpu::new().unwrap();
        let (mut framegen, pair) = pair(&gpu);
        framegen.last_error = Some(MediaError::Create("earlier"));
        assert!(framegen.render(&pair, 0.5).is_some());
        assert_eq!(framegen.last_error(), None);
    }

    #[test]
    fn too_many_vectors_are_refused() {
        let gpu = Gpu::new().unwrap();
        let (_, pair) = pair(&gpu);
        let slot = pair.slot.as_ref().unwrap();
        let vectors = vec![[0.0; 2]; 100_000];
        assert!(slot.upload(Direction::Forward, &vectors).is_err());
    }
}
