//! A network that has learned this kind of picture says what the scalers of the console and of the card have taken from the
//! luma. The GPU puts it back, as far as it can be believed, while it fits the frame to the target.
//!
//! What the network makes does not depend on how the frame is enlarged otherwise, or to what size: it says how the luma at
//! twice the size differs from Catmull-Rom, which is the same everywhere.

use std::path::PathBuf;
use std::ptr::NonNull;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSBundle;
use objc2_metal::*;
use objc2_metal_fx::*;

use super::steady::Steady;
use super::{Axis, SHADERS, Started, Tiles, Upscaled, fast, shaders};
use crate::levels::Levels;
use crate::neuralnet::{NeuralNet, Side, Weights};
use crate::{CommandBuffer, ComputePipeline, Frame, FramePool, Gpu, MediaError};

pub(super) type Plane = Retained<ProtocolObject<dyn MTLTexture>>;

/// Runs a network that restores detail. One at a time: it is not started again before `done` was called.
///
/// Luma is counted in the levels of the console, 255 for one: black is 16/255 and white 235/255, whatever the card did to
/// them. The input is the luma of a frame. The output is the luma at twice the size, less what Catmull-Rom makes of the
/// frame at that size. Both are folded: one place holds `fold` by `fold` pixels of the frame, or twice as many each way
/// of the output, as channels, line by line.
pub trait Restorer: Send + Sync {
    /// Has `fold * fold` channels.
    fn input(&self) -> &Cells;
    /// Has `4 * fold * fold` channels, and as many places as the input.
    fn output(&self) -> &Cells;
    /// Starts and returns. The input is complete, and nobody touches either side until `done`, which gets the time that
    /// it took once the output is complete, on any thread. It is quick.
    fn start(&self, done: Restored);
}

/// A network of our own on the Neural Engine.
pub struct DetailNet {
    net: NeuralNet,
    input: Cells,
    output: Cells,
}

impl DetailNet {
    /// For frames of this size. As slow as [`NeuralNet::new`].
    pub fn new(gpu: &Gpu, weights: &Weights, (w, h): (u32, u32)) -> Result<DetailNet, MediaError> {
        let fold = weights.channels().0.isqrt() as u32;
        let net = NeuralNet::new(gpu, weights, (w / fold, h / fold), &folder())?;
        let cells = |side: &Side| Cells::of(side.memory().clone(), side.shape(), side.row());
        Ok(DetailNet {
            input: cells(net.input())?,
            output: cells(net.output())?,
            net,
        })
    }

    /// The one that comes with the app.
    pub fn shipped(gpu: &Gpu, frame: (u32, u32)) -> Result<DetailNet, MediaError> {
        let weights = Weights::read(include_bytes!("../../weights/detail.weights"))?;
        DetailNet::new(gpu, &weights, frame)
    }
}

impl Restorer for DetailNet {
    fn input(&self) -> &Cells {
        &self.input
    }

    fn output(&self) -> &Cells {
        &self.output
    }

    fn start(&self, done: Restored) {
        self.net.start(done);
    }
}

/// Where the app keeps what macOS prepares for the network. Tests are no app and leave the user's folders alone.
fn folder() -> PathBuf {
    match (
        NSBundle::mainBundle().bundleIdentifier(),
        std::env::home_dir(),
    ) {
        (Some(id), Some(home)) => home.join(format!("Library/Caches/{id}/networks")),
        _ => std::env::temp_dir().join("b30-networks"),
    }
}

/// See [`Restorer::start`].
pub type Restored = Box<dyn FnOnce(Result<Duration, MediaError>) + Send>;

/// One side of a network: 16 bit floats in memory that the GPU shares with whoever runs it, one channel below the other.
pub struct Cells {
    memory: Retained<ProtocolObject<dyn MTLBuffer>>,
    channels: u32,
    height: u32,
    width: u32,
    row: u32,
}

// SAFETY: Metal's buffers may be used from any thread. What is in the memory only unsafe code gets at, which has to follow
// what `Restorer::start` says about who may touch it when.
unsafe impl Send for Cells {}
// SAFETY: as above.
unsafe impl Sync for Cells {}

impl Cells {
    /// Memory of its own for this many channels, lines and columns.
    pub fn new(gpu: &Gpu, [channels, height, width]: [u32; 3]) -> Result<Cells, MediaError> {
        let length = [channels, height, width, 2].map(|n| n as usize);
        let options = MTLResourceOptions::StorageModeShared;
        let memory = gpu
            .device()
            .newBufferWithLength_options(length.iter().product(), options)
            .ok_or(MediaError::Create("Metal buffer"))?;
        Cells::of(memory, [channels, height, width], width)
    }

    /// Of memory that exists. A line begins `row` numbers after the one before it.
    pub fn of(
        memory: Retained<ProtocolObject<dyn MTLBuffer>>,
        [channels, height, width]: [u32; 3],
        row: u32,
    ) -> Result<Cells, MediaError> {
        let needed = [channels, height, row, 2].map(u64::from).iter().product();
        if channels * height * width == 0 || row < width || (memory.length() as u64) < needed {
            return Err(MediaError::Create("memory for a network"));
        }
        Ok(Cells {
            memory,
            channels,
            height,
            width,
            row,
        })
    }

    pub fn memory(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.memory
    }

    /// Channels, lines and columns.
    pub fn shape(&self) -> [u32; 3] {
        [self.channels, self.height, self.width]
    }

    /// How many numbers further the next line begins.
    pub fn row(&self) -> u32 {
        self.row
    }
}

/// What enlarges the frame where the network is not believed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UpscaleBase {
    /// The filter of the fast engine, in the middle of its range.
    #[default]
    Filter,
    /// Apple's MetalFX, for the luma.
    MetalFx,
}

/// As in upscale.metal.
const BROAD: u32 = 16;

pub(super) struct Detail {
    shared: Arc<Shared>,
    fitted: Arc<Fitted>,
    output: FramePool,
    /// Which of the two that `Steady` has is for the frame at hand.
    turn: usize,
}

struct Shared {
    gpu: Gpu,
    network: Box<dyn Restorer>,
    shaders: Shaders,
    /// What the network changes at each pixel of the frame, and over squares of [`BROAD`] by [`BROAD`].
    mean: Plane,
    broad: Plane,
    /// The restored luma at twice the size of the frame, and how much of it to use.
    restored: Plane,
    trust: Plane,
    steady: Steady,
    /// The levels of the frame before, if it was restored: then there is something to keep.
    before: Mutex<Option<Levels>>,
    work: Mutex<Option<Work>>,
    idle: Condvar,
}

// SAFETY: Metal's objects may be used from any thread. Everything else is Send and Sync.
unsafe impl Send for Shared {}
// SAFETY: as above.
unsafe impl Sync for Shared {}

/// What depends on the size of the target. The frame that is being enlarged has its own.
struct Fitted {
    metal_fx: Option<MetalFx>,
    /// With all of what the network makes, for the levels of the console.
    layout: Layout,
    chroma: Tiles,
}

// SAFETY: Metal's objects may be used from any thread, and MetalFX's from one at a time: only the thread that has the one
// `Work` there is uses them, and `drop` waits for it.
unsafe impl Send for Fitted {}
// SAFETY: as above.
unsafe impl Sync for Fitted {}

impl Fitted {
    fn new(
        gpu: &Gpu,
        network: &dyn Restorer,
        base: UpscaleBase,
        source: (u32, u32),
        target: (u32, u32),
    ) -> Result<Fitted, MediaError> {
        const REFUSED: MediaError = MediaError::Create("AI Upscale for this size");
        let layout = Layout::new(network.input(), network.output(), source, target);
        let whole = [source.0, source.1].map(Axis::whole);
        Ok(Fitted {
            layout: layout.ok_or(REFUSED)?,
            metal_fx: match base {
                UpscaleBase::Filter => None,
                UpscaleBase::MetalFx => Some(MetalFx::new(gpu, source, target)?),
            },
            chroma: Tiles::new(whole, [1.0; 2], 1.0, source, target),
        })
    }
}

struct Shaders {
    fold: ComputePipeline,
    mean: ComputePipeline,
    broad: ComputePipeline,
    restore: ComputePipeline,
    fit: ComputePipeline,
    chroma: ComputePipeline,
}

/// The frame that is being enlarged.
struct Work {
    order: Order,
    done: Box<dyn FnOnce(Result<Upscaled, MediaError>) + Send>,
    neural: Duration,
    gpu: Duration,
}

/// What the steps have to know of it.
#[derive(Clone)]
struct Order {
    frame: Frame,
    made: Frame,
    fitted: Arc<Fitted>,
    /// How much of what the network makes is wanted.
    share: f32,
    /// Which of the two that `Steady` has is for this frame.
    turn: usize,
    /// Whether the other one is of the frame before, in the same levels.
    known: bool,
}

/// Matches `Detail` in upscale.metal.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Layout {
    source_scale: [f32; 2],
    restored_scale: [f32; 2],
    share: f32,
    sharpening: f32,
    stretch: f32,
    offset: f32,
    places: [u32; 2],
    fold: u32,
    input_row: u32,
    output_row: u32,
    /// Shaders round the size of a struct up to that of its largest member.
    _rest: u32,
}

impl Layout {
    /// `None` if this network does not take frames of this size.
    fn new(input: &Cells, output: &Cells, source: (u32, u32), target: (u32, u32)) -> Option<Self> {
        let [channels, height, width] = input.shape();
        let fold = channels.isqrt();
        let fits = fold * fold == channels
            && output.shape() == [4 * channels, height, width]
            && (width * fold, height * fold) == source;
        let scale = |side: f32| {
            [
                side * source.0 as f32 / target.0 as f32,
                side * source.1 as f32 / target.1 as f32,
            ]
        };
        fits.then(|| Layout {
            source_scale: scale(1.0),
            restored_scale: scale(2.0),
            share: 1.0,
            sharpening: fast::sharpening(0.5),
            stretch: 1.0,
            offset: 0.0,
            places: [width, height],
            fold,
            input_row: input.row(),
            output_row: output.row(),
            _rest: 0,
        })
    }

    /// For a frame with these levels.
    fn with(self, share: f32, levels: Levels) -> Layout {
        let (stretch, offset) = match levels {
            Levels::Video => (1.0, 0.0),
            // What was 0 to 255 is now 16 to 235.
            Levels::Squeezed => (255.0 / 219.0, -16.0 / 219.0),
        };
        Layout {
            share,
            stretch,
            offset,
            ..self
        }
    }
}

impl Detail {
    /// With our own network.
    pub(super) fn new(
        gpu: &Gpu,
        source: (u32, u32),
        target: (u32, u32),
    ) -> Result<Detail, MediaError> {
        let network = Box::new(DetailNet::shipped(gpu, source)?);
        Detail::with(gpu, network, UpscaleBase::default(), source, target)
    }

    pub(super) fn with(
        gpu: &Gpu,
        network: Box<dyn Restorer>,
        base: UpscaleBase,
        source: (u32, u32),
        target: (u32, u32),
    ) -> Result<Detail, MediaError> {
        let fitted = Arc::new(Fitted::new(gpu, &*network, base, source, target)?);
        let fit = match base {
            UpscaleBase::Filter => "fit_detail",
            UpscaleBase::MetalFx => "fit_detail_over",
        };
        let names = [
            "fold_luma",
            "mean_change",
            "broad_change",
            "restore_luma",
            fit,
            "fit_chroma",
        ];
        let [fold, mean, broad, restore, fit, chroma] =
            shaders(gpu, "upscale.metal", SHADERS, names)?;
        let plane = |format, (w, h)| gpu.scratch_texture(format, w, h, MTLStorageMode::Private);
        let doubled = (2 * source.0, 2 * source.1);
        let squares = (source.0.div_ceil(BROAD), source.1.div_ceil(BROAD));
        Ok(Detail {
            shared: Arc::new(Shared {
                gpu: gpu.clone(),
                shaders: Shaders {
                    fold,
                    mean,
                    broad,
                    restore,
                    fit,
                    chroma,
                },
                mean: plane(MTLPixelFormat::R16Float, source)?,
                broad: plane(MTLPixelFormat::R16Float, squares)?,
                restored: plane(MTLPixelFormat::R16Float, doubled)?,
                trust: plane(MTLPixelFormat::R8Unorm, source)?,
                steady: Steady::new(gpu, source)?,
                before: Mutex::new(None),
                network,
                work: Mutex::new(None),
                idle: Condvar::new(),
            }),
            fitted,
            output: FramePool::new(target.0, target.1)?,
            turn: 0,
        })
    }

    /// From the next frame on for this target. The network and all that has the size of the source stay as they are.
    pub(super) fn resize(
        &mut self,
        source: (u32, u32),
        target: (u32, u32),
    ) -> Result<(), MediaError> {
        let base = match self.fitted.metal_fx {
            Some(_) => UpscaleBase::MetalFx,
            None => UpscaleBase::Filter,
        };
        let output = FramePool::new(target.0, target.1)?;
        let shared = &self.shared;
        let fitted = Fitted::new(&shared.gpu, &*shared.network, base, source, target)?;
        (self.fitted, self.output) = (Arc::new(fitted), output);
        Ok(())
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
        self.turn = 1 - self.turn;
        // Until this frame is done, it has left nothing for the next one.
        let before = shared.before().take();
        *shared.work() = Some(Work {
            order: Order {
                frame: frame.clone(),
                made,
                fitted: self.fitted.clone(),
                share,
                turn: self.turn,
                known: before == Some(frame.levels()),
            },
            done: Box::new(done),
            neural: Duration::ZERO,
            gpu: Duration::ZERO,
        });
        if let Err(error) = shared.begin() {
            shared.finish(Err(error));
        }
        Started::Later
    }
}

impl Drop for Detail {
    fn drop(&mut self) {
        let work = self.shared.work();
        // A frame takes about 0.02 seconds. If it never ends, waiting for ever does not help.
        let time = Duration::from_secs(1);
        drop(
            self.shared
                .idle
                .wait_timeout_while(work, time, |w| w.is_some()),
        );
    }
}

impl Shared {
    fn work(&self) -> MutexGuard<'_, Option<Work>> {
        self.work.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn before(&self) -> MutexGuard<'_, Option<Levels>> {
        self.before.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn order(&self) -> Option<Order> {
        self.work().as_ref().map(|work| work.order.clone())
    }

    /// Gives the network its input, looks for the motion from the frame before, gives MetalFX the frame, and goes on from
    /// there.
    fn begin(self: &Arc<Self>) -> Result<(), MediaError> {
        let gpu = &self.gpu;
        let Some(order) = self.order() else {
            return Ok(());
        };
        let restored = order.share > 0.0;
        // Apart from each other, so that the network waits for nothing but its input. All are ready before one of them
        // runs: whatever fails here leaves nothing behind that is still at work.
        let folding = restored.then(|| self.fold(&order)).transpose()?;
        let mut beside = Vec::new();
        if restored {
            beside.push(self.steady.follow(gpu, order.turn, order.known)?);
        }
        if let Some(metal_fx) = &order.fitted.metal_fx {
            beside.push(metal_fx.enlarge(gpu, &order.frame)?);
        }
        // The network may be done before the last one is committed. The place in the queue makes `fit` wait for them.
        for commands in folding.iter().chain(&beside) {
            commands.enqueue();
        }
        if let Some(commands) = &folding {
            let shared = self.clone();
            gpu.commit_then(commands, order.frame.clone(), move |result| match result {
                Ok(time) => shared.restore(time),
                Err(error) => shared.finish(Err(error)),
            });
        }
        for commands in &beside {
            let shared = self.clone();
            gpu.commit_then(commands, order.frame.clone(), move |result| {
                if let Ok(time) = result {
                    shared.add(time, Duration::ZERO);
                }
            });
        }
        if restored { Ok(()) } else { self.fit() }
    }

    fn add(&self, gpu: Duration, neural: Duration) {
        if let Some(work) = &mut *self.work() {
            work.gpu += gpu;
            work.neural += neural;
        }
    }

    /// Commands that write the input of the network, and keep the luma for the next frame.
    fn fold(&self, order: &Order) -> Result<CommandBuffer, MediaError> {
        let luma = order.frame.luma(&self.gpu)?;
        let commands = self.gpu.command_buffer()?;
        let fitted = &order.fitted;
        let layout = fitted.layout.with(order.share, order.frame.levels());
        let encoder = begin(&commands, &layout)?;
        // SAFETY: the shader writes at buffer 1, and the layout comes from the shape of this memory.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(self.network.input().memory()), 0, 1);
        }
        let textures = [luma.metal(), self.steady.luma(order.turn)];
        draw(&encoder, &self.shaders.fold, luma.metal(), &textures);
        encoder.endEncoding();
        Ok(commands)
    }

    /// The input is complete.
    fn restore(self: &Arc<Self>, time: Duration) {
        self.add(time, Duration::ZERO);
        let shared = self.clone();
        self.network.start(Box::new(move |result| {
            autoreleasepool(|_| {
                let fitting = result.and_then(|time| {
                    shared.add(Duration::ZERO, time);
                    shared.fit()
                });
                if let Err(error) = fitting {
                    shared.finish(Err(error));
                }
            });
        }));
    }

    /// Fills the picture, from the output of the network if it is wanted at all.
    fn fit(self: &Arc<Self>) -> Result<(), MediaError> {
        let gpu = &self.gpu;
        let Some(Order {
            frame,
            made,
            fitted,
            share,
            turn,
            known,
        }) = self.order()
        else {
            return Ok(());
        };
        let (luma, chroma) = (frame.luma(gpu)?, frame.chroma(gpu)?);
        let (to_luma, to_chroma) = (made.luma(gpu)?, made.chroma(gpu)?);
        let (mean, broad, trust) = (&*self.mean, &*self.broad, &*self.trust);
        let kept = self.steady.kept(turn);
        // With nothing from before, what the network makes is what is kept.
        let restored = if known { &*self.restored } else { kept };
        let base = match &fitted.metal_fx {
            Some(metal_fx) => &*metal_fx.made,
            None => luma.metal(),
        };
        let commands = gpu.command_buffer()?;
        let encoder = begin(&commands, &fitted.layout.with(share, frame.levels()))?;
        if share > 0.0 {
            // SAFETY: the shaders read at buffer 2, and the layout comes from the shape of this memory.
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(self.network.output().memory()), 0, 2);
            }
            draw(&encoder, &self.shaders.mean, mean, &[mean]);
            draw(&encoder, &self.shaders.broad, broad, &[broad, mean]);
            let textures = [restored, trust, luma.metal(), mean, broad];
            draw(&encoder, &self.shaders.restore, luma.metal(), &textures);
            if known {
                self.steady.steady(&encoder, turn, restored);
            }
        }
        let textures = [to_luma.metal(), base, kept, trust];
        draw(&encoder, &self.shaders.fit, to_luma.metal(), &textures);
        encoder.endEncoding();
        let encoder = begin(&commands, &fitted.chroma)?;
        let textures = [to_chroma.metal(), chroma.metal()];
        draw(&encoder, &self.shaders.chroma, to_chroma.metal(), &textures);
        encoder.endEncoding();
        let shared = self.clone();
        gpu.commit_filling(&commands, &made, frame, move |result| shared.finish(result));
        Ok(())
    }

    /// Ends the work, with the GPU time of the last step or with what went wrong.
    fn finish(&self, result: Result<Duration, MediaError>) {
        let mut at_hand = self.work();
        let work = at_hand.take();
        // Before anybody can begin the next one.
        if let (Some(work), Ok(_)) = (&work, &result)
            && work.order.share > 0.0
        {
            *self.before() = Some(work.order.frame.levels());
        }
        drop(at_hand);
        self.idle.notify_all();
        if let Some(work) = work {
            (work.done)(result.map(|time| Upscaled {
                frame: work.order.made,
                gpu: work.gpu + time,
                neural: work.neural,
            }));
        }
    }
}

/// An encoder for shaders that declare this layout at buffer 0.
pub(super) fn begin<T: Copy>(
    commands: &CommandBuffer,
    layout: &T,
) -> Result<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>, MediaError> {
    let encoder = commands
        .computeCommandEncoder()
        .ok_or(MediaError::Create("compute encoder"))?;
    // SAFETY: Metal copies the bytes during the call.
    unsafe {
        encoder.setBytes_length_atIndex(NonNull::from(layout).cast(), size_of::<T>(), 0);
    }
    Ok(encoder)
}

/// Runs a shader once for each pixel of `over`, with these textures from 0 on.
pub(super) fn draw(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    shader: &ComputePipeline,
    over: &ProtocolObject<dyn MTLTexture>,
    textures: &[&ProtocolObject<dyn MTLTexture>],
) {
    encoder.setComputePipelineState(shader);
    for (index, texture) in textures.iter().enumerate() {
        // SAFETY: every shader here declares as many textures as it is given, and whoever commits the commands keeps the
        // frames that they belong to.
        unsafe { encoder.setTexture_atIndex(Some(texture), index) };
    }
    let size = |width, height| MTLSize {
        width,
        height,
        depth: 1,
    };
    encoder.dispatchThreads_threadsPerThreadgroup(size(over.width(), over.height()), size(16, 8));
}

/// Apple's filter that follows edges, on the luma alone.
struct MetalFx {
    scaler: Retained<ProtocolObject<dyn MTLFXSpatialScaler>>,
    /// What it draws into: it needs memory that only the GPU sees.
    made: Plane,
}

impl MetalFx {
    fn new(gpu: &Gpu, source: (u32, u32), target: (u32, u32)) -> Result<MetalFx, MediaError> {
        const FORMAT: MTLPixelFormat = MTLPixelFormat::R8Unorm;
        // SAFETY: plain settings. The curve of the video is close to that of sRGB, which "perceptual" stands for.
        let scaler = unsafe {
            let wanted = MTLFXSpatialScalerDescriptor::new();
            wanted.setColorTextureFormat(FORMAT);
            wanted.setOutputTextureFormat(FORMAT);
            wanted.setInputWidth(source.0 as usize);
            wanted.setInputHeight(source.1 as usize);
            wanted.setOutputWidth(target.0 as usize);
            wanted.setOutputHeight(target.1 as usize);
            wanted.setColorProcessingMode(MTLFXSpatialScalerColorProcessingMode::Perceptual);
            wanted.newSpatialScalerWithDevice(gpu.device())
        }
        .ok_or(MediaError::Create("MetalFX scaler"))?;
        // SAFETY: the size is above zero, and Metal checks it against its limits.
        let wanted = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                FORMAT,
                target.0 as usize,
                target.1 as usize,
                false,
            )
        };
        wanted.setStorageMode(MTLStorageMode::Private);
        // SAFETY: the scaler is valid.
        wanted.setUsage(unsafe { scaler.outputTextureUsage() } | MTLTextureUsage::ShaderRead);
        let made = gpu
            .device()
            .newTextureWithDescriptor(&wanted)
            .ok_or(MediaError::Create("Metal texture"))?;
        Ok(MetalFx { scaler, made })
    }

    /// Commands that enlarge the luma of a frame.
    fn enlarge(&self, gpu: &Gpu, frame: &Frame) -> Result<CommandBuffer, MediaError> {
        let luma = frame.luma(gpu)?;
        let commands = gpu.command_buffer()?;
        // SAFETY: both textures have the format, size and usage that the scaler was made for or asked for. Whoever commits
        // the commands keeps the frame until the GPU is done, and the scaler lets go of its texture here.
        unsafe {
            self.scaler.setColorTexture(Some(luma.metal()));
            self.scaler.setOutputTexture(Some(&self.made));
            self.scaler.encodeToCommandBuffer(&commands);
            self.scaler.setColorTexture(None);
        }
        Ok(commands)
    }
}
