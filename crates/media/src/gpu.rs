//! The Metal device, its command queues, the shader library, and the texture cache.

use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use block2::RcBlock;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_core_foundation::{CFDictionary, CFNumber, CFRetained, CFString, CFType};
use objc2_core_video::*;
use objc2_foundation::NSString;
use objc2_metal::*;

use crate::{MediaError, guard};

pub type CommandBuffer = Retained<ProtocolObject<dyn MTLCommandBuffer>>;
pub type Library = Retained<ProtocolObject<dyn MTLLibrary>>;
pub type ComputePipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
pub(crate) type RenderPipeline = Retained<ProtocolObject<dyn MTLRenderPipelineState>>;

/// Shader files, embedded because the build must not need the offline `metal` compiler. They are
/// compiled as one library in this order.
const SHADERS: &[(&str, &str)] = &[
    ("common.metal", include_str!("../shaders/common.metal")),
    ("framegen.metal", include_str!("../shaders/framegen.metal")),
    ("margin.metal", include_str!("../shaders/margin.metal")),
    ("still.metal", include_str!("../shaders/still.metal")),
    ("applegen.metal", include_str!("../shaders/applegen.metal")),
    ("hybrid.metal", include_str!("../shaders/hybrid.metal")),
    ("detail.metal", include_str!("../shaders/detail.metal")),
    ("present.metal", include_str!("../shaders/present.metal")),
    ("enhance.metal", include_str!("../shaders/enhance.metal")),
];

/// Emptying the texture cache this often lets go of surfaces that no frame uses any more.
const FRAMES_PER_FLUSH: u32 = 60;

/// The GPU context. Make one per process and clone it: a clone shares everything.
///
/// All GPU work but drawing to the screen goes through one command queue, see [`Gpu::screen_buffer`]. Metal runs the
/// command buffers of one queue in commit order and tracks which textures they write, so a [`Frame`](crate::Frame)
/// may be handed on as soon as the work that fills it is committed: work committed later on this queue sees it filled.
/// Anything outside the queue (the CPU, VideoToolbox, the screen's queue) has to wait for that work to complete.
#[derive(Clone)]
pub struct Gpu(Arc<Shared>);

struct Shared {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    /// Only for drawing to the screen, see [`Gpu::screen_buffer`].
    screen: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    library: Library,
    compile_time: Duration,
    textures: Mutex<TextureCache>,
    // Its own Arc, so completion handlers do not keep the whole context alive.
    failures: Arc<Mutex<Failures>>,
    fills: Arc<Fills>,
    busy_ns: Arc<AtomicU64>,
}

/// Counts the frames that the GPU fills on the main queue, for the screen's queue to wait on. Generated images are
/// complete when they are shown; it is upscaling that will hand on pictures before they are.
struct Fills {
    /// Its value is the last one that is complete.
    event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    last: Mutex<u64>,
}

// SAFETY: Metal's shared events may be used from any thread.
unsafe impl Send for Fills {}
// SAFETY: as above.
unsafe impl Sync for Fills {}

#[derive(Default)]
struct Failures {
    count: u64,
    last: Option<String>,
}

struct TextureCache {
    cache: CFRetained<CVMetalTextureCache>,
    frames_since_flush: u32,
}

// SAFETY: a CoreFoundation object may be used and released on any thread as long as calls into it do
// not overlap. The cache is only called through this struct, which lives in a Mutex; textures merely
// hold a reference. The one thing the Mutex does not cover is a texture that is released, which changes
// the cache from any thread. CoreVideo takes its own lock for that and for the calls made here, but not
// for the start of destroying a cache, so a cache has to outlive its textures: see `Texture`.
unsafe impl Send for TextureCache {}

impl Gpu {
    pub fn new() -> Result<Gpu, MediaError> {
        autoreleasepool(|_| {
            let device = MTLCreateSystemDefaultDevice().ok_or(MediaError::NoGpu)?;
            let queue = device
                .newCommandQueue()
                .ok_or(MediaError::Create("command queue"))?;
            let screen = device
                .newCommandQueue()
                .ok_or(MediaError::Create("command queue"))?;
            let source: String = SHADERS
                .iter()
                .map(|(name, source)| numbered(name, source))
                .collect();
            let started = Instant::now();
            let library = compile(&device, &source)?;
            let compile_time = started.elapsed();
            let textures = Mutex::new(TextureCache::new(&device)?);
            let (failures, busy_ns) = Default::default();
            let event = device
                .newSharedEvent()
                .ok_or(MediaError::Create("shared event"))?;
            let fills = Arc::new(Fills {
                event,
                last: Mutex::new(0),
            });
            Ok(Gpu(Arc::new(Shared {
                device,
                queue,
                screen,
                library,
                compile_time,
                textures,
                failures,
                fills,
                busy_ns,
            })))
        })
    }

    pub fn name(&self) -> String {
        autoreleasepool(|_| self.0.device.name().to_string())
    }

    /// How long the embedded shaders took to compile. macOS keeps compiled shaders on disk, so only the
    /// first run after a shader change shows the full cost.
    pub fn compile_time(&self) -> Duration {
        self.0.compile_time
    }

    pub fn device(&self) -> &ProtocolObject<dyn MTLDevice> {
        &self.0.device
    }

    /// Names of all embedded shader functions.
    pub fn shader_names(&self) -> Vec<String> {
        autoreleasepool(|_| {
            self.0
                .library
                .functionNames()
                .iter()
                .map(|name| name.to_string())
                .collect()
        })
    }

    /// Compiles Metal source that is not embedded. Errors name `file` and the line in `source`.
    pub fn compile(&self, file: &str, source: &str) -> Result<Library, MediaError> {
        autoreleasepool(|_| compile(&self.0.device, &numbered(file, source)))
    }

    /// Builds the pipeline for one embedded compute shader. Slow; keep the result.
    pub fn pipeline(&self, name: &str) -> Result<ComputePipeline, MediaError> {
        autoreleasepool(|_| {
            let function = self.function(name)?;
            self.0
                .device
                .newComputePipelineStateWithFunction_error(&function)
                .map_err(|error| MediaError::Pipeline {
                    name: name.to_owned(),
                    message: error.localizedDescription().to_string(),
                })
        })
    }

    /// Builds the pipeline that draws with two embedded shaders into a target of this format. Slow; keep the
    /// result.
    pub(crate) fn render_pipeline(
        &self,
        vertex: &str,
        fragment: &str,
        target: MTLPixelFormat,
    ) -> Result<RenderPipeline, MediaError> {
        autoreleasepool(|_| {
            let (vertex, by_name) = (self.function(vertex)?, self.function(fragment)?);
            let descriptor = MTLRenderPipelineDescriptor::new();
            descriptor.setVertexFunction(Some(&vertex));
            descriptor.setFragmentFunction(Some(&by_name));
            // SAFETY: every pipeline has a first colour attachment.
            unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) }
                .setPixelFormat(target);
            self.0
                .device
                .newRenderPipelineStateWithDescriptor_error(&descriptor)
                .map_err(|error| MediaError::Pipeline {
                    name: fragment.to_owned(),
                    message: error.localizedDescription().to_string(),
                })
        })
    }

    fn function(
        &self,
        name: &str,
    ) -> Result<Retained<ProtocolObject<dyn MTLFunction>>, MediaError> {
        self.0
            .library
            .newFunctionWithName(&NSString::from_str(name))
            .ok_or_else(|| MediaError::MissingShader(name.to_owned()))
    }

    /// A new command buffer on the shared queue. Submit it with [`Gpu::commit`].
    pub fn command_buffer(&self) -> Result<CommandBuffer, MediaError> {
        autoreleasepool(|_| self.0.queue.commandBuffer())
            .ok_or(MediaError::Create("command buffer"))
    }

    /// A command buffer for drawing `frame` to a drawable, on a queue of its own. The GPU does not start it until
    /// the display has let go of the drawable, 11 to 25 ms when the compositor is behind, and everything committed
    /// later on the same queue waits as well: frame generation must not.
    ///
    /// Metal orders nothing between the two queues, so:
    ///
    /// - The picture must be complete. Commit GPU work that fills a frame with [`Gpu::commit_filling`]. Then this
    ///   waits for it on the GPU, or not at all if it is complete already. A frame that other parts of the system
    ///   filled (capture, decoder, CPU) must be complete when it is wrapped.
    /// - Nobody may write to the frame again before the screen has read it. Pass the frame to [`Gpu::commit_then`]
    ///   to be kept; its pool then cannot give the memory away.
    pub fn screen_buffer(&self, frame: &crate::Frame) -> Result<CommandBuffer, MediaError> {
        let commands = autoreleasepool(|_| self.0.screen.commandBuffer())
            .ok_or(MediaError::Create("command buffer"))?;
        let filled = frame.filled();
        if self.0.fills.event.signaledValue() < filled {
            let event = ProtocolObject::from_ref(&*self.0.fills.event);
            commands.encodeWaitForEvent_value(event, filled);
        }
        Ok(commands)
    }

    /// Like [`Gpu::commit_then`], for the commands that fill `frame`, all of whose encoders have ended. It may be
    /// handed on right after this, also to [`Gpu::screen_buffer`].
    pub fn commit_filling(
        &self,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
        frame: &crate::Frame,
        keep: impl Send + 'static,
        done: impl FnOnce(Result<Duration, MediaError>) + Send + 'static,
    ) {
        let fills = self.0.fills.clone();
        // Held until the commit, so that the values come in the order in which the GPU signals them.
        let mut last = fills.last.lock().unwrap_or_else(PoisonError::into_inner);
        *last += 1;
        let filled = *last;
        commands.encodeSignalEvent_value(ProtocolObject::from_ref(&*fills.event), filled);
        frame.set_filled(filled);
        let of_handler = fills.clone();
        self.commit_then(commands, keep, move |result| {
            // Failed commands signal nothing, and the screen must not wait for them.
            if result.is_err() && of_handler.event.signaledValue() < filled {
                of_handler.event.setSignaledValue(filled);
            }
            done(result);
        });
        drop(last);
    }

    /// Submits `commands` and holds on to `keep` until the GPU has finished them.
    ///
    /// Pass every [`Frame`](crate::Frame) or [`Texture`](crate::Texture) the commands use. Metal itself
    /// only keeps the `MTLTexture`, which does not stop a capture device or a pool from reusing the
    /// memory behind it. `keep` is dropped on a Metal thread, so dropping it must be quick.
    ///
    /// This returns before the GPU runs, so it cannot report that the GPU failed, for example by a
    /// timeout or lack of memory. The frames being filled then hold wrong pixels. Every failure is
    /// counted in [`Gpu::failure_count`] by the time the command buffer is complete.
    pub fn commit(
        &self,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
        keep: impl Send + 'static,
    ) {
        self.commit_then(commands, keep, |_| ());
    }

    /// Like [`Gpu::commit`], and calls `done` when the GPU has finished, with the time it spent on
    /// `commands` or its error. `done` runs on a Metal thread, after the failure is counted, and must be
    /// quick: later completions wait for it.
    pub fn commit_then(
        &self,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
        keep: impl Send + 'static,
        done: impl FnOnce(Result<Duration, MediaError>) + Send + 'static,
    ) {
        #[cfg(feature = "measure")]
        let keep = (keep, crate::held::COMMANDS.token());
        let once = Mutex::new(Some((keep, done)));
        let failures = self.0.failures.clone();
        let busy_ns = self.0.busy_ns.clone();
        let handler = RcBlock::new(
            move |commands: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                guard(|| {
                    // SAFETY: Metal passes the completed command buffer, which is valid during the call.
                    let commands = unsafe { commands.as_ref() };
                    let result = match commands.error() {
                        Some(error) => {
                            let message = error.localizedDescription().to_string();
                            let mut failures =
                                failures.lock().unwrap_or_else(PoisonError::into_inner);
                            failures.count += 1;
                            failures.last = Some(message.clone());
                            Err(MediaError::Gpu(message))
                        }
                        None => {
                            let seconds = commands.GPUEndTime() - commands.GPUStartTime();
                            let time = Duration::try_from_secs_f64(seconds).unwrap_or_default();
                            busy_ns.fetch_add(time.as_nanos() as u64, Relaxed);
                            Ok(time)
                        }
                    };
                    let taken = once.lock().unwrap_or_else(PoisonError::into_inner).take();
                    if let Some((keep, done)) = taken {
                        drop(keep);
                        done(result);
                    }
                });
            },
        );
        // SAFETY: the block pointer is valid and Metal copies the block. The block runs on a Metal
        // thread, perhaps after this context is gone; all it owns is `keep`, `done` and the failure
        // record, which are Send and borrow nothing.
        unsafe { commands.addCompletedHandler(RcBlock::as_ptr(&handler)) };
        commands.commit();
    }

    /// How many command buffers passed to [`Gpu::commit`] the GPU failed to run. Compare with an earlier
    /// value to notice new failures.
    pub fn failure_count(&self) -> u64 {
        self.failures().count
    }

    /// GPU time of everything passed to [`Gpu::commit`] so far. What runs at the same time counts twice.
    pub fn busy(&self) -> Duration {
        Duration::from_nanos(self.0.busy_ns.load(Relaxed))
    }

    /// Metal's message for the latest failure.
    pub fn last_failure(&self) -> Option<String> {
        self.failures().last.clone()
    }

    /// A texture for results between shaders. It holds garbage until it is written.
    pub(crate) fn scratch_texture(
        &self,
        format: MTLPixelFormat,
        w: u32,
        h: u32,
        storage: MTLStorageMode,
    ) -> Result<Retained<ProtocolObject<dyn MTLTexture>>, MediaError> {
        autoreleasepool(|_| {
            // SAFETY: the size is above zero, and Metal checks it against its limits.
            let descriptor = unsafe {
                MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                    format, w as usize, h as usize, false,
                )
            };
            descriptor.setStorageMode(storage);
            descriptor.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
            self.0
                .device
                .newTextureWithDescriptor(&descriptor)
                .ok_or(MediaError::Create("Metal texture"))
        })
    }

    fn failures(&self) -> MutexGuard<'_, Failures> {
        self.0
            .failures
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Wraps one plane of a pixel buffer as a Metal texture, without a copy. `new_frame` says whether
    /// this is the first plane used of its frame. The texture must be released before the cache that
    /// comes with it.
    pub(crate) fn texture(
        &self,
        buffer: &CVPixelBuffer,
        plane: usize,
        format: MTLPixelFormat,
        new_frame: bool,
    ) -> Result<(CFRetained<CVMetalTexture>, CFRetained<CVMetalTextureCache>), MediaError> {
        let mut textures = self
            .0
            .textures
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if new_frame {
            textures.count_frame();
        }
        let (w, h) = if CVPixelBufferIsPlanar(buffer) {
            (
                CVPixelBufferGetWidthOfPlane(buffer, plane),
                CVPixelBufferGetHeightOfPlane(buffer, plane),
            )
        } else {
            (
                CVPixelBufferGetWidth(buffer),
                CVPixelBufferGetHeight(buffer),
            )
        };
        let mut out = std::ptr::null_mut();
        // SAFETY: all references are valid for the call, there are no attributes to have wrong types,
        // and `out` is a valid out-pointer.
        let code = unsafe {
            CVMetalTextureCache::create_texture_from_image(
                None,
                &textures.cache,
                buffer,
                None,
                format,
                w,
                h,
                plane,
                NonNull::from(&mut out),
            )
        };
        // SAFETY: on success the call hands us one reference to a new texture.
        let texture = unsafe { created("CVMetalTextureCacheCreateTextureFromImage", code, out)? };
        Ok((texture, textures.cache.clone()))
    }
}

impl Gpu {
    /// Lets go of the memory of frames that are not in use any more. For when no more of them come: while they do,
    /// it happens by itself.
    pub fn flush_textures(&self) {
        let textures = self.0.textures.lock();
        textures.unwrap_or_else(PoisonError::into_inner).flush();
    }
}

impl TextureCache {
    fn new(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self, MediaError> {
        // Frames are read by shaders, written by compute, and drawn into.
        let usage = MTLTextureUsage::ShaderRead
            | MTLTextureUsage::ShaderWrite
            | MTLTextureUsage::RenderTarget;
        let usage = CFNumber::new_i64(usage.0 as i64);
        // SAFETY: the key is a constant string that CoreVideo defines.
        let key = unsafe { kCVMetalTextureUsage };
        let attributes = CFDictionary::<CFString, CFType>::from_slices(&[key], &[usage.as_ref()]);
        let mut out = std::ptr::null_mut();
        // SAFETY: the attributes hold the type CoreVideo documents for the key, and `out` is a valid
        // out-pointer.
        let code = unsafe {
            CVMetalTextureCache::create(
                None,
                None,
                device,
                Some(attributes.as_opaque()),
                NonNull::from(&mut out),
            )
        };
        // SAFETY: on success the call hands us one reference to a new cache.
        let cache = unsafe { created("CVMetalTextureCacheCreate", code, out)? };
        Ok(Self {
            cache,
            frames_since_flush: 0,
        })
    }

    fn flush(&mut self) {
        self.cache.flush(0);
        self.frames_since_flush = 0;
    }

    /// Counts one more frame, and empties the cache first if 60 have passed. Textures that are still in
    /// use survive this. Returns whether it emptied the cache.
    fn count_frame(&mut self) -> bool {
        let due = self.frames_since_flush == FRAMES_PER_FLUSH;
        if due {
            self.flush();
        }
        self.frames_since_flush += 1;
        due
    }
}

/// Turns the result of a CoreVideo create call into an owned object.
///
/// # Safety
///
/// If `code` is success, `out` must be null or point to an object that the caller owns one reference to.
pub(crate) unsafe fn created<T: objc2_core_foundation::Type>(
    call: &'static str,
    code: CVReturn,
    out: *mut T,
) -> Result<CFRetained<T>, MediaError> {
    match NonNull::new(out) {
        // SAFETY: the caller passes on its reference.
        Some(object) if code == kCVReturnSuccess => Ok(unsafe { CFRetained::from_raw(object) }),
        _ => Err(MediaError::CoreVideo { call, code }),
    }
}

/// Makes the compiler report positions in `file` instead of in the joined source.
fn numbered(file: &str, source: &str) -> String {
    format!("#line 1 \"{file}\"\n{source}\n")
}

fn compile(device: &ProtocolObject<dyn MTLDevice>, source: &str) -> Result<Library, MediaError> {
    device
        .newLibraryWithSource_options_error(&NSString::from_str(source), None)
        .map_err(|error| MediaError::ShaderCompile(error.localizedDescription().to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Frame;
    use crate::frame::filled_buffer;

    #[test]
    fn texture_cache_is_flushed_every_60_frames() {
        let gpu = Gpu::new().unwrap();
        let mut textures = TextureCache::new(gpu.device()).unwrap();
        let flushed: Vec<u32> = (0..200).filter(|_| textures.count_frame()).collect();
        assert_eq!(flushed, [60, 120, 180]);
    }

    #[test]
    fn textures_are_let_go_of_when_told() {
        let gpu = with_own_cache(&Gpu::new().unwrap());
        for _ in 0..10 {
            let frame = Frame::from_nv12(64, 64, &[100; 6144], 0, 0).unwrap();
            frame.luma(&gpu).unwrap();
        }
        gpu.flush_textures();
        assert_eq!(gpu.0.textures.lock().unwrap().frames_since_flush, 0);
    }

    #[test]
    fn a_frame_counts_once_whichever_planes_are_used() {
        for planes in [[true, false], [false, true], [true, true]] {
            let gpu = Gpu::new().unwrap();
            for _ in 0..10 {
                let frame = Frame::from_nv12(64, 64, &[100; 6144], 0, 0).unwrap();
                // Asking twice must not count twice either.
                for _ in 0..2 {
                    if planes[0] {
                        frame.luma(&gpu).unwrap();
                    }
                    if planes[1] {
                        frame.chroma(&gpu).unwrap();
                    }
                }
            }
            let counted = gpu.0.textures.lock().unwrap().frames_since_flush;
            assert_eq!(counted, 10, "{planes:?}");
        }
    }

    /// A context that shares all but the texture cache, because compiling the shaders again is slow.
    fn with_own_cache(gpu: &Gpu) -> Gpu {
        let shared = &gpu.0;
        Gpu(Arc::new(Shared {
            device: shared.device.clone(),
            queue: shared.queue.clone(),
            screen: shared.screen.clone(),
            library: shared.library.clone(),
            compile_time: shared.compile_time,
            textures: Mutex::new(TextureCache::new(&shared.device).unwrap()),
            failures: Arc::default(),
            fills: shared.fills.clone(),
            busy_ns: Arc::default(),
        }))
    }

    #[test]
    fn a_texture_keeps_its_cache_alive() {
        let gpu = with_own_cache(&Gpu::new().unwrap());
        let cache = gpu.0.textures.lock().unwrap().cache.clone();
        let frame = Frame::from_nv12(64, 64, &[100; 6144], 0, 0).unwrap();
        let texture = frame.luma(&gpu).unwrap();
        drop(gpu);
        assert!(cache.retain_count() > 1, "only this test holds the cache");
        drop(frame);
        assert!(cache.retain_count() > 1, "only this test holds the cache");
        drop(texture);
        assert_eq!(cache.retain_count(), 1);
    }

    /// The last reference to the context goes while a completion handler releases textures. CoreVideo
    /// crashes if that takes the cache away under them.
    #[test]
    fn a_context_can_go_while_its_textures_are_released() {
        let gpu = Gpu::new().unwrap();
        let buffers: Vec<_> = (0..32)
            .map(|_| filled_buffer(64, 64, &[100; 6144]).unwrap())
            .collect();
        let end = Instant::now() + Duration::from_millis(500);
        let mut rounds = 0;
        while Instant::now() < end {
            let short_lived = with_own_cache(&gpu);
            let textures: Vec<_> = buffers
                .iter()
                .flat_map(|buffer| {
                    let frame = Frame::from_pixel_buffer(buffer.clone(), 0, 0).unwrap();
                    [frame.luma(&short_lived), frame.chroma(&short_lived)]
                })
                .map(Result::unwrap)
                .collect();
            let commands = short_lived.command_buffer().unwrap();
            // Dropped just before the textures.
            let kept = Arc::new(());
            short_lived.commit(&commands, (kept.clone(), textures));
            while Arc::strong_count(&kept) > 1 {
                std::hint::spin_loop();
            }
            drop(short_lived);
            commands.waitUntilCompleted();
            rounds += 1;
        }
        println!("{rounds} rounds");
    }
}
