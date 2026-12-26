//! One video frame in GPU memory, and the pool that output frames come from.

use std::arch::aarch64::*;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_core_foundation::{CFBoolean, CFDictionary, CFNumber, CFRetained, CFString, CFType};
use objc2_core_video::*;
use objc2_io_surface::IOSurfaceRef;
use objc2_metal::{MTLPixelFormat, MTLTexture};

use crate::MediaError;
use crate::gpu::{Gpu, created};
use crate::levels::Levels;

const FORMAT: u32 = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
/// The tag of a buffer that holds [`Levels`], true if they are squeezed.
const SQUEEZED: &str = "id.brian.bye30fps.squeezed";

/// One video frame: 8-bit NV12 in video range, in an IOSurface that the GPU uses without a copy.
///
/// Cloning is cheap and shares the pixels. A frame can be handed on before the GPU has filled it, see
/// [`Gpu::commit_filling`]. While the GPU uses a frame, something must keep it alive: pass it to [`Gpu::commit`].
///
/// A frame belongs to the first [`Gpu`] that asks for its textures. It keeps those textures and hands
/// them out whatever `Gpu` is passed later, so never use one frame with two.
#[derive(Clone)]
pub struct Frame(Arc<Inner>);

struct Inner {
    buffer: CFRetained<CVPixelBuffer>,
    w: u32,
    h: u32,
    pts_ns: u64,
    arrival_ns: u64,
    // Made once and shared by all clones. Metal tracks which work depends on which by texture object, so
    // two textures over the same memory might not be ordered.
    textures: [OnceLock<Texture>; 2],
    /// The GPU work that fills it, see `Gpu::commit_filling`. 0 if it was complete from the start.
    filled: AtomicU64,
    #[cfg(feature = "measure")]
    _held: crate::held::Token,
}

// SAFETY: CoreVideo buffers have atomic reference counts and may be used from any thread. Everything
// `Frame` does through a shared reference is a read: size, attachments, and pixels under a read-only
// lock. Pixels are written before the frame exists, or by the GPU, which `Gpu` orders by its queue or event.
unsafe impl Send for Inner {}
// SAFETY: as above.
unsafe impl Sync for Inner {}

/// One plane of a [`Frame`] as a Metal texture. Keeps the pixels behind it alive.
///
/// Do not retain the `MTLTexture` past this value, also not by leaving it in a command buffer: its
/// memory may then be reused for another frame. Keep a clone of the `Texture` or the frame instead.
#[derive(Clone)]
pub struct Texture {
    metal: Retained<ProtocolObject<dyn MTLTexture>>,
    // The MTLTexture is only valid while its CVMetalTexture lives, and a pool may reuse the pixels once
    // the pixel buffer is gone.
    _wrapper: CFRetained<CVMetalTexture>,
    // Must come after `_wrapper`, as fields are dropped in order: releasing a CVMetalTexture crashes if
    // its cache is being destroyed on another thread. The texture itself does not keep the cache.
    _cache: CFRetained<CVMetalTextureCache>,
    _buffer: CFRetained<CVPixelBuffer>,
    #[cfg(feature = "measure")]
    _held: Arc<crate::held::Token>,
}

// SAFETY: Metal textures may be used from any thread, and the other fields are only ever retained and
// released. The counts are atomic, and CoreVideo locks what the last release of a CVMetalTexture does to
// its cache, which `_cache` keeps alive until then, whatever else is dropped before.
unsafe impl Send for Texture {}
// SAFETY: as above.
unsafe impl Sync for Texture {}

impl Texture {
    /// The Metal texture, valid only while this `Texture` or a clone of it lives.
    pub fn metal(&self) -> &ProtocolObject<dyn MTLTexture> {
        &self.metal
    }

    /// Wraps one plane of a buffer. `new_buffer` says whether this is the first plane used of it.
    pub(crate) fn of(
        gpu: &Gpu,
        buffer: &CFRetained<CVPixelBuffer>,
        plane: usize,
        format: MTLPixelFormat,
        new_buffer: bool,
    ) -> Result<Texture, MediaError> {
        let (wrapper, cache) = gpu.texture(buffer, plane, format, new_buffer)?;
        let metal = autoreleasepool(|_| CVMetalTextureGetTexture(&wrapper))
            .ok_or(MediaError::Create("Metal texture"))?;
        Ok(Texture {
            metal,
            _wrapper: wrapper,
            _cache: cache,
            _buffer: buffer.clone(),
            #[cfg(feature = "measure")]
            _held: Arc::new(crate::held::TEXTURES.token()),
        })
    }
}

impl Frame {
    /// Wraps a buffer from a capture device, a decoder, or a pool.
    ///
    /// It must be `420v` and backed by an IOSurface. Missing colour tags are filled in as BT.709;
    /// existing ones are kept, and so is any chroma location. Wrap a buffer once and clone the frame,
    /// because Metal may not order work between two frames made from the same buffer.
    pub fn from_pixel_buffer(
        buffer: CFRetained<CVPixelBuffer>,
        pts_ns: u64,
        arrival_ns: u64,
    ) -> Result<Frame, MediaError> {
        let format = CVPixelBufferGetPixelFormatType(&buffer);
        if format != FORMAT {
            return Err(MediaError::PixelFormat(format));
        }
        let (w, h) = checked_size(
            CVPixelBufferGetWidth(&buffer),
            CVPixelBufferGetHeight(&buffer),
        )?;
        if CVPixelBufferGetIOSurface(Some(&buffer)).is_none() {
            return Err(MediaError::NoIoSurface);
        }
        // SAFETY: the keys and values are constant strings that CoreVideo defines for each other.
        unsafe {
            for (key, value) in [
                (
                    kCVImageBufferYCbCrMatrixKey,
                    kCVImageBufferYCbCrMatrix_ITU_R_709_2,
                ),
                (
                    kCVImageBufferColorPrimariesKey,
                    kCVImageBufferColorPrimaries_ITU_R_709_2,
                ),
                (
                    kCVImageBufferTransferFunctionKey,
                    kCVImageBufferTransferFunction_ITU_R_709_2,
                ),
            ] {
                if !buffer.has_attachment(key) {
                    buffer.set_attachment(key, value, CVAttachmentMode::ShouldPropagate);
                }
            }
        }
        let textures = Default::default();
        Ok(Frame(Arc::new(Inner {
            buffer,
            w,
            h,
            pts_ns,
            arrival_ns,
            textures,
            filled: AtomicU64::new(0),
            #[cfg(feature = "measure")]
            _held: crate::held::FRAMES.token(),
        })))
    }

    /// Makes a frame from tightly packed NV12: all luma rows, then all chroma rows.
    pub fn from_nv12(
        w: u32,
        h: u32,
        bytes: &[u8],
        pts_ns: u64,
        arrival_ns: u64,
    ) -> Result<Frame, MediaError> {
        Frame::from_pixel_buffer(filled_buffer(w, h, bytes)?, pts_ns, arrival_ns)
    }

    pub fn size(&self) -> (u32, u32) {
        (self.0.w, self.0.h)
    }

    /// When the source says the frame was made, in nanoseconds.
    pub fn pts_ns(&self) -> u64 {
        self.0.pts_ns
    }

    /// When the frame reached this Mac, in nanoseconds.
    pub fn arrival_ns(&self) -> u64 {
        self.0.arrival_ns
    }

    /// For frameworks outside Metal. The GPU work that fills the frame must have completed first.
    pub fn pixel_buffer(&self) -> &CVPixelBuffer {
        &self.0.buffer
    }

    pub(crate) fn filled(&self) -> u64 {
        self.0.filled.load(Relaxed)
    }

    pub(crate) fn set_filled(&self, value: u64) {
        self.0.filled.store(value, Relaxed);
    }

    /// Whether both are the same frame, not just equal pixels.
    pub(crate) fn is_same(&self, other: &Frame) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// Gives `to` the colour tags and levels of this frame, so both are shown the same way.
    pub(crate) fn copy_tags(&self, to: &Frame) {
        self.0.buffer.propagate_attachments(&to.0.buffer);
    }

    /// The levels it arrived with. Everything that is made from a frame has the same, because they go with the colour
    /// tags.
    pub fn levels(&self) -> Levels {
        let key = CFString::from_static_str(SQUEEZED);
        // SAFETY: a null pointer says that the mode of the tag is not wanted.
        let tag = unsafe { self.0.buffer.attachment(&key, std::ptr::null_mut()) };
        match tag.and_then(|tag| tag.downcast::<CFBoolean>().ok()) {
            Some(tag) if tag.as_bool() => Levels::Squeezed,
            _ => Levels::Video,
        }
    }

    /// Says what levels it arrived with. Before it is handed on, because others may read it then. Always said by a
    /// source that knows them, because the buffer may have been used before.
    pub fn with_levels(self, levels: Levels) -> Frame {
        let key = CFString::from_static_str(SQUEEZED);
        let squeezed = CFBoolean::new(levels == Levels::Squeezed);
        // On the buffer and not in the frame, because some code wraps the buffer of a frame once more.
        // SAFETY: the key is our own, and only this file reads it, as the type that it is written as.
        unsafe {
            let mode = CVAttachmentMode::ShouldPropagate;
            self.0.buffer.set_attachment(&key, squeezed.as_ref(), mode);
        }
        self
    }

    /// The full-size luma plane, `r8Unorm`. Always pass the same `gpu`, see [`Frame`].
    pub fn luma(&self, gpu: &Gpu) -> Result<Texture, MediaError> {
        self.texture(gpu, 0, MTLPixelFormat::R8Unorm)
    }

    /// The half-size chroma plane, `rg8Unorm`: Cb in red, Cr in green. Always pass the same `gpu`, see
    /// [`Frame`].
    pub fn chroma(&self, gpu: &Gpu) -> Result<Texture, MediaError> {
        self.texture(gpu, 1, MTLPixelFormat::RG8Unorm)
    }

    fn texture(
        &self,
        gpu: &Gpu,
        plane: usize,
        format: MTLPixelFormat,
    ) -> Result<Texture, MediaError> {
        if let Some(texture) = self.0.textures[plane].get() {
            return Ok(texture.clone());
        }
        let new_frame = self.0.textures.iter().all(|other| other.get().is_none());
        let texture = Texture::of(gpu, &self.0.buffer, plane, format, new_frame)?;
        Ok(self.0.textures[plane].get_or_init(|| texture).clone())
    }

    /// Copies the pixels out as tightly packed NV12. For tests and measurements only: it is slow, and
    /// it does not wait, so the GPU work that fills the frame must have completed.
    pub fn read_nv12(&self) -> Result<Vec<u8>, MediaError> {
        let mut bytes = Vec::with_capacity(nv12_len(self.0.w, self.0.h));
        let lock = Lock::new(&self.0.buffer, CVPixelBufferLockFlags::ReadOnly)?;
        for (plane, rows) in [(0, self.0.h), (1, self.0.h / 2)] {
            for y in 0..rows as usize {
                let row = lock.row(plane, y)?;
                // SAFETY: row `y` exists in this plane and holds `w` bytes in both planes: `w` luma
                // samples, or `w / 2` pairs. The buffer stays locked while the slice is in use.
                bytes.extend_from_slice(unsafe {
                    std::slice::from_raw_parts(row, self.0.w as usize)
                });
            }
        }
        Ok(bytes)
    }
}

impl std::fmt::Debug for Frame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Frame({}x{} at {} ns)",
            self.0.w, self.0.h, self.0.pts_ns
        )
    }
}

/// Reuses the memory of output frames. A buffer returns to the pool when its last [`Frame`] and
/// [`Texture`] are gone, which is why [`Gpu::commit`] has to keep them until the GPU is done.
pub struct FramePool(CFRetained<CVPixelBufferPool>);

// SAFETY: the pool has an atomic reference count and is not tied to a thread. It is not Sync, so calls
// into it never overlap. Its buffers may be released on other threads, also while it is destroyed or
// later: CoreVideo detaches them from the pool under a lock.
unsafe impl Send for FramePool {}

impl FramePool {
    pub fn new(w: u32, h: u32) -> Result<FramePool, MediaError> {
        checked_size(w as usize, h as usize)?;
        Ok(FramePool(new_pool(w, h, FORMAT)?))
    }

    /// A frame to draw into. It holds old pixels until the GPU has filled it.
    pub fn frame(&self, pts_ns: u64, arrival_ns: u64) -> Result<Frame, MediaError> {
        Frame::from_pixel_buffer(new_buffer(&self.0)?, pts_ns, arrival_ns)
    }
}

/// A pool of buffers in this pixel format, in IOSurfaces that Metal can use.
pub(crate) fn new_pool(
    w: u32,
    h: u32,
    format: u32,
) -> Result<CFRetained<CVPixelBufferPool>, MediaError> {
    let numbers = [w, h, format].map(|value| CFNumber::new_i64(value.into()));
    // SAFETY: these are constant strings that CoreVideo defines.
    let keys = unsafe {
        [
            kCVPixelBufferWidthKey,
            kCVPixelBufferHeightKey,
            kCVPixelBufferPixelFormatTypeKey,
        ]
    };
    let attributes = buffer_attributes(&[
        (keys[0], numbers[0].as_ref()),
        (keys[1], numbers[1].as_ref()),
        (keys[2], numbers[2].as_ref()),
    ]);
    let mut out = std::ptr::null_mut();
    // SAFETY: the attributes hold the types CoreVideo documents, and `out` is a valid out-pointer.
    let code = unsafe {
        CVPixelBufferPool::create(
            None,
            None,
            Some(attributes.as_opaque()),
            NonNull::from(&mut out),
        )
    };
    // SAFETY: on success the call hands us one reference to a new pool.
    unsafe { created("CVPixelBufferPoolCreate", code, out) }
}

/// A buffer of the pool, with old pixels in it.
pub(crate) fn new_buffer(
    pool: &CVPixelBufferPool,
) -> Result<CFRetained<CVPixelBuffer>, MediaError> {
    let mut out = std::ptr::null_mut();
    // SAFETY: `out` is a valid out-pointer.
    let code =
        unsafe { CVPixelBufferPool::create_pixel_buffer(None, pool, NonNull::from(&mut out)) };
    // SAFETY: on success the call hands us one reference to a buffer.
    unsafe { created("CVPixelBufferPoolCreatePixelBuffer", code, out) }
}

/// Peak signal-to-noise ratio of the luma planes in dB; infinite when they are equal. Reads the pixels
/// on the CPU, so both frames must be complete, as for [`Frame::read_nv12`].
pub fn psnr_luma(a: &Frame, b: &Frame) -> Result<f64, MediaError> {
    if a.size() != b.size() {
        return Err(MediaError::SizeMismatch {
            a: a.size(),
            b: b.size(),
        });
    }
    let pixels = a.0.w as usize * a.0.h as usize;
    let (left, right) = (a.read_nv12()?, b.read_nv12()?);
    let squares: u64 = left[..pixels]
        .iter()
        .zip(&right[..pixels])
        .map(|(x, y)| u64::from(x.abs_diff(*y)).pow(2))
        .sum();
    // No error at all divides by zero, which is infinity as it should be.
    Ok(10.0 * (255.0 * 255.0 * pixels as f64 / squares as f64).log10())
}

/// Pixel buffer attributes for zero-copy use by Metal, plus `extra`.
fn buffer_attributes(extra: &[(&CFString, &CFType)]) -> CFRetained<CFDictionary<CFString, CFType>> {
    let surface = CFDictionary::<CFString, CFType>::empty();
    // SAFETY: these are constant strings that CoreVideo defines.
    let (surface_key, metal_key) = unsafe {
        (
            kCVPixelBufferIOSurfacePropertiesKey,
            kCVPixelBufferMetalCompatibilityKey,
        )
    };
    let mut keys = vec![surface_key, metal_key];
    let mut values: Vec<&CFType> = vec![surface.as_ref(), CFBoolean::new(true)];
    for (key, value) in extra {
        keys.push(key);
        values.push(value);
    }
    CFDictionary::from_slices(&keys, &values)
}

/// A new `420v` buffer holding tightly packed NV12, without colour tags.
pub(crate) fn filled_buffer(
    w: u32,
    h: u32,
    bytes: &[u8],
) -> Result<CFRetained<CVPixelBuffer>, MediaError> {
    checked_size(w as usize, h as usize)?;
    let expected = nv12_len(w, h);
    if bytes.len() != expected {
        return Err(MediaError::ByteCount {
            expected,
            got: bytes.len(),
        });
    }
    let attributes = buffer_attributes(&[]);
    let mut out = std::ptr::null_mut();
    // SAFETY: the attributes hold the types CoreVideo documents, and `out` is a valid out-pointer.
    let code = unsafe {
        CVPixelBufferCreate(
            None,
            w as usize,
            h as usize,
            FORMAT,
            Some(attributes.as_opaque()),
            NonNull::from(&mut out),
        )
    };
    // SAFETY: on success the call hands us one reference to a new buffer.
    let buffer = unsafe { created("CVPixelBufferCreate", code, out)? };
    {
        let lock = Lock::new(&buffer, CVPixelBufferLockFlags(0))?;
        let (luma, chroma) = bytes.split_at(w as usize * h as usize);
        for (plane, source) in [luma, chroma].into_iter().enumerate() {
            for (y, row) in source.chunks_exact(w as usize).enumerate() {
                // SAFETY: `row` is `w` bytes and row `y` exists in this plane. The buffer is new,
                // so nothing else reads or writes it.
                unsafe {
                    lock.row(plane, y)?
                        .copy_from_nonoverlapping(row.as_ptr(), row.len())
                };
            }
        }
    }
    Ok(buffer)
}

pub(crate) fn checked_size(w: usize, h: usize) -> Result<(u32, u32), MediaError> {
    match (u32::try_from(w), u32::try_from(h)) {
        (Ok(a), Ok(b)) if a > 0 && b > 0 && a % 2 == 0 && b % 2 == 0 => Ok((a, b)),
        _ => Err(MediaError::Size { w, h }),
    }
}

fn nv12_len(w: u32, h: u32) -> usize {
    w as usize * h as usize * 3 / 2
}

/// Bytes that are read at a time, see [`Block`].
pub(crate) const BLOCK: usize = 64;

/// 64 bytes of a line in the registers of the processor.
///
/// The memory of a captured picture may be such that the processor does not cache it. Then each instruction that reads goes to
/// memory for itself, whether it wants one byte or 64, so one is used for all of them. How long that takes depends on how many
/// the processor waits for at once, and that on how little there is to do in between. So what is taken from a block takes a
/// few instructions too. In cached memory it is as good as any other way.
#[derive(Clone, Copy)]
pub(crate) struct Block(uint8x16x4_t);

impl Block {
    #[inline(always)]
    pub(crate) fn read(from: &[u8; BLOCK]) -> Block {
        let (a, b, c, d): (uint8x16_t, uint8x16_t, uint8x16_t, uint8x16_t);
        // The instruction itself, because the compiler makes many small ones of `vld1q_u8_x4` when some of the bytes are not
        // used.
        // SAFETY: it reads exactly the bytes of `from`.
        unsafe {
            std::arch::asm!(
                "ld1 {{v0.16b, v1.16b, v2.16b, v3.16b}}, [{from}]",
                from = in(reg) from.as_ptr(),
                out("v0") a, out("v1") b, out("v2") c, out("v3") d,
                options(pure, readonly, nostack, preserves_flags),
            );
        }
        Block(uint8x16x4_t(a, b, c, d))
    }

    #[inline(always)]
    fn write(self, to: &mut [u8; BLOCK]) {
        // SAFETY: it writes exactly the bytes of `to`.
        unsafe { vst1q_u8_x4(to.as_mut_ptr(), self.0) }
    }

    /// The bytes 4, 12, 20 and so on, and their mean.
    #[inline(always)]
    pub(crate) fn every_eighth(self) -> ([u8; 8], u8) {
        const AT: [u8; 8] = [4, 12, 20, 28, 36, 44, 52, 60];
        let mut bytes = [0; 8];
        // SAFETY: plain arithmetic, and reads and writes of the arrays' own bytes.
        let sum = unsafe {
            let eight = vqtbl4_u8(self.0, vld1_u8(AT.as_ptr()));
            vst1_u8(bytes.as_mut_ptr(), eight);
            vaddlv_u8(eight)
        };
        (bytes, (sum / 8) as u8)
    }

    /// The means of Cb and Cr in a block of chroma, from every second eight bytes: sixteen pairs.
    #[inline(always)]
    pub(crate) fn colour(self) -> [u8; 2] {
        const BLUE: [u8; 16] = [0, 2, 4, 6, 16, 18, 20, 22, 32, 34, 36, 38, 48, 50, 52, 54];
        const RED: [u8; 16] = [1, 3, 5, 7, 17, 19, 21, 23, 33, 35, 37, 39, 49, 51, 53, 55];
        [BLUE, RED].map(|at| {
            // SAFETY: plain arithmetic, and a read of the array's own bytes.
            let sum = unsafe { vaddlvq_u8(vqtbl4q_u8(self.0, vld1q_u8(at.as_ptr()))) };
            (sum / 16) as u8
        })
    }
}

/// Copies a line of a picture, block by block. Both have the same length.
pub(crate) fn copy_line(from: &[u8], to: &mut [u8]) {
    let (blocks, rest) = from.as_chunks::<BLOCK>();
    let (whole, end) = to.as_chunks_mut::<BLOCK>();
    for (from, to) in blocks.iter().zip(whole) {
        Block::read(from).write(to);
    }
    for (from, to) in rest.iter().zip(end) {
        *to = *from;
    }
}

/// One plane of a locked picture, to be read.
pub(crate) struct Plane<'a> {
    first: *const u8,
    stride: usize,
    /// Bytes in a line, and lines.
    size: (usize, usize),
    _lock: std::marker::PhantomData<&'a ()>,
}

impl<'a> Plane<'a> {
    /// Line `y`, which must exist.
    pub(crate) fn line(&self, y: usize) -> &'a [u8] {
        let (w, h) = self.size;
        assert!(y < h);
        // SAFETY: the plane has this line, and it holds `w` bytes, see `Lock::plane`. The buffer stays locked while the slice
        // is in use, and a captured frame is not written to.
        unsafe { std::slice::from_raw_parts(self.first.add(y * self.stride), w) }
    }
}

/// Keeps the memory of the last few pictures mapped.
///
/// The pictures of a device are in the memory of another process, and it fills the same few again and again. When nothing here
/// refers to one any more, macOS takes it out of this process, and the next picture in it costs a page fault for each 16 kB
/// that is looked at: 591 at 4K, which takes longer than the look itself.
///
/// This holds a reference only. The device counts who uses a picture apart from that, so it still gets all of them back.
#[derive(Default)]
pub(crate) struct Mapped {
    /// With the number of the picture that came in it last.
    surfaces: Vec<(CFRetained<IOSurfaceRef>, u64)>,
    pictures: u64,
}

// SAFETY: IOSurfaces have atomic reference counts and may be used from any thread, and here they are only retained and released.
unsafe impl Send for Mapped {}

impl Mapped {
    /// A second at 60 fps. What no picture came in for so long is not in turn any more.
    const GONE: u64 = 60;
    /// More than any device has in turn.
    const MOST: usize = 16;

    pub(crate) fn keep(&mut self, buffer: &CVPixelBuffer) {
        self.pictures += 1;
        let Some(surface) = CVPixelBufferGetIOSurface(Some(buffer)) else {
            return;
        };
        let known = self
            .surfaces
            .iter_mut()
            .find(|(known, _)| *known == surface);
        match known {
            Some((_, last)) => *last = self.pictures,
            None => {
                if self.surfaces.len() == Self::MOST {
                    self.surfaces.clear();
                }
                self.surfaces.push((surface, self.pictures));
            }
        }
        let now = self.pictures;
        self.surfaces.retain(|(_, last)| now - last < Self::GONE);
    }

    pub(crate) fn clear(&mut self) {
        self.surfaces.clear();
    }
}

/// Keeps a pixel buffer mapped for the CPU.
pub(crate) struct Lock<'a> {
    buffer: &'a CVPixelBuffer,
    flags: CVPixelBufferLockFlags,
}

impl<'a> Lock<'a> {
    pub(crate) fn new(
        buffer: &'a CVPixelBuffer,
        flags: CVPixelBufferLockFlags,
    ) -> Result<Self, MediaError> {
        // SAFETY: the buffer is valid, and `drop` unlocks it once with the same flags.
        let code = unsafe { CVPixelBufferLockBaseAddress(buffer, flags) };
        if code != kCVReturnSuccess {
            return Err(MediaError::CoreVideo {
                call: "CVPixelBufferLockBaseAddress",
                code,
            });
        }
        Ok(Self { buffer, flags })
    }

    /// Luma is plane 0 and chroma plane 1. In `420v` the lines of both have as many bytes as the picture has pixels across.
    pub(crate) fn plane(&self, plane: usize) -> Result<Plane<'_>, MediaError> {
        let stride = CVPixelBufferGetBytesPerRowOfPlane(self.buffer, plane);
        let size = (
            CVPixelBufferGetWidth(self.buffer).min(stride),
            CVPixelBufferGetHeightOfPlane(self.buffer, plane),
        );
        Ok(Plane {
            first: self.row(plane, 0)?,
            stride,
            size,
            _lock: std::marker::PhantomData,
        })
    }

    /// Start of row `y`, which must exist in `plane`.
    pub(crate) fn row(&self, plane: usize, y: usize) -> Result<*mut u8, MediaError> {
        let base = CVPixelBufferGetBaseAddressOfPlane(self.buffer, plane).cast::<u8>();
        if base.is_null() {
            return Err(MediaError::Create("CPU mapping of a pixel buffer"));
        }
        debug_assert!(y < CVPixelBufferGetHeightOfPlane(self.buffer, plane));
        Ok(base.wrapping_add(y * CVPixelBufferGetBytesPerRowOfPlane(self.buffer, plane)))
    }
}

impl Drop for Lock<'_> {
    fn drop(&mut self) {
        // SAFETY: `new` locked the buffer with these flags.
        unsafe { CVPixelBufferUnlockBaseAddress(self.buffer, self.flags) };
    }
}

#[cfg(test)]
mod tests {
    use objc2_core_foundation::Type;

    use super::*;

    #[test]
    fn levels_go_with_the_buffer_and_the_tags() {
        let grey = || Frame::from_nv12(64, 64, &[128; 64 * 96], 0, 0).unwrap();
        assert_eq!(grey().levels(), Levels::Video);
        let squeezed = grey().with_levels(Levels::Squeezed);
        assert_eq!(squeezed.levels(), Levels::Squeezed);
        // Generated and enlarged pictures come from a pool and get the tags of a real frame.
        let pool = FramePool::new(64, 64).unwrap();
        let made = pool.frame(0, 0).unwrap();
        squeezed.copy_tags(&made);
        assert_eq!(made.levels(), Levels::Squeezed);
        // The pipeline gives one picture another time by wrapping its buffer again.
        let buffer = made.pixel_buffer().retain();
        let again = Frame::from_pixel_buffer(buffer, 1, 1).unwrap();
        assert_eq!(again.levels(), Levels::Squeezed);
        // The memory comes back for a frame with other levels.
        drop((made, again));
        let next = pool.frame(0, 0).unwrap();
        grey().with_levels(Levels::Video).copy_tags(&next);
        assert_eq!(next.levels(), Levels::Video);
    }

    #[test]
    fn what_is_kept_mapped_goes_back_to_its_pool() {
        let pool = FramePool::new(64, 64).unwrap();
        let mut mapped = Mapped::default();
        let mut ids = Vec::new();
        for _ in 0..10 {
            let frame = pool.frame(0, 0).unwrap();
            mapped.keep(frame.pixel_buffer());
            let surface = CVPixelBufferGetIOSurface(Some(frame.pixel_buffer())).unwrap();
            ids.push(surface.id());
            drop(frame);
            assert!(!surface.is_in_use());
        }
        assert!(ids.iter().all(|id| *id == ids[0]), "{ids:?}");
        assert_eq!(mapped.surfaces.len(), 1);
        // Other memory takes its turn, as after a change of mode, and the old is let go of.
        let others = [(); 3].map(|()| Frame::from_nv12(64, 64, &[100; 6144], 0, 0).unwrap());
        for i in 0..Mapped::GONE as usize {
            mapped.keep(others[i % 3].pixel_buffer());
        }
        assert_eq!(mapped.surfaces.len(), 3);
    }

    /// However a device hands them out.
    #[test]
    fn memory_that_never_comes_again_is_not_collected() {
        let mut mapped = Mapped::default();
        for _ in 0..100 {
            let frame = Frame::from_nv12(64, 64, &[100; 6144], 0, 0).unwrap();
            mapped.keep(frame.pixel_buffer());
            assert!(mapped.surfaces.len() <= Mapped::MOST);
        }
    }

    #[test]
    fn a_line_is_copied_whole() {
        for length in [0, 1, 63, 64, 65, 1000, 3840] {
            let from: Vec<u8> = (0..length).map(|i| (i * 7 % 251) as u8).collect();
            let mut to = vec![0; length];
            copy_line(&from, &mut to);
            assert_eq!(from, to);
        }
    }
}
