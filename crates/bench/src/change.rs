//! `b30-bench change`: what it costs to look at a frame before it is shown, in each kind of memory that frames can be in.
//!
//! The pictures of a card are made by another process. Reading memory that the processor does not cache takes several times as
//! long as the usual kind, and so does everything on a slow core.
//!
//! Which kind a card's pictures are in is not known before `b30-bench capture` has run on one. Measured with made pictures at
//! 4K and 60 fps: half of the looks take under 0.2 ms in cached memory, also in that of another process, and under 0.7 ms
//! where it is not cached. The aim of 0.3 ms is not reached there.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::ptr::NonNull;
use std::time::{Duration, Instant};

use b30_media::{ChangeMeter, Frame, MediaError, SyntheticScene};
use objc2_core_foundation::{CFBoolean, CFDictionary, CFNumber, CFRetained, CFString, CFType};
use objc2_core_video::*;
use objc2_io_surface::*;

/// Enough memory that a frame is not in the processor's cache when its turn comes, as with new ones.
const PICTURES: usize = 12;
const LOOKS: usize = 240;

/// Pictures of one size as packed NV12.
struct Pictures {
    size: (u32, u32),
    all: Vec<Vec<u8>>,
}

pub fn change(folder: Option<&str>) -> Result<(), MediaError> {
    let sets = match folder {
        Some(folder) => vec![recorded(Path::new(folder))?],
        None => vec![made(2560, 1440)?, made(3840, 2160)?],
    };
    println!("{:<34}{:>9}{:>9}{:>9}", "ms", "least", "p50", "p95");
    for pictures in &sets {
        let (w, h) = pictures.size;
        for (name, pause, slow) in [
            ("back to back", 0, false),
            ("at 60 fps", 16, false),
            ("at 60 fps, on the slow cores", 16, true),
        ] {
            println!("{w}x{h} {name}");
            set_quality_of_service(if slow { BACKGROUND } else { USER_INITIATED });
            let result = kinds(pictures, pause);
            set_quality_of_service(USER_INITIATED);
            result?;
        }
    }
    Ok(())
}

/// Times the look in each kind of memory.
fn kinds(pictures: &Pictures, pause: u64) -> Result<(), MediaError> {
    let own = |mode| -> Result<Vec<_>, MediaError> {
        let buffers = pictures.all.iter().cycle().take(PICTURES);
        buffers
            .map(|p| buffer(pictures.size, mode, false, p))
            .collect()
    };
    let (cached, uncached) = (own(None)?, own(Some(WRITE_COMBINED))?);
    look("  cached", pause, |i| Ok(cached[i % PICTURES].clone()))?;
    look(
        "  not cached",
        pause,
        |i| Ok(uncached[i % PICTURES].clone()),
    )?;
    // As from a card, which has two or three in turn and fills each just before it hands it over.
    look("  not cached, just filled", pause, |i| {
        let buffer = &uncached[i % 3];
        fill(buffer, pictures.size, &pictures.all[i % pictures.all.len()]);
        Ok(buffer.clone())
    })?;
    drop((cached, uncached));
    for (name, mode) in [
        ("  of another process", None),
        ("  of another process, not cached", Some(WRITE_COMBINED)),
    ] {
        let mut other = Other::start(pictures, mode)?;
        // Told by the memory itself, so that nobody has to believe that the child did what it was asked.
        let first = other.buffer(0)?;
        if asked_cache_mode(&first) != mode {
            println!("    the next one is not in the memory that was asked for");
        }
        drop(first);
        look(name, pause, |i| other.buffer(i))?;
    }
    Ok(())
}

/// `QOS_CLASS_BACKGROUND`, which macOS keeps on the efficiency cores, and `QOS_CLASS_USER_INITIATED`.
const BACKGROUND: u32 = 0x09;
const USER_INITIATED: u32 = 0x19;

/// Of this thread.
fn set_quality_of_service(class: u32) {
    unsafe extern "C" {
        safe fn pthread_set_qos_class_self_np(class: u32, relative: i32) -> i32;
    }
    if pthread_set_qos_class_self_np(class, 0) != 0 {
        println!("    macOS did not change the priority");
    }
}

/// Times the look at each frame, without wrapping it.
fn look(
    name: &str,
    pause: u64,
    mut next: impl FnMut(usize) -> Result<CFRetained<CVPixelBuffer>, MediaError>,
) -> Result<(), MediaError> {
    let mut meter = ChangeMeter::new(60);
    let mut times = Vec::new();
    let mut damaged = 0;
    for i in 0..LOOKS {
        std::thread::sleep(Duration::from_millis(pause));
        let frame = Frame::from_pixel_buffer(next(i)?, 0, 0)?;
        let started = Instant::now();
        let sample = meter.measure(&frame)?;
        times.push(started.elapsed().as_secs_f64() * 1e3);
        damaged += u32::from(sample.damaged);
    }
    // The first ones are new to this process in any case.
    times.drain(..PICTURES);
    // The least is what it takes when no other program is in the way.
    times.sort_unstable_by(f64::total_cmp);
    let at = |percent: usize| times[times.len() * percent / 100];
    println!("{name:<34}{:>9.3}{:>9.3}{:>9.3}", at(0), at(50), at(95));
    if damaged > 0 {
        println!("    {damaged} of {LOOKS} taken for damaged");
    }
    Ok(())
}

fn made(w: u32, h: u32) -> Result<Pictures, MediaError> {
    let scene = SyntheticScene::new(w, h, 7);
    let all = (0..PICTURES).map(|i| scene.frame(i as f64 / 60.0)?.read_nv12());
    Ok(Pictures {
        size: (w, h),
        all: all.collect::<Result<_, _>>()?,
    })
}

/// The pictures of a folder whose names end in `-WxH.nv12`, those of the size of the first one.
fn recorded(folder: &Path) -> Result<Pictures, MediaError> {
    let failed = |error: std::io::Error| MediaError::Capture(error.to_string());
    let entries = std::fs::read_dir(folder).map_err(failed)?;
    let mut paths: Vec<_> = entries.flatten().map(|entry| entry.path()).collect();
    paths.sort();
    let mut set: Option<Pictures> = None;
    for path in paths {
        let name = path.file_stem().unwrap_or_default().to_string_lossy();
        let size = name
            .rsplit('-')
            .next()
            .and_then(|size| size.split_once('x'));
        let Some((Ok(w), Ok(h))) = size.map(|(w, h)| (w.parse(), h.parse())) else {
            continue;
        };
        let set = set.get_or_insert(Pictures {
            size: (w, h),
            all: Vec::new(),
        });
        if set.size == (w, h) && set.all.len() < PICTURES {
            set.all.push(std::fs::read(&path).map_err(failed)?);
        }
    }
    set.ok_or(MediaError::Create("pictures from this folder"))
}

/// `kIOMapWriteCombineCache` of IOKit.
const WRITE_COMBINED: i32 = 4 << 8;

/// The way of caching that was asked for when the memory of this buffer was made, in this process or in another one. `None` if
/// none was, or if it does not say.
///
/// `IOSurfaceCopyValue` has no answer for any surface, it only knows what was set later.
fn asked_cache_mode(buffer: &CVPixelBuffer) -> Option<i32> {
    let values = CVPixelBufferGetIOSurface(Some(buffer))?.all_values()?;
    // SAFETY: the keys of a surface's values are strings, and its values are objects. So are those of what it was made with.
    let get = |values: &CFDictionary, key: &CFString| unsafe {
        let values = values.cast_unchecked::<CFString, CFType>();
        values.get(key)
    };
    let made = get(&values, &CFString::from_static_str("CreationProperties"))?;
    let made = made.downcast::<CFDictionary>().ok()?;
    // SAFETY: a constant of the framework.
    let mode = get(&made, unsafe { kIOSurfaceCacheMode })?;
    mode.downcast::<CFNumber>().ok()?.as_i32()
}

/// How the processor sees the memory of a picture, as far as the memory says so.
pub fn kind_of_memory(buffer: &CVPixelBuffer) -> String {
    match asked_cache_mode(buffer).map(|mode| mode >> 8) {
        None => "not known, nothing was asked for".to_owned(),
        Some(mode @ (1 | 4)) => format!("not cached (mode {mode} of IOKit)"),
        Some(mode) => format!("mode {mode} of IOKit"),
    }
}

/// Reads one byte in 64 of the luma, which is one of each piece that the processor fetches. Returns the nanoseconds for each.
/// It needs no property: where memory is not cached this takes several times as long.
pub fn time_to_read(buffer: &CVPixelBuffer) -> f64 {
    // SAFETY: the lines hold `stride` bytes and are locked while they are read.
    unsafe {
        CVPixelBufferLockBaseAddress(buffer, CVPixelBufferLockFlags::ReadOnly);
        let first = CVPixelBufferGetBaseAddressOfPlane(buffer, 0).cast::<u8>();
        let stride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0);
        let count = stride * CVPixelBufferGetHeightOfPlane(buffer, 0) / 64;
        let started = Instant::now();
        let mut sum = 0_u64;
        if !first.is_null() {
            for i in 0..count {
                sum += u64::from(first.add(i * 64).read());
            }
        }
        std::hint::black_box(sum);
        let took = started.elapsed().as_nanos() as f64 / count.max(1) as f64;
        CVPixelBufferUnlockBaseAddress(buffer, CVPixelBufferLockFlags::ReadOnly);
        took
    }
}

/// A picture of our own in the usual kind of memory, to compare [`time_to_read`] with.
pub fn usual(w: u32, h: u32) -> Result<CFRetained<CVPixelBuffer>, MediaError> {
    let bytes = vec![90; w as usize * h as usize * 3 / 2];
    buffer((w, h), None, false, &bytes)
}

/// A buffer with this picture in it, in memory that is cached in this way, or as macOS thinks best. Others can look it up by
/// its number if it is `global`.
fn buffer(
    (w, h): (u32, u32),
    cache: Option<i32>,
    global: bool,
    bytes: &[u8],
) -> Result<CFRetained<CVPixelBuffer>, MediaError> {
    // SAFETY: constant strings that the frameworks define.
    let (cache_key, global_key, surface_key) = unsafe {
        #[expect(
            deprecated,
            reason = "the other ways need a port, and this is no secret"
        )]
        let global_key = kIOSurfaceIsGlobal;
        (
            kIOSurfaceCacheMode,
            global_key,
            kCVPixelBufferIOSurfacePropertiesKey,
        )
    };
    let mode = CFNumber::new_i32(cache.unwrap_or_default());
    let (mut keys, mut values): (Vec<&CFString>, Vec<&CFType>) = (Vec::new(), Vec::new());
    if cache.is_some() {
        keys.push(cache_key);
        values.push(mode.as_ref());
    }
    if global {
        keys.push(global_key);
        values.push(CFBoolean::new(true).as_ref());
    }
    let surface = CFDictionary::<CFString, CFType>::from_slices(&keys, &values);
    let attributes =
        CFDictionary::<CFString, CFType>::from_slices(&[surface_key], &[surface.as_ref()]);
    let mut out = std::ptr::null_mut();
    // SAFETY: the attributes hold the types that CoreVideo documents, and `out` is a valid out-pointer. On success it holds one
    // reference that is ours.
    let buffer = unsafe {
        let format = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
        let (w, h) = (w as usize, h as usize);
        let attributes = Some(attributes.as_opaque());
        CVPixelBufferCreate(None, w, h, format, attributes, NonNull::from(&mut out));
        CFRetained::from_raw(NonNull::new(out).ok_or(MediaError::Create("pixel buffer"))?)
    };
    fill(&buffer, (w, h), bytes);
    Ok(buffer)
}

fn fill(buffer: &CVPixelBuffer, (w, h): (u32, u32), bytes: &[u8]) {
    let (luma, chroma) = bytes.split_at(w as usize * h as usize);
    // SAFETY: the buffer has this size, nothing else uses it, and it is locked while it is written. Its lines hold `w` bytes in
    // both planes.
    unsafe {
        CVPixelBufferLockBaseAddress(buffer, CVPixelBufferLockFlags(0));
        for (plane, bytes) in [luma, chroma].into_iter().enumerate() {
            let first = CVPixelBufferGetBaseAddressOfPlane(buffer, plane).cast::<u8>();
            let stride = CVPixelBufferGetBytesPerRowOfPlane(buffer, plane);
            for (y, line) in bytes.chunks_exact(w as usize).enumerate() {
                first
                    .add(y * stride)
                    .copy_from_nonoverlapping(line.as_ptr(), line.len());
            }
        }
        CVPixelBufferUnlockBaseAddress(buffer, CVPixelBufferLockFlags(0));
    }
}

/// A child process that has the pictures. Each is looked up for every frame and let go of after it, as with a camera.
struct Other {
    child: Child,
    ids: Vec<u32>,
}

impl Other {
    /// The child asks for its memory to be cached in this way, or for nothing.
    fn start(pictures: &Pictures, cache: Option<i32>) -> Result<Other, MediaError> {
        let failed = |error: std::io::Error| MediaError::Capture(error.to_string());
        let program = std::env::current_exe().map_err(failed)?;
        let (w, h) = pictures.size;
        let mut child = Command::new(program)
            .args([
                "pictures-of-another-process",
                &w.to_string(),
                &h.to_string(),
                &cache.unwrap_or_default().to_string(),
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(failed)?;
        let missing = MediaError::Create("pipe to a child");
        let mut to = child.stdin.as_ref().ok_or(missing.clone())?;
        let mut from = BufReader::new(child.stdout.as_mut().ok_or(missing)?);
        let mut ids = Vec::new();
        for picture in pictures.all.iter().cycle().take(PICTURES) {
            to.write_all(picture).map_err(failed)?;
            let mut line = String::new();
            from.read_line(&mut line).map_err(failed)?;
            ids.extend(line.trim().parse::<u32>());
        }
        Ok(Other { child, ids })
    }

    fn buffer(&mut self, i: usize) -> Result<CFRetained<CVPixelBuffer>, MediaError> {
        let gone = MediaError::Create("picture of a child");
        let id = self.ids.get(i % PICTURES).ok_or(gone.clone())?;
        let surface = IOSurfaceRef::lookup(*id).ok_or(gone.clone())?;
        let mut out = std::ptr::null_mut();
        // SAFETY: as in `buffer`.
        unsafe {
            CVPixelBufferCreateWithIOSurface(None, &surface, None, NonNull::from(&mut out));
            Ok(CFRetained::from_raw(NonNull::new(out).ok_or(gone)?))
        }
    }
}

impl Drop for Other {
    fn drop(&mut self) {
        // It ends when nothing more can come.
        drop(self.child.stdin.take());
        _ = self.child.wait();
    }
}

/// The child: takes pictures and says the numbers of the buffers they are in, until its input ends.
pub fn pictures(w: &str, h: &str, cache: &str) -> Result<(), MediaError> {
    let size = |text: &str| text.parse::<u32>().map_err(|_| MediaError::Create("size"));
    let size = (size(w)?, size(h)?);
    let cache = cache.parse().ok().filter(|mode| *mode != 0);
    let mut bytes = vec![0; size.0 as usize * size.1 as usize * 3 / 2];
    let mut kept = Vec::new();
    while std::io::stdin().read_exact(&mut bytes).is_ok() {
        let buffer = buffer(size, cache, true, &bytes)?;
        let id = CVPixelBufferGetIOSurface(Some(&buffer)).map_or(0, |surface| surface.id());
        println!("{id}");
        kept.push(buffer);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_that_is_not_cached_is_told_from_the_usual_kind() {
        let bytes = vec![90; 1920 * 1080 * 3 / 2];
        let made = |cache| buffer((1920, 1080), cache, false, &bytes).unwrap();
        let (usual, uncached) = (made(None), made(Some(WRITE_COMBINED)));
        assert_eq!(asked_cache_mode(&uncached), Some(WRITE_COMBINED));
        assert_eq!(kind_of_memory(&uncached), "not cached (mode 4 of IOKit)");
        // It may be cached, but nothing here says so.
        assert_eq!(asked_cache_mode(&usual), None);
        assert_eq!(kind_of_memory(&usual), "not known, nothing was asked for");
        // The time says it without any property. The least of several, for other programs run as well.
        let least = |buffer| {
            let times = (0..20).map(|_| time_to_read(buffer));
            times.fold(f64::MAX, f64::min)
        };
        let (quick, slow) = (least(&usual), least(&uncached));
        assert!(slow > 2.0 * quick, "{slow} against {quick} ns");
    }
}
