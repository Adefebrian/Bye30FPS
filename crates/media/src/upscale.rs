//! AI Upscale: enlarges real frames to the size they are shown at, before images are generated from them.

mod detail;
mod fast;
mod layout;
mod neural;
mod steady;

use std::ffi::c_void;
use std::ptr::NonNull;
use std::time::Duration;

use objc2::rc::autoreleasepool;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;

use crate::frame::checked_size;
use crate::{ComputePipeline, Frame, Gpu, MediaError};
use detail::Detail;
pub use detail::{Cells, DetailNet, Restored, Restorer, UpscaleBase};
use fast::Fast;
use layout::{Axis, MAX_COUNT};
use neural::Neural;

/// How frames are enlarged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpscaleEngine {
    /// A filter on the GPU that is equally sharp everywhere, so that slow pans do not shimmer. It adds no detail.
    Fast,
    /// Apple's low latency super resolution, on the Neural Engine, in tiles. A little closer to the original than `Fast`
    /// from 1440p on, and far slower: about 10 ms for a 1440p frame when nothing else runs, more in a game.
    Neural,
    /// A network of our own, which puts back the lines and edges that a small signal has lost, within limits.
    Detail,
}

/// An enlarged frame, complete, and what it took.
#[derive(Clone, Debug)]
pub struct Upscaled {
    /// Has the times and the colour tags of the frame it was made from.
    pub frame: Frame,
    /// Time on the GPU.
    pub gpu: Duration,
    /// From the first tile to the last on the Neural Engine, or what the network took. Zero for `Fast`.
    pub neural: Duration,
}

/// What became of a call to [`Upscaler::upscale`].
#[derive(Clone, Debug)]
#[must_use]
pub enum Started {
    /// The picture of `Fast`, which the GPU has been told to fill. Commands that are committed after this may read it
    /// at once: the GPU gets to them in this order. The CPU has to wait for `done`.
    Filling(Frame),
    /// `done` has the result, or gets it later.
    Later,
    /// `Neural` or `Detail` still works on the frame before. Nothing happens and `done` is not called: show the frame as it is, or
    /// a later one.
    Busy,
}

/// Enlarges frames of one size to another. Holds no memory for pictures but its own, and gives all of it back when
/// dropped. Metal holds on to that of the last frames for about a second. After that it comes back with the next
/// [`Gpu::flush_textures`], which happens by itself while frames keep coming.
pub struct Upscaler {
    gpu: Gpu,
    source: (u32, u32),
    engine: Engine,
}

enum Engine {
    Fast(Fast),
    Neural(Neural),
    Detail(Detail),
}

impl Upscaler {
    /// Whether this Mac has this engine at all.
    pub fn is_supported(_gpu: &Gpu, engine: UpscaleEngine) -> bool {
        match engine {
            UpscaleEngine::Fast => true,
            UpscaleEngine::Neural => neural::is_supported(),
            // Every Mac with an Apple chip has a Neural Engine.
            UpscaleEngine::Detail => cfg!(target_arch = "aarch64"),
        }
    }

    /// The size at which a picture fills a screen. `None` if it is not smaller than the screen. One side can be a
    /// pixel off, because frames have even sides; drawn to that screen with [`Aspect::Fit`], the picture is not
    /// resampled again.
    ///
    /// [`Aspect::Fit`]: b30_core::settings::Aspect::Fit
    pub fn size_for(source: (u32, u32), screen: (u32, u32)) -> Option<(u32, u32)> {
        let [w, h, across, down] = [source.0, source.1, screen.0, screen.1].map(u64::from);
        // The side that meets the edge of the screen first says how much larger it gets: `to` for each `from`.
        let (to, from) = if across * h <= down * w {
            (across, w)
        } else {
            (down, h)
        };
        let even =
            |side: u64, most: u64| ((side * to + from) / (2 * from) * 2).min(most & !1) as u32;
        let size = (even(w, across), even(h, down));
        (size.0 > source.0 && size.1 > source.1).then_some(size)
    }

    /// Prepares everything. Not on a thread that draws: `Neural` and `Detail` take one to five seconds the first time a size
    /// is used, until macOS has compiled and stored the model, and about 0.02 seconds after that.
    pub fn new(
        gpu: &Gpu,
        engine: UpscaleEngine,
        source: (u32, u32),
        target: (u32, u32),
    ) -> Result<Upscaler, MediaError> {
        Upscaler::made(gpu, source, target, || match engine {
            UpscaleEngine::Fast => Fast::new(gpu, source, target).map(Engine::Fast),
            UpscaleEngine::Neural => Neural::new(gpu, source, target).map(Engine::Neural),
            UpscaleEngine::Detail => Detail::new(gpu, source, target).map(Engine::Detail),
        })
    }

    /// [`UpscaleEngine::Detail`] with this network over this base.
    pub fn with_network(
        gpu: &Gpu,
        network: Box<dyn Restorer>,
        base: UpscaleBase,
        source: (u32, u32),
        target: (u32, u32),
    ) -> Result<Upscaler, MediaError> {
        Upscaler::made(gpu, source, target, || {
            Detail::with(gpu, network, base, source, target).map(Engine::Detail)
        })
    }

    fn made(
        gpu: &Gpu,
        source: (u32, u32),
        target: (u32, u32),
        engine: impl FnOnce() -> Result<Engine, MediaError>,
    ) -> Result<Upscaler, MediaError> {
        checked_sizes(source, target)?;
        Ok(Upscaler {
            gpu: gpu.clone(),
            source,
            engine: autoreleasepool(|_| engine())?,
        })
    }

    /// Pictures of another size from the next frame on. The network of `Detail` stays loaded, the other engines are made
    /// anew. After an error everything is as it was.
    pub fn resize(&mut self, target: (u32, u32)) -> Result<(), MediaError> {
        let (gpu, source) = (&self.gpu, self.source);
        checked_sizes(source, target)?;
        autoreleasepool(|_| {
            match &mut self.engine {
                Engine::Fast(fast) => *fast = Fast::new(gpu, source, target)?,
                Engine::Neural(neural) => *neural = Neural::new(gpu, source, target)?,
                Engine::Detail(detail) => detail.resize(source, target)?,
            }
            Ok(())
        })
    }

    /// Where tiles meet, in pixels of the target, across and down. Empty for all but `Neural`. For tests.
    pub fn seams(&self) -> [Vec<u32>; 2] {
        match &self.engine {
            Engine::Fast(_) | Engine::Detail(_) => Default::default(),
            Engine::Neural(neural) => neural.seams(),
        }
    }

    /// Starts to enlarge a frame and returns. The GPU work that fills the frame must be committed for `Fast` and
    /// complete for the others.
    ///
    /// `sharpness` from 0 to 100 says how sharp the filter of `Fast` is, and how much to use of what the others make.
    /// The rest of `Neural` is the frame through a neutral filter. In the middle both are closest to the original. The
    /// rest of `Detail` is its base, and at 0 there is nothing else, bit for bit.
    ///
    /// `done` gets the result once, when the picture is complete, on a thread of Metal or VideoToolbox, or at once on
    /// this one if it could not start. It must be quick.
    pub fn upscale(
        &mut self,
        frame: &Frame,
        sharpness: u8,
        done: impl FnOnce(Result<Upscaled, MediaError>) + Send + 'static,
    ) -> Started {
        let share = f32::from(sharpness.min(100)) / 100.0;
        if frame.size() != self.source {
            done(Err(MediaError::SizeMismatch {
                a: frame.size(),
                b: self.source,
            }));
            return Started::Later;
        }
        autoreleasepool(|_| match &mut self.engine {
            Engine::Fast(fast) => fast.upscale(&self.gpu, frame, share, done),
            Engine::Neural(neural) => neural.upscale(frame, share, done),
            Engine::Detail(detail) => detail.upscale(frame, share, done),
        })
    }
}

/// Sizes that frames can have, the second no smaller than the first.
fn checked_sizes(source: (u32, u32), target: (u32, u32)) -> Result<(), MediaError> {
    for (w, h) in [source, target] {
        checked_size(w as usize, h as usize)?;
    }
    if target.0 < source.0 || target.1 < source.1 {
        return Err(MediaError::SizeMismatch {
            a: source,
            b: target,
        });
    }
    Ok(())
}

/// Matches `Tiles` in upscale.metal.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Tiles {
    left: [f32; MAX_COUNT],
    top: [f32; MAX_COUNT],
    seam_x: [f32; MAX_COUNT],
    seam_y: [f32; MAX_COUNT],
    scale: [f32; 2],
    source_scale: [f32; 2],
    fade: f32,
    share: f32,
    sharpening: f32,
    columns: u32,
}

impl Tiles {
    /// For tiles that were cut out by this layout and enlarged by `factor`. One fades into the next over `fade`
    /// pixels of the source.
    fn new(
        [across, down]: [Axis; 2],
        factor: [f32; 2],
        fade: f32,
        source: (u32, u32),
        target: (u32, u32),
    ) -> Tiles {
        let starts = |axis: Axis, factor| filled(axis.starts().map(|at| at as f32 * factor), 0.0);
        let seams = |axis: Axis, factor| filled(axis.seams().map(|at| at * factor), f32::MAX / 4.0);
        let source_scale = [
            source.0 as f32 / target.0 as f32,
            source.1 as f32 / target.1 as f32,
        ];
        Tiles {
            left: starts(across, factor[0]),
            top: starts(down, factor[1]),
            seam_x: seams(across, factor[0]),
            seam_y: seams(down, factor[1]),
            scale: [source_scale[0] * factor[0], source_scale[1] * factor[1]],
            source_scale,
            fade: 1.0 / (fade * factor[0]),
            share: 1.0,
            sharpening: 0.0,
            columns: across.count(),
        }
    }
}

fn filled(values: impl Iterator<Item = f32>, rest: f32) -> [f32; MAX_COUNT] {
    let mut all = [rest; MAX_COUNT];
    for (place, value) in all.iter_mut().zip(values) {
        *place = value;
    }
    all
}

/// The shaders that make the finished frame. They are compiled here and not with the others, because without
/// AI Upscale nobody needs them.
struct Fitter {
    luma: ComputePipeline,
    chroma: ComputePipeline,
}

const SHADERS: &str = include_str!("../shaders/upscale.metal");

/// These shaders of a file with this name and text.
fn shaders<const N: usize>(
    gpu: &Gpu,
    file: &str,
    text: &str,
    names: [&str; N],
) -> Result<[ComputePipeline; N], MediaError> {
    let library = gpu.compile(file, text)?;
    let pipeline = |name: &str| {
        let function = library
            .newFunctionWithName(&NSString::from_str(name))
            .ok_or_else(|| MediaError::MissingShader(name.to_owned()))?;
        gpu.device()
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|error| MediaError::Pipeline {
                name: name.to_owned(),
                message: error.localizedDescription().to_string(),
            })
    };
    let made: Vec<_> = names.into_iter().map(pipeline).collect::<Result<_, _>>()?;
    made.try_into()
        .map_err(|_| MediaError::Create("shaders of AI Upscale"))
}

impl Fitter {
    /// `luma` is the shader that makes the luma.
    fn new(gpu: &Gpu, luma: &str) -> Result<Fitter, MediaError> {
        let [luma, chroma] = shaders(gpu, "upscale.metal", SHADERS, [luma, "fit_chroma"])?;
        Ok(Fitter { luma, chroma })
    }

    /// Fills `made` from the frame and from the enlarged luma, if there is any, whose tiles are sorted by row and then
    /// by column.
    /// Whoever commits the commands keeps both frames and the tiles.
    fn draw<'a>(
        &self,
        gpu: &Gpu,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
        frame: &Frame,
        enlarged: impl Iterator<Item = &'a ProtocolObject<dyn MTLTexture>>,
        layout: &Tiles,
        made: &Frame,
    ) -> Result<(), MediaError> {
        let luma = [made.luma(gpu)?, frame.luma(gpu)?];
        let chroma = [made.chroma(gpu)?, frame.chroma(gpu)?];
        let encoder = commands
            .computeCommandEncoder()
            .ok_or(MediaError::Create("compute encoder"))?;
        let bytes = NonNull::from(layout).cast::<c_void>();
        // SAFETY: Metal copies the bytes during the call. Both shaders declare `Tiles` at buffer 0, a texture to write
        // at 0 and one to read at 1. The one for tiles
        // also reads those, up to 16 of them from 2 on.
        unsafe {
            encoder.setBytes_length_atIndex(bytes, size_of::<Tiles>(), 0);
            for (index, tile) in enlarged.enumerate() {
                encoder.setTexture_atIndex(Some(tile), 2 + index);
            }
        }
        for (shader, [to, from]) in [(&self.luma, luma), (&self.chroma, chroma)] {
            encoder.setComputePipelineState(shader);
            // SAFETY: as above.
            unsafe {
                encoder.setTexture_atIndex(Some(to.metal()), 0);
                encoder.setTexture_atIndex(Some(from.metal()), 1);
            }
            let size = |width, height| MTLSize {
                width,
                height,
                depth: 1,
            };
            encoder.dispatchThreads_threadsPerThreadgroup(
                size(to.metal().width(), to.metal().height()),
                size(16, 8),
            );
        }
        encoder.endEncoding();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_fill_the_screen_and_are_even() {
        let panel = (3024, 1964);
        for (source, screen, size) in [
            // Fullscreen on a MacBook Pro in its scaled mode.
            ((2560, 1440), (3600, 2338), Some((3600, 2026))),
            ((1920, 1080), (3600, 2338), Some((3600, 2026))),
            ((2560, 1440), panel, Some((3024, 1702))),
            ((1920, 1080), panel, Some((3024, 1702))),
            ((2560, 1440), (3840, 2160), Some((3840, 2160))),
            ((3840, 2160), (3840, 2160), None),
            ((3840, 2160), panel, None),
            ((720, 480), (1001, 999), Some((1000, 668))),
        ] {
            assert_eq!(Upscaler::size_for(source, screen), size, "{source:?}");
        }
    }

    #[test]
    fn tiles_are_placed_in_enlarged_pixels() {
        let axes = [
            Axis::new(2560, 1280, 16).unwrap(),
            Axis::new(1440, 1280, 16).unwrap(),
        ];
        let tiles = Tiles::new(axes, [1.5; 2], 8.0, (2560, 1440), (3840, 2160));
        assert_eq!(tiles.left[..3], [0.0, 1272.0, 2544.0]);
        assert_eq!(tiles.top[..2], [0.0, 1056.0]);
        assert_eq!(tiles.seam_x[..2], [1284.0, 2556.0]);
        assert!(tiles.seam_x[2] > 1e30 && tiles.seam_y[1] > 1e30);
        assert_eq!((tiles.fade, tiles.columns), (1.0 / 12.0, 3));
        assert_eq!(tiles.scale, [1.0; 2]);
        // Shaders round the size of a struct up to that of its largest member.
        assert_eq!(size_of::<Tiles>() % 16, 0);
    }
}
