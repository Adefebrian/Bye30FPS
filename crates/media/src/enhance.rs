//! Makes the picture richer right before it is shown: finer detail, more depth in light and material, and colours that go
//! with it. See enhance.metal. It works on the pixels of the window, so that it is the same at every size of the signal.

use std::cell::RefCell;

use b30_core::settings::ColorRange;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;

use crate::framegen::{dispatch, encoder, textures, value};
use crate::gpu::RenderPipeline;
use crate::{ComputePipeline, Gpu, Levels, Look, MediaError};

type Texture = Retained<ProtocolObject<dyn MTLTexture>>;

/// The struct `Enhance` in enhance.metal.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Uniforms {
    luma_gain: f32,
    luma_offset: f32,
    chroma_gain: f32,
    sharpness: f32,
    shrink: f32,
    detail: f32,
    light: f32,
    _rest: f32,
    shift: [f32; 2],
    contrast: f32,
    brightness: f32,
    chroma: f32,
    gamma: f32,
}

/// The struct `Fit` there.
#[repr(C)]
#[derive(Clone, Copy)]
struct Fit {
    reach: i32,
    edge: f32,
    noise: f32,
    broad: i32,
}

const FITS: [Fit; 3] = [
    Fit { reach: 2, edge: 14.0, noise: 3.0, broad: 0 },
    Fit { reach: 3, edge: 18.0, noise: 1.0, broad: 1 },
    Fit { reach: 5, edge: 26.0, noise: 1.0, broad: 1 },
];

/// At full strength, of what the shader can do. With more detail the grit of asphalt and the noise of dark places come out,
/// with more light the picture looks painted.
const DETAIL: f32 = 0.7;
const LIGHT: f32 = 0.15;

/// What is made on the way, for one size of the picture in the window.
struct Made {
    source: (u32, u32),
    size: (u32, u32),
    /// Only where the signal is enlarged: its luma without steps along edges, and enlarged.
    larger: Option<(Texture, Texture)>,
    luma: Texture,
    /// Half the size, a quarter, an eighth, a 16th, a 32nd.
    sizes: [Texture; 5],
    fits: [Texture; 3],
    calm: [Texture; 3],
}

pub(crate) struct Enhancer {
    gpu: Gpu,
    luma: ComputePipeline,
    unstep: ComputePipeline,
    edges: ComputePipeline,
    crisp: ComputePipeline,
    half: ComputePipeline,
    again: ComputePipeline,
    fit: ComputePipeline,
    calm: ComputePipeline,
    calm_fine: ComputePipeline,
    present: RenderPipeline,
    made: RefCell<Option<Made>>,
}

// SAFETY: Metal's pipelines and textures may be used from any thread, and `RefCell` keeps this to one at a time.
unsafe impl Send for Enhancer {}

impl Uniforms {
    /// `gains` as the window's own shader has them: luma, its offset, chroma. `shown` is the size in the window.
    pub(crate) fn new(
        look: &Look,
        levels: Levels,
        gains: (f32, f32, f32),
        sharpness: f32,
        source: (u32, u32),
        shown: (f32, f32),
    ) -> Uniforms {
        let part = |slider: i8| f32::from(slider) / 100.0;
        let strength = f32::from(look.enhance.min(100)) / 100.0;
        // Found on pictures of the card: its colour lies beside its brightness.
        let from_card = levels == Levels::Squeezed || source == (1920, 1080);
        let shift = match source.0 {
            _ if look.range == ColorRange::Full || !from_card => [0.0, 0.0],
            3840 => [0.45, 0.17],
            2560 => [1.5, 0.0],
            1920 => [1.1, 0.45],
            _ => [0.0, 0.0],
        };
        let contrast = 1.0 + part(look.contrast) / 2.0;
        Uniforms {
            luma_gain: gains.0,
            luma_offset: gains.1,
            chroma_gain: gains.2,
            sharpness,
            shrink: (source.0 as f32 / shown.0.max(1.0)).max(1.0),
            detail: strength * DETAIL,
            light: strength * LIGHT,
            _rest: 0.0,
            shift: [shift[0] / source.0 as f32, shift[1] / source.1 as f32],
            contrast,
            brightness: part(look.brightness) / 4.0,
            chroma: contrast * (1.0 + part(look.saturation)),
            gamma: (-part(look.gamma)).exp2(),
        }
    }
}

impl Enhancer {
    pub(crate) fn new(gpu: &Gpu, target: MTLPixelFormat) -> Result<Enhancer, MediaError> {
        Ok(Enhancer {
            gpu: gpu.clone(),
            luma: gpu.pipeline("enhance_luma")?,
            unstep: gpu.pipeline("enhance_unstep")?,
            edges: gpu.pipeline("enhance_edges")?,
            crisp: gpu.pipeline("enhance_crisp")?,
            half: gpu.pipeline("enhance_half")?,
            again: gpu.pipeline("enhance_again")?,
            fit: gpu.pipeline("enhance_fit")?,
            calm: gpu.pipeline("enhance_calm")?,
            calm_fine: gpu.pipeline("enhance_calm_fine")?,
            present: gpu.render_pipeline("present_vertex", "enhance_fragment", target)?,
            made: RefCell::default(),
        })
    }

    /// Lets go of its memory, for as long as it is off.
    pub(crate) fn rest(&self) {
        self.made.take();
    }

    /// Everything before the drawing itself. `size` is that of the picture in the window.
    pub(crate) fn prepare(
        &self,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
        luma: &ProtocolObject<dyn MTLTexture>,
        uniforms: &Uniforms,
        size: (u32, u32),
    ) -> Result<(), MediaError> {
        let mut made = self.made.borrow_mut();
        let source = (luma.width() as u32, luma.height() as u32);
        let fits = |made: &Made| made.size == size && made.source == source;
        if !made.as_ref().is_some_and(fits) {
            *made = None;
            *made = Some(Made::new(&self.gpu, source, size)?);
        }
        let Some(made) = &*made else {
            return Ok(());
        };
        let encoder = encoder(commands)?;
        let run = |pipeline: &ComputePipeline, list: &[&Texture]| {
            let list: Vec<_> = list.iter().map(|t| &***t).collect();
            textures(&encoder, &list);
            dispatch(&encoder, pipeline, list[1].width(), list[1].height());
        };
        value(&encoder, 0, uniforms);
        if let Some((stepless, plain)) = &made.larger {
            textures(&encoder, &[luma, stepless]);
            dispatch(&encoder, &self.unstep, luma.width(), luma.height());
            run(&self.edges, &[stepless, plain]);
            run(&self.crisp, &[plain, &made.luma]);
        } else {
            textures(&encoder, &[luma, &made.luma]);
            dispatch(&encoder, &self.luma, size.0 as usize, size.1 as usize);
        }
        run(&self.half, &[&made.luma, &made.sizes[0]]);
        for pair in made.sizes.windows(2) {
            run(&self.again, &[&pair[0], &pair[1]]);
        }
        for (i, fit) in FITS.iter().enumerate() {
            let from = &made.sizes[[1, 3, 4][i]];
            value(&encoder, 0, fit);
            run(&self.fit, &[from, &made.fits[i]]);
            if i == 0 {
                run(
                    &self.calm_fine,
                    &[&made.fits[i], &made.calm[i], &made.sizes[1], &made.sizes[2]],
                );
            } else {
                run(&self.calm, &[&made.fits[i], &made.calm[i]]);
            }
        }
        encoder.endEncoding();
        Ok(())
    }

    /// Sets up the drawing with what [`Enhancer::prepare`] made. The vertex shader's constants are the caller's.
    pub(crate) fn bind(
        &self,
        encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
        chroma: &ProtocolObject<dyn MTLTexture>,
        uniforms: &Uniforms,
    ) {
        let made = self.made.borrow();
        let Some(made) = &*made else {
            return;
        };
        encoder.setRenderPipelineState(&self.present);
        let bytes = std::ptr::NonNull::from(uniforms).cast();
        // SAFETY: Metal copies the bytes during the call. The shader declares these textures in this order, and Metal keeps
        // them for as long as the command buffer runs.
        unsafe {
            encoder.setFragmentBytes_length_atIndex(bytes, size_of::<Uniforms>(), 0);
            let list = [&*made.luma, chroma, &made.sizes[0], &made.calm[0], &made.calm[1], &made.calm[2]];
            for (index, texture) in list.into_iter().enumerate() {
                encoder.setFragmentTexture_atIndex(Some(texture), index);
            }
        }
    }
}

impl Made {
    fn new(gpu: &Gpu, source: (u32, u32), size: (u32, u32)) -> Result<Made, MediaError> {
        let one = |(w, h)| {
            gpu.scratch_texture(MTLPixelFormat::R16Unorm, w, h, MTLStorageMode::Private)
        };
        let four = |(w, h)| {
            gpu.scratch_texture(MTLPixelFormat::RGBA16Float, w, h, MTLStorageMode::Private)
        };
        let half = |(w, h): (u32, u32)| (w.div_ceil(2), h.div_ceil(2));
        let mut at = size;
        let mut next = || {
            at = half(at);
            at
        };
        let sizes = [next(), next(), next(), next(), next()];
        let larger = if size.0 > source.0 { Some((one(source)?, one(size)?)) } else { None };
        Ok(Made {
            source,
            size,
            larger,
            luma: one(size)?,
            sizes: [
                four(sizes[0])?,
                four(sizes[1])?,
                four(sizes[2])?,
                four(sizes[3])?,
                four(sizes[4])?,
            ],
            fits: [four(sizes[1])?, four(sizes[3])?, four(sizes[4])?],
            calm: [four(sizes[1])?, four(sizes[3])?, four(sizes[4])?],
        })
    }
}
