//! Gives an image of Apple's engines the detail of the real frames beside it, see `detail.metal`.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;

use crate::framegen::{dispatch, textures, value};
use crate::margin::Inside;
use crate::still::Moved;
use crate::{ComputePipeline, Gpu, MediaError};

type Texture = Retained<ProtocolObject<dyn MTLTexture>>;

/// `DETAIL_CELL` and `DETAIL_FINE` in `detail.metal`.
const CELL: u32 = 8;
const FINE: u32 = 4;

pub(crate) struct Detail {
    motion: ComputePipeline,
    finer: ComputePipeline,
    frame: ComputePipeline,
    found: Texture,
    found_finer: Texture,
}

/// Luma and chroma.
pub(crate) type Planes<'a> = [&'a ProtocolObject<dyn MTLTexture>; 2];

/// What an image lies between, and where.
pub(crate) struct Between<'a> {
    pub(crate) a: Planes<'a>,
    pub(crate) b: Planes<'a>,
    pub(crate) keep: &'a ProtocolObject<dyn MTLTexture>,
    pub(crate) moved: Moved<'a>,
    pub(crate) inside: Inside,
    pub(crate) phase: f32,
    pub(crate) strength: f32,
}

/// `DetailInfo` in `detail.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Info {
    inside: Inside,
    cell: f32,
    unit: f32,
    phase: f32,
    strength: f32,
}

impl Detail {
    pub(crate) fn new(gpu: &Gpu, (w, h): (u32, u32)) -> Result<Detail, MediaError> {
        let field = |cell: u32| {
            let (format, storage) = (MTLPixelFormat::RG16Float, MTLStorageMode::Private);
            gpu.scratch_texture(format, w.div_ceil(cell), h.div_ceil(cell), storage)
        };
        Ok(Detail {
            motion: gpu.pipeline("detail_motion")?,
            finer: gpu.pipeline("detail_finer")?,
            frame: gpu.pipeline("detail_frame")?,
            found: field(CELL)?,
            found_finer: field(FINE)?,
        })
    }

    pub(crate) fn encode(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        made: Planes,
        between: &Between,
        to: Planes,
    ) {
        let info = Info {
            inside: between.inside,
            cell: between.moved.cell,
            unit: between.moved.unit,
            phase: between.phase,
            strength: between.strength,
        };
        value(encoder, 0, &info);
        let ([luma, chroma], [luma_a, chroma_a], [luma_b, chroma_b]) = (made, between.a, between.b);
        let (found, finer) = (&*self.found, &*self.found_finer);
        textures(encoder, &[luma, luma_a, luma_b, between.moved.field, found]);
        dispatch(encoder, &self.motion, found.width(), found.height());
        textures(encoder, &[luma, luma_a, luma_b, found, finer]);
        dispatch(encoder, &self.finer, finer.width(), finer.height());
        textures(
            encoder,
            &[
                luma,
                chroma,
                luma_a,
                chroma_a,
                luma_b,
                chroma_b,
                between.keep,
                finer,
                to[0],
                to[1],
            ],
        );
        dispatch(encoder, &self.frame, to[1].width(), to[1].height());
    }
}
