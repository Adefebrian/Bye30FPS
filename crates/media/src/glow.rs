//! Finds what in a picture may be shown brighter than white: the sun, lamps, neon, glints. See `glow.metal`.
//!
//! A game that is not HDR ends at white, and the sun is no brighter than the letters of the HUD. The panel can show several times
//! as much light. To give it to the right places takes more than a curve, which would let the subtitles glare as well, make steps
//! out of the 8 bits of a sky and noise out of its noise. So the picture is made small, and in that a place counts as a lamp if it
//! is still bright when thin things have been smoothed away. A pixel gets light by that map, but never more than its own
//! brightness allows, so nothing dark beside a lamp changes and there is no halo.
//!
//! It is a function of the one picture, so real and generated images get the same, and nothing is left over from the one before.

use std::sync::{Mutex, PoisonError};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;

use crate::framegen::{dispatch, encoder, textures, value};
use crate::{ComputePipeline, Frame, Gpu, MediaError};

/// Cells of the map, for a picture of 16:9. With 360 lines the light of a moving lamp of 12 pixels changes by 41 % from picture to
/// picture, with 432 by 5 %.
const COLUMNS: usize = 768;
const ROWS: usize = 432;

/// Matches `Glow` in glow.metal.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Uniforms {
    pub(crate) luma_gain: f32,
    pub(crate) luma_offset: f32,
    pub(crate) chroma_gain: f32,
    /// The most light, in times of white. 1: none is above white, and the map is not looked at.
    pub(crate) cap: f32,
    /// Samples across and down for each cell, see [`taps`].
    pub(crate) taps: u32,
}

/// So many that every pixel of a picture of this height has a share in a cell. One linear sample takes in two.
pub(crate) fn taps(height: u32) -> u32 {
    height.div_ceil(2 * ROWS as u32).clamp(2, 8)
}

type Texture = Retained<ProtocolObject<dyn MTLTexture>>;
type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;

/// Holds one map, so everything that is drawn with it goes through one queue.
pub(crate) struct Glow {
    gpu: Gpu,
    start: ComputePipeline,
    cells: ComputePipeline,
    near: [ComputePipeline; 2],
    far: [ComputePipeline; 2],
    /// Only there once it is needed.
    memory: Mutex<Option<Memory>>,
}

#[derive(Clone)]
struct Memory {
    cells: Texture,
    between: [Texture; 2],
    map: Map,
}

/// What a pixel looks up.
#[derive(Clone)]
pub(crate) struct Map {
    /// How bright each place is as a lamp.
    pub(crate) places: Texture,
    /// How much of the picture is bright: a white screen gets less.
    pub(crate) white: Buffer,
}

impl Memory {
    fn new(gpu: &Gpu) -> Result<Memory, MediaError> {
        let texture = |format| {
            let (w, h) = (COLUMNS as u32, ROWS as u32);
            gpu.scratch_texture(format, w, h, MTLStorageMode::Private)
        };
        let between = || texture(MTLPixelFormat::RGBA16Float);
        let white = gpu
            .device()
            .newBufferWithLength_options(size_of::<u32>(), MTLResourceOptions::StorageModePrivate)
            .ok_or(MediaError::Create("Metal buffer"))?;
        Ok(Memory {
            cells: texture(MTLPixelFormat::R16Float)?,
            between: [between()?, between()?],
            map: Map {
                places: texture(MTLPixelFormat::R16Float)?,
                white,
            },
        })
    }
}

impl Glow {
    pub(crate) fn new(gpu: &Gpu) -> Result<Glow, MediaError> {
        Ok(Glow {
            gpu: gpu.clone(),
            start: gpu.pipeline("glow_start")?,
            cells: gpu.pipeline("glow_cells")?,
            near: [
                gpu.pipeline("glow_near_across")?,
                gpu.pipeline("glow_near_down")?,
            ],
            far: [
                gpu.pipeline("glow_far_across")?,
                gpu.pipeline("glow_far_down")?,
            ],
            memory: Mutex::default(),
        })
    }

    /// Adds the work to `commands` that looks for the lamps in `frame`. The next call writes over the map.
    pub(crate) fn encode(
        &self,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
        frame: &Frame,
        uniforms: &Uniforms,
    ) -> Result<Map, MediaError> {
        let Memory {
            cells,
            between: [one, other],
            map,
        } = self.memory()?;
        let (luma, chroma) = (frame.luma(&self.gpu)?, frame.chroma(&self.gpu)?);
        let encoder = encoder(commands)?;
        // SAFETY: the shaders that count declare the buffer at 1, with room for one number.
        unsafe { encoder.setBuffer_offset_atIndex(Some(&map.white), 0, 1) };
        dispatch(&encoder, &self.start, 1, 1);
        value(&encoder, 0, uniforms);
        textures(&encoder, &[luma.metal(), chroma.metal(), &cells]);
        dispatch(&encoder, &self.cells, COLUMNS, ROWS);
        for (pipeline, from, to) in [
            (&self.near[0], &cells, &one),
            (&self.near[1], &one, &other),
            (&self.far[0], &other, &one),
            (&self.far[1], &one, &map.places),
        ] {
            textures(&encoder, &[from, to]);
            dispatch(&encoder, pipeline, COLUMNS, ROWS);
        }
        encoder.endEncoding();
        Ok(map)
    }

    fn memory(&self) -> Result<Memory, MediaError> {
        let mut memory = self.memory.lock().unwrap_or_else(PoisonError::into_inner);
        if memory.is_none() {
            *memory = Some(Memory::new(&self.gpu)?);
        }
        memory
            .clone()
            .ok_or(MediaError::Create("map for light above white"))
    }

    /// A map without anything in it, for what is drawn without light above white.
    pub(crate) fn nothing(&self) -> Result<Map, MediaError> {
        Ok(self.memory()?.map)
    }

    /// Lets go of the memory. For when the setting is off.
    pub(crate) fn rest(&self) {
        *self.memory.lock().unwrap_or_else(PoisonError::into_inner) = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cell_takes_in_every_pixel() {
        for (height, want) in [
            (720, 2),
            (1080, 2),
            (1440, 2),
            (2024, 3),
            (2160, 3),
            (4320, 5),
            (64, 2),
        ] {
            assert_eq!(taps(height), want, "{height}");
        }
        assert_eq!(taps(100_000), 8);
    }
}
