//! Finds what stands still on the screen while the scene behind it moves, see `still.metal`.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;

use crate::framegen::{dispatch, encoder, textures, value};
use crate::margin::Inside;
use crate::{ComputePipeline, Frame, Gpu, MediaError};

type Texture = Retained<ProtocolObject<dyn MTLTexture>>;

/// What an engine must not see of a frame, because it does not move with the scene.
pub(crate) struct Unseen<'a> {
    /// Everything but the black margin.
    pub(crate) inside: Inside,
    /// See [`Still::hide`].
    pub(crate) still: &'a ProtocolObject<dyn MTLTexture>,
}

/// Motion of a pair, as the GPU has it.
#[derive(Clone, Copy)]
pub(crate) struct Moved<'a> {
    /// For cells of B where they were in A, in red and green.
    pub(crate) field: &'a ProtocolObject<dyn MTLTexture>,
    /// The side of a cell, in pixels of the frame.
    pub(crate) cell: f32,
    /// What a vector of length 1 means, in pixels of the frame.
    pub(crate) unit: f32,
}

pub(crate) struct Still {
    across: ComputePipeline,
    down: ComputePipeline,
    count: ComputePipeline,
    settle: ComputePipeline,
    soften: ComputePipeline,
    /// How sure it is, and for how long a place has been the same. After the latest pair and after the one before.
    known: [Texture; 2],
    /// What the latest pair said, before the places around it were asked.
    said: Texture,
    /// How far the known places are, for each place, after the latest pair.
    reach: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// For frames that come after the latest pair, for its B, and for its A.
    hide: [Texture; 3],
    keep: Texture,
    /// How many were looked at one after the other.
    pairs: u32,
    /// Whether frames were left out before the pair that comes next.
    jumped: bool,
}

/// `StillInfo` in `still.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Info {
    inside: Inside,
    cell: f32,
    unit: f32,
    moves: u32,
    pairs: u32,
}

impl Still {
    pub(crate) fn new(gpu: &Gpu, (w, h): (u32, u32)) -> Result<Still, MediaError> {
        let private = |format| gpu.scratch_texture(format, w / 2, h / 2, MTLStorageMode::Private);
        let texture = || private(MTLPixelFormat::R8Unorm);
        let two = || private(MTLPixelFormat::RG8Unorm);
        let (bytes, options) = (w / 2 * (h / 2) * 4, MTLResourceOptions::StorageModePrivate);
        Ok(Still {
            across: gpu.pipeline("still_across")?,
            down: gpu.pipeline("still_down")?,
            count: gpu.pipeline("still_count")?,
            settle: gpu.pipeline("still_settle")?,
            soften: gpu.pipeline("still_keep")?,
            known: [two()?, two()?],
            said: two()?,
            reach: gpu
                .device()
                .newBufferWithLength_options(bytes as usize, options)
                .ok_or(MediaError::Create("Metal buffer"))?,
            hide: [texture()?, texture()?, texture()?],
            keep: texture()?,
            pairs: 0,
            jumped: false,
        })
    }

    /// Looks at one more pair, whose motion must be complete. `most` says whether most of the picture moves. Not waited
    /// for: only work that is committed later reads what it finds.
    pub(crate) fn watch(
        &mut self,
        gpu: &Gpu,
        a: &Frame,
        b: &Frame,
        inside: Inside,
        moved: Moved,
        most: bool,
    ) -> Result<(), MediaError> {
        self.known.swap(0, 1);
        self.hide.rotate_right(1);
        let ([now, before], [hide, of_b, of_a]) = (&self.known, &self.hide);
        // Then the engine got both frames at the same time.
        let of_a = if std::mem::take(&mut self.jumped) {
            of_b
        } else {
            of_a
        };
        let info = Info {
            inside,
            cell: moved.cell,
            unit: moved.unit,
            moves: u32::from(most),
            pairs: self.pairs,
        };
        let commands = gpu.command_buffer()?;
        let encoder = encoder(&commands)?;
        let lumas = [a.luma(gpu)?, b.luma(gpu)?];
        let [luma_a, luma_b] = [lumas[0].metal(), lumas[1].metal()];
        let (w, h) = (now.width(), now.height());
        value(&encoder, 0, &info);
        // SAFETY: the shaders read and write one value per place, for which the buffer is large enough.
        unsafe { encoder.setBuffer_offset_atIndex(Some(&self.reach), 0, 1) };
        textures(&encoder, &[luma_a, luma_b, moved.field, before, &self.said]);
        dispatch(&encoder, &self.count, w, h);
        textures(&encoder, &[luma_a, luma_b, before, &self.said, now]);
        dispatch(&encoder, &self.settle, w, h);
        textures(&encoder, &[now]);
        dispatch(&encoder, &self.across, h, 1);
        dispatch(&encoder, &self.down, w, 1);
        textures(&encoder, &[now, &self.said, of_a, of_b, hide, &self.keep]);
        dispatch(&encoder, &self.soften, w, h);
        encoder.endEncoding();
        // The commands keep the field, and later pairs only write to it after them.
        gpu.commit(&commands, (a.clone(), b.clone(), lumas));
        self.pairs = self.pairs.saturating_add(1);
        Ok(())
    }

    /// Before the first pair of a scene: what was still in another one says nothing.
    pub(crate) fn forget(&mut self) {
        self.pairs = 0;
    }

    /// Before a pair that comes a little later in the same scene than the end of the last one.
    pub(crate) fn jump(&mut self) {
        self.jumped = true;
    }

    /// What an engine must not see of the frames that it gets next, at half the size of the frame. It reads this before
    /// the next pair is looked at.
    pub(crate) fn hide(&self) -> &ProtocolObject<dyn MTLTexture> {
        &self.hide[0]
    }

    /// How much of the real frames to take for the latest pair, from 0 to 1, at half the size of the frame.
    pub(crate) fn keep(&self) -> &ProtocolObject<dyn MTLTexture> {
        &self.keep
    }
}
