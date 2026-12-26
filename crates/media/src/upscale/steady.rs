//! Carries part of the restored luma of the frame before along the motion of the picture: the network sees every frame for
//! itself, and without this thin lines crawl.

use std::ptr::NonNull;

use objc2::runtime::ProtocolObject;
use objc2_metal::*;

use super::detail::{Plane, begin, draw};
use super::shaders;
use crate::{CommandBuffer, ComputePipeline, Gpu, MediaError};

/// Copies of the luma that motion is looked for on, each half as wide and high as the one before.
const COPIES: usize = 4;

/// Two of everything that a frame leaves for the next one. `turn` says which one belongs to the frame at hand, 0 or 1.
pub(super) struct Steady {
    halve: ComputePipeline,
    find_far: ComputePipeline,
    find_near: ComputePipeline,
    find_exactly: ComputePipeline,
    find_kept: ComputePipeline,
    steady: ComputePipeline,
    /// The luma in the levels of the console, and its copies.
    luma: [Vec<Plane>; 2],
    /// What was found on each copy, the largest first.
    found: Vec<Plane>,
    motion: Plane,
    /// For each two by two pixels of the frame, where to take what was kept from, and how much of it.
    places: Plane,
    /// The restored luma as it was shown.
    kept: [Plane; 2],
}

impl Steady {
    /// For frames of this size.
    pub(super) fn new(gpu: &Gpu, frame: (u32, u32)) -> Result<Steady, MediaError> {
        let names = [
            "halve",
            "find_far",
            "find_near",
            "find_exactly",
            "find_kept",
            "steady_luma",
        ];
        let source = include_str!("../../shaders/steady.metal");
        let [halve, find_far, find_near, find_exactly, find_kept, steady] =
            shaders(gpu, "steady.metal", source, names)?;
        let plane = |format, (w, h)| gpu.scratch_texture(format, w, h, MTLStorageMode::Private);
        let smaller = |by: u32| (frame.0.div_ceil(by), frame.1.div_ceil(by));
        let luma = || {
            let sizes = (0..=COPIES).map(|i| smaller(1 << i));
            sizes
                .map(|size| plane(MTLPixelFormat::R16Float, size))
                .collect::<Result<Vec<_>, _>>()
        };
        // A cell is four by four pixels of the copy.
        let cells = |copy: usize| plane(MTLPixelFormat::RGBA16Float, smaller(4 << copy));
        let kept = || plane(MTLPixelFormat::R16Float, (2 * frame.0, 2 * frame.1));
        Ok(Steady {
            halve,
            find_far,
            find_near,
            find_exactly,
            find_kept,
            steady,
            luma: [luma()?, luma()?],
            found: (1..=COPIES).map(cells).collect::<Result<_, _>>()?,
            motion: cells(1)?,
            places: plane(MTLPixelFormat::RGBA16Float, smaller(2))?,
            kept: [kept()?, kept()?],
        })
    }

    /// Where the luma of this frame belongs.
    pub(super) fn luma(&self, turn: usize) -> &ProtocolObject<dyn MTLTexture> {
        &self.luma[turn][0]
    }

    /// Where the restored luma belongs, for the picture and for the next frame.
    pub(super) fn kept(&self, turn: usize) -> &ProtocolObject<dyn MTLTexture> {
        &self.kept[turn]
    }

    /// Commands that make the copies of this frame, and if the one before is known look for what can be kept of it.
    pub(super) fn follow(
        &self,
        gpu: &Gpu,
        turn: usize,
        known: bool,
    ) -> Result<CommandBuffer, MediaError> {
        let commands = gpu.command_buffer()?;
        let encoder = begin(&commands, &0.0_f32)?;
        let (now, before) = (&self.luma[turn], &self.luma[1 - turn]);
        for pair in now.windows(2) {
            draw(&encoder, &self.halve, &pair[1], &[&pair[1], &pair[0]]);
        }
        if known {
            for (i, found) in self.found.iter().enumerate().rev() {
                let copy = i + 1;
                unit(&encoder, 1 << copy);
                let coarser = self.found.get(copy);
                let shader = match coarser {
                    Some(_) => &self.find_near,
                    None => &self.find_far,
                };
                let mut textures = vec![&**found, &*now[copy], &*before[copy]];
                textures.extend(coarser.map(|coarser| &**coarser));
                draw(&encoder, shader, found, &textures);
            }
            let textures = [&*self.motion, &now[0], &before[0], &self.found[0]];
            draw(&encoder, &self.find_exactly, &self.motion, &textures);
            let textures = [&*self.places, &now[0], &before[0], &self.motion];
            draw(&encoder, &self.find_kept, &self.places, &textures);
        }
        encoder.endEncoding();
        Ok(commands)
    }

    /// Mixes what the network made of this frame with what was kept of the one before.
    pub(super) fn steady(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        turn: usize,
        fresh: &ProtocolObject<dyn MTLTexture>,
    ) {
        let textures = [&*self.kept[turn], fresh, &self.kept[1 - turn], &self.places];
        draw(encoder, &self.steady, &self.luma[turn][0], &textures);
    }
}

/// Pixels of the frame per pixel of the copy, for the shaders that look for motion.
fn unit(encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>, pixels: u32) {
    let pixels = pixels as f32;
    // SAFETY: Metal copies the bytes during the call.
    unsafe {
        encoder.setBytes_length_atIndex(NonNull::from(&pixels).cast(), size_of::<f32>(), 0);
    }
}
