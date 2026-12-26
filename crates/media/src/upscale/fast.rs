//! One filter over the whole picture, on the GPU.
//!
//! MetalFX did this at first. On real frames of a game it was further from the original than the filter of the window at
//! every strength, it shimmered in slow pans, and it took most of the time.

use std::time::Duration;

use super::{Axis, Fitter, Started, Tiles, Upscaled};
use crate::{CommandBuffer, Frame, FramePool, Gpu, MediaError};

pub(super) struct Fast {
    fitter: Fitter,
    layout: Tiles,
    output: FramePool,
}

/// How much the frame is sharpened before it is enlarged. In the middle the picture was closest to the original on real
/// frames of a game, and slow pans change less from frame to frame than through a bilinear filter.
pub(super) fn sharpening(sharpness: f32) -> f32 {
    0.08 + 0.32 * sharpness
}

impl Fast {
    pub(super) fn new(
        gpu: &Gpu,
        source: (u32, u32),
        target: (u32, u32),
    ) -> Result<Fast, MediaError> {
        let whole = [source.0, source.1].map(Axis::whole);
        Ok(Fast {
            fitter: Fitter::new(gpu, "enlarge_luma")?,
            layout: Tiles::new(whole, [1.0; 2], 1.0, source, target),
            output: FramePool::new(target.0, target.1)?,
        })
    }

    pub(super) fn upscale(
        &mut self,
        gpu: &Gpu,
        frame: &Frame,
        sharpness: f32,
        done: impl FnOnce(Result<Upscaled, MediaError>) + Send + 'static,
    ) -> Started {
        match self.draw(gpu, frame, sharpness) {
            Ok((commands, made)) => {
                let filled = made.clone();
                gpu.commit_filling(&commands, &filled, frame.clone(), move |result| {
                    done(result.map(|gpu| Upscaled {
                        frame: made,
                        gpu,
                        neural: Duration::ZERO,
                    }));
                });
                Started::Filling(filled)
            }
            Err(error) => {
                done(Err(error));
                Started::Later
            }
        }
    }

    fn draw(
        &mut self,
        gpu: &Gpu,
        frame: &Frame,
        sharpness: f32,
    ) -> Result<(CommandBuffer, Frame), MediaError> {
        let made = self.output.frame(frame.pts_ns(), frame.arrival_ns())?;
        frame.copy_tags(&made);
        let commands = gpu.command_buffer()?;
        let layout = Tiles {
            sharpening: sharpening(sharpness),
            ..self.layout
        };
        self.fitter
            .draw(gpu, &commands, frame, std::iter::empty(), &layout, &made)?;
        Ok((commands, made))
    }
}
