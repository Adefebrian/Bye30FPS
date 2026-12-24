//! Draws a frame into a window's drawable: colour conversion, picture controls, and how it fits.

use std::ffi::c_void;
use std::ptr::NonNull;

use b30_core::settings::{Aspect, ColorRange, Settings, Upscale};
use objc2::rc::autoreleasepool;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;

use crate::enhance::{self, Enhancer};
use crate::gpu::RenderPipeline;
use crate::{Frame, Gpu, Levels, MediaError, Texture};

/// The settings that change how a frame is drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Look {
    pub range: ColorRange,
    pub aspect: Aspect,
    pub brightness: i8,
    pub contrast: i8,
    pub saturation: i8,
    pub gamma: i8,
    /// 0..=100.
    pub sharpness: u8,
    /// How much richer the picture is made, 0 to 100. See enhance.rs.
    pub enhance: u8,
}

impl From<&Settings> for Look {
    fn from(s: &Settings) -> Look {
        Look {
            range: s.range,
            aspect: s.aspect,
            brightness: s.brightness,
            contrast: s.contrast,
            saturation: s.saturation,
            gamma: s.gamma,
            sharpness: s.sharpness,
            enhance: match s.upscale {
                Upscale::Off => 0,
                Upscale::Cepat => 60,
                Upscale::Neural => 100,
            },
        }
    }
}

/// Matches `Present` in present.metal.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Uniforms {
    place: [f32; 4],
    luma_gain: f32,
    luma_offset: f32,
    chroma_gain: f32,
    gamma: f32,
    sharpness: f32,
    shrink: f32,
    /// Shaders round the size of a struct up to that of its largest member.
    _rest: [f32; 2],
}

pub struct Renderer {
    gpu: Gpu,
    pipeline: RenderPipeline,
    line: RenderPipeline,
    enhancer: Enhancer,
}

/// A part of the target, from the left: where it starts and how wide it is, of all of it.
type Part = (usize, usize);

impl Renderer {
    /// The format of everything drawn into.
    pub const TARGET: MTLPixelFormat = MTLPixelFormat::BGRA8Unorm;

    pub fn new(gpu: &Gpu) -> Result<Renderer, MediaError> {
        Ok(Renderer {
            gpu: gpu.clone(),
            pipeline: gpu.render_pipeline("present_vertex", "present_fragment", Self::TARGET)?,
            line: gpu.render_pipeline("present_vertex", "plain_fragment", Self::TARGET)?,
            enhancer: Enhancer::new(gpu, Self::TARGET)?,
        })
    }

    /// Adds the drawing of `frame` to `commands`. What it does not cover becomes black. Keep the frame alive
    /// until the GPU is done, see [`Gpu::commit`].
    pub fn draw(
        &self,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
        frame: &Frame,
        target: &ProtocolObject<dyn MTLTexture>,
        look: &Look,
    ) -> Result<(), MediaError> {
        self.draw_beside(commands, None, frame, target, look)
    }

    /// The same, but the left half shows `before`, neither enhanced nor sharpened: what the card sent. Keep that alive too.
    pub fn draw_beside(
        &self,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
        before: Option<&Frame>,
        frame: &Frame,
        target: &ProtocolObject<dyn MTLTexture>,
        look: &Look,
    ) -> Result<(), MediaError> {
        let (w, h) = (target.width(), target.height());
        let to = (w as u32, h as u32);
        let uniforms = Uniforms::new(look, frame.levels(), frame.size(), to);
        let (luma, chroma) = (frame.luma(&self.gpu)?, frame.chroma(&self.gpu)?);
        let plain = Look {
            sharpness: 0,
            enhance: 0,
            ..*look
        };
        let left = match before {
            Some(before) => Some((
                Uniforms::new(&plain, before.levels(), before.size(), to),
                before.luma(&self.gpu)?,
                before.chroma(&self.gpu)?,
            )),
            None => None,
        };
        autoreleasepool(|_| {
            let richer = if look.enhance > 0 {
                let place = place(look.aspect, frame.size(), to);
                let shown = (place[2] - place[0], place[3] - place[1]);
                let neutral = Look {
                    brightness: 0,
                    contrast: 0,
                    saturation: 0,
                    gamma: 0,
                    ..*look
                };
                let neutral = Uniforms::new(&neutral, frame.levels(), frame.size(), to);
                let richer = enhance::Uniforms::new(
                    look,
                    frame.levels(),
                    (neutral.luma_gain, neutral.luma_offset, neutral.chroma_gain),
                    neutral.sharpness,
                    frame.size(),
                    shown,
                );
                let shown = (shown.0 as u32, shown.1 as u32);
                self.enhancer
                    .prepare(commands, luma.metal(), &richer, shown)?;
                Some(richer)
            } else {
                self.enhancer.rest();
                None
            };
            let pass = MTLRenderPassDescriptor::new();
            // SAFETY: every pass has a first colour attachment.
            let colour = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
            colour.setTexture(Some(target));
            colour.setLoadAction(MTLLoadAction::Clear);
            colour.setClearColor(MTLClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 1.0,
            });
            colour.setStoreAction(MTLStoreAction::Store);
            let encoder = commands
                .renderCommandEncoderWithDescriptor(&pass)
                .ok_or(MediaError::Create("render encoder"))?;
            let draw = |uniforms: &Uniforms, textures: Option<[&Texture; 2]>, (x, width): Part| {
                encoder.setScissorRect(MTLScissorRect {
                    x,
                    y: 0,
                    width,
                    height: h,
                });
                let size = size_of::<Uniforms>();
                let bytes = NonNull::from(uniforms).cast::<c_void>();
                // SAFETY: both shaders declare `Uniforms` at buffer 0, which Metal copies here, and the fragment
                // shader declares both textures. Four corners of a strip need no vertex buffer. The part lies in the
                // target.
                unsafe {
                    encoder.setVertexBytes_length_atIndex(bytes, size, 0);
                    if let Some([luma, chroma]) = textures {
                        encoder.setFragmentBytes_length_atIndex(bytes, size, 0);
                        encoder.setFragmentTexture_atIndex(Some(luma.metal()), 0);
                        encoder.setFragmentTexture_atIndex(Some(chroma.metal()), 1);
                    }
                    encoder.drawPrimitives_vertexStart_vertexCount(
                        MTLPrimitiveType::TriangleStrip,
                        0,
                        4,
                    );
                }
            };
            let middle = if left.is_some() { w / 2 } else { 0 };
            if let Some((uniforms, luma, chroma)) = &left {
                encoder.setRenderPipelineState(&self.pipeline);
                draw(uniforms, Some([luma, chroma]), (0, middle));
            }
            if let Some(richer) = &richer {
                self.enhancer.bind(&encoder, chroma.metal(), richer);
                draw(&uniforms, None, (middle, w - middle));
            } else {
                encoder.setRenderPipelineState(&self.pipeline);
                draw(&uniforms, Some([&luma, &chroma]), (middle, w - middle));
            }
            if middle > 1 {
                encoder.setRenderPipelineState(&self.line);
                draw(&uniforms, None, (middle - 1, 2));
            }
            encoder.endEncoding();
            Ok(())
        })
    }
}

impl Uniforms {
    fn new(look: &Look, levels: Levels, source: (u32, u32), target: (u32, u32)) -> Uniforms {
        const WHITE: f32 = 255.0;
        const VIDEO: (f32, f32, f32) = (16.0, WHITE / 219.0, WHITE / 224.0);
        // Auto shows the levels that the frame arrived with. Chosen by hand, Limited means those of the console as they
        // are, and Full a console that sends all levels through a card that does not know.
        let (black, luma, chroma) = match (look.range, levels) {
            // 29.7 and 217.8 arrive as 30 and 218. Black has to be exactly that, or the pattern of the shader would
            // light single pixels in it.
            (ColorRange::Auto, Levels::Squeezed) => (30.0, WHITE / 188.0, VIDEO.2 * VIDEO.2),
            (ColorRange::Auto | ColorRange::Limited, _) => VIDEO,
            (ColorRange::Full, _) => (0.0, 1.0, WHITE / 254.0),
        };
        let black = black / WHITE;
        let part = |slider: i8| f32::from(slider) / 100.0;
        let contrast = 1.0 + part(look.contrast) / 2.0;
        let brightness = part(look.brightness) / 4.0;
        let place = place(look.aspect, source, target);
        let shown = (place[2] - place[0], place[3] - place[1]);
        // What is not scaled is shown as it is.
        let sharpness = if shown == (source.0 as f32, source.1 as f32) {
            0
        } else {
            look.sharpness.min(100)
        };
        Uniforms {
            place: clip_space(place, target),
            luma_gain: luma * contrast,
            // Contrast turns around middle grey.
            luma_offset: (1.0 - contrast) / 2.0 + brightness - black * luma * contrast,
            chroma_gain: chroma * contrast * (1.0 + part(look.saturation)),
            // From 2 to 1/2; a positive slider brightens.
            gamma: (-part(look.gamma)).exp2(),
            sharpness: f32::from(sharpness) / 100.0,
            shrink: (source.0 as f32 / shown.0.max(1.0)).max(1.0),
            _rest: [0.0; 2],
        }
    }
}

/// Left, top, right and bottom of the picture in pixels of the target. Whole pixels, so its edges are sharp
/// and a picture of the right size is not resampled.
fn place(aspect: Aspect, source: (u32, u32), target: (u32, u32)) -> [f32; 4] {
    let [sw, sh, tw, th] = [source.0, source.1, target.0, target.1].map(f64::from);
    let scale = match aspect {
        Aspect::Fit => (tw / sw).min(th / sh),
        Aspect::Fill => (tw / sw).max(th / sh),
        Aspect::Pixel => 1.0,
    };
    let (w, h) = ((sw * scale).round(), (sh * scale).round());
    let (left, top) = (((tw - w) / 2.0).floor(), ((th - h) / 2.0).floor());
    [left, top, left + w, top + h].map(|v| v as f32)
}

fn clip_space([left, top, right, bottom]: [f32; 4], (w, h): (u32, u32)) -> [f32; 4] {
    let (w, h) = (w as f32, h as f32);
    [
        left / w * 2.0 - 1.0,
        1.0 - top / h * 2.0,
        right / w * 2.0 - 1.0,
        1.0 - bottom / h * 2.0,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the shader makes of one colour before it rounds, in steps of 255.
    fn shown(range: ColorRange, levels: Levels, [y, cb, cr]: [f32; 3]) -> [f32; 3] {
        let look = Look {
            range,
            ..Look::from(&Settings::default())
        };
        let u = Uniforms::new(&look, levels, (64, 64), (64, 64));
        assert_eq!(u.gamma, 1.0);
        let y = y / 255.0 * u.luma_gain + u.luma_offset;
        let [cb, cr] = [cb, cr].map(|c| (c - 128.0) / 255.0 * u.chroma_gain);
        [
            y + 1.5748 * cr,
            y - 0.1873 * cb - 0.4681 * cr,
            y + 1.8556 * cb,
        ]
        .map(|v| v.clamp(0.0, 1.0) * 255.0)
    }

    fn squeezed([y, cb, cr]: [f32; 3]) -> [f32; 3] {
        [
            16.0 + y * 219.0 / 255.0,
            128.0 + (cb - 128.0) * 224.0 / 255.0,
            128.0 + (cr - 128.0) * 224.0 / 255.0,
        ]
    }

    const COLOURS: [[f32; 3]; 7] = [
        [16.0, 128.0, 128.0],
        [235.0, 128.0, 128.0],
        [126.0, 128.0, 128.0],
        [63.0, 102.0, 240.0],
        [173.0, 42.0, 26.0],
        [32.0, 240.0, 118.0],
        [81.0, 90.0, 200.0],
    ];

    #[test]
    fn auto_shows_a_squeezed_picture_like_one_that_is_not() {
        for colour in COLOURS {
            let want = shown(ColorRange::Auto, Levels::Video, colour);
            let got = shown(ColorRange::Auto, Levels::Squeezed, squeezed(colour));
            for (got, want) in got.iter().zip(want) {
                assert!((got - want).abs() < 0.5, "{colour:?}: {got} for {want}");
            }
        }
        // Black and white in whole steps, as they arrive.
        let steps = |colour| squeezed(colour).map(f32::round);
        for (colour, want) in [([16.0, 128.0, 128.0], 0.0), ([235.0, 128.0, 128.0], 255.0)] {
            for got in shown(ColorRange::Auto, Levels::Squeezed, steps(colour)) {
                assert!((got - want).abs() < 0.001, "{got} for {want}");
            }
        }
    }

    #[test]
    fn chosen_by_hand_the_levels_of_the_frame_do_not_matter() {
        for range in [ColorRange::Limited, ColorRange::Full] {
            for colour in COLOURS {
                assert_eq!(
                    shown(range, Levels::Squeezed, colour),
                    shown(range, Levels::Video, colour)
                );
            }
        }
        let grey = |y| shown(ColorRange::Limited, Levels::Squeezed, [y, 128.0, 128.0])[0];
        assert!(grey(16.0) == 0.0 && (grey(30.0) - 16.3).abs() < 0.1);
        let grey = |y| shown(ColorRange::Full, Levels::Squeezed, [y, 128.0, 128.0])[0];
        assert!((grey(30.0) - 30.0).abs() < 0.01 && (grey(235.0) - 235.0).abs() < 0.01);
    }
}
