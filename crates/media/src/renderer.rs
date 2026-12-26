//! Draws a frame into a window's drawable: colour conversion, picture controls, and how it fits.

use std::ffi::c_void;
use std::ptr::NonNull;

use b30_core::settings::{self, Aspect, ColorRange, Settings};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_metal::*;

use crate::glow::{self, Glow};
use crate::gpu::RenderPipeline;
use crate::response::{HIGH, LOW, RISE, Strength};
use crate::{Frame, Gpu, Levels, MediaError};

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
    /// The light of the brightest lamps in hundredths of white. Above 100 only a target that has room for it shows more.
    pub light: u16,
}

impl Look {
    /// For a display that can show so many times the light of white at the moment.
    pub fn with_room(self, above_white: f32) -> Look {
        // What is no number is no room.
        let room = (above_white * 100.0) as u16;
        Look {
            light: self.light.min(room.max(WHITE)),
            ..self
        }
    }

    /// The picture as it came, with the right levels and nothing else.
    fn untouched(self) -> Look {
        Look {
            range: self.range,
            aspect: self.aspect,
            brightness: 0,
            contrast: 0,
            saturation: 0,
            gamma: 0,
            sharpness: 0,
            light: WHITE,
        }
    }
}

/// The light of white in [`Look::light`].
pub(crate) const WHITE: u16 = 100;

/// How far the setting goes on a display that can do it: Lembut stays under what a format of 4 bytes would hold, Kuat under what
/// this panel has at a usual brightness.
fn light(glow: settings::Glow) -> u16 {
    match glow {
        settings::Glow::Off => WHITE,
        settings::Glow::Lembut => 160,
        settings::Glow::Kuat => 250,
    }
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
            light: light(s.glow),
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
    steps: f32,
    shift: f32,
}

/// For a display whose pixels are slow, see response.rs: the picture goes a little further than it should, away from the
/// one that the screen shows now.
#[derive(Clone, Copy)]
pub struct Push<'a> {
    /// The picture on the screen, and the one that is drawn. Before either was enlarged, or both after.
    pub old: &'a Frame,
    pub new: &'a Frame,
    pub strength: Strength,
    /// How long the picture stays before the next one comes, or before it is drawn again without a push.
    pub held_ns: u64,
}

/// A piece of the test picture.
pub(crate) struct Tile<'a> {
    pub(crate) frame: &'a Frame,
    /// Where the left top corner of the frame would be, in pixels of the target.
    pub(crate) at: (i32, i32),
    /// Left, top, width and height of what is drawn of it.
    pub(crate) clip: [u32; 4],
    pub(crate) push: Option<Lane>,
}

/// The push of a frame that only moves to the left.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Lane {
    /// How many pixels further right the picture was that the screen shows now.
    pub(crate) back: u32,
    pub(crate) strength: Strength,
    pub(crate) held_ns: u64,
}

/// Matches `Push` in present.metal.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct PushUniforms {
    luma_gain: f32,
    chroma_gain: f32,
    gamma: f32,
    gain: f32,
    cap: f32,
    low: f32,
    high: f32,
    rise: f32,
    back: [f32; 2],
}

/// Draws into targets of [`Renderer::TARGET`] and [`Renderer::BRIGHT`]. Light above white has a memory of its own, so everything
/// drawn by one of these goes through one queue.
pub struct Renderer {
    gpu: Gpu,
    normal: Shaders,
    bright: Shaders,
    glow: Glow,
}

/// For targets of one format.
struct Shaders {
    plain: RenderPipeline,
    pushed: RenderPipeline,
    /// The same with a gamma that is not neutral.
    pushed_gamma: RenderPipeline,
    /// The left half and the line, to compare.
    linear: RenderPipeline,
    line: RenderPipeline,
}

/// From black to white. Of one with room above white none is seen.
fn steps(target: &ProtocolObject<dyn MTLTexture>) -> f32 {
    match target.pixelFormat() {
        MTLPixelFormat::BGRA8Unorm => 255.0,
        MTLPixelFormat::BGR10A2Unorm => 1023.0,
        _ => 65535.0,
    }
}

/// A part of the target from top to bottom, and how many pixels the picture is moved to the right in it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Part {
    left: u32,
    width: u32,
    shift: i32,
}

/// What the line between two halves leaves free on each side of the middle: one pixel that is lit, and one that is black.
const LINE: u32 = 2;

/// The two halves of a target that shows a picture twice. Each has the middle half of what is there otherwise, pixel for pixel:
/// the same place of the picture can be seen on both, and as large as always.
fn halves(width: u32) -> [Part; 2] {
    let (half, quarter) = (width / 2, (width / 4) as i32);
    [
        Part {
            left: 0,
            width: half.saturating_sub(LINE),
            shift: -quarter,
        },
        Part {
            left: (half + LINE).min(width),
            width: (width - half).saturating_sub(LINE),
            shift: half as i32 - quarter,
        },
    ]
}

impl Shaders {
    fn new(gpu: &Gpu, kind: &str, target: MTLPixelFormat) -> Result<Shaders, MediaError> {
        let shader =
            |rest: &str| gpu.render_pipeline("present_vertex", &format!("present_{rest}"), target);
        let of_kind = |rest: &str| shader(&format!("{kind}{rest}"));
        Ok(Shaders {
            plain: of_kind("fragment")?,
            pushed: of_kind("pushed_fragment")?,
            pushed_gamma: of_kind("pushed_gamma_fragment")?,
            linear: shader("linear_fragment")?,
            line: shader("line_fragment")?,
        })
    }
}

/// What light above white needs besides.
struct Light {
    uniforms: glow::Uniforms,
    map: glow::Map,
}

impl Renderer {
    /// The usual format of what is drawn into: as large as one of 8 bits, with steps a quarter as high.
    pub const TARGET: MTLPixelFormat = MTLPixelFormat::BGR10A2Unorm;
    /// The one that has room above white. It holds R'G'B' as sRGB has it, continued above 1.
    pub const BRIGHT: MTLPixelFormat = MTLPixelFormat::RGBA16Float;

    pub fn new(gpu: &Gpu) -> Result<Renderer, MediaError> {
        Self::with_target(gpu, Self::TARGET)
    }

    /// For another format than the usual one, of 8 or 10 bits.
    pub fn with_target(gpu: &Gpu, target: MTLPixelFormat) -> Result<Renderer, MediaError> {
        Ok(Renderer {
            gpu: gpu.clone(),
            normal: Shaders::new(gpu, "", target)?,
            bright: Shaders::new(gpu, "bright_", Self::BRIGHT)?,
            glow: Glow::new(gpu)?,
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
        self.draw_pushed(commands, frame, target, look, None)
    }

    /// Like [`Renderer::draw`], and exactly that without a push. Keep the frames of the push alive as well.
    pub fn draw_pushed(
        &self,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
        frame: &Frame,
        target: &ProtocolObject<dyn MTLTexture>,
        look: &Look,
        push: Option<&Push>,
    ) -> Result<(), MediaError> {
        let (w, h) = (target.width() as u32, target.height() as u32);
        let uniforms = Uniforms {
            steps: steps(target),
            ..Uniforms::new(look, frame.levels(), frame.size(), (w, h))
        };
        autoreleasepool(|_| {
            let light = self.light(commands, frame, target, look)?;
            let encoder = clear(commands, target)?;
            let push = push.map(|push| (push, [0.0; 2]));
            let drawn = self.picture(&encoder, frame, &uniforms, light.as_ref(), push);
            // Also after a failure, or Metal stops the app.
            encoder.endEncoding();
            drawn
        })
    }

    /// The picture twice, to compare: what [`Renderer::draw_pushed`] draws on the right, and on the left `before`, as macOS itself
    /// enlarges a video, with the right levels and without any setting of the picture. Both halves have the same place, the
    /// middle half of the picture, as large as always, with a thin line between them. Keep `before` alive as well.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_beside(
        &self,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
        before: &Frame,
        frame: &Frame,
        target: &ProtocolObject<dyn MTLTexture>,
        look: &Look,
        push: Option<&Push>,
    ) -> Result<(), MediaError> {
        let size = (target.width() as u32, target.height() as u32);
        let clip =
            |encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>, left: u32, width: u32| {
                encoder.setScissorRect(MTLScissorRect {
                    x: left as usize,
                    y: 0,
                    width: width as usize,
                    height: size.1 as usize,
                });
            };
        let uniforms = |frame: &Frame, look: &Look, part: Part| Uniforms {
            steps: steps(target),
            ..Uniforms::new(look, frame.levels(), frame.size(), size).moved(part.shift, size.0)
        };
        let [left, right] = halves(size.0);
        autoreleasepool(|_| {
            let light = self.light(commands, frame, target, look)?;
            let shaders = if light.is_some() {
                &self.bright
            } else {
                &self.normal
            };
            let encoder = clear(commands, target)?;
            // No window is so narrow that nothing is left of a half.
            let drawn = if left.width == 0 || right.width == 0 {
                Ok(())
            } else {
                clip(&encoder, left.left, left.width);
                encoder.setRenderPipelineState(&shaders.linear);
                let plain = uniforms(before, &look.untouched(), left);
                self.quad(&encoder, before, &plain).and_then(|()| {
                    clip(&encoder, size.0 / 2 - 1, 2);
                    encoder.setRenderPipelineState(&shaders.line);
                    let all = [0.0, 0.0, size.0 as f32, size.1 as f32];
                    let all = Uniforms {
                        place: clip_space(all, size),
                        ..plain
                    };
                    self.quad(&encoder, before, &all)?;
                    clip(&encoder, right.left, right.width);
                    let push = push.map(|push| (push, [0.0; 2]));
                    let uniforms = uniforms(frame, look, right);
                    self.picture(&encoder, frame, &uniforms, light.as_ref(), push)
                })
            };
            encoder.endEncoding();
            drawn
        })
    }

    /// Looks for the lamps in `frame`, if the target has room above white and `look` asks for it. `None` for a target without.
    fn light(
        &self,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
        frame: &Frame,
        target: &ProtocolObject<dyn MTLTexture>,
        look: &Look,
    ) -> Result<Option<Light>, MediaError> {
        if target.pixelFormat() != Self::BRIGHT {
            self.glow.rest();
            return Ok(None);
        }
        let (black, luma, chroma) = levels(look.range, frame.levels());
        let uniforms = glow::Uniforms {
            luma_gain: luma,
            luma_offset: -black * luma,
            chroma_gain: chroma,
            cap: f32::from(look.light.max(WHITE)) / f32::from(WHITE),
            taps: glow::taps(frame.size().1),
        };
        let map = if look.light > WHITE {
            self.glow.encode(commands, frame, &uniforms)?
        } else {
            self.glow.nothing()?
        };
        Ok(Some(Light { uniforms, map }))
    }

    /// With `light` for a target of [`Renderer::BRIGHT`], without for one of [`Renderer::TARGET`].
    fn picture(
        &self,
        encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
        frame: &Frame,
        uniforms: &Uniforms,
        light: Option<&Light>,
        push: Option<(&Push, [f32; 2])>,
    ) -> Result<(), MediaError> {
        let shaders = if light.is_some() {
            &self.bright
        } else {
            &self.normal
        };
        if let Some((push, back)) = push {
            let neutral = uniforms.gamma == 1.0;
            encoder.setRenderPipelineState(if neutral {
                &shaders.pushed
            } else {
                &shaders.pushed_gamma
            });
            self.push(encoder, push, uniforms, back)?;
        } else {
            encoder.setRenderPipelineState(&shaders.plain);
        }
        if let Some(Light { uniforms, map }) = light {
            let bytes = NonNull::from(uniforms).cast::<c_void>();
            // SAFETY: the shaders for this format declare `glow::Uniforms` at buffer 2, which Metal copies here, one number at
            // buffer 3 and the map at texture 6.
            unsafe {
                encoder.setFragmentBytes_length_atIndex(bytes, size_of::<glow::Uniforms>(), 2);
                encoder.setFragmentBuffer_offset_atIndex(Some(&map.white), 0, 3);
                encoder.setFragmentTexture_atIndex(Some(&map.places), 6);
            }
        }
        self.quad(encoder, frame, uniforms)
    }

    /// Draws `frame` with the pipeline that is set.
    fn quad(
        &self,
        encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
        frame: &Frame,
        uniforms: &Uniforms,
    ) -> Result<(), MediaError> {
        let (luma, chroma) = (frame.luma(&self.gpu)?, frame.chroma(&self.gpu)?);
        let size = size_of::<Uniforms>();
        let bytes = NonNull::from(uniforms).cast::<c_void>();
        // SAFETY: all shaders that need them declare `Uniforms` at buffer 0, which Metal copies here, and the fragment
        // shaders both textures. Four corners of a strip need no vertex buffer.
        unsafe {
            encoder.setVertexBytes_length_atIndex(bytes, size, 0);
            encoder.setFragmentBytes_length_atIndex(bytes, size, 0);
            encoder.setFragmentTexture_atIndex(Some(luma.metal()), 0);
            encoder.setFragmentTexture_atIndex(Some(chroma.metal()), 1);
            encoder.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::TriangleStrip, 0, 4);
        }
        Ok(())
    }

    /// Draws pieces of frames pixel for pixel, each over the ones before, and black where there are none. For the test
    /// picture, in the same pass and by the same shaders as a game. Keep the frames alive as in [`Renderer::draw`].
    pub(crate) fn draw_tiles(
        &self,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
        target: &ProtocolObject<dyn MTLTexture>,
        tiles: &[Tile],
    ) -> Result<(), MediaError> {
        let size = (target.width() as u32, target.height() as u32);
        let look = Look::from(&Settings::default());
        autoreleasepool(|_| {
            let light = match tiles.first() {
                Some(tile) => self.light(commands, tile.frame, target, &look)?,
                None => None,
            };
            let encoder = clear(commands, target)?;
            let drawn = tiles.iter().try_for_each(|tile| {
                let [left, top, w, h] = tile.clip;
                let (left, top) = (left.min(size.0), top.min(size.1));
                let clip = MTLScissorRect {
                    x: left as usize,
                    y: top as usize,
                    width: w.min(size.0 - left) as usize,
                    height: h.min(size.1 - top) as usize,
                };
                if clip.width == 0 || clip.height == 0 {
                    return Ok(());
                }
                encoder.setScissorRect(clip);
                let (w, h) = tile.frame.size();
                let (x, y) = (tile.at.0 as f32, tile.at.1 as f32);
                let uniforms = Uniforms {
                    place: clip_space([x, y, x + w as f32, y + h as f32], size),
                    steps: steps(target),
                    ..Uniforms::new(&look, tile.frame.levels(), (w, h), (w, h))
                };
                let push = tile.push.map(|lane| {
                    let push = Push {
                        old: tile.frame,
                        new: tile.frame,
                        strength: lane.strength,
                        held_ns: lane.held_ns,
                    };
                    (push, [-(lane.back as f32) / w as f32, 0.0])
                });
                let push = push.as_ref().map(|(push, back)| (push, *back));
                self.picture(&encoder, tile.frame, &uniforms, light.as_ref(), push)
            });
            encoder.endEncoding();
            drawn
        })
    }

    /// What the shader needs besides for a push. `back` is where the old picture was, seen from the new one, in shares of its
    /// size.
    fn push(
        &self,
        encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
        push: &Push,
        drawn: &Uniforms,
        back: [f32; 2],
    ) -> Result<(), MediaError> {
        let textures = [
            push.new.luma(&self.gpu)?,
            push.new.chroma(&self.gpu)?,
            push.old.luma(&self.gpu)?,
            push.old.chroma(&self.gpu)?,
        ];
        let uniforms = PushUniforms {
            luma_gain: drawn.luma_gain,
            chroma_gain: drawn.chroma_gain,
            gamma: drawn.gamma,
            gain: push.strength.gain(push.held_ns),
            cap: push.strength.cap,
            low: LOW,
            high: HIGH,
            rise: RISE,
            back,
        };
        let bytes = NonNull::from(&uniforms).cast::<c_void>();
        // SAFETY: the shader declares `PushUniforms` at buffer 1, which Metal copies here, and these four textures.
        unsafe {
            encoder.setFragmentBytes_length_atIndex(bytes, size_of::<PushUniforms>(), 1);
            for (i, texture) in textures.iter().enumerate() {
                encoder.setFragmentTexture_atIndex(Some(texture.metal()), 2 + i);
            }
        }
        Ok(())
    }
}

/// Begins to draw into a target that is black.
fn clear(
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    target: &ProtocolObject<dyn MTLTexture>,
) -> Result<Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>, MediaError> {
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
    commands
        .renderCommandEncoderWithDescriptor(&pass)
        .ok_or(MediaError::Create("render encoder"))
}

/// Where black is in the signal, and what makes luma and chroma as large as the console meant them.
fn levels(range: ColorRange, levels: Levels) -> (f32, f32, f32) {
    const WHITE: f32 = 255.0;
    const VIDEO: (f32, f32, f32) = (16.0 / WHITE, WHITE / 219.0, WHITE / 224.0);
    // Auto shows the levels that the frame arrived with. Chosen by hand, Limited means those of the console as they
    // are, and Full a console that sends all levels through a card that does not know.
    match (range, levels) {
        // 29.7 and 217.8 arrive as 30 and 218. Black has to be exactly that, or the pattern of the shader would
        // light single pixels in it.
        (ColorRange::Auto, Levels::Squeezed) => (30.0 / WHITE, WHITE / 188.0, VIDEO.2 * VIDEO.2),
        (ColorRange::Auto | ColorRange::Limited, _) => VIDEO,
        (ColorRange::Full, _) => (0.0, 1.0, WHITE / 254.0),
    }
}

impl Uniforms {
    fn new(look: &Look, levels: Levels, source: (u32, u32), target: (u32, u32)) -> Uniforms {
        let (black, luma, chroma) = self::levels(look.range, levels);
        let part = |slider: i8| f32::from(slider) / 100.0;
        let contrast = 1.0 + part(look.contrast) / 2.0;
        let brightness = part(look.brightness) / 4.0;
        let place = place(look.aspect, source, target);
        let shown = (place[2] - place[0], place[3] - place[1]);
        // What is not scaled is shown as it is.
        let (sharpness, shrink) = if shown == (source.0 as f32, source.1 as f32) {
            (0, 0.0)
        } else {
            let shrink = source.0 as f32 / shown.0.max(1.0);
            (look.sharpness.min(100), shrink.max(1.0))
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
            shrink,
            steps: 0.0,
            shift: 0.0,
        }
    }

    /// The same so many pixels further right, in a target of this width.
    fn moved(self, by: i32, width: u32) -> Uniforms {
        let shift = by as f32;
        let across = shift / width as f32 * 2.0;
        let [left, top, right, bottom] = self.place;
        Uniforms {
            place: [left + across, top, right + across, bottom],
            shift,
            ..self
        }
    }
}

/// Left, top, right and bottom of the picture in pixels of the target. Whole pixels, so its edges are sharp
/// and a picture of the right size is not resampled. Neither is one that was enlarged for this window: it has even sides, so up
/// to `NEARLY` pixels are missing or too many, and to scale it by those would blur all of it.
fn place(aspect: Aspect, source: (u32, u32), target: (u32, u32)) -> [f32; 4] {
    let [sw, sh, tw, th] = [source.0, source.1, target.0, target.1].map(f64::from);
    let scale = match aspect {
        Aspect::Fit => (tw / sw).min(th / sh),
        Aspect::Fill => (tw / sw).max(th / sh),
        Aspect::Pixel => 1.0,
    };
    let (mut w, mut h) = ((sw * scale).round(), (sh * scale).round());
    if (w - sw).abs() <= NEARLY && (h - sh).abs() <= NEARLY {
        (w, h) = (sw, sh);
    }
    let (left, top) = (((tw - w) / 2.0).floor(), ((th - h) / 2.0).floor());
    [left, top, left + w, top + h].map(|v| v as f32)
}

const NEARLY: f64 = 2.0;

fn clip_space([left, top, right, bottom]: [f32; 4], (w, h): (u32, u32)) -> [f32; 4] {
    let (w, h) = (w as f32, h as f32);
    [
        left / w * 2.0 - 1.0,
        1.0 - top / h * 2.0,
        right / w * 2.0 - 1.0,
        1.0 - bottom / h * 2.0,
    ]
}

impl Levels {
    /// How frames that arrived with these levels are shown with this setting: the share of white that becomes black, and what
    /// luma and chroma are stretched by. Two settings with the same three show the same.
    pub fn shown(self, range: ColorRange) -> (f32, f32, f32) {
        levels(range, self)
    }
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
    fn both_halves_have_the_same_place() {
        for width in [3600, 3601, 1920, 1282, 1283] {
            let [left, right] = halves(width);
            // The middle of the picture is in the middle of each half, or beside it.
            let middle = |part: Part| (width / 2) as i32 + part.shift;
            assert_eq!(middle(right) - middle(left), (width / 2) as i32);
            let of_left = middle(left) - (width / 4) as i32;
            assert!((0..=1).contains(&of_left), "{width}: {of_left}");
            // Nothing is drawn beyond them, and the line has its room.
            assert_eq!(left.left + left.width + 2 * LINE, right.left);
            assert_eq!(right.left + right.width, width);
        }
    }

    #[test]
    fn a_picture_that_was_enlarged_for_the_window_is_not_scaled() {
        // Fullscreen on the usual desktop of a MacBook Pro with 14 inches, whose pixels are those of the panel, and on the largest.
        for (width, height) in [(3024, 1701), (3600, 2025)] {
            let window = (width, height);
            for aspect in [Aspect::Fit, Aspect::Fill] {
                for (less, down) in [(0, 1), (0, -1), (2, 1), (-2, -1)] {
                    let (w, h) = (width as i32 - less, height as i32 - down);
                    let made = (w as u32, h as u32);
                    let [left, top, right, bottom] = place(aspect, made, window);
                    assert_eq!((right - left, bottom - top), (w as f32, h as f32));
                    assert_eq!((left.fract(), top.fract()), (0.0, 0.0));
                    // It covers the window but for a pixel at an edge.
                    assert!(left <= 1.0 && top <= 1.0);
                    assert!(right >= width as f32 - 1.0 && bottom >= height as f32 - 1.0);
                }
                let [left, _, right, _] = place(aspect, (width - 16, height - 9), window);
                assert_eq!(right - left, width as f32);
            }
        }
    }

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
