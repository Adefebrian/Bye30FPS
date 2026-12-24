//! A made-up game scene with known motion: the truth that generated frames are scored against.
//!
//! Every pixel is computed from the exact time, at sub-pixel positions, so a frame for a moment between
//! two others is what a real game would have drawn. It is drawn on the CPU: frames are complete when
//! they are returned, and positions keep full precision however long the scene runs.

use std::num::NonZeroUsize;

use objc2_core_video::*;

use crate::frame::{checked_size, filled_buffer};
use crate::{Frame, MediaError};

/// Luma, Cb, Cr in video range.
type Colour = [f32; 3];

const WHITE: Colour = [235.0, 128.0, 128.0];
const PANEL: Colour = [28.0, 134.0, 124.0];
const GREEN: Colour = [150.0, 80.0, 70.0];

const SMALL_DIAMETER: f64 = 12.0;
const POPUP_TEXT: &str = "MISSION COMPLETE";

/// What to draw. [`SyntheticScene::new`] is the full scene; change fields to leave parts out.
#[derive(Clone, Debug, PartialEq)]
pub struct SyntheticScene {
    pub w: u32,
    pub h: u32,
    pub seed: u64,
    /// How the background moves, in pixels per second: positive is right and down.
    pub velocity: (f64, f64),
    /// Two large objects and six of 12 pixels that move against the background and cover it.
    pub objects: bool,
    /// Text and marks that never move: two panels, plus a title and a crosshair without a panel.
    pub hud: bool,
    /// Shows a line of text over the picture, without a panel, from this time in seconds on.
    pub popup_at: Option<f64>,
}

/// A box in whole pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

impl SyntheticScene {
    /// The full scene: a textured background moving right at 600 pixels per second, objects, and HUD.
    pub fn new(w: u32, h: u32, seed: u64) -> Self {
        Self {
            w,
            h,
            seed,
            velocity: (600.0, 0.0),
            objects: true,
            hud: true,
            popup_at: None,
        }
    }

    /// Only the background, moving at `velocity` pixels per second.
    pub fn pan(w: u32, h: u32, seed: u64, velocity: (f64, f64)) -> Self {
        Self {
            velocity,
            objects: false,
            hud: false,
            ..Self::new(w, h, seed)
        }
    }

    /// The picture at `t_seconds`. Capture and arrival time are both set to `t_seconds`.
    pub fn frame(&self, t_seconds: f64) -> Result<Frame, MediaError> {
        let (w, h) = (self.w as usize, self.h as usize);
        checked_size(w, h)?;
        let objects = self.objects(t_seconds);
        let overlay = self.overlay(t_seconds);

        let mut bytes = vec![0; w * h * 3 / 2];
        let (luma, chroma) = bytes.split_at_mut(w * h);
        let workers = std::thread::available_parallelism().map_or(4, NonZeroUsize::get);
        // Work goes in pairs of rows, because one chroma row covers two luma rows.
        let pairs = (h / 2).div_ceil(workers);
        std::thread::scope(|scope| {
            let bands = luma
                .chunks_mut(pairs * 2 * w)
                .zip(chroma.chunks_mut(pairs * w));
            for (band, (luma, chroma)) in bands.enumerate() {
                let (objects, overlay) = (&objects, &overlay);
                scope.spawn(move || {
                    let mut rows = [vec![[0.0; 3]; w], vec![[0.0; 3]; w]];
                    let mut noise = vec![0.0; w];
                    let outputs = luma.chunks_exact_mut(2 * w).zip(chroma.chunks_exact_mut(w));
                    for (pair, (luma, chroma)) in outputs.enumerate() {
                        let top = (band * pairs + pair) * 2;
                        for (i, row) in rows.iter_mut().enumerate() {
                            self.background(row, &mut noise, top + i, t_seconds);
                            for object in objects {
                                object.draw(row, top + i);
                            }
                            for (rect, colour) in overlay {
                                rect.fill(row, top + i, *colour);
                            }
                        }
                        store(&rows, luma, chroma);
                    }
                });
            }
        });
        let ns = (t_seconds * 1e9).round() as u64;
        let buffer = filled_buffer(self.w, self.h, &bytes)?;
        // `store` averages four pixels per chroma sample, which puts the sample in their centre.
        // SAFETY: the keys and the value are constant strings that CoreVideo defines for each other.
        unsafe {
            for key in [
                kCVImageBufferChromaLocationTopFieldKey,
                kCVImageBufferChromaLocationBottomFieldKey,
            ] {
                let centre = kCVImageBufferChromaLocation_Center;
                buffer.set_attachment(key, centre, CVAttachmentMode::ShouldPropagate);
            }
        }
        Frame::from_pixel_buffer(buffer, ns, ns)
    }

    /// The opaque HUD panels. Nothing inside them ever changes. Empty when the HUD is off.
    pub fn hud_rects(&self) -> Vec<Rect> {
        if !self.hud {
            return Vec::new();
        }
        let s = self.scale();
        let margin = 12 * s;
        let (w, h) = (100 * s, 34 * s);
        let right = self.w.saturating_sub(margin + w);
        let bottom = self.h.saturating_sub(margin + h);
        [(margin, margin), (right, bottom)]
            .map(|(x, y)| Rect { x, y, w, h }.clip(self))
            .into()
    }

    /// The box around the popup text, whether or not it is showing.
    pub fn popup_rect(&self) -> Rect {
        let s = 2 * self.scale();
        let w = text_width(POPUP_TEXT) * s;
        Rect {
            x: self.w.saturating_sub(w) / 2,
            y: self.h * 2 / 3,
            w,
            h: 7 * s,
        }
        .clip(self)
    }

    /// Centres of the objects in pixels, large ones first. They leave one edge and return at the other,
    /// so a centre can be outside the picture. Empty when objects are off.
    pub fn object_centers(&self, t_seconds: f64) -> Vec<(f64, f64)> {
        self.objects(t_seconds)
            .iter()
            .map(|object| (object.x, object.y))
            .collect()
    }

    /// Size of one font pixel, so text covers the same part of the picture at any resolution.
    fn scale(&self) -> u32 {
        (self.h / 360).max(1)
    }

    fn salt(&self, layer: u32) -> u32 {
        let seed = self.seed as u32 ^ (self.seed >> 32) as u32;
        seed.wrapping_mul(0x9E37_79B1)
            .wrapping_add(layer.wrapping_mul(0x85EB_CA77))
    }

    /// Bricks with shaded surfaces: edges in both directions, detail at several sizes, and no two
    /// places alike.
    fn background(&self, row: &mut [Colour], noise: &mut [f32], y: usize, t: f64) {
        let x0 = 0.5 - self.velocity.0 * t;
        let y = y as f64 + 0.5 - self.velocity.1 * t;

        for (layer, channel, cell, strength) in [
            (0, 0, 97.0, 34.0),
            (1, 0, 23.0, 26.0),
            (2, 0, 7.0, 20.0),
            (3, 1, 170.0, 30.0),
            (4, 2, 210.0, 30.0),
        ] {
            noise_row(noise, x0, y, cell, self.salt(layer));
            let base = if channel == 0 { 0.0 } else { 128.0 };
            for (pixel, n) in row.iter_mut().zip(noise.iter()) {
                // The first layer of each channel replaces what the previous row left behind.
                let below = if matches!(layer, 0 | 3 | 4) {
                    base
                } else {
                    pixel[channel]
                };
                pixel[channel] = below + strength * n;
            }
        }

        const BRICK: (f64, f64) = (64.0, 40.0);
        const GAP: f64 = 2.0;
        let line = (y / BRICK.1).floor();
        let in_y = cover(y - line * BRICK.1, GAP, BRICK.1 - GAP);
        // Every other line is shifted by half a brick.
        let x0 = x0
            + if line.rem_euclid(2.0) == 1.0 {
                BRICK.0 / 2.0
            } else {
                0.0
            };
        let mut last = i64::MIN;
        let mut brick = [0.0; 3];
        for (i, pixel) in row.iter_mut().enumerate() {
            let x = x0 + i as f64;
            let column = (x / BRICK.0).floor();
            if column as i64 != last {
                last = column as i64;
                let [light, tint] = [5, 6].map(|layer| hash(last, line as i64, self.salt(layer)));
                // One in eight is a lit window.
                brick = if light > 0.875 {
                    [190.0, 100.0, 150.0]
                } else {
                    [
                        80.0 + 70.0 * light,
                        116.0 + 24.0 * tint,
                        140.0 - 24.0 * tint,
                    ]
                };
            }
            let covered = in_y * cover(x - column * BRICK.0, GAP, BRICK.0 - GAP);
            let shade = [
                40.0 + (brick[0] - 40.0) * covered,
                (brick[1] - 128.0) * covered,
                (brick[2] - 128.0) * covered,
            ];
            for (value, shade) in pixel.iter_mut().zip(shade) {
                *value += shade;
            }
        }
    }

    fn objects(&self, t: f64) -> Vec<Object> {
        if !self.objects {
            return Vec::new();
        }
        let (w, h) = (f64::from(self.w), f64::from(self.h));
        let length = self.velocity.0.hypot(self.velocity.1);
        let against = if length > 0.0 {
            (-self.velocity.0 / length, -self.velocity.1 / length)
        } else {
            (-1.0, 0.0)
        };
        let object = |x: f64, y: f64, radius: f64, speed: f64, round, textured, base, id| {
            // Wrap only when the object is fully outside, so nothing ever jumps in view.
            let margin = radius + 2.0;
            let place = |start: f64, direction: f64, size: f64| {
                (start + direction * speed * t + margin).rem_euclid(size + 2.0 * margin) - margin
            };
            Object {
                x: place(x * w, against.0, w),
                y: place(y * h, against.1, h),
                radius,
                round,
                textured,
                base,
                salt: self.salt(id),
            }
        };
        let mut objects = vec![
            object(
                0.68,
                0.42,
                h * 0.15,
                420.0,
                true,
                true,
                [165.0, 95.0, 175.0],
                10,
            ),
            object(
                0.36,
                0.66,
                h * 0.11,
                300.0,
                false,
                true,
                [95.0, 165.0, 100.0],
                11,
            ),
        ];
        for i in 0..6 {
            let (x, y) = (
                0.12 + 0.15 * f64::from(i),
                0.24 + 0.11 * f64::from((i * 5) % 6),
            );
            let base = if i % 2 == 0 {
                [225.0, 60.0, 150.0]
            } else {
                [25.0, 150.0, 120.0]
            };
            let speed = 240.0 + 60.0 * f64::from(i);
            objects.push(object(
                x,
                y,
                SMALL_DIAMETER / 2.0,
                speed,
                true,
                false,
                base,
                12 + i as u32,
            ));
        }
        objects
    }

    /// Everything that is locked to the screen, as solid boxes from back to front.
    fn overlay(&self, t: f64) -> Vec<(Rect, Colour)> {
        let mut boxes = Vec::new();
        let s = self.scale();
        if let [score, ammo] = self.hud_rects()[..] {
            boxes.extend([(score, PANEL), (ammo, PANEL)]);
            text(
                &mut boxes,
                "SCORE 048210",
                score.x + 8 * s,
                score.y + 6 * s,
                s,
            );
            text(&mut boxes, "HP", score.x + 8 * s, score.y + 20 * s, s);
            let health = Rect {
                x: score.x + 24 * s,
                y: score.y + 20 * s,
                w: 56 * s,
                h: 7 * s,
            };
            boxes.push((health, GREEN));
            text(&mut boxes, "AMMO 30/120", ammo.x + 8 * s, ammo.y + 6 * s, s);
            text(&mut boxes, "RELOAD R", ammo.x + 8 * s, ammo.y + 20 * s, s);

            let title = "BYE30FPS";
            let x = self.w.saturating_sub((text_width(title) + 12) * s);
            text(&mut boxes, title, x, 14 * s, s);
            let (x, y) = (self.w / 2, self.h / 2);
            for (dx, dy, w, h) in [(-8, 0, 6, 1), (3, 0, 6, 1), (0, -8, 1, 6), (0, 3, 1, 6)] {
                let x = x.saturating_add_signed(dx * s as i32);
                let y = y.saturating_add_signed(dy * s as i32);
                boxes.push((
                    Rect {
                        x,
                        y,
                        w: w * s,
                        h: h * s,
                    },
                    WHITE,
                ));
            }
        }
        if self.popup_at.is_some_and(|start| t >= start) {
            let popup = self.popup_rect();
            text(&mut boxes, POPUP_TEXT, popup.x, popup.y, 2 * s);
        }
        boxes
            .iter()
            .map(|(rect, colour)| (rect.clip(self), *colour))
            .collect()
    }
}

impl Rect {
    pub fn holds(&self, x: u32, y: u32) -> bool {
        (self.x..self.x + self.w).contains(&x) && (self.y..self.y + self.h).contains(&y)
    }

    fn clip(self, scene: &SyntheticScene) -> Rect {
        let (x, y) = (self.x.min(scene.w), self.y.min(scene.h));
        Rect {
            x,
            y,
            w: self.w.min(scene.w - x),
            h: self.h.min(scene.h - y),
        }
    }

    fn fill(&self, row: &mut [Colour], y: usize, colour: Colour) {
        if (self.y as usize..(self.y + self.h) as usize).contains(&y) {
            row[self.x as usize..(self.x + self.w) as usize].fill(colour);
        }
    }
}

struct Object {
    x: f64,
    y: f64,
    radius: f64,
    round: bool,
    textured: bool,
    base: Colour,
    salt: u32,
}

impl Object {
    fn draw(&self, row: &mut [Colour], y: usize) {
        let dy = y as f64 + 0.5 - self.y;
        let reach = self.radius + 1.0;
        if dy.abs() > reach {
            return;
        }
        let edge = |x: f64| x.clamp(0.0, row.len() as f64) as usize;
        let (from, to) = (edge(self.x - reach), edge((self.x + reach).ceil()));
        for (x, pixel) in row.iter_mut().enumerate().take(to).skip(from) {
            let dx = x as f64 + 0.5 - self.x;
            let covered = if self.round {
                (self.radius - dx.hypot(dy) + 0.5).clamp(0.0, 1.0) as f32
            } else {
                cover(dx, -self.radius, self.radius) * cover(dy, -self.radius, self.radius)
            };
            if covered == 0.0 {
                continue;
            }
            // The texture belongs to the object and moves with it.
            let shade = if self.textured {
                let coarse = noise(dx, dy, 31.0, self.salt);
                let fine = noise(dx, dy, 8.0, self.salt ^ 1);
                28.0 * coarse + 22.0 * fine
            } else {
                0.0
            };
            let colour = [self.base[0] + shade, self.base[1], self.base[2]];
            for (value, colour) in pixel.iter_mut().zip(colour) {
                *value += (colour - *value) * covered;
            }
        }
    }
}

/// Writes two rows of pixels as two luma rows and one chroma row, each chroma sample the average of
/// its four pixels.
fn store(rows: &[Vec<Colour>; 2], luma: &mut [u8], chroma: &mut [u8]) {
    let level = |value: f32, max: f32| value.round().clamp(16.0, max) as u8;
    for (row, out) in rows.iter().zip(luma.chunks_exact_mut(rows[0].len())) {
        for (pixel, out) in row.iter().zip(out) {
            *out = level(pixel[0], 235.0);
        }
    }
    let blocks = rows[0]
        .as_chunks::<2>()
        .0
        .iter()
        .zip(rows[1].as_chunks::<2>().0);
    for ((top, bottom), out) in blocks.zip(chroma.as_chunks_mut::<2>().0) {
        for (c, out) in out.iter_mut().enumerate() {
            let sum = top[0][c + 1] + top[1][c + 1] + bottom[0][c + 1] + bottom[1][c + 1];
            *out = level(sum / 4.0, 240.0);
        }
    }
}

/// How much of the pixel centred on `x` lies between `from` and `to`.
fn cover(x: f64, from: f64, to: f64) -> f32 {
    ((x + 0.5).min(to) - (x - 0.5).max(from)).clamp(0.0, 1.0) as f32
}

/// A fixed random number in 0..1 for a grid point.
fn hash(x: i64, y: i64, salt: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x9E37_79B1) ^ (y as u32).wrapping_mul(0xC2B2_AE3D) ^ salt;
    h = (h ^ (h >> 16)).wrapping_mul(0x85EB_CA6B);
    h = (h ^ (h >> 13)).wrapping_mul(0xC2B2_AE35);
    h ^= h >> 16;
    (h >> 8) as f32 / (1 << 24) as f32
}

/// Smooth random surface in -1..1 with features of about `cell` pixels.
fn noise(x: f64, y: f64, cell: f64, salt: u32) -> f32 {
    let mut out = [0.0];
    noise_row(&mut out, x, y, cell, salt);
    out[0]
}

/// [`noise`] for a whole row, starting at `x0` with steps of one pixel.
fn noise_row(out: &mut [f32], x0: f64, y: f64, cell: f64, salt: u32) {
    // Ease with zero slope and curvature at both ends, so grid lines do not show.
    let ease = |f: f32| f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let row = (y / cell).floor();
    let down = ease((y / cell - row) as f32);
    let at = |column: i64| {
        let (top, bottom) = (
            hash(column, row as i64, salt),
            hash(column, row as i64 + 1, salt),
        );
        (top + (bottom - top) * down) * 2.0 - 1.0
    };
    let mut last = i64::MIN;
    let (mut left, mut right) = (0.0, 0.0);
    for (i, out) in out.iter_mut().enumerate() {
        let x = (x0 + i as f64) / cell;
        let column = x.floor();
        if column as i64 != last {
            last = column as i64;
            (left, right) = (at(last), at(last + 1));
        }
        *out = left + (right - left) * ease((x - column) as f32);
    }
}

/// Width of a text in font pixels, without the gap after the last letter.
fn text_width(text: &str) -> u32 {
    (text.len() as u32 * 6).saturating_sub(1)
}

/// Adds white text as solid boxes on whole pixels, so its edges are perfectly sharp.
fn text(boxes: &mut Vec<(Rect, Colour)>, text: &str, x: u32, y: u32, scale: u32) {
    for (i, letter) in text.chars().enumerate() {
        let left = x + i as u32 * 6 * scale;
        for (line, bits) in glyph(letter).into_iter().enumerate() {
            for column in 0..5 {
                if bits & (0b10000 >> column) != 0 {
                    let (x, y) = (left + column * scale, y + line as u32 * scale);
                    boxes.push((
                        Rect {
                            x,
                            y,
                            w: scale,
                            h: scale,
                        },
                        WHITE,
                    ));
                }
            }
        }
    }
}

/// 5x7 letters, one byte per line with the leftmost pixel in bit 4. Only the letters used above.
fn glyph(letter: char) -> [u8; 7] {
    match letter {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        '/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
        _ => [0; 7],
    }
}
