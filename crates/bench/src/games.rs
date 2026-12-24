//! `b30-bench games`: which settings suit which type of game. Made-up scenes stand in for the types, and generated
//! frames are scored against what the game would have drawn at that moment. The values of the presets in
//! `b30_core::settings` come from here.

use std::sync::mpsc;

use b30_core::settings::{HudProtection, MotionLimit, MotionQuality};
use b30_media::{Frame, FrameGen, FrameGenEngine, FrameGenParams, Gpu, MediaError, SyntheticScene};

use crate::framegen::measure;

const W: usize = 2560;
const H: usize = 1440;
/// Pairs in a row for one score. The one before them only gives the engine something to go by.
const PAIRS: usize = 8;
/// So far around the outline of a thing its edge can be torn.
const RING: f64 = 12.0;

/// How a type of game moves, in pixels per second at 2560x1440.
struct Game {
    name: &'static str,
    /// The scenery: a camera that turns.
    turn: (f64, f64),
    /// How much closer everything comes per second: a camera that goes forward.
    forward: f64,
    things: &'static [Thing],
}

/// Something that moves differently from the scenery.
struct Thing {
    /// From the middle of the picture.
    at: (f64, f64),
    speed: (f64, f64),
    /// Half its size.
    half: (f64, f64),
    round: bool,
}

const fn thing(at: (f64, f64), speed: (f64, f64), half: (f64, f64)) -> Thing {
    Thing {
        at,
        speed,
        half,
        round: false,
    }
}

const fn ball(at: (f64, f64), speed: (f64, f64), radius: f64) -> Thing {
    Thing {
        at,
        speed,
        half: (radius, radius),
        round: true,
    }
}

/// Cars and people.
const STREET: &[Thing] = &[
    thing((-500.0, 120.0), (420.0, 0.0), (170.0, 70.0)),
    thing((420.0, 200.0), (-300.0, 20.0), (45.0, 130.0)),
];
const PITCH: &[Thing] = &[
    thing((-620.0, -80.0), (260.0, 40.0), (28.0, 70.0)),
    thing((-150.0, 160.0), (-240.0, 0.0), (32.0, 84.0)),
    thing((380.0, -60.0), (180.0, -60.0), (28.0, 72.0)),
    ball((-200.0, -200.0), (1900.0, 500.0), 11.0),
];
const TRACK: &[Thing] = &[
    thing((-260.0, 90.0), (-120.0, 30.0), (120.0, 60.0)),
    thing((330.0, 60.0), (300.0, 40.0), (80.0, 42.0)),
];

/// With a field of view of 90 degrees, 5120 pixels per second are 180 degrees and 8530 are 300.
const GAMES: &[Game] = &[
    Game {
        name: "open world, turn 90/s",
        turn: (2560.0, 160.0),
        forward: 0.0,
        things: STREET,
    },
    Game {
        name: "open world, turn 180/s",
        turn: (5120.0, 320.0),
        forward: 0.0,
        things: STREET,
    },
    Game {
        name: "open world, turn 300/s",
        turn: (8530.0, 320.0),
        forward: 0.0,
        things: STREET,
    },
    Game {
        name: "open world, flick 525/s",
        turn: (15000.0, 320.0),
        forward: 0.0,
        things: STREET,
    },
    Game {
        name: "sport, ball over a field",
        turn: (900.0, 40.0),
        forward: 0.0,
        things: PITCH,
    },
    Game {
        name: "sport, long pass",
        turn: (4300.0, 200.0),
        forward: 0.0,
        things: PITCH,
    },
    Game {
        name: "rpg, slow pan",
        turn: (110.0, 26.0),
        forward: 0.0,
        things: &[],
    },
    Game {
        name: "rpg, walk",
        turn: (330.0, 14.0),
        forward: 0.05,
        things: STREET,
    },
    Game {
        name: "racing, straight",
        turn: (40.0, 0.0),
        forward: 1.5,
        things: TRACK,
    },
    Game {
        name: "racing, curve",
        turn: (3000.0, 0.0),
        forward: 1.2,
        things: TRACK,
    },
    Game {
        name: "racing, hairpin",
        turn: (8000.0, 0.0),
        forward: 0.6,
        things: TRACK,
    },
];

/// The scenery, twice as fine as the picture and wider, so that the camera can turn and come closer.
struct Scenery {
    w: usize,
    h: usize,
    bytes: Vec<u8>,
}

impl Scenery {
    fn new() -> Result<Scenery, MediaError> {
        let (w, h) = (2 * (W + 5600), 2 * (H + 160));
        let still = SyntheticScene::pan(w as u32, h as u32, 1, (0.0, 0.0));
        let bytes = still.frame(0.0)?.read_nv12()?;
        Ok(Scenery { w, h, bytes })
    }

    /// Brightness at a place in pixels of the picture, from the middle.
    fn luma(&self, x: f64, y: f64) -> f64 {
        let (x, y) = (2.0 * x + self.w as f64 / 2.0, 2.0 * y + self.h as f64 / 2.0);
        let taps = [(-0.5, -0.5), (0.5, -0.5), (-0.5, 0.5), (0.5, 0.5)];
        let sum: f64 = taps
            .iter()
            .map(|(dx, dy)| linear(&self.bytes, self.w, self.h, 1, x + dx, y + dy))
            .sum();
        sum / 4.0
    }

    fn chroma(&self, x: f64, y: f64, channel: usize) -> f64 {
        let (x, y) = (x + self.w as f64 / 4.0, y + self.h as f64 / 4.0);
        let plane = &self.bytes[self.w * self.h + channel..];
        linear(plane, self.w / 2, self.h / 2, 2, x, y)
    }
}

/// A sample of a plane whose values are `step` bytes apart, at a place counted from its corner.
fn linear(plane: &[u8], w: usize, h: usize, step: usize, x: f64, y: f64) -> f64 {
    let (x, y) = (
        (x - 0.5).clamp(0.0, (w - 2) as f64),
        (y - 0.5).clamp(0.0, (h - 2) as f64),
    );
    let (i, j) = (x as usize, y as usize);
    let (fx, fy) = (x - i as f64, y - j as f64);
    let at = |i: usize, j: usize| f64::from(plane[(j * w + i) * step]);
    let top = at(i, j) * (1.0 - fx) + at(i + 1, j) * fx;
    let bottom = at(i, j + 1) * (1.0 - fx) + at(i + 1, j + 1) * fx;
    top * (1.0 - fy) + bottom * fy
}

/// Text and panels that stand still, with the soft edges and the shadow that games give them.
struct Hud {
    /// The values, and how much of each pixel they cover.
    bytes: Vec<u8>,
    ink: Vec<f32>,
    shadow: Vec<f32>,
}

impl Hud {
    fn new(soft: bool) -> Result<Hud, MediaError> {
        let picture = |hud: bool, seed: u64| {
            let bare = SyntheticScene::pan(W as u32, H as u32, seed, (0.0, 0.0));
            let scene = SyntheticScene { hud, ..bare };
            scene.frame(0.0)?.read_nv12()
        };
        // Where it differs from the scenery. With three of them nothing is the same by chance.
        let mut ink = vec![0.0f32; W * H];
        let mut bytes = Vec::new();
        for seed in 1..=3 {
            bytes = picture(true, seed)?;
            for (ink, (with, without)) in
                ink.iter_mut().zip(bytes.iter().zip(picture(false, seed)?))
            {
                if *with != without {
                    *ink = 1.0;
                }
            }
        }
        let shadow = if soft {
            box_blur(&ink, 4)
                .iter()
                .map(|s| (3.0 * s).min(0.6))
                .collect()
        } else {
            vec![0.0; W * H]
        };
        if soft {
            ink = box_blur(&ink, 1);
            // Beside the text there is scenery, not text, in `bytes`.
            let sharp = bytes.clone();
            for i in (0..W * H).filter(|&i| ink[i] > 0.0 && ink[i] < 1.0) {
                let (x, y) = (i % W, i / W);
                if (1..W - 1).contains(&x) && (1..H - 1).contains(&y) {
                    let around = [
                        i - W - 1,
                        i - W,
                        i - W + 1,
                        i - 1,
                        i + 1,
                        i + W - 1,
                        i + W,
                        i + W + 1,
                    ];
                    bytes[i] = around
                        .iter()
                        .map(|&j| sharp[j])
                        .max()
                        .unwrap_or(0)
                        .max(sharp[i]);
                }
            }
        }
        Ok(Hud { bytes, ink, shadow })
    }

    fn over(&self, i: usize, below: f64) -> f64 {
        let (ink, shadow) = (f64::from(self.ink[i]), f64::from(self.shadow[i]));
        let below = below + (16.0 - below) * shadow;
        below + (f64::from(self.bytes[i]) - below) * ink
    }
}

/// The mean of the pixels up to `reach` away.
fn box_blur(from: &[f32], reach: usize) -> Vec<f32> {
    let mut out = vec![0.0; W * H];
    for y in reach..H - reach {
        for x in reach..W - reach {
            let rows =
                (y - reach..=y + reach).map(|y| &from[y * W + x - reach..=y * W + x + reach]);
            out[y * W + x] =
                rows.flatten().sum::<f32>() / ((2 * reach + 1) * (2 * reach + 1)) as f32;
        }
    }
    out
}

impl Game {
    /// The picture after so many seconds.
    fn frame(&self, scenery: &Scenery, hud: &Hud, t: f64) -> Result<Frame, MediaError> {
        let closer = (self.forward * t).exp();
        let camera = (2700.0 - self.turn.0 * t, 40.0 - self.turn.1 * t);
        let place = |x: f64, y: f64| (x / closer + camera.0, y / closer + camera.1);
        let mut bytes = vec![0u8; W * H * 3 / 2];
        let (luma, chroma) = bytes.split_at_mut(W * H);
        let bands = 16;
        std::thread::scope(|scope| {
            let luma = luma.chunks_mut(W * H / bands);
            let chroma = chroma.chunks_mut(W * H / 2 / bands);
            for (band, (luma, chroma)) in luma.zip(chroma).enumerate() {
                scope.spawn(move || {
                    let first = band * H / bands;
                    for (i, out) in luma.iter_mut().enumerate() {
                        let (px, py) = (i % W, first + i / W);
                        let (x, y) = from_middle(px as f64 + 0.5, py as f64 + 0.5);
                        let (sx, sy) = place(x, y);
                        let mut value = scenery.luma(sx, sy);
                        for (n, thing) in self.things.iter().enumerate() {
                            let (dx, dy, inside) = thing.inside(x, y, t);
                            let covered = (inside + 0.5).clamp(0.0, 1.0);
                            if covered > 0.0 {
                                let own = thing.shade(scenery, n, dx, dy);
                                value += (own - value) * covered;
                            }
                        }
                        *out = hud.over(py * W + px, value).round().clamp(16.0, 235.0) as u8;
                    }
                    for (i, out) in chroma.iter_mut().enumerate() {
                        let (px, py) = (i % W / 2, first / 2 + i / W);
                        let (x, y) = from_middle(2.0 * px as f64 + 1.0, 2.0 * py as f64 + 1.0);
                        let (sx, sy) = place(x, y);
                        let mut value = scenery.chroma(sx, sy, i % 2);
                        for thing in self.things {
                            let covered = (thing.inside(x, y, t).2 / 2.0 + 0.5).clamp(0.0, 1.0);
                            value += (150.0 - value) * covered;
                        }
                        let ink = f64::from(hud.ink[2 * py * W + 2 * px]);
                        *out = (value + (128.0 - value) * ink).round() as u8;
                    }
                });
            }
        });
        let ns = (t * 1e9).round() as u64;
        Frame::from_nv12(W as u32, H as u32, &bytes, ns, ns)
    }

    /// Where a thing's outline is near at that moment, and nothing covers it.
    fn edges(&self, hud: &Hud, t: f64) -> Vec<bool> {
        let near = |i: usize| {
            let (x, y) = from_middle((i % W) as f64 + 0.5, (i / W) as f64 + 0.5);
            let mut things = self.things.iter();
            things.any(|thing| thing.inside(x, y, t).2.abs() <= RING)
        };
        (0..W * H).map(|i| !hud.holds(i) && near(i)).collect()
    }
}

impl Hud {
    /// Whether it is HUD or its shadow, or close enough to a hard edge to be touched by it.
    fn holds(&self, i: usize) -> bool {
        self.ink[i] > 0.0 || self.shadow[i] > 0.0
    }
}

fn from_middle(x: f64, y: f64) -> (f64, f64) {
    (x - W as f64 / 2.0, y - H as f64 / 2.0)
}

impl Thing {
    /// A place as seen from its middle, and how far that is inside of its outline.
    fn inside(&self, x: f64, y: f64, t: f64) -> (f64, f64, f64) {
        let (dx, dy) = (
            x - self.at.0 - self.speed.0 * t,
            y - self.at.1 - self.speed.1 * t,
        );
        let inside = if self.round {
            self.half.0 - dx.hypot(dy)
        } else {
            (self.half.0 - dx.abs()).min(self.half.1 - dy.abs())
        };
        (dx, dy, inside)
    }

    /// Its own surface, which moves with it. A ball is plain.
    fn shade(&self, scenery: &Scenery, n: usize, dx: f64, dy: f64) -> f64 {
        if self.round {
            return 228.0;
        }
        scenery.luma(dx + 300.0 * n as f64 - 700.0, dy - 300.0) * 0.8 + 45.0
    }
}

/// How close a picture is to the true one where `counts` says so, in dB. More is better. `None` if that is nowhere.
fn psnr(made: &[u8], truth: &[u8], counts: impl Fn(usize) -> bool) -> Option<f64> {
    let off = |i: usize| f64::from(made[i]) - f64::from(truth[i]);
    let (mut sum, mut pixels) = (0.0, 0);
    for i in (0..made.len().min(truth.len())).filter(|&i| counts(i)) {
        sum += off(i) * off(i);
        pixels += 1;
    }
    (pixels > 0).then(|| 10.0 * (255.0 * 255.0 / (sum / f64::from(pixels)).max(0.01)).log10())
}

/// What is compared: the default, and one thing changed at a time. Where the default shows nothing because the motion
/// is too fast, the rest is compared without a limit.
const VARIANTS: [(&str, MotionQuality, MotionLimit, HudProtection); 5] = {
    use HudProtection::{Kuat, Normal as Hud};
    use MotionLimit::{Normal, TanpaBatas, Tinggi};
    use MotionQuality as Q;
    [
        ("default", Q::Seimbang, Normal, Hud),
        ("limit Tinggi", Q::Seimbang, Tinggi, Hud),
        ("no limit", Q::Seimbang, TanpaBatas, Hud),
        ("no limit, HUD Kuat", Q::Seimbang, TanpaBatas, Kuat),
        ("no limit, quality Tinggi", Q::Tinggi, TanpaBatas, Hud),
    ]
};

/// Scores every variant on the scenes with `only` in their name. With `soft` text has soft edges and a shadow.
pub fn pictures(only: &str, soft: bool) -> Result<(), MediaError> {
    let (gpu, scenery, hud) = (Gpu::new()?, Scenery::new()?, Hud::new(soft)?);
    println!(
        "luma PSNR in dB, mean of {PAIRS} pairs: whole picture, moving edges, HUD; pairs with a frame"
    );
    for game in GAMES.iter().filter(|game| game.name.contains(only)) {
        for fps in [30, 60] {
            let dt = 1.0 / f64::from(fps);
            let frames = (0..=PAIRS + 1)
                .map(|i| game.frame(&scenery, &hud, i as f64 * dt))
                .collect::<Result<Vec<_>, _>>()?;
            let middle = |i: usize| (i as f64 + 0.5) * dt;
            let truths = (1..=PAIRS)
                .map(|i| game.frame(&scenery, &hud, middle(i))?.read_nv12())
                .collect::<Result<Vec<_>, _>>()?;
            let speed = game.turn.0.hypot(game.turn.1) * dt;
            println!("{}, {fps} fps, {speed:.0} pixels per frame", game.name);
            let print = |name: &str, shown: &[Frame], made: usize| {
                let mut sums = [0.0; 3];
                for (i, (shown, truth)) in shown.iter().zip(&truths).enumerate() {
                    let (shown, edges) = (shown.read_nv12()?, game.edges(&hud, middle(i + 1)));
                    let (shown, truth) = (&shown[..W * H], &truth[..W * H]);
                    let scores = [
                        psnr(shown, truth, |_| true),
                        psnr(shown, truth, |i| edges[i]),
                        psnr(shown, truth, |i| hud.holds(i)),
                    ];
                    for (sum, score) in sums.iter_mut().zip(scores) {
                        *sum += score.unwrap_or(f64::NAN) / PAIRS as f64;
                    }
                }
                let [whole, edges, still] = sums;
                println!("  {name:<26} {whole:6.2} {edges:6.2} {still:6.2}   {made}");
                Ok::<_, MediaError>(())
            };
            print("repeat", &frames[1..=PAIRS], 0)?;
            for (name, quality, limit, protection) in VARIANTS {
                let mut framegen =
                    FrameGen::with_engine(&gpu, W as u32, H as u32, quality, FrameGenEngine::Own)?;
                let params = FrameGenParams {
                    limit,
                    hud: protection,
                    ..Default::default()
                };
                framegen.begin_pair(&frames[0], &frames[1], &params);
                let (mut shown, mut made) = (Vec::new(), 0);
                for real in frames[1..].windows(2) {
                    let pair = framegen.begin_pair(&real[0], &real[1], &params);
                    let (send, receive) = mpsc::channel();
                    let frame = framegen.render_then(&pair, 0.5, move |_, result| {
                        // The receiver is waiting.
                        let _ = send.send(result);
                    });
                    // Without a generated frame the app goes on showing the real one.
                    let Some(frame) = frame else {
                        shown.push(real[0].clone());
                        continue;
                    };
                    let finished = receive.recv();
                    finished.map_err(|_| MediaError::Timeout("generated frame"))??;
                    shown.push(frame);
                    made += 1;
                }
                print(name, &shown, made)?;
            }
        }
    }
    Ok(())
}

/// Times every quality and HUD protection on the scenes with `only` in their name, at game speed. On a display with
/// 120 Hz an image has to be ready one refresh after its frame came, or two with one frame in the buffer.
pub fn times(only: &str) -> Result<(), MediaError> {
    let (gpu, scenery, hud) = (Gpu::new()?, Scenery::new()?, Hud::new(true)?);
    println!(
        "ms from the later real frame to the first generated one, p50 p95 max; late with buffer 0, 1"
    );
    for game in GAMES.iter().filter(|game| game.name.contains(only)) {
        for fps in [30, 60] {
            let frames = (0..=PAIRS)
                .map(|i| game.frame(&scenery, &hud, i as f64 / f64::from(fps)))
                .collect::<Result<Vec<_>, _>>()?;
            for quality in [MotionQuality::Seimbang, MotionQuality::Tinggi] {
                for protection in [HudProtection::Normal, HudProtection::Kuat] {
                    let mut framegen = FrameGen::with_engine(
                        &gpu,
                        W as u32,
                        H as u32,
                        quality,
                        FrameGenEngine::Own,
                    )?;
                    let params = FrameGenParams {
                        limit: MotionLimit::TanpaBatas,
                        hud: protection,
                        ..Default::default()
                    };
                    let factor = 120 / fps;
                    let mut columns =
                        measure(&mut framegen, &frames, factor, &params, Some(fps), 150)?;
                    let [first, second] = [1.0, 2.0].map(|n| columns.late(n * 1000.0 / 120.0));
                    let (_, [p50, p95, max]) = columns.summary().next().unwrap_or_default();
                    let names = format!("{quality:?}, HUD {protection:?}");
                    println!(
                        "{:<26} {fps} fps  {names:<22} {p50:6.2} {p95:6.2} {max:6.2}  {first:3.0} % {second:3.0} %",
                        game.name
                    );
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn things_move_and_have_an_outline() {
        let car = thing((10.0, 0.0), (100.0, 0.0), (20.0, 5.0));
        assert_eq!(car.inside(10.0, 0.0, 0.0), (0.0, 0.0, 5.0));
        // Half a second later it is 50 pixels to the right.
        assert_eq!(car.inside(80.0, 0.0, 0.5), (20.0, 0.0, 0.0));
        assert!(car.inside(10.0, 0.0, 0.5).2 < 0.0);
        let ball = ball((0.0, 0.0), (0.0, 0.0), 5.0);
        assert_eq!(ball.inside(3.0, 4.0, 1.0).2, 0.0);
    }

    #[test]
    fn scores_count_only_what_is_asked_for() {
        let (made, truth) = ([100, 100, 0], [100, 110, 255]);
        assert_eq!(psnr(&made, &truth, |_| false), None);
        let ten_off = psnr(&made, &truth, |i| i == 1).unwrap();
        assert!((ten_off - 28.13).abs() < 0.01, "{ten_off}");
        assert!(psnr(&made, &truth, |i| i == 0).unwrap() > 60.0);
    }
}
