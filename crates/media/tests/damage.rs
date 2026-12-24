//! Damaged pictures from the card: made here from good ones, because the card sends them when it likes.
//!
//! Two kinds. `lost` is what was seen on the user's screen: pixels are missing in the order of the lines, so all that
//! follows moves sideways, and with an odd number missing Cb and Cr change places. `blocks` is what JPEG data does
//! after losing bytes: blocks of 16 pixels move on, and the levels of all that follow are off.

use b30_media::{ChangeMeter, Frame, SyntheticScene};

/// NV12.
#[derive(Clone)]
struct Picture {
    w: usize,
    h: usize,
    bytes: Vec<u8>,
}

/// Random numbers that are the same in every run.
struct Dice(u64);

impl Dice {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % n
    }

    fn between(&mut self, from: i32, to: i32) -> i32 {
        from + self.below((to - from + 1) as usize) as i32
    }
}

/// From pixel `from` to `to`, counted along the lines, the picture is `missing` pixels ahead.
fn lost(good: &Picture, from: usize, to: usize, missing: usize) -> Picture {
    let (w, h) = (good.w, good.h);
    let mut out = good.clone();
    let to = to.min(w * h);
    for p in from..to {
        out.bytes[p] = good.bytes[(p + missing) % (w * h)];
    }
    for y in (0..h).step_by(2) {
        for x in (0..w).step_by(2) {
            let p = y * w + x;
            if p < from || p >= to {
                continue;
            }
            let there = (p + missing) % (w * h);
            let source = w * h + there / w / 2 * w + there % w / 2 * 2;
            let here = w * h + y / 2 * w + x;
            let odd = missing % 2;
            out.bytes[here] = good.bytes[source + odd];
            out.bytes[here + 1] = good.bytes[source + 1 - odd];
        }
    }
    out
}

/// From block `from` to `to` the picture is `moved` blocks ahead and its levels are off.
fn blocks(good: &Picture, from: usize, to: usize, moved: usize, off: [i32; 3]) -> Picture {
    const B: usize = 16;
    let (w, h) = (good.w, good.h);
    let (across, all) = (w / B, w / B * (h / B));
    let mut out = good.clone();
    let add = |v: u8, off: i32| (i32::from(v) + off).clamp(0, 255) as u8;
    for b in from..to.min(all) {
        let s = (b + moved) % all;
        for y in 0..B {
            let (there, here) = ((s / across * B + y) * w, (b / across * B + y) * w);
            for x in 0..B {
                out.bytes[here + b % across * B + x] =
                    add(good.bytes[there + s % across * B + x], off[0]);
            }
        }
        for y in 0..B / 2 {
            let there = w * h + (s / across * B / 2 + y) * w + s % across * B;
            let here = w * h + (b / across * B / 2 + y) * w + b % across * B;
            for x in 0..B {
                out.bytes[here + x] = add(good.bytes[there + x], off[1 + x % 2]);
            }
        }
    }
    out
}

const KINDS: [&str; 4] = ["360 lost", "few lost", "any lost", "blocks"];

/// One random piece of damage, at least 24 lines high.
fn damage(good: &Picture, kind: &str, dice: &mut Dice) -> Picture {
    let (w, h) = (good.w, good.h);
    let first = 40 + dice.below(h - 200);
    let last = first + 24 + dice.below(h - first - 24);
    let mut lose = |missing: usize| lost(good, first * w + dice.below(w), last * w, missing);
    match kind {
        "360 lost" => lose(353 + first % 17),
        "few lost" => lose(3 + first % 4 * 2),
        "any lost" => lose(40 + first * 7919 % (w - 80)),
        _ => {
            let across = w / 16;
            let from = first / 16 * across + dice.below(across);
            let off = [0; 3].map(|_| dice.between(8, 40) * (1 - 2 * dice.between(0, 1)));
            blocks(
                good,
                from,
                last / 16 * across,
                3 + dice.below(across - 6),
                off,
            )
        }
    }
}

/// The first `y` lines of `a`, and the rest of `b`.
fn split(a: &Picture, b: &Picture, y: usize) -> Picture {
    let (w, h, y) = (a.w, a.h, y / 2 * 2);
    let mut out = a.clone();
    out.bytes[y * w..w * h].copy_from_slice(&b.bytes[y * w..w * h]);
    let chroma = w * h + y / 2 * w;
    out.bytes[chroma..].copy_from_slice(&b.bytes[chroma..]);
    out
}

fn frame(picture: &Picture) -> Frame {
    let (w, h) = (picture.w as u32, picture.h as u32);
    Frame::from_nv12(w, h, &picture.bytes, 0, 0).unwrap()
}

/// With the noise of a card.
fn noisy(picture: &Picture, dice: &mut Dice) -> Picture {
    let mut out = picture.clone();
    for bytes in out.bytes.chunks_mut(20) {
        let bits = dice.below(1 << 40);
        for (i, byte) in bytes.iter_mut().enumerate() {
            *byte = byte.saturating_add_signed((bits >> (2 * i) & 3) as i8 - 1);
        }
    }
    out
}

/// Whether `now` is taken for damaged after `before`.
fn is_damaged(before: &Picture, now: &Picture) -> bool {
    let mut meter = ChangeMeter::new(60);
    assert!(!meter.measure(&frame(before)).unwrap().damaged);
    meter.measure(&frame(now)).unwrap().damaged
}

/// A game scene that was made up, at a time in seconds.
fn scene((w, h): (usize, usize), seed: u64, t: f64) -> Picture {
    let scene = SyntheticScene::new(w as u32, h as u32, seed);
    Picture {
        w,
        h,
        bytes: scene.frame(t).unwrap().read_nv12().unwrap(),
    }
}

const SIZES: [(usize, usize); 3] = [(1920, 1080), (2560, 1440), (3840, 2160)];

/// Lines `from` to `to` changed, by plane: 0 for luma, 1 for Cb, 2 for Cr.
fn lines(good: &Picture, from: usize, to: usize, change: impl Fn(usize, u8) -> u8) -> Picture {
    let mut out = good.clone();
    let (w, h) = (good.w, good.h);
    for v in &mut out.bytes[from * w..to * w] {
        *v = change(0, *v);
    }
    for (i, v) in out.bytes[w * h + from / 2 * w..w * h + to / 2 * w]
        .iter_mut()
        .enumerate()
    {
        *v = change(1 + i % 2, *v);
    }
    out
}

/// Everything that games and menus do from one picture to the next and that has edges across the picture.
fn changes(size: (usize, usize), seed: u64) -> Vec<(&'static str, Picture)> {
    let (w, h) = size;
    let (good, other) = (scene(size, seed, 1.0), scene(size, seed + 100, 4.0));
    let toward = |v: u8, to: u8, share: u32| {
        ((u32::from(v) * (8 - share) + u32::from(to) * share) / 8) as u8
    };
    let black = |plane: usize| if plane == 0 { 16 } else { 128 };
    let bar = h / 8 / 2 * 2;
    let band = (h / 3 / 2 * 2, h / 2 / 2 * 2);
    let mut popup = SyntheticScene::new(w as u32, h as u32, seed);
    popup.popup_at = Some(0.0);
    let popup = popup.frame(1.0).unwrap().read_nv12().unwrap();

    let letterbox = lines(&good, 0, bar, |p, _| black(p));
    let letterbox = lines(&letterbox, h - bar, h, |p, _| black(p));
    let mut menu = lines(&good, 0, h, |p, v| toward(v, black(p), 4));
    let mut stripes = good.clone();
    let mut scrolled = good.clone();
    for y in 0..h {
        let (from, to) = (w / 4 + y * w, w * 3 / 4 + y * w);
        if (h / 5..h * 4 / 5).contains(&y) {
            menu.bytes[from..to].fill(if y / 60 % 2 == 0 { 60 } else { 180 });
        }
        if y > h / 2 {
            // Like a blind, a stair or a fence.
            let shade = [40, 90, 170, 120][y / 24 % 4];
            stripes.bytes[y * w..(y + 1) * w]
                .iter_mut()
                .for_each(|v| *v = toward(*v, shade, 6));
        }
        let there = (y + 48).min(h - 1) * w;
        scrolled.bytes[y * w..(y + 1) * w].copy_from_slice(&good.bytes[there..there + w]);
    }
    let mut two_players = split(&good, &other, h / 2);
    // The second one's picture begins at its own top.
    for (from, to, count) in [
        (0, h / 2 * w, h / 2 * w),
        (w * h, w * h + h / 4 * w, h / 4 * w),
    ] {
        two_players.bytes[to..to + count].copy_from_slice(&other.bytes[from..from + count]);
    }
    vec![
        ("the next frame", scene(size, seed, 1.0 + 1.0 / 60.0)),
        ("a cut", other.clone()),
        ("a cut to black", lines(&good, 0, h, |p, _| black(p))),
        (
            "a flash",
            lines(&good, 0, h, |p, v| {
                toward(v, if p == 0 { 235 } else { 128 }, 6)
            }),
        ),
        ("darker", lines(&good, 0, h, |p, v| toward(v, black(p), 5))),
        (
            "a darker band",
            lines(&good, band.0, band.1, |p, v| toward(v, black(p), 5)),
        ),
        (
            "a grey band",
            lines(&good, band.0, band.1, |p, v| if p == 0 { v } else { 128 }),
        ),
        (
            "a bar in one colour",
            lines(&good, h - 2 * bar, h - bar, |p, _| [70, 90, 180][p]),
        ),
        ("letterbox", letterbox),
        ("a menu", menu),
        ("subtitles", Picture { w, h, bytes: popup }),
        ("horizontal lines", stripes),
        ("a list that scrolls", scrolled),
        ("split screen", two_players),
        ("half of a cut", split(&good, &other, band.0)),
    ]
}

/// The hit rate on made-up scenes in motion, of each kind of damage. On 48 real pictures of a game, sent by the card in
/// 4K, 2K and 1080p, it was 189, 185, 191 and 148 of 192. These scenes are harder: they are walls of bricks, and damage
/// that begins at a row of mortar is not told from it.
#[test]
fn damage_is_found() {
    let mut dice = Dice(1);
    let mut found = [0; KINDS.len()];
    let mut tries = 0;
    for size in SIZES {
        for seed in 1..=4 {
            let before = scene(size, seed, 1.0);
            let now = scene(size, seed, 1.0 + 1.0 / 60.0);
            tries += 3;
            for (kind, found) in KINDS.iter().zip(&mut found) {
                for _ in 0..3 {
                    let bad = damage(&now, kind, &mut dice);
                    let hit = is_damaged(&before, &bad);
                    *found += usize::from(hit);
                }
            }
        }
    }
    println!("found of {tries}: {KINDS:?} {found:?}");
    let [seen @ .., blocks] = found;
    for kind in seen {
        assert!(kind * 10 >= tries * 8, "{found:?} of {tries}");
    }
    assert!(blocks * 10 >= tries * 6, "{found:?} of {tries}");
}

#[test]
fn nothing_else_is_taken_for_damaged() {
    let mut wrong = Vec::new();
    let mut tries = 0;
    for size in SIZES {
        for seed in 1..=4 {
            let good = scene(size, seed, 1.0);
            for (what, next) in changes(size, seed) {
                // And back again.
                for (before, now) in [(&good, &next), (&next, &good)] {
                    tries += 1;
                    if is_damaged(before, now) {
                        wrong.push((what, size, seed));
                    }
                }
            }
        }
    }
    println!("{} of {tries}", wrong.len());
    assert!(wrong.is_empty(), "{wrong:?}");
}

/// What is known about each frame of a clip, from a meter that was told nothing before.
fn measure(clip: &[&Picture]) -> Vec<b30_media::FrameSample> {
    let mut meter = ChangeMeter::new(60);
    let clip = clip.iter().map(|p| meter.measure(&frame(p)).unwrap());
    clip.collect()
}

#[test]
fn the_last_good_picture_stays_for_three_damaged_ones() {
    let size = SIZES[0];
    let good = |i: usize| scene(size, 1, 1.0 + i as f64 / 60.0);
    let bad = |i: usize| lost(&good(i), (200 + i * 60) * size.0, 900 * size.0, 360);
    let clip = [
        good(0),
        good(1),
        bad(2),
        good(3),
        bad(4),
        bad(5),
        bad(6),
        bad(7),
        bad(8),
        good(9),
        bad(10),
        good(11),
    ];
    let samples = measure(&clip.each_ref());
    let damaged = [2, 4, 5, 6, 7, 8, 10];
    let held = [2, 4, 5, 6, 10];
    for (i, sample) in samples.iter().enumerate() {
        assert_eq!(sample.damaged, damaged.contains(&i), "{i}");
        assert_eq!(sample.held, held.contains(&i), "{i}");
    }
    // To the frames that are handed on, those that are not never were there.
    let changes = |clip: &[&Picture]| -> Vec<_> {
        let samples = measure(clip).into_iter().filter(|s| !s.held);
        samples.map(|s| s.change).collect()
    };
    let [a, b, bad, c, ..] = &clip;
    assert_eq!(changes(&[a, b, bad, c]), changes(&[a, b, c]));
}

/// Damage comes and goes. What is there again and again belongs to the game, whatever it looks like.
#[test]
fn a_picture_that_stays_is_good() {
    let good = scene(SIZES[0], 1, 1.0);
    let odd = lost(&good, 300 * good.w, 900 * good.w, 360);
    let samples = measure(&[&good, &odd, &odd, &odd, &odd, &odd, &odd, &good]);
    let which = |f: fn(&b30_media::FrameSample) -> bool| -> Vec<usize> {
        let all = samples.iter().enumerate();
        all.filter(|(_, s)| f(s)).map(|(i, _)| i).collect()
    };
    assert_eq!(which(|s| s.damaged), [1, 2, 3, 4]);
    assert_eq!(which(|s| s.held), [1, 2, 3]);
}

/// Measures the detector on pictures that are not in the repository: files in NV12 whose names end in `-WxH.nv12` in
/// the folder B30_PICTURES. Those that follow each other are taken for a clip.
/// `cargo test -p b30-media --test damage real -- --ignored --nocapture`
#[test]
#[ignore = "needs a folder of pictures"]
fn real_pictures() {
    let folder = std::env::var("B30_PICTURES").unwrap();
    let files = std::fs::read_dir(folder).unwrap();
    let mut files: Vec<_> = files.map(|f| f.unwrap().path()).collect();
    files.sort();
    let read = |file: &std::path::Path| {
        let name = file.file_stem().unwrap().to_string_lossy().into_owned();
        let (w, h) = name.rsplit('-').next().unwrap().split_once('x').unwrap();
        Picture {
            w: w.parse().unwrap(),
            h: h.parse().unwrap(),
            bytes: std::fs::read(file).unwrap(),
        }
    };
    let mut dice = Dice(7);
    let (mut wrong, mut hard, mut tries) = (0, 0, 0);
    let mut found = [0; KINDS.len()];
    let mut meter = ChangeMeter::new(60);
    for (i, file) in files.iter().enumerate() {
        let now = read(file);
        println!("  good {}", file.display());
        wrong += usize::from(meter.measure(&frame(&now)).unwrap().damaged);
        let before = noisy(&now, &mut dice);
        for (kind, found) in KINDS.iter().zip(&mut found) {
            for _ in 0..4 {
                println!("  {kind}");
                let hit = is_damaged(&before, &damage(&now, kind, &mut dice));
                println!("    hit {hit}");
                *found += usize::from(hit);
            }
        }
        // Another scene in a part of the picture, which is the hardest edge there is.
        let other = read(&files[(i + files.len() / 2) % files.len()]);
        for k in 0..6 {
            let y = 40 + dice.below(now.h - 280);
            let next = match k % 3 {
                0 => split(&now, &other, y),
                1 => split(&other, &now, y),
                _ => split(&split(&now, &other, y), &now, y + 200),
            };
            println!("  hard");
            hard += usize::from(is_damaged(&now, &next));
        }
        tries += 4;
    }
    println!("== found of {tries}: {KINDS:?} {found:?}");
    println!(
        "== good ones taken for damaged: {wrong} of {}, with an edge {hard} of {}",
        files.len(),
        files.len() * 6
    );
}
