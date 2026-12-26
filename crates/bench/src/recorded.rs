//! Generated images against frames recorded from a real game. The frames belong to whoever played, so they are never
//! part of the repository: the command gets the folder.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

use b30_core::settings::{MotionLimit, MotionQuality};
use b30_media::{
    AppleWay, Frame, FrameGen, FrameGenEngine, FrameGenParams, Gpu, MediaError, Pair, Started,
    UpscaleEngine, Upscaled, Upscaler, Verdict, psnr_luma,
};

use crate::memory::Memory;

/// Frames that came further apart than this are not neighbours, in microseconds.
const NEIGHBOURS: u64 = 52_000;
/// How often a burst is played back and forth before its warm pictures.
const WARM: usize = 2;
/// Loading Apple's engine for a size that this Mac has never seen takes up to 9 seconds.
const PATIENCE: Duration = Duration::from_secs(20);

pub struct Options {
    folder: PathBuf,
    images: u32,
    engine: FrameGenEngine,
    /// Only the motion is Apple's.
    carried: bool,
    /// Instead of choosing by the images that are wanted.
    way: Option<AppleWay>,
    out: Option<PathBuf>,
    /// How wide Apple's image is at most, with the detail of the real frames on top of it.
    base: Option<u32>,
    /// Only the image in the middle is Apple's, and the others are moved real frames.
    carries_beside: bool,
    /// The real frames are enlarged to this size by this engine, and give the images their detail.
    enlarged: Option<(u32, u32)>,
    by: UpscaleEngine,
    /// Or they are read from this folder, where they have the same times in their names.
    large: Option<PathBuf>,
    /// Frames per second of the game. The recorded ones had 30, and played faster they stay as far apart as they are.
    fps: u32,
}

impl Options {
    pub fn parse(args: &[&str]) -> Result<Options, String> {
        let [folder, rest @ ..] = args else {
            return Err("recorded needs a folder".to_owned());
        };
        let mut options = Options {
            folder: folder.into(),
            images: 3,
            engine: FrameGenEngine::best(),
            carried: false,
            way: None,
            out: None,
            base: None,
            carries_beside: false,
            enlarged: None,
            by: UpscaleEngine::Neural,
            large: None,
            fps: 30,
        };
        for option in rest.chunks(2) {
            match option {
                ["--images", count] => {
                    options.images = count
                        .parse()
                        .ok()
                        .filter(|count| (1..=7).contains(count))
                        .ok_or_else(|| format!("{count} is not 1 to 7"))?;
                }
                ["--engine", "apple"] => options.engine = FrameGenEngine::Apple,
                ["--engine", "carry"] => {
                    options.engine = FrameGenEngine::Apple;
                    options.carried = true;
                }
                ["--engine", "own"] => options.engine = FrameGenEngine::Own,
                ["--fps", fps @ ("30" | "60")] => options.fps = fps.parse().unwrap_or(30),
                ["--way", "quick"] => options.way = Some(AppleWay::Quick),
                ["--way", "conversion"] => options.way = Some(AppleWay::Conversion),
                ["--base", width] => options.base = width.parse().ok(),
                ["--based", "all"] => options.carries_beside = false,
                ["--based", "middle"] => options.carries_beside = true,
                ["--enlarge", size] => {
                    let size = size.split_once('x');
                    options.enlarged =
                        size.and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)));
                }
                ["--enlarged", folder] => options.large = Some(folder.into()),
                ["--by", "neural"] => options.by = UpscaleEngine::Neural,
                ["--by", "fast"] => options.by = UpscaleEngine::Fast,
                ["--out", folder] => options.out = Some(folder.into()),
                other => return Err(format!("unknown option {}", other.join(" "))),
            }
        }
        Ok(options)
    }

    fn frame(&self) -> Duration {
        Duration::from_secs(1) / self.fps
    }

    /// When the `k`th of the images is, between the two frames.
    fn phase(&self, k: u32) -> f32 {
        k as f32 / (self.images + 1) as f32
    }
}

struct Recorded {
    /// When it came, in microseconds.
    at: u64,
    frame: Frame,
    /// At the size of the images, if that is another one.
    enlarged: Option<Frame>,
}

impl Recorded {
    /// As it is shown.
    fn shown(&self) -> &Frame {
        self.enlarged.as_ref().unwrap_or(&self.frame)
    }
}

/// Enlarges real frames while the generator already works on them.
struct Enlarger {
    upscaler: Upscaler,
}

/// In the middle both engines are closest to the original.
const SHARPNESS: u8 = 50;

impl Enlarger {
    fn start(&mut self, frame: &Frame) -> Receiver<Result<Upscaled, MediaError>> {
        loop {
            let (send, receive) = channel();
            let started = self.upscaler.upscale(frame, SHARPNESS, move |result| {
                _ = send.send(result);
            });
            if !matches!(started, Started::Busy) {
                return receive;
            }
            std::thread::sleep(Duration::from_micros(200));
        }
    }
}

fn enlarged(waiting: &Receiver<Result<Upscaled, MediaError>>) -> Result<Upscaled, MediaError> {
    let none = |_| MediaError::Create("enlarged frame");
    waiting.recv().map_err(none)?
}

pub fn run(options: &Options) -> Result<(), MediaError> {
    let pace = 30.0 / f64::from(options.fps);
    let mut frames = read(&options.folder, pace)?;
    let Some(first) = frames.first() else {
        println!("no frames named real-TIME-...-WxH.nv12 in this folder");
        return Ok(());
    };
    let (w, h) = first.frame.size();
    let gpu = Gpu::new()?;
    let mut enlarger = None;
    if let Some(size) = options.enlarged {
        let upscaler = Upscaler::new(&gpu, options.by, (w, h), size)?;
        let mut new = Enlarger { upscaler };
        for one in &mut frames {
            one.enlarged = Some(enlarged(&new.start(&one.frame))?.frame);
        }
        for one in &frames {
            save(options, &format!("real-{}-0", one.at), one.shown())?;
        }
        enlarger = Some(new);
    }
    let mut size = options.enlarged;
    if let Some(folder) = &options.large {
        let large = read(folder, pace)?;
        for one in &mut frames {
            let same = large.iter().find(|large| large.at == one.at);
            one.enlarged = same.map(|large| large.frame.clone());
            if one.enlarged.is_none() {
                println!("no enlarged frame of {}", one.at);
                return Ok(());
            }
        }
        size = large.first().map(|large| large.frame.size());
    }
    println!("before: {:.0} MB", footprint());
    let started = Instant::now();
    let quality = MotionQuality::Seimbang;
    let mut generator = FrameGen::with_engine(&gpu, w, h, quality, options.engine)?;
    if options.carried {
        generator.only_carried()?;
    }
    if let Some(base) = options.base {
        generator.only_base(size.unwrap_or((w, h)), base)?;
    } else if let Some(size) = size {
        generator.enlarge_to(size)?;
    }
    if options.carries_beside {
        generator.carry_beside();
    }
    if let Some(way) = options.way {
        generator.only_way(way)?;
    }
    let made = started.elapsed();
    let params = FrameGenParams {
        limit: MotionLimit::TanpaBatas,
        ..FrameGenParams::default()
    };
    let played: Vec<Frame> = frames.iter().map(|one| one.frame.clone()).collect();
    wait_for(&mut generator, &played, &params)?;
    println!(
        "{w}x{h}, {:?}: made in {:.0} ms, first pair after {:.0} ms, {:.0} MB",
        options.engine,
        ms(made),
        ms(started.elapsed()),
        footprint()
    );
    leave_out(&gpu, &mut generator, &frames, &params, options)?;
    if options.out.is_some() {
        pictures(&mut generator, &frames, &params, options, 0)?;
        pictures(&mut generator, &frames, &params, options, WARM)?;
    }
    paced(
        &gpu,
        &mut generator,
        enlarger.as_mut(),
        &frames,
        &params,
        options,
    )
}

/// A pair whose real frames are already as large as the images.
fn begun(generator: &mut FrameGen, a: &Recorded, b: &Recorded, params: &FrameGenParams) -> Pair {
    let mut pair = generator.begin_pair(&a.frame, &b.frame, params);
    if let (Some(a), Some(b)) = (&a.enlarged, &b.enlarged) {
        pair.enlarge([a.clone(), b.clone()]);
    }
    pair
}

/// Returns when the engine of a generator is loaded.
pub fn wait_for(
    generator: &mut FrameGen,
    frames: &[Frame],
    params: &FrameGenParams,
) -> Result<(), MediaError> {
    let started = Instant::now();
    let [.., a, b] = frames else {
        return Err(MediaError::Create(
            "pair of frames: fewer than two in the folder",
        ));
    };
    while generator.begin_pair(a, b, params).verdict() == &Verdict::Loading {
        if started.elapsed() > PATIENCE {
            return Err(MediaError::Timeout("frame generation"));
        }
        std::thread::sleep(Duration::from_millis(33));
    }
    Ok(())
}

/// Makes every middle frame of three from the other two.
fn leave_out(
    gpu: &Gpu,
    generator: &mut FrameGen,
    frames: &[Recorded],
    params: &FrameGenParams,
    options: &Options,
) -> Result<(), MediaError> {
    println!("left-out frame, luma: generated, mix of both, nearest");
    let mut sums = [0.0; 3];
    let mut count = 0;
    for (i, three) in frames.windows(3).enumerate() {
        if !neighbours(three) {
            continue;
        }
        let mut pair = begun(generator, &three[0], &three[2], params);
        if pair.verdict() == &Verdict::PartCut {
            // The first pair of a scene gets no images.
            pair = begun(generator, &three[0], &three[2], params);
        }
        let [a, truth, b] = [0, 1, 2].map(|k| three[k].shown());
        let Some((image, _)) = finished(generator, &pair, 0.5) else {
            println!("  {:2}: none, {:?}", i + 1, pair.verdict());
            continue;
        };
        let scores = [
            psnr_luma(&image, truth)?,
            psnr_luma(&mix(a, b)?, truth)?,
            psnr_luma(a, truth)?,
        ];
        println!(
            "  {:2}: {:.2} dB, {:.2}, {:.2}",
            i + 1,
            scores[0],
            scores[1],
            scores[2]
        );
        for (sum, score) in sums.iter_mut().zip(scores) {
            *sum += score;
        }
        count += 1;
        save(options, &format!("left{:02}-0", i + 1), &image)?;
    }
    let [made, mixed, nearest] = sums.map(|sum| sum / f64::from(count.max(1)));
    println!("mean of {count}: {made:.2} dB, {mixed:.2}, {nearest:.2}");
    gpu.flush_textures();
    Ok(())
}

/// All images between neighbours, for the eye. A burst begins like a scene after a cut, or after it was played back and forth some
/// times, as if the player had been there for a while.
fn pictures(
    generator: &mut FrameGen,
    frames: &[Recorded],
    params: &FrameGenParams,
    options: &Options,
    before: usize,
) -> Result<(), MediaError> {
    let name = if before == 0 { "pair" } else { "warm" };
    let mut count = 0;
    for burst in frames.chunk_by(|a, b| b.at - a.at < NEIGHBOURS) {
        let there = burst.windows(2).map(|two| [&two[0], &two[1]]);
        let back = burst.windows(2).rev().map(|two| [&two[1], &two[0]]);
        for _ in 0..before {
            for [a, b] in there.clone().chain(back.clone()) {
                let pair = begun(generator, a, b, params);
                finished(generator, &pair, 0.5);
            }
        }
        for [a, b] in there {
            let pair = begun(generator, a, b, params);
            for k in 1..=options.images {
                let phase = options.phase(k);
                let image = finished(generator, &pair, phase).map(|(image, _)| image);
                if image.is_none() {
                    println!("{name}{count:02}: no image, {:?}", pair.verdict());
                }
                // What the screen shows then.
                let nearer = if phase > 0.5 { b } else { a };
                let shown = image.unwrap_or_else(|| nearer.shown().clone());
                save(options, &format!("{name}{count:02}-{k}"), &shown)?;
            }
            count += 1;
        }
    }
    Ok(())
}

/// As in play: a pair every 33.3 ms, each beginning with the frame that the last one ended with. The few recorded
/// frames are played forwards and backwards, one burst for two seconds, then the next.
fn paced(
    gpu: &Gpu,
    generator: &mut FrameGen,
    mut enlarger: Option<&mut Enlarger>,
    frames: &[Recorded],
    params: &FrameGenParams,
    options: &Options,
) -> Result<(), MediaError> {
    const PAIRS: usize = 60;
    /// The GPU raises its clock during these, and the first one after a jump costs more by itself.
    const WARM_UP: usize = 10;
    let images = options.images as usize;
    let mut names: Vec<String> = (1..=images).map(|k| format!("image {k} ready")).collect();
    // Pairs line up here, which the app does not let them do. So a slow stretch counts many times in the images above, but
    // not in what a pair takes by itself.
    let parts = [
        "pair by itself",
        "copy",
        "both ready",
        "wait for motion",
        "first conversion",
        "enlarged ready",
        "on neural engine",
    ];
    names.extend(parts.map(str::to_owned));
    let mut times = vec![Vec::new(); names.len()];
    let mut jumps = Vec::new();
    let mut late = 0;
    let mut quick = 0;
    let mut most = 0.0f64;
    let (mut busy, mut on_gpu) = (Duration::ZERO, Duration::ZERO);
    let bursts = frames.chunk_by(|a, b| b.at - a.at < NEIGHBOURS);
    for burst in bursts.filter(|burst| burst.len() > 2) {
        let mut next = Instant::now();
        let turn = 2 * (burst.len() - 1);
        let at = |i: usize| (i % turn).min(turn - i % turn);
        for i in 0..PAIRS {
            next += options.frame();
            if let Some(rest) = next.checked_duration_since(Instant::now()) {
                std::thread::sleep(rest);
            }
            // Waiting for the pair before counts, too.
            let started = Instant::now();
            let begun = next.min(started);
            let [a, b] = [i, i + 1].map(|i| &burst[at(i)]);
            // The one before was enlarged with its own pair.
            let waiting = enlarger.as_mut().map(|enlarger| enlarger.start(&b.frame));
            let mut pair = generator.begin_pair(&a.frame, &b.frame, params);
            let both = begun.elapsed();
            let (mut large, mut on_engine) = (Duration::ZERO, Duration::ZERO);
            if let (Some(waiting), Some(a)) = (&waiting, &a.enlarged) {
                let b = enlarged(waiting)?;
                (large, on_engine) = (begun.elapsed(), b.neural);
                pair.enlarge([a.clone(), b.frame]);
            } else if let (Some(a), Some(b)) = (&a.enlarged, &b.enlarged) {
                pair.enlarge([a.clone(), b.clone()]);
            }
            let mut done = Vec::new();
            let mut first = Duration::ZERO;
            let mut alone = Duration::ZERO;
            // One after the other without waiting for any of them, like the app.
            let mut waiting = Vec::new();
            for k in 1..=options.images {
                waiting.extend(started_image(generator, &pair, options.phase(k)));
                first = first.max(pair.timings().apple.image);
            }
            for image in waiting {
                let Some((_, at)) = finished_image(&image) else {
                    break;
                };
                done.push(at - begun);
                alone = at - started;
            }
            most = most.max(footprint());
            let Some(last) = done.last() else {
                continue;
            };
            if i == 0 {
                jumps.push(format!("{:.1}", ms(*last)));
            }
            if i < WARM_UP {
                busy = gpu.busy();
                continue;
            }
            on_gpu += gpu
                .busy()
                .saturating_sub(std::mem::replace(&mut busy, gpu.busy()));
            late += u32::from(*last > options.frame());
            quick += u32::from(pair.timings().apple.way == AppleWay::Quick);
            for (times, done) in times.iter_mut().zip(&done) {
                times.push(*done);
            }
            let timings = pair.timings();
            let parts = [
                alone,
                timings.apple.copy,
                both,
                timings.apple.motion,
                first,
                large,
                on_engine,
            ];
            for (times, part) in times[images..].iter_mut().zip(parts) {
                times.push(part);
            }
        }
    }
    println!(
        "a pair every {:.1} ms, {images} images each, in ms:",
        ms(options.frame())
    );
    for (name, times) in names.iter().zip(&mut times) {
        times.sort_unstable();
        if let Some(last) = times.last() {
            let at = |share: usize| ms(times[times.len() * share / 100]);
            let (half, most, last) = (at(50), at(95), ms(*last));
            println!("  {name:16} p50 {half:5.1}, p95 {most:5.1}, worst {last:5.1}");
        }
    }
    println!(
        "  first pair of each burst, all images: {}",
        jumps.join(", ")
    );
    let count = times[0].len();
    println!(
        "  {late} of {count} pairs took longer than a frame, {quick} by the quick engine; at most {most:.0} MB"
    );
    println!(
        "  the GPU worked {:.2} ms for each pair",
        ms(on_gpu) / count.max(1) as f64
    );
    Ok(())
}

/// An image that the GPU may still be at work on, and when it was complete.
type Coming = Receiver<(Frame, Instant, Result<Duration, MediaError>)>;

fn started_image(generator: &mut FrameGen, pair: &Pair, phase: f32) -> Option<Coming> {
    let (send, receive) = channel();
    generator.render_then(pair, phase, move |frame, result| {
        _ = send.send((frame, Instant::now(), result));
    })?;
    Some(receive)
}

/// The image when it is complete, and when that was.
pub fn finished(generator: &mut FrameGen, pair: &Pair, phase: f32) -> Option<(Frame, Instant)> {
    finished_image(&started_image(generator, pair, phase)?)
}

fn finished_image(coming: &Coming) -> Option<(Frame, Instant)> {
    let (frame, at, result) = coming.recv().ok()?;
    if let Err(error) = result {
        println!("  {error}");
        return None;
    }
    Some((frame, at))
}

fn neighbours(frames: &[Recorded]) -> bool {
    frames
        .windows(2)
        .all(|two| two[1].at - two[0].at < NEIGHBOURS)
}

fn mix(a: &Frame, b: &Frame) -> Result<Frame, MediaError> {
    let (w, h) = a.size();
    let halves = a.read_nv12()?.into_iter().zip(b.read_nv12()?);
    let bytes: Vec<u8> = halves.map(|(a, b)| a.midpoint(b)).collect();
    Frame::from_nv12(w, h, &bytes, 0, 0)
}

/// The longest row of neighbours in a folder.
pub fn burst(folder: &Path) -> Result<Vec<Frame>, MediaError> {
    let frames = read(folder, 1.0)?;
    let bursts = frames.chunk_by(|a, b| b.at - a.at < NEIGHBOURS);
    let longest = bursts.max_by_key(|burst| burst.len()).unwrap_or(&[]);
    Ok(longest.iter().map(|one| one.frame.clone()).collect())
}

/// Frames are called `real-<arrival in microseconds>-<anything>-WxH.nv12`.
fn read(folder: &Path, pace: f64) -> Result<Vec<Recorded>, MediaError> {
    let failed = |error: std::io::Error| MediaError::Capture(error.to_string());
    let mut files = Vec::new();
    for entry in std::fs::read_dir(folder).map_err(failed)? {
        let path = entry.map_err(failed)?.path();
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        let parts: Vec<&str> = name.trim_end_matches(".nv12").split('-').collect();
        let (Some(&"real"), Some(at), Some(size)) = (parts.first(), parts.get(1), parts.last())
        else {
            continue;
        };
        let size = size.split_once('x');
        let size = size.and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)));
        if let (Ok(at), Some(size)) = (at.parse::<u64>(), size) {
            files.push((at, size, path));
        }
    }
    files.sort();
    let frame = |(at, (w, h), path): (u64, (u32, u32), PathBuf)| {
        let bytes = std::fs::read(path).map_err(failed)?;
        let pts = (at as f64 * pace) as u64 * 1000;
        let frame = Frame::from_nv12(w, h, &bytes, pts, pts)?;
        Ok(Recorded {
            at,
            frame,
            enlarged: None,
        })
    };
    files.into_iter().map(frame).collect()
}

fn save(options: &Options, name: &str, frame: &Frame) -> Result<(), MediaError> {
    let Some(folder) = &options.out else {
        return Ok(());
    };
    let (w, h) = frame.size();
    let path = folder.join(format!("{name}-{w}x{h}.nv12"));
    std::fs::write(path, frame.read_nv12()?).map_err(|e| MediaError::Capture(e.to_string()))
}

pub fn ms(time: Duration) -> f64 {
    time.as_secs_f64() * 1e3
}

/// Memory of this process as Activity Monitor shows it, in MB.
pub fn footprint() -> f64 {
    Memory::now().all_mb()
}
