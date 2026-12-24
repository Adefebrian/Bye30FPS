//! `b30-bench framegen`: how long after a pair arrives its generated frames are complete.

use std::sync::mpsc;
use std::time::{Duration, Instant};

use b30_core::settings::{MotionLimit, MotionQuality};
use b30_media::{Frame, FrameGen, FrameGenEngine, FrameGenParams, Gpu, MediaError, SyntheticScene};

const WARM_UP: usize = 60;
const PAIRS: usize = 300;
/// Scene frames made in advance. They are played forwards and backwards, so motion never jumps.
const FRAMES: usize = 8;

pub struct Options {
    pub size: (u32, u32),
    pub factor: u32,
    pub quality: MotionQuality,
    /// Only one of the two modes, if set.
    pub paced: Option<bool>,
}

impl Options {
    /// Reads the arguments after `framegen`, or says what is wrong with them.
    pub fn parse(args: &[&str]) -> Result<Options, String> {
        let mut options = Options {
            size: (2560, 1440),
            factor: 2,
            quality: MotionQuality::Seimbang,
            paced: None,
        };
        let mut args = args.iter();
        while let Some(&name) = args.next() {
            let value = *args.next().ok_or(format!("{name} needs a value"))?;
            let wrong = || format!("{name} cannot be {value}");
            match name {
                "--size" => {
                    let (w, h) = value.split_once('x').ok_or_else(wrong)?;
                    options.size = (
                        w.parse().map_err(|_| wrong())?,
                        h.parse().map_err(|_| wrong())?,
                    );
                }
                "--factor" => {
                    options.factor = match value {
                        "2" => 2,
                        "3" => 3,
                        "4" => 4,
                        _ => return Err(wrong()),
                    }
                }
                "--quality" => {
                    options.quality = match value {
                        "hemat" => MotionQuality::Hemat,
                        "seimbang" => MotionQuality::Seimbang,
                        "tinggi" => MotionQuality::Tinggi,
                        _ => return Err(wrong()),
                    }
                }
                "--mode" => {
                    options.paced = match value {
                        "paced" => Some(true),
                        "burst" => Some(false),
                        "both" => None,
                        _ => return Err(wrong()),
                    }
                }
                _ => return Err(format!("unknown option {name}")),
            }
        }
        Ok(options)
    }
}

pub fn run(options: &Options) -> Result<(), MediaError> {
    let (w, h) = options.size;
    // The output is 120 fps, so this is also how fast the game runs.
    let fps = 120 / options.factor;
    let gpu = Gpu::new()?;
    println!(
        "{} framegen {w}x{h}, factor {}, {:?}, {PAIRS} pairs after {WARM_UP} to warm up",
        gpu.name(),
        options.factor,
        options.quality
    );
    let scene = SyntheticScene::new(w, h, 1);
    let frames: Vec<Frame> = (0..FRAMES)
        .map(|i| scene.frame(1.0 + i as f64 / f64::from(fps)))
        .collect::<Result<_, _>>()?;
    for paced in [false, true] {
        if options.paced.is_some_and(|only| only != paced) {
            continue;
        }
        let mut framegen = FrameGen::with_engine(&gpu, w, h, options.quality, FrameGenEngine::Own)?;
        let params = FrameGenParams {
            limit: MotionLimit::TanpaBatas,
            ..Default::default()
        };
        let rate = paced.then_some(fps);
        match rate {
            Some(rate) => println!("paced, {rate} pairs per second"),
            None => println!("back to back"),
        }
        measure(&mut framegen, &frames, options.factor, &params, rate, PAIRS)?.print();
    }
    if let Some(failure) = gpu.last_failure() {
        println!("GPU failures: {}, last: {failure}", gpu.failure_count());
    }
    Ok(())
}

/// Times of one pair in milliseconds.
#[derive(Default)]
pub struct Columns(Vec<(&'static str, Vec<f64>)>);

impl Columns {
    fn add(&mut self, name: &'static str, time: Duration) {
        let time = time.as_secs_f64() * 1000.0;
        match self.0.iter_mut().find(|(other, _)| *other == name) {
            Some((_, times)) => times.push(time),
            None => self.0.push((name, vec![time])),
        }
    }

    /// p50, p95 and the worst of each. The first one is the time until the first generated frame is ready.
    pub fn summary(&mut self) -> impl Iterator<Item = (&'static str, [f64; 3])> {
        self.0.iter_mut().map(|(name, times)| {
            times.sort_by(f64::total_cmp);
            let at = |share: f64| times[((times.len() - 1) as f64 * share).round() as usize];
            (*name, [at(0.5), at(0.95), at(1.0)])
        })
    }

    /// How many first frames took longer than this, in percent.
    pub fn late(&self, ms: f64) -> f64 {
        let first = self.0.first().map_or(&[][..], |(_, times)| times);
        let late = first.iter().filter(|time| **time > ms).count();
        100.0 * late as f64 / first.len().max(1) as f64
    }

    fn print(&mut self) {
        for (name, [p50, p95, max]) in self.summary() {
            println!("  {name:<34} p50 {p50:6.2}   p95 {p95:6.2}   max {max:6.2} ms");
        }
    }
}

/// Plays the frames forwards and backwards, and times `count` pairs after those to warm up.
pub fn measure(
    framegen: &mut FrameGen,
    frames: &[Frame],
    factor: u32,
    params: &FrameGenParams,
    pairs_per_second: Option<u32>,
    count: usize,
) -> Result<Columns, MediaError> {
    let round_trip = 2 * (frames.len() - 1);
    let frame = |i: usize| {
        let at = i % round_trip;
        &frames[at.min(round_trip - at)]
    };
    let mut columns = Columns::default();
    let begin = Instant::now();
    for i in 0..WARM_UP + count {
        if let Some(rate) = pairs_per_second {
            let due = begin + Duration::from_secs(1) * i as u32 / rate;
            std::thread::sleep(due.saturating_duration_since(Instant::now()));
        }
        let started = Instant::now();
        let pair = framegen.begin_pair(frame(i), frame(i + 1), params);
        let begun = started.elapsed();
        let (send, receive) = mpsc::channel();
        for step in 1..factor {
            let send = send.clone();
            let phase = step as f32 / factor as f32;
            let made = framegen.render_then(&pair, phase, move |_, gpu_time| {
                // The receiver outlives every callback that matters.
                let _ = send.send((started.elapsed(), gpu_time));
            });
            if made.is_none() {
                eprintln!("pair {i} rendered nothing: {:?}", pair.verdict());
                return Err(MediaError::Create("generated frame"));
            }
        }
        drop(send);
        let done: Vec<(Duration, Duration)> = receive
            .iter()
            .map(|(at, gpu_time)| gpu_time.map(|time| (at, time)))
            .collect::<Result<_, _>>()?;
        if i < WARM_UP {
            continue;
        }
        let stages = pair.timings();
        columns.add("begin_pair to first frame ready", done[0].0);
        if done.len() > 1 {
            columns.add("begin_pair to last frame ready", done[done.len() - 1].0);
        }
        columns.add("begin_pair returns", begun);
        columns.add("estimation, both directions", stages.estimate);
        columns.add("HUD, GPU, during estimation", stages.hud);
        columns.add("refinement forward, GPU", stages.refine_forward);
        columns.add("refinement backward, GPU", stages.refine_backward);
        columns.add("torn places, GPU", stages.torn);
        columns.add("warp per frame, GPU", done[0].1);
    }
    Ok(columns)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_are_read() {
        let args = ["--size", "3840x2160", "--factor", "4", "--quality", "hemat"];
        let options = Options::parse(&args).unwrap();
        assert_eq!(options.size, (3840, 2160));
        assert_eq!(options.factor, 4);
        assert_eq!(options.quality, MotionQuality::Hemat);
        assert_eq!(options.paced, None);
        assert_eq!(
            Options::parse(&["--mode", "paced"]).unwrap().paced,
            Some(true)
        );
    }

    #[test]
    fn wrong_options_are_refused() {
        for args in [
            &["--size", "3840"][..],
            &["--size"],
            &["--factor", "5"],
            &["--quality", "ultra"],
            &["--mode", "fast"],
            &["--fast", "1"],
        ] {
            assert!(Options::parse(args).is_err(), "{args:?}");
        }
    }
}
