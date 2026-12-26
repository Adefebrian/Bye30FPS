//! Pairs of a real game without a break, for as long as a game lasts: whether they stay as quick as the first ones, and what they
//! cost.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use b30_core::settings::{MotionLimit, MotionQuality};
use b30_media::{
    AppleWay, FrameGen, FrameGenEngine, FrameGenParams, Gpu, MediaError, keep_awake, kept_awake,
};

use crate::recorded::{burst, finished, footprint, ms, wait_for};

pub struct Options {
    folder: PathBuf,
    pairs: usize,
    images: u32,
    way: Option<AppleWay>,
    /// Lets all cores sleep while the Neural Engine works, to see the difference.
    asleep: bool,
}

/// So many pairs are told in one line.
const BLOCK: usize = 60;
const FRAME: Duration = Duration::from_nanos(1_000_000_000 / 30);

impl Options {
    pub fn parse(args: &[&str]) -> Result<Options, String> {
        let [folder, rest @ ..] = args else {
            return Err("long needs a folder".to_owned());
        };
        let mut options = Options {
            folder: folder.into(),
            pairs: 1500,
            images: 1,
            way: None,
            asleep: false,
        };
        let mut rest = rest.iter();
        while let Some(option) = rest.next() {
            let mut value = || rest.next().ok_or(format!("{option} needs a value"));
            match *option {
                "--pairs" => {
                    let text = value()?;
                    options.pairs = text.parse().map_err(|_| format!("{text} is no count"))?;
                }
                "--images" => {
                    let text = value()?;
                    let count = text.parse().ok().filter(|count| (1..=7).contains(count));
                    options.images = count.ok_or_else(|| format!("{text} is not 1 to 7"))?;
                }
                "--way" => {
                    options.way = Some(match *value()? {
                        "quick" => AppleWay::Quick,
                        "conversion" => AppleWay::Conversion,
                        other => return Err(format!("unknown way {other}")),
                    });
                }
                "--asleep" => options.asleep = true,
                other => return Err(format!("unknown option {other}")),
            }
        }
        Ok(options)
    }
}

/// What the pairs of a block took.
#[derive(Default)]
struct Block {
    ready: Vec<Duration>,
    alone: Vec<Duration>,
    motion: Vec<Duration>,
    image: Vec<Duration>,
    late: u32,
    none: u32,
}

impl Block {
    fn tell(&mut self, to: usize, on_gpu: Duration, awake: Duration) {
        let of = |times: &mut Vec<Duration>| {
            times.sort_unstable();
            let at = |share: usize| {
                times
                    .get(times.len() * share / 100)
                    .map_or(0.0, |time| ms(*time))
            };
            format!("{:5.1} {:5.1}", at(50), at(95))
        };
        let Block {
            ready,
            alone,
            motion,
            image,
            late,
            none,
        } = self;
        println!(
            "{to:5} | {} | {} | {} | {} | {:4.1} | {:3.0} | {late:3} | {none:3} | {:.0}",
            of(ready),
            of(alone),
            of(motion),
            of(image),
            ms(on_gpu) / BLOCK as f64,
            100.0 * awake.as_secs_f64() / (FRAME.as_secs_f64() * BLOCK as f64),
            footprint(),
        );
    }
}

pub fn run(options: &Options) -> Result<(), MediaError> {
    let frames = burst(&options.folder)?;
    let gpu = Gpu::new()?;
    let Some(first) = frames.first().filter(|_| frames.len() > 2) else {
        println!("no three frames in a row in this folder");
        return Ok(());
    };
    let (w, h) = first.size();
    let mut generator =
        FrameGen::with_engine(&gpu, w, h, MotionQuality::Seimbang, FrameGenEngine::Apple)?;
    if let Some(way) = options.way {
        generator.only_way(way)?;
    }
    let params = FrameGenParams {
        limit: MotionLimit::TanpaBatas,
        ..FrameGenParams::default()
    };
    wait_for(&mut generator, &frames, &params)?;
    keep_awake(!options.asleep);
    println!(
        "{w}x{h}, {} frames there and back, a pair every {:.1} ms",
        frames.len(),
        ms(FRAME)
    );
    println!(
        "p50 and p95 in ms, the GPU in ms for each pair, a core awake in % of the time, late, without image, MB"
    );
    println!(
        "pairs |    ready    | by itself   |   motion    |    image    | GPU  | core | late | none | MB"
    );
    let turn = 2 * (frames.len() - 1);
    let at = |i: usize| &frames[(i % turn).min(turn - i % turn)];
    let mut block = Block::default();
    let (mut busy, mut awake) = (gpu.busy(), kept_awake());
    let mut next = Instant::now();
    for i in 0..options.pairs {
        next += FRAME;
        std::thread::sleep(next.saturating_duration_since(Instant::now()));
        let started = Instant::now();
        let pair = generator.begin_pair(at(i), at(i + 1), &params);
        let phase = |k: u32| k as f32 / (options.images + 1) as f32;
        let mut done = None;
        for k in 1..=options.images {
            done = finished(&mut generator, &pair, phase(k)).map(|(_, at)| at);
        }
        if let Some(done) = done {
            // Waiting for the pair before counts, too.
            let ready = done - next.min(started);
            let apple = pair.timings().apple;
            block.ready.push(ready);
            block.alone.push(done - started);
            block.motion.push(apple.motion);
            block.image.push(apple.image);
            block.late += u32::from(ready > FRAME);
        } else {
            block.none += 1;
        }
        if (i + 1) % BLOCK == 0 {
            let now = (gpu.busy(), kept_awake());
            std::mem::take(&mut block).tell(i + 1, now.0 - busy, now.1 - awake);
            (busy, awake) = now;
        }
    }
    Ok(())
}
