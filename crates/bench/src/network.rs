//! How long a network of our own takes on the Neural Engine, alone and beside Apple's frame generation, which uses it too.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

use b30_core::settings::{MotionLimit, MotionQuality};
use b30_media::{
    Frame, FrameGen, FrameGenEngine, FrameGenParams, Gpu, MediaError, NeuralNet, Weights,
    keep_awake, kept_awake,
};

use crate::recorded;

/// How often each kind of run is done, in each round.
const COUNT: usize = 90;
const ROUNDS: usize = 2;
/// Those at the beginning are not counted: the clocks of the chip go up during them.
const WARM_UP: usize = 10;

pub struct Options {
    weights: Net,
    /// Channels in and out of random weights.
    channels: [usize; 2],
    size: (u32, u32),
    beside: Option<PathBuf>,
    fps: u32,
    /// Lets all cores sleep while the network runs, to see the difference.
    asleep: bool,
}

enum Net {
    File(PathBuf),
    /// Channels in between, and layers.
    Random(usize, usize),
}

impl Options {
    pub fn parse(args: &[&str]) -> Result<Options, String> {
        let [net, rest @ ..] = args else {
            return Err("network needs a file of weights, or a shape as 48x8".to_owned());
        };
        let mut options = Options {
            weights: match pair(net) {
                Some((width, layers)) => Net::Random(width as usize, layers as usize),
                None => Net::File(net.into()),
            },
            channels: [4, 16],
            size: (1920, 1080),
            beside: None,
            fps: 30,
            asleep: rest.contains(&"--asleep"),
        };
        let rest: Vec<&str> = rest
            .iter()
            .copied()
            .filter(|one| *one != "--asleep")
            .collect();
        for option in rest.chunks(2) {
            match option {
                ["--in", count @ ("4" | "16")] => options.channels[0] = count.parse().unwrap_or(4),
                ["--out", count @ ("4" | "16" | "64")] => {
                    options.channels[1] = count.parse().unwrap_or(16);
                }
                ["--size", size] => {
                    options.size = pair(size).ok_or_else(|| format!("{size} is not a size"))?;
                }
                ["--fps", fps @ ("30" | "60")] => options.fps = fps.parse().unwrap_or(30),
                ["--beside", folder] => options.beside = Some(folder.into()),
                other => return Err(format!("unknown option {}", other.join(" "))),
            }
        }
        Ok(options)
    }

    fn weights(&self) -> Result<Weights, MediaError> {
        match &self.weights {
            Net::File(path) => {
                let failed = |error| MediaError::CoreMl(format!("{}: {error}", path.display()));
                Weights::read(&std::fs::read(path).map_err(failed)?)
            }
            Net::Random(width, layers) => random(self.channels, *width, *layers),
        }
    }
}

fn pair(text: &str) -> Option<(u32, u32)> {
    let (a, b) = text.split_once('x')?;
    Some((a.parse().ok()?, b.parse().ok()?))
}

/// Weights that leave numbers about as large as they are, the same in each run.
fn random(channels: [usize; 2], width: usize, layers: usize) -> Result<Weights, MediaError> {
    let mut state = 1_u32;
    // The gain of a layer that a ReLU follows is 1 if the squares of the weights at a channel sum up to 2.
    let size = (2.0 / (9.0 * width as f32) / (7.0 / 3.0)).sqrt();
    let exponent = (15 + size.log2().round() as i32) as u16;
    Weights::of(channels, width, layers, |_, _, _| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        // A sign and a fraction, so from 1 to 2 times the size.
        (state >> 16) as u16 & 0x83FF | exponent << 10
    })
}

pub fn run(options: &Options) -> Result<(), MediaError> {
    let weights = options.weights()?;
    let gpu = Gpu::new()?;
    let fold = weights.channels().0.isqrt() as u32;
    let places = (options.size.0 / fold, options.size.1 / fold);
    println!(
        "{weights:?}, for {}x{} places: {:.1} G",
        places.0,
        places.1,
        weights.cost(places)
    );
    let folder = std::env::temp_dir().join("b30-bench-networks");
    for word in ["loaded", "again"] {
        let started = Instant::now();
        NeuralNet::new(&gpu, &weights, places, &folder)?;
        println!("  {word} in {:.0} ms", ms(started.elapsed()));
    }
    let net = NeuralNet::new(&gpu, &weights, places, &folder)?;
    let grey = net.input().shape().iter().product::<u32>() as usize;
    net.input().write(&vec![0x3800; grey]);
    let frame = Duration::from_secs(1) / options.fps;
    keep_awake(!options.asleep);
    let mut game = options
        .beside
        .as_deref()
        .map(|folder| Game::new(&gpu, folder))
        .transpose()?;
    let mut alone = [Times::default(), Times::default()];
    alone[0].add(Duration::ZERO, Some((&net, Begins::Frame)), None)?;
    alone[1].add(frame, Some((&net, Begins::Frame)), None)?;
    alone[0].tell("one after the other");
    alone[1].tell("one each frame");
    let Some(game) = &mut game else {
        return Ok(());
    };
    let kinds = [
        ("pairs alone", None),
        ("both from the same moment", Some(Begins::Frame)),
        ("the network after the image", Some(Begins::Image)),
    ];
    let mut times = [(); 3].map(|()| Times::default());
    // In turns: the clocks of the chip wander over seconds.
    for _ in 0..ROUNDS {
        for ((_, begins), times) in kinds.iter().zip(&mut times) {
            times.add(frame, begins.map(|begins| (&net, begins)), Some(game))?;
        }
    }
    for ((name, _), times) in kinds.iter().zip(&mut times) {
        times.tell(name);
    }
    Ok(())
}

/// With what the network begins.
#[derive(Clone, Copy)]
enum Begins {
    Frame,
    /// When the image between this frame and the one before it is complete.
    Image,
}

/// Frame generation between recorded frames.
struct Game {
    generator: FrameGen,
    frames: Vec<Frame>,
    params: FrameGenParams,
}

impl Game {
    fn new(gpu: &Gpu, folder: &Path) -> Result<Game, MediaError> {
        let frames = recorded::burst(folder)?;
        let (w, h) = frames
            .first()
            .ok_or(MediaError::Create("frame: none in the folder"))?
            .size();
        let quality = MotionQuality::Seimbang;
        let mut game = Game {
            generator: FrameGen::with_engine(gpu, w, h, quality, FrameGenEngine::Apple)?,
            frames,
            params: FrameGenParams {
                limit: MotionLimit::TanpaBatas,
                ..FrameGenParams::default()
            },
        };
        recorded::wait_for(&mut game.generator, &game.frames, &game.params)?;
        Ok(game)
    }

    /// Makes the image in the middle of a pair, and says when it was complete.
    fn image(&mut self, i: usize) -> Option<Instant> {
        // Back and forth, each pair beginning with the frame that the last one ended with.
        let turn = 2 * (self.frames.len() - 1);
        let [a, b] = [i, i + 1].map(|i| &self.frames[(i % turn).min(turn - i % turn)]);
        let pair = self.generator.begin_pair(a, b, &self.params);
        recorded::finished(&mut self.generator, &pair, 0.5).map(|(_, at)| at)
    }
}

#[derive(Default)]
struct Times {
    /// What the network took.
    net: Vec<Duration>,
    /// When it was done and when the image was, after the frame.
    net_done: Vec<Duration>,
    image: Vec<Duration>,
    /// Of how much time a core was kept awake for how much.
    awake: Duration,
    all: Duration,
}

impl Times {
    /// Does each once in every `frame`, or without a rest.
    fn add(
        &mut self,
        frame: Duration,
        net: Option<(&NeuralNet, Begins)>,
        mut game: Option<&mut Game>,
    ) -> Result<(), MediaError> {
        let (began, awake) = (Instant::now(), kept_awake());
        let mut next = began;
        for i in 0..COUNT + WARM_UP {
            next = (next + frame).max(Instant::now());
            std::thread::sleep(next.saturating_duration_since(Instant::now()));
            let started = Instant::now();
            let begin = |net: &NeuralNet| (started.elapsed(), start(net));
            let mut out = match net {
                Some((net, Begins::Frame)) => Some(begin(net)),
                _ => None,
            };
            let image = game.as_mut().and_then(|game| game.image(i));
            if let Some((net, Begins::Image)) = net {
                out = Some(begin(net));
            }
            let answer = out.map(|(begun, answer)| (begun, answer.recv()));
            if i < WARM_UP {
                continue;
            }
            self.image.extend(image.map(|at| at - started));
            if let Some((begun, took)) = answer {
                let took = took.map_err(|_| MediaError::Timeout("the network"))??;
                self.net.push(took);
                self.net_done.push(begun + took);
            }
        }
        self.awake += kept_awake() - awake;
        self.all += began.elapsed();
        Ok(())
    }

    fn tell(&mut self, name: &str) {
        let Times {
            net,
            net_done,
            image,
            awake,
            all,
        } = self;
        let share = 100.0 * awake.as_secs_f64() / all.as_secs_f64();
        println!("{name}, a core awake for {share:.0} % of the time:");
        for (name, times) in [
            ("network", net),
            ("done after the frame", net_done),
            ("image after the frame", image),
        ] {
            times.sort_unstable();
            if let Some(worst) = times.last() {
                let at = |share: usize| ms(times[times.len() * share / 100]);
                let (half, most) = (at(50), at(95));
                println!(
                    "  {name:21} p50 {half:5.1} ms, p95 {most:5.1}, worst {:5.1}",
                    ms(*worst)
                );
            }
        }
    }
}

fn start(net: &NeuralNet) -> Receiver<Result<Duration, MediaError>> {
    let (send, receive) = channel();
    net.start(move |result| _ = send.send(result));
    receive
}

fn ms(time: Duration) -> f64 {
    time.as_secs_f64() * 1e3
}
