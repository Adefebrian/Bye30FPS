//! A network of our own on the Neural Engine, with the GPU at both ends of it.

use std::sync::mpsc;
use std::time::{Duration, Instant};

use b30_media::{CommandBuffer, Gpu, NeuralNet, Side, Weights};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;

type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;

/// Channels in and out, channels in between, and layers.
#[derive(Clone, Copy)]
struct Shape([usize; 2], usize, usize);

impl Shape {
    /// Random weights that leave numbers about as large as they are, also in the order of the file.
    fn weights(self, seed: u32) -> (Weights, Vec<f32>) {
        let (mut random, mut plain) = (Random(seed), Vec::new());
        let weights = Weights::of(self.0, self.1, self.2, |_, _, at| {
            let bits = random.half(if at.is_some() { -4 } else { -6 });
            plain.push(number(bits));
            bits
        });
        (weights.unwrap(), plain)
    }

    /// What the weights say, as plainly as possible.
    fn plain(self, weights: &[f32], (w, h): (usize, usize), mut picture: Vec<f32>) -> Vec<f32> {
        let mut weights = weights.iter();
        for layer in 0..self.2 {
            let is_last = layer + 1 == self.2;
            let mut made = vec![0.0; if is_last { self.0[1] } else { self.1 } * w * h];
            for made in made.chunks_exact_mut(w * h) {
                for from in picture.chunks_exact(w * h) {
                    for (at, weight) in (0..9).zip(&mut weights) {
                        // Zeros lie around the picture, so that nothing comes from there.
                        for y in (0..h).filter(|y| (1..=h).contains(&(y + at / 3))) {
                            for x in (0..w).filter(|x| (1..=w).contains(&(x + at % 3))) {
                                let from = from[(y + at / 3 - 1) * w + x + at % 3 - 1];
                                made[y * w + x] += weight * from;
                            }
                        }
                    }
                }
            }
            for (made, bias) in made.chunks_exact_mut(w * h).zip(&mut weights) {
                let after = |made: f32| if is_last { made } else { made.max(0.0) };
                made.iter_mut().for_each(|made| *made = after(*made + bias));
            }
            picture = made;
        }
        picture
    }
}

/// Numbers that are the same in each run.
struct Random(u32);

impl Random {
    /// The bits of a half float from 1 to 2, times this power of two, with either sign.
    fn half(&mut self, power: i32) -> u16 {
        for (left, by) in [(true, 13), (false, 17), (true, 5)] {
            self.0 ^= if left { self.0 << by } else { self.0 >> by };
        }
        (self.0 >> 8 & 0x83FF) as u16 | ((15 + power) as u16) << 10
    }
}

fn number(half: u16) -> f32 {
    let sign = if half & 0x8000 == 0 { 1.0 } else { -1.0 };
    let (exponent, fraction) = (half >> 10 & 31, f32::from(half & 1023) / 1024.0);
    match exponent {
        0 => sign * fraction * 2f32.powi(-14),
        31 => f32::NAN,
        _ => sign * (1.0 + fraction) * 2f32.powi(i32::from(exponent) - 15),
    }
}

/// With the files in a folder that stays, so that macOS prepares a network once and not in every run.
fn load(gpu: &Gpu, weights: &Weights, places: (u32, u32)) -> NeuralNet {
    let folder = std::env::temp_dir().join("b30-neuralnet-tests");
    NeuralNet::new(gpu, weights, places, &folder).unwrap()
}

fn run(net: &NeuralNet) -> Duration {
    let (send, receive) = mpsc::channel();
    net.start(move |result| send.send(result).unwrap());
    receive
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap()
}

/// Memory of the GPU that is as large as this side.
fn like(gpu: &Gpu, side: &Side) -> Buffer {
    let options = MTLResourceOptions::StorageModeShared;
    let device = gpu.device();
    device
        .newBufferWithLength_options(side.memory().length(), options)
        .unwrap()
}

/// Commands that copy a whole buffer on the GPU, which has them.
fn copy(gpu: &Gpu, from: &Buffer, to: &Buffer) -> CommandBuffer {
    let commands = gpu.command_buffer().unwrap();
    let encoder = commands.blitCommandEncoder().unwrap();
    // SAFETY: both have the same length.
    unsafe {
        encoder.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
            from,
            0,
            to,
            0,
            from.length(),
        );
    }
    encoder.endEncoding();
    gpu.commit(&commands, ());
    commands
}

/// Where the number at a place of a channel lies in the memory.
fn at(side: &Side, place: usize) -> usize {
    let width = side.shape()[2] as usize;
    place / width * side.row() as usize + place % width
}

fn numbers(buffer: &Buffer) -> *mut u16 {
    buffer.contents().cast().as_ptr()
}

/// The GPU writes the input and reads the output, each from memory of its own, and gets what the weights say.
#[test]
fn the_gpu_gets_what_the_weights_say() {
    let gpu = Gpu::new().unwrap();
    // As large as a small network for the app, in fewer places. And one whose lines are not as long as the engine wants them.
    let cases = [
        (Shape([4, 16], 32, 6), (240, 135)),
        (Shape([16, 64], 24, 3), (75, 41)),
    ];
    for (shape, (w, h)) in cases {
        let (weights, plain) = shape.weights(7);
        let net = load(&gpu, &weights, (w, h));
        let (inputs, outputs) = weights.channels();
        assert_eq!(net.input().shape(), [inputs as u32, h, w]);
        assert_eq!(net.output().shape(), [outputs as u32, h, w]);
        let places = (w * h) as usize;
        let mut random = Random(3);
        let picture: Vec<u16> = (0..inputs * places)
            .map(|_| random.half(-1) & 0x7FFF)
            .collect();
        let (from, to) = (like(&gpu, net.input()), like(&gpu, net.output()));
        for (place, bits) in picture.iter().enumerate() {
            // SAFETY: inside of the buffer, and no commands use it yet.
            unsafe { *numbers(&from).add(at(net.input(), place)) = *bits };
        }
        copy(&gpu, &from, net.input().memory()).waitUntilCompleted();
        run(&net);
        let (commands, output) = (copy(&gpu, net.output().memory(), &to), net.output());
        let place_of = |place| at(output, place);
        let where_to_look: Vec<usize> = (0..outputs * places).map(place_of).collect();
        // The commands may outlive the network.
        drop(net);
        commands.waitUntilCompleted();
        assert_eq!(commands.status(), MTLCommandBufferStatus::Completed);
        let expected = shape.plain(
            &plain,
            (w as usize, h as usize),
            picture.into_iter().map(number).collect(),
        );
        let mut sums = [0.0_f64; 2];
        for (at, expected) in where_to_look.into_iter().zip(expected) {
            // SAFETY: inside of the buffer, and the commands are complete.
            let got = number(unsafe { *numbers(&to).add(at) });
            sums[0] += f64::from(got - expected).powi(2);
            sums[1] += f64::from(expected).powi(2);
        }
        let share = (sums[0] / sums[1]).sqrt();
        println!(
            "{weights:?}, {w}x{h}: differs by {:.4} % of its size",
            share * 100.0
        );
        assert!(share < 0.005, "differs by {share} of its size");
    }
}

/// Memory of this process in megabytes: as macOS counts it against an app, and what it has on the Neural Engine.
fn memory() -> [f64; 2] {
    #[repr(C)]
    struct Usage {
        uuid: [u8; 16],
        values: [u64; 56],
    }
    unsafe extern "C" {
        fn getpid() -> i32;
        fn proc_pid_rusage(pid: i32, flavor: i32, out: *mut Usage) -> i32;
    }
    let mut usage = Usage {
        uuid: [0; 16],
        values: [0; 56],
    };
    // SAFETY: flavor 6 fills 464 bytes, which the struct has. It asks about this process only.
    let code = unsafe { proc_pid_rusage(getpid(), 6, &mut usage) };
    assert_eq!(code, 0);
    // `ri_phys_footprint` and `ri_neural_footprint`.
    [7, 44].map(|index| usage.values[index] as f64 / 1e6)
}

#[test]
fn it_runs_on_the_engine_and_gives_everything_back() {
    let gpu = Gpu::new().unwrap();
    let shape = Shape([4, 16], 48, 4);
    let (weights, _) = shape.weights(11);
    let (mut before, mut used) = (memory(), [0.0; 2]);
    for round in 0..12 {
        let net = load(&gpu, &weights, (960, 540));
        run(&net);
        used = memory();
        if round % 2 == 0 {
            // Dropped while it runs.
            net.start(|_| ());
            std::thread::sleep(Duration::from_millis(round));
        }
        let started = Instant::now();
        drop(net);
        let took = started.elapsed();
        assert!(
            took < Duration::from_millis(5),
            "round {round}: waited {took:?} for it"
        );
        if round == 1 {
            // What Core ML itself needs stays.
            std::thread::sleep(Duration::from_secs(2));
            before = memory();
        }
    }
    let since = Instant::now();
    let is_back = |now: [f64; 2]| now[0] < before[0] + 8.0 && now[1] < before[1] + 1.0;
    while !is_back(memory()) && since.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(50));
    }
    let after = memory();
    println!(
        "MB of the app and of the engine: {before:.1?} before, {used:.1?} with it, {after:.1?} after {:.1?}",
        since.elapsed()
    );
    // Two pictures of 48 channels of half floats: one is read while the other is written.
    assert!(
        used[1] > before[1] + 50.0,
        "it did not run on the Neural Engine"
    );
    assert!(is_back(after));
}
