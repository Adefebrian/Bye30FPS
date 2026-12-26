//! A network of our own on the Neural Engine, through Core ML, with memory that the GPU shares.
//!
//! What the engine likes was measured on an M4 Pro: plain convolutions that fill 48 channels and more, about 9 thousand
//! million multiplications in a millisecond. It costs time to cut a picture into strips, and also to add a PReLU.

mod core_ml;
mod program;
mod weights;

use std::ffi::c_void;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering::{AcqRel, Release};
use std::time::{Duration, Instant};

use block2::RcBlock;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_core_video::{CVPixelBufferGetIOSurface, kCVPixelFormatType_OneComponent16Half};
use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions};

use crate::frame::{new_buffer, new_pool};
use crate::{Gpu, MediaError, awake};
use core_ml::{MLMultiArray, Model, Units};
pub use weights::Weights;

/// A network that is ready to run. Dropping it gives its memory back, also while it runs.
pub struct NeuralNet {
    model: Model,
    input: Side,
    output: Side,
    busy: Arc<AtomicBool>,
}

/// What a network reads or writes: half floats in memory of the Neural Engine that the GPU uses without a copy, one
/// channel below the other.
pub struct Side {
    memory: Retained<ProtocolObject<dyn MTLBuffer>>,
    array: Retained<MLMultiArray>,
    shape: [u32; 3],
    row: u32,
}

// SAFETY: Metal's buffers may be used from any thread. The array is only handed to Core ML, when the network is loaded.
unsafe impl Send for Side {}
// SAFETY: as above.
unsafe impl Sync for Side {}

impl NeuralNet {
    /// For pictures of `places`, which are the cells of a folded frame: each holds as many channels as the network takes.
    ///
    /// Slow, so not on a thread that somebody waits for: 0.03 seconds, and some seconds the first time that this Mac sees
    /// the network. What macOS prepares then belongs to a file that is kept in `folder`. It has to stay where it is.
    ///
    /// Fails if the network does not run on the Neural Engine: Core ML takes the CPU without a word, which is far too
    /// slow for a picture and takes the time from the rest of the app.
    pub fn new(
        gpu: &Gpu,
        weights: &Weights,
        places: (u32, u32),
        folder: &Path,
    ) -> Result<NeuralNet, MediaError> {
        let net = Self::on(Units::NeuralEngine, gpu, weights, places, folder)?;
        net.prove()?;
        Ok(net)
    }

    fn on(
        units: Units,
        gpu: &Gpu,
        weights: &Weights,
        (w, h): (u32, u32),
        folder: &Path,
    ) -> Result<NeuralNet, MediaError> {
        autoreleasepool(|_| {
            let (inputs, outputs) = weights.channels();
            let input = Side::new(gpu, [inputs as u32, h, w])?;
            let output = Side::new(gpu, [outputs as u32, h, w])?;
            let load = || {
                let file = kept(weights, (w, h), folder)?;
                Model::load(&file, units, [&input.array, &output.array])
            };
            // A file that does not load was cut short or damaged, so it is made once more.
            let model = load().or_else(|_| {
                let _ = std::fs::remove_dir_all(file(weights, (w, h), folder));
                load()
            })?;
            Ok(NeuralNet {
                model,
                input,
                output,
                busy: Arc::default(),
            })
        })
    }

    pub fn input(&self) -> &Side {
        &self.input
    }

    pub fn output(&self) -> &Side {
        &self.output
    }

    /// Starts and returns. The GPU must have finished what it writes to the input, and neither side may be touched until
    /// `done` is called, once the output is complete, with the time that it took. That is on a thread of Core ML, and it must
    /// be quick.
    ///
    /// One at a time: while the network runs, `done` gets an error at once. A core stays awake until the answer.
    pub fn start(&self, done: impl FnOnce(Result<Duration, MediaError>) + Send + 'static) {
        if self.busy.swap(true, AcqRel) {
            return done(Err(MediaError::Timeout("the network")));
        }
        let (busy, started, hold) = (self.busy.clone(), Instant::now(), awake::hold());
        autoreleasepool(|_| {
            self.model.start(move |result| {
                let time = started.elapsed();
                drop(hold);
                busy.store(false, Release);
                done(result.map(|()| time));
            });
        });
    }

    /// Runs it twice and looks at what came of it.
    fn prove(&self) -> Result<(), MediaError> {
        const NOT_A_NUMBER: u16 = 0x7E00;
        autoreleasepool(|_| {
            let count: u32 = self.output.shape.iter().product();
            self.output.write(&vec![NOT_A_NUMBER; count as usize]);
            // The first call still sets things up.
            self.model.run()?;
            let (started, before) = (Instant::now(), own_time());
            self.model.run()?;
            let (took, own) = (started.elapsed(), own_time() - before);
            // On the CPU this thread does the work itself. While the engine does it, it sleeps.
            if own > Duration::from_millis(1) && own * 2 > took {
                return Err(MediaError::NoNeuralEngine);
            }
            // Core ML would also be free to put the numbers elsewhere.
            let is_number = |bits: u16| bits & 0x7C00 != 0x7C00;
            if !self.output.read().into_iter().all(is_number) {
                return Err(MediaError::Weights(
                    "what the network makes is not a number",
                ));
            }
            Ok(())
        })
    }
}

impl Side {
    fn new(gpu: &Gpu, shape: [u32; 3]) -> Result<Side, MediaError> {
        /// Metal takes memory in whole pages.
        const PAGE: usize = 16384;
        let [channels, height, width] = shape;
        let pool = new_pool(
            width,
            channels * height,
            kCVPixelFormatType_OneComponent16Half,
        )?;
        let buffer = new_buffer(&pool)?;
        let array = core_ml::array(&buffer, shape);
        let surface = CVPixelBufferGetIOSurface(Some(&buffer)).ok_or(MediaError::NoIoSurface)?;
        let row = surface.bytes_per_row();
        let length = (row * (channels * height) as usize).next_multiple_of(PAGE);
        // Whoever has the memory has the surface that it belongs to.
        let keeper = RcBlock::new(move |_: NonNull<c_void>, _: usize| {
            std::hint::black_box(&buffer);
        });
        // SAFETY: a surface begins at a page and is made of whole ones, is there for the CPU all the time, and stays where
        // it is until its last owner is gone. One of them is this block, which Metal keeps as long as the buffer.
        let memory = unsafe {
            gpu.device()
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    surface.base_address(),
                    length,
                    MTLResourceOptions::StorageModeShared,
                    Some(&keeper),
                )
        };
        Ok(Side {
            memory: memory.ok_or(MediaError::Create("Metal buffer"))?,
            array,
            shape,
            row: (row / 2) as u32,
        })
    }

    /// Lives on its own: commands of the GPU that use it may go on when the network is gone.
    pub fn memory(&self) -> &Retained<ProtocolObject<dyn MTLBuffer>> {
        &self.memory
    }

    /// Channels, lines and columns.
    pub fn shape(&self) -> [u32; 3] {
        self.shape
    }

    /// How many numbers further the next line begins.
    pub fn row(&self) -> u32 {
        self.row
    }

    /// The bits of all numbers, by channel, line and column. For tests: nobody may write to it meanwhile.
    pub fn read(&self) -> Vec<u16> {
        self.lines().flatten().copied().collect()
    }

    /// Fills it with these bits, by channel, line and column. For tests: nobody may use it meanwhile.
    pub fn write(&self, values: &[u16]) {
        let width = self.shape[2] as usize;
        for (line, values) in self.lines().zip(values.chunks_exact(width)) {
            // SAFETY: a line of memory that is there as long as `self`, and that nobody else uses.
            unsafe { line.as_ptr().cast_mut().copy_from(values.as_ptr(), width) };
        }
    }

    fn lines(&self) -> impl Iterator<Item = &[u16]> {
        let [channels, height, width] = self.shape;
        let start = self.memory.contents().cast::<u16>();
        (0..channels * height).map(move |line| {
            let at = (line * self.row) as usize;
            // SAFETY: the memory holds this many lines of half floats, and is there as long as `self`.
            unsafe { std::slice::from_raw_parts(start.add(at).as_ptr(), width as usize) }
        })
    }
}

/// The program of this network, which is made if it is not there yet.
///
/// macOS keeps what it has prepared for the Neural Engine, and finds it by the place of this file and its time. Made
/// again, copied or moved, the same network costs the long first time again.
fn kept(weights: &Weights, places: (u32, u32), folder: &Path) -> Result<PathBuf, MediaError> {
    let file = file(weights, places, folder);
    if file.exists() {
        return Ok(file);
    }
    let failed = |error: std::io::Error| MediaError::CoreMl(format!("{}: {error}", file.display()));
    let package = file.with_extension(format!("{}.mlpackage", std::process::id()));
    let made = program::write(weights, places, &package)
        .map_err(failed)
        .and_then(|()| core_ml::compile(&package));
    let _ = std::fs::remove_dir_all(&package);
    match std::fs::rename(made?, &file) {
        // Somebody else may have made the same one meanwhile.
        Err(error) if !file.exists() => Err(failed(error)),
        _ => Ok(file),
    }
}

fn file(weights: &Weights, places: (u32, u32), folder: &Path) -> PathBuf {
    let mut hasher = DefaultHasher::new();
    (program::EDITION, places, weights).hash(&mut hasher);
    folder.join(format!("{:016x}.mlmodelc", hasher.finish()))
}

/// How long this thread has worked, not slept.
fn own_time() -> Duration {
    unsafe extern "C" {
        safe fn clock_gettime_nsec_np(clock: u32) -> u64;
    }
    const CLOCK_THREAD_CPUTIME_ID: u32 = 16;
    Duration::from_nanos(clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID))
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;

    use super::*;

    const ONE: u16 = 0x3C00;
    const HALF: u16 = 0x3800;

    /// A folder of this test alone, empty.
    fn folder(name: &str) -> PathBuf {
        let folder =
            std::env::temp_dir().join(format!("b30-neuralnet-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        folder
    }

    fn on_the_cpu(weights: &Weights, places: (u32, u32), folder: &Path) -> NeuralNet {
        NeuralNet::on(Units::Cpu, &Gpu::new().unwrap(), weights, places, folder).unwrap()
    }

    /// Different at each place of each channel, from 1 on: every bit pattern is a number of its own.
    fn picture(side: &Side) -> Vec<u16> {
        let count: u32 = side.shape().iter().product();
        (0..count).map(|n| ONE + n as u16).collect()
    }

    fn made(net: &NeuralNet, picture: &[u16]) -> Vec<u16> {
        net.input().write(picture);
        let (send, receive) = mpsc::channel();
        net.start(move |result| send.send(result).unwrap());
        receive
            .recv_timeout(Duration::from_secs(5))
            .unwrap()
            .unwrap();
        net.output().read()
    }

    #[test]
    fn a_network_that_passes_its_input_on_does_so() {
        // Through three layers, and with more channels between them than there are to pass on.
        let weights = Weights::of([4, 4], 6, 3, |_, to, at| match at {
            Some([from, 1, 1]) if from == to => ONE,
            _ => 0,
        });
        let folder = folder("same");
        let net = on_the_cpu(&weights.unwrap(), (12, 7), &folder);
        assert_eq!(
            (net.input().shape(), net.output().shape()),
            ([4, 7, 12], [4, 7, 12])
        );
        let picture = picture(net.input());
        assert_eq!(made(&net, &picture), picture);
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn channels_lines_and_columns_are_in_the_order_of_the_file() {
        // Each channel out is made of another one, from the place to the left of it or the one above it, and one has a bias.
        let weights = Weights::of([3, 4], 1, 1, |_, to, at| match (to, at) {
            (0, Some([2, 1, 0])) | (1, Some([0, 0, 1])) | (2, Some([1, 1, 2])) => ONE,
            (3, None) => HALF,
            _ => 0,
        });
        let folder = folder("order");
        let net = on_the_cpu(&weights.unwrap(), (5, 3), &folder);
        let picture = picture(net.input());
        // Zeros around the picture.
        let at = |channel: usize, x: i32, y: i32| match (x, y) {
            (0..5, 0..3) => picture[channel * 15 + y as usize * 5 + x as usize],
            _ => 0,
        };
        let places = || (0..3).flat_map(|y| (0..5).map(move |x| (x, y)));
        let mut expected: Vec<u16> = places().map(|(x, y)| at(2, x - 1, y)).collect();
        expected.extend(places().map(|(x, y)| at(0, x, y - 1)));
        expected.extend(places().map(|(x, y)| at(1, x + 1, y)));
        expected.extend([HALF; 15]);
        assert_eq!(made(&net, &picture), expected);
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn what_runs_on_the_cpu_is_refused() {
        // Large enough that the CPU has something to do.
        let weights = Weights::of([4, 4], 32, 4, |_, _, _| 0x1000).unwrap();
        let folder = folder("cpu");
        let net = on_the_cpu(&weights, (960, 540), &folder);
        assert_eq!(net.prove(), Err(MediaError::NoNeuralEngine));
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn weights_that_make_no_numbers_are_refused() {
        let weights = Weights::of(
            [4, 4],
            4,
            2,
            |_, _, at| if at.is_some() { 0 } else { 0x7C00 },
        );
        let folder = folder("infinite");
        let net = on_the_cpu(&weights.unwrap(), (8, 8), &folder);
        assert!(matches!(net.prove(), Err(MediaError::Weights(_))));
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn the_program_is_made_once_and_again_if_it_is_broken() {
        let folder = folder("kept");
        let one = Weights::of([4, 4], 4, 2, |_, _, _| ONE).unwrap();
        let other = Weights::of([4, 4], 4, 2, |_, _, _| HALF).unwrap();
        let age = |weights| {
            on_the_cpu(weights, (8, 8), &folder);
            let file = file(weights, (8, 8), &folder).join("model.mil");
            std::fs::metadata(&file)
                .map(|data| (data.modified().unwrap(), file))
                .unwrap()
        };
        let first = age(&one);
        assert_ne!(age(&other).1, first.1);
        assert_eq!(age(&one), first);
        // Cut short, as when the Mac is switched off meanwhile.
        std::fs::write(&first.1, "program").unwrap();
        assert_eq!(age(&one).1, first.1);
        let left: Vec<_> = std::fs::read_dir(&folder)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect();
        assert!(
            left.iter()
                .all(|path| path.extension().is_some_and(|name| name == "mlmodelc")),
            "{left:?}"
        );
        assert_eq!(left.len(), 2);
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_folder_that_cannot_be_written_is_an_error() {
        let weights = Weights::of([4, 4], 4, 2, |_, _, _| ONE).unwrap();
        let net = NeuralNet::on(
            Units::Cpu,
            &Gpu::new().unwrap(),
            &weights,
            (8, 8),
            Path::new("/dev/null/x"),
        );
        assert!(matches!(net.err(), Some(MediaError::CoreMl(_))));
    }

    #[test]
    fn one_picture_at_a_time_and_it_may_go_meanwhile() {
        let weights = Weights::of([4, 4], 32, 4, |_, _, _| 0x1000).unwrap();
        let folder = folder("busy");
        for _ in 0..10 {
            let net = on_the_cpu(&weights, (480, 270), &folder);
            let (send, receive) = mpsc::channel();
            let second = send.clone();
            net.start(move |result| send.send(("first", result.map(|_| ()))).unwrap());
            net.start(move |result| second.send(("second", result.map(|_| ()))).unwrap());
            let busy = Err(MediaError::Timeout("the network"));
            assert_eq!(receive.try_recv(), Ok(("second", busy)));
            let started = Instant::now();
            drop(net);
            let took = started.elapsed();
            assert!(took < Duration::from_millis(5), "waited {took:?} for it");
            let first = receive.recv_timeout(Duration::from_secs(5));
            assert_eq!(first, Ok(("first", Ok(()))));
        }
        std::fs::remove_dir_all(folder).unwrap();
    }
}
