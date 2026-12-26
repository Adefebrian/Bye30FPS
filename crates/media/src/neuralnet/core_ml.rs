//! The few calls of Core ML that a network needs, by the names and types in the headers of macOS 26.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError, mpsc};
use std::time::Duration;

use block2::{DynBlock, RcBlock};
use objc2::rc::{Allocated, Retained};
use objc2::runtime::{AnyObject, NSObject};
use objc2::{AnyThread, ClassType, extern_class, extern_methods};
use objc2_core_video::CVPixelBuffer;
use objc2_foundation::{NSArray, NSDictionary, NSError, NSNumber, NSString, NSURL};

use super::program::{INPUT, OUTPUT};
use crate::{MediaError, guard};

#[link(name = "CoreML", kind = "framework")]
unsafe extern "C" {}

macro_rules! class {
    ($name:ident) => {
        extern_class!(
            #[unsafe(super(NSObject))]
            pub(super) struct $name;
        );
    };
}
class!(MLModel);
class!(MLModelConfiguration);
class!(MLOptimizationHints);
class!(MLMultiArray);
class!(MLDictionaryFeatureProvider);
class!(MLPredictionOptions);

type Answer<T> = Result<Retained<T>, Retained<NSError>>;

/// Where a network may run, an `MLComputeUnits`.
#[derive(Clone, Copy)]
#[repr(isize)]
pub(super) enum Units {
    #[cfg(test)]
    Cpu = 0,
    /// The rest runs on the CPU. With "all" some may go to the GPU, which the picture needs.
    NeuralEngine = 3,
}

/// `MLSpecializationStrategyFastPrediction` and `MLReshapeFrequencyHintInfrequent`.
const FOR_SPEED: isize = 1;

// SAFETY of all of these: the names, types and the kind of ownership are those of the headers.
impl MLModel {
    extern_methods!(
        #[unsafe(method(compileModelAtURL:completionHandler:))]
        unsafe fn compile(package: &NSURL, done: &DynBlock<dyn Fn(*mut NSURL, *mut NSError)>);
        #[unsafe(method(modelWithContentsOfURL:configuration:error:_))]
        unsafe fn load(compiled: &NSURL, with: &MLModelConfiguration) -> Answer<MLModel>;
        #[unsafe(method(predictionFromFeatures:options:error:_))]
        unsafe fn predict(
            &self,
            input: &NSObject,
            options: &MLPredictionOptions,
        ) -> Answer<NSObject>;
        #[unsafe(method(predictionFromFeatures:options:completionHandler:))]
        unsafe fn start(
            &self,
            input: &NSObject,
            options: &MLPredictionOptions,
            done: &DynBlock<dyn Fn(*mut NSObject, *mut NSError)>,
        );
    );
}

impl MLModelConfiguration {
    extern_methods!(
        #[unsafe(method(new))]
        fn new() -> Retained<Self>;
        #[unsafe(method(setComputeUnits:))]
        fn set_units(&self, units: isize);
        #[unsafe(method(setOptimizationHints:))]
        fn set_hints(&self, hints: &MLOptimizationHints);
    );
}

impl MLOptimizationHints {
    extern_methods!(
        #[unsafe(method(new))]
        fn new() -> Retained<Self>;
        #[unsafe(method(setSpecializationStrategy:))]
        fn set_strategy(&self, strategy: isize);
        #[unsafe(method(setReshapeFrequency:))]
        fn set_reshape(&self, frequency: isize);
    );
}

impl MLMultiArray {
    extern_methods!(
        #[unsafe(method(initWithPixelBuffer:shape:))]
        unsafe fn over(
            this: Allocated<Self>,
            buffer: &CVPixelBuffer,
            shape: &NSArray<NSNumber>,
        ) -> Retained<Self>;
    );
}

impl MLDictionaryFeatureProvider {
    extern_methods!(
        #[unsafe(method(initWithDictionary:error:_))]
        unsafe fn of(
            this: Allocated<Self>,
            features: &NSDictionary<NSString, AnyObject>,
        ) -> Answer<Self>;
    );
}

impl MLPredictionOptions {
    extern_methods!(
        #[unsafe(method(new))]
        fn new() -> Retained<Self>;
        #[unsafe(method(setOutputBackings:))]
        unsafe fn set_outputs(&self, outputs: &NSDictionary<NSString, AnyObject>);
    );
}

/// A half float for each channel, line and column of a picture, over a buffer that is as wide as one line and as high as
/// the lines of all channels together.
pub(super) fn array(buffer: &CVPixelBuffer, shape: [u32; 3]) -> Retained<MLMultiArray> {
    let [channels, height, width] = shape;
    let shape = [1, channels, height, width].map(|side| NSNumber::new_usize(side as usize));
    let shape = NSArray::from_retained_slice(&shape);
    // SAFETY: the buffer has one channel of half floats, and the sides that this class asks for. It keeps the buffer.
    unsafe { MLMultiArray::over(MLMultiArray::alloc(), buffer, &shape) }
}

/// Turns a package into the form that is loaded, in a folder for temporary files. Returns where.
pub(super) fn compile(package: &Path) -> Result<PathBuf, MediaError> {
    /// It takes 0.03 seconds.
    const LIMIT: Duration = Duration::from_secs(30);
    let (answer, answered) = mpsc::channel();
    let handler = RcBlock::new(move |made: *mut NSURL, error: *mut NSError| {
        guard(|| {
            // SAFETY: both are valid during the call, or null.
            let (made, error) = unsafe { (made.as_ref(), error.as_ref()) };
            let path = made.and_then(|made| made.path());
            let path = path.map(|path| PathBuf::from(path.to_string()));
            let _ = answer.send(path.ok_or_else(|| failed(error)));
        });
    });
    // SAFETY: Core ML copies the block, which owns nothing but its end of the channel.
    unsafe { MLModel::compile(&url(package), &handler) };
    answered
        .recv_timeout(LIMIT)
        .unwrap_or(Err(MediaError::Timeout("Core ML")))
}

/// A network that is ready to run, with what it reads and what it writes.
pub(super) struct Model {
    model: Retained<MLModel>,
    input: Retained<MLDictionaryFeatureProvider>,
    options: Retained<MLPredictionOptions>,
}

// SAFETY: Core ML's objects may be used and released on any thread, and nothing changes the arrays and the options.
unsafe impl Send for Model {}
// SAFETY: as above. A model makes one prediction at a time, which `NeuralNet` sees to.
unsafe impl Sync for Model {}

impl Model {
    /// The first time that this Mac sees a network, macOS prepares it for the Neural Engine, for a second or longer.
    pub(super) fn load(
        compiled: &Path,
        units: Units,
        [input, output]: [&MLMultiArray; 2],
    ) -> Result<Model, MediaError> {
        let (with, hints) = (MLModelConfiguration::new(), MLOptimizationHints::new());
        hints.set_strategy(FOR_SPEED);
        hints.set_reshape(FOR_SPEED);
        with.set_hints(&hints);
        with.set_units(units as isize);
        let options = MLPredictionOptions::new();
        // SAFETY: the names are those in the program, and the arrays have the shapes that are written there.
        let (input, model) = unsafe {
            options.set_outputs(&named(OUTPUT, output));
            let new = MLDictionaryFeatureProvider::alloc();
            (
                MLDictionaryFeatureProvider::of(new, &named(INPUT, input)),
                MLModel::load(&url(compiled), &with),
            )
        };
        Ok(Model {
            model: model.map_err(|error| failed(Some(&error)))?,
            input: input.map_err(|error| failed(Some(&error)))?,
            options,
        })
    }

    /// Returns when the output is complete.
    pub(super) fn run(&self) -> Result<(), MediaError> {
        // SAFETY: nobody writes to the arrays meanwhile, as `NeuralNet` asks for.
        let made = unsafe { self.model.predict(&self.input, &self.options) };
        made.map(drop).map_err(|error| failed(Some(&error)))
    }

    /// Returns at once, and calls `done` when the output is complete, on a thread of Core ML.
    pub(super) fn start(&self, done: impl FnOnce(Result<(), MediaError>) + Send + 'static) {
        let once = Mutex::new(Some(done));
        let handler = RcBlock::new(move |made: *mut NSObject, error: *mut NSError| {
            guard(|| {
                // SAFETY: the error, if there is one, is valid during the call.
                let error = unsafe { error.as_ref() };
                let done = once.lock().unwrap_or_else(PoisonError::into_inner).take();
                if let Some(done) = done {
                    done(if made.is_null() {
                        Err(failed(error))
                    } else {
                        Ok(())
                    });
                }
            });
        });
        // SAFETY: as for `run`. Core ML copies the block, and keeps the model and the arrays until it has called it.
        unsafe { self.model.start(&self.input, &self.options, &handler) };
    }
}

fn named(name: &str, array: &MLMultiArray) -> Retained<NSDictionary<NSString, AnyObject>> {
    let array: &AnyObject = array.as_super().as_super();
    NSDictionary::from_slices(&[&*NSString::from_str(name)], &[array])
}

fn url(path: &Path) -> Retained<NSURL> {
    NSURL::fileURLWithPath(&NSString::from_str(&path.to_string_lossy()))
}

fn failed(error: Option<&NSError>) -> MediaError {
    let message = error.map(|error| error.localizedDescription().to_string());
    MediaError::CoreMl(message.unwrap_or_else(|| "no reason given".to_owned()))
}
