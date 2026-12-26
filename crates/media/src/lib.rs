//! Apple framework layer: GPU context, video frames, and the synthetic scene used to score them.

mod applechoice;
mod appleconvert;
mod appleflow;
mod applegen;
mod applequick;
mod audio;
mod awake;
mod capture;
mod change;
#[cfg(feature = "measure")]
mod chart;
mod damage;
mod demo;
mod detail;
mod display;
mod frame;
mod framegen;
mod generator;
mod glow;
mod governor;
mod gpu;
mod guard;
mod headroom;
#[cfg(feature = "measure")]
mod held;
mod hybrid;
mod levels;
mod margin;
#[cfg(feature = "measure")]
mod measure;
mod meter;
mod modes;
mod motion;
mod motiontest;
mod neuralnet;
mod pipeline;
mod processor;
mod renderer;
mod response;
mod source;
mod still;
mod synthetic;
#[cfg(feature = "measure")]
mod threads;
mod upscale;

pub use applechoice::AppleWay;
pub use applegen::AppleTimings;
pub use audio::{
    AudioInput, AudioOutput, Controls, Sound, SoundLink, SoundState, SoundStats, SoundStatus,
    pair_audio_input,
};
pub use awake::{keep_awake, kept_awake};
pub use capture::{
    CameraAccess, Capture, CaptureStats, DeviceInfo, DeviceKind, FrameSink, camera_access, now_ns,
    request_camera_access, run_main_loop,
};
pub use change::{ChangeMeter, FrameSample};
pub use demo::Demo;
pub use frame::{Frame, FramePool, Texture, psnr_luma};
pub use framegen::{FrameGen, FrameGenEngine, FrameGenParams, Pair, PairTimings, Verdict};
pub use generator::{SMOOTH_PIXELS, able, generates, params, quality};
pub use governor::Slow;
pub use gpu::{CommandBuffer, ComputePipeline, Gpu, Library};
pub use guard::guard;
pub use headroom::Headroom;
#[cfg(feature = "measure")]
pub use held::Held;
pub use levels::Levels;
#[cfg(feature = "measure")]
pub use meter::{Captured, Presented};
pub use meter::{Stats, Totals, Trouble};
pub use modes::{
    CaptureMode, ProbeMeter, ProbeResult, Wanted, choose_probed, is_steady, probe_candidates,
    rank_modes,
};
pub use motion::{MotionEstimator, MotionField};
pub use motiontest::{MotionSpeed, test_lanes};
pub use neuralnet::{NeuralNet, Side, Weights};
pub use pipeline::{Condition, Pipeline, enlarges, plan_input};
pub use renderer::{Look, Push, Renderer};
pub use response::{Responds, Rhythm, Strength, is_slow_panel};
pub use source::{Damage, ModeTrial, Source, SourceConfig, SourceStatus, probe_mode};
pub use synthetic::{Rect, SyntheticScene};
#[cfg(feature = "measure")]
pub use threads::Threads;
pub use upscale::{
    Cells, DetailNet, Restored, Restorer, Started, UpscaleBase, UpscaleEngine, Upscaled, Upscaler,
};

/// What can go wrong between us and the Apple frameworks.
#[derive(Clone, Debug, PartialEq)]
pub enum MediaError {
    /// This Mac has no Metal GPU.
    NoGpu,
    /// A framework refused to create an object and gave no reason.
    Create(&'static str),
    /// A CoreVideo call failed with this `CVReturn`.
    CoreVideo { call: &'static str, code: i32 },
    /// A VideoToolbox call failed with this `OSStatus`.
    VideoToolbox { call: &'static str, code: i32 },
    /// A CoreAudio call failed with this `OSStatus`.
    CoreAudio { call: &'static str, code: i32 },
    /// The sound of this device cannot be used as it is, for this reason.
    Sound(&'static str),
    /// A framework did not answer in time.
    Timeout(&'static str),
    /// The GPU could not run a command buffer. Holds Metal's message.
    Gpu(String),
    /// The Metal compiler's own message, with the shader file and line.
    ShaderCompile(String),
    /// No shader function has this name.
    MissingShader(String),
    /// Metal could not build a pipeline from a compiled shader.
    Pipeline { name: String, message: String },
    /// The buffer is not 8-bit biplanar 4:2:0 in video range (`420v`). Holds its format code.
    PixelFormat(u32),
    /// The buffer is not backed by an IOSurface, so the GPU cannot use it without a copy.
    NoIoSurface,
    /// NV12 needs an even width and height above zero.
    Size { w: usize, h: usize },
    /// Two frames that must have the same size do not.
    SizeMismatch { a: (u32, u32), b: (u32, u32) },
    /// The NV12 bytes do not match the frame size.
    ByteCount { expected: usize, got: usize },
    /// macOS does not let this app use cameras, or has not asked the user yet.
    NoCameraAccess(CameraAccess),
    /// The capture device is not connected, or was unplugged.
    DeviceGone,
    /// Another app holds the capture device.
    DeviceBusy,
    /// The capture device does not offer this mode.
    NoSuchMode(CaptureMode),
    /// The capture device was told to use one mode and runs in another, or does not say in which.
    WrongMode {
        asked: CaptureMode,
        got: Option<CaptureMode>,
    },
    /// AVFoundation refused. Holds its message.
    Capture(String),
    /// Core ML refused, or a file for it could not be written. Holds the message.
    CoreMl(String),
    /// Core ML would run the network on the CPU.
    NoNeuralEngine,
    /// The weights of a network cannot be used, for this reason.
    Weights(&'static str),
}

impl std::fmt::Display for MediaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoGpu => write!(f, "no Metal GPU found"),
            Self::Create(what) => write!(f, "could not create {what}"),
            Self::CoreVideo { call, code }
            | Self::VideoToolbox { call, code }
            | Self::CoreAudio { call, code } => {
                write!(f, "{call} failed with code {code}")
            }
            Self::Sound(why) => write!(f, "sound cannot be used: {why}"),
            Self::Timeout(what) => write!(f, "{what} did not answer in time"),
            Self::Gpu(message) => write!(f, "GPU error: {message}"),
            Self::ShaderCompile(message) => write!(f, "shader compile error: {message}"),
            Self::MissingShader(name) => write!(f, "no shader named {name}"),
            Self::Pipeline { name, message } => write!(f, "pipeline {name}: {message}"),
            Self::PixelFormat(code) => {
                let text = String::from_utf8_lossy(&code.to_be_bytes()).into_owned();
                write!(f, "pixel format {text:?} ({code}) is not 420v")
            }
            Self::NoIoSurface => write!(f, "pixel buffer has no IOSurface"),
            Self::Size { w, h } => write!(f, "{w}x{h} is not a valid NV12 size"),
            Self::SizeMismatch { a, b } => {
                write!(f, "frame sizes differ: {}x{} and {}x{}", a.0, a.1, b.0, b.1)
            }
            Self::ByteCount { expected, got } => {
                write!(f, "expected {expected} NV12 bytes, got {got}")
            }
            Self::NoCameraAccess(CameraAccess::NotAsked) => {
                write!(f, "macOS has not asked for camera access yet")
            }
            Self::NoCameraAccess(_) => write!(f, "camera access is turned off for this app"),
            Self::DeviceGone => write!(f, "the capture device is not connected"),
            Self::DeviceBusy => write!(f, "another app is using the capture device"),
            Self::NoSuchMode(mode) => write!(f, "the capture device does not offer {mode}"),
            Self::WrongMode { asked, got } => {
                let got = got.map_or("an unknown mode".to_owned(), |mode| mode.to_string());
                write!(f, "asked the capture device for {asked}, got {got}")
            }
            Self::Capture(message) => write!(f, "capture error: {message}"),
            Self::CoreMl(message) => write!(f, "Core ML: {message}"),
            Self::NoNeuralEngine => {
                write!(f, "the network does not run on the Neural Engine")
            }
            Self::Weights(why) => write!(f, "weights of a network: {why}"),
        }
    }
}

impl std::error::Error for MediaError {}
