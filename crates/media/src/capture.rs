//! Video from a capture card through AVFoundation.
//!
//! Only external devices are ever listed or opened, so the Mac's own camera and an iPhone cannot be.

use std::mem::ManuallyDrop;
use std::panic::AssertUnwindSafe;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use b30_core::cadence::Change;
use block2::RcBlock;
use dispatch2::{DispatchQoS, DispatchQueue, DispatchQueueAttr, DispatchRetained};
use objc2::rc::{Allocated, Retained, autoreleasepool};
use objc2::runtime::{AnyObject, Bool, NSObject, NSObjectProtocol, ProtocolObject};
use objc2::{AnyThread, DefinedClass, define_class, msg_send};
use objc2_av_foundation::*;
use objc2_core_foundation::{CFRunLoop, CFRunLoopRunResult, CFString, kCFRunLoopDefaultMode};
use objc2_core_media::{
    CMClock, CMFormatDescription, CMSampleBuffer, CMSyncConvertTime, CMTime, CMTimeFlags,
    CMVideoFormatDescriptionGetDimensions,
};
use objc2_core_video::{
    kCVPixelBufferIOSurfacePropertiesKey, kCVPixelBufferMetalCompatibilityKey,
    kCVPixelBufferPixelFormatTypeKey, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
};
use objc2_foundation::{
    NSArray, NSDictionary, NSError, NSNotification, NSNotificationCenter, NSNumber, NSString,
};

use crate::MediaError;
use crate::change::{ChangeMeter, FrameSample};
use crate::frame::Frame;
use crate::guard;
use crate::levels::LevelMeter;
use crate::meter::Transports;
use crate::modes::CaptureMode;

/// CoreAudio's transport code for USB, which AVFoundation uses as well.
const USB: i32 = i32::from_be_bytes(*b"usb ");
/// USB vendor and product of the chips in capture cards, in decimal as they appear in a model ID, and vendors that
/// make nothing but cards. A card without a name of its own calls itself something like "USB Video".
///
/// The products of MacroSilicon are listed one by one, because its numbers are on other things as well, such as
/// 534d:6021, a display adapter (usb.ids). Sources: docs/hardware.md of github.com/libre213x/libre213x for 345f, a
/// Linux log of 345f:2130 named "USB3 Video" (hackaday.io/project/196140), and sound/usb/quirks-table.h of Linux
/// for 534d. The firmware can be given other numbers; such a card is `Unknown`.
const CHIPS: [&str; 7] = [
    "VendorID_13407 ProductID_8496", // 345f:2130, MS2130
    "VendorID_13407 ProductID_8497", // 345f:2131, MS2131
    "VendorID_13407 ProductID_8498", // 345f:2132, MS2130S, which is in the Hagibis UHC08
    "VendorID_13407 ProductID_8499", // 345f:2133, MS2131S
    "VendorID_21325 ProductID_8457", // 534d:2109, MS2109
    "VendorID_21325 ProductID_33",   // 534d:0021, MS2100 and MS2106
    "VendorID_10549",                // Magewell
];
/// USB vendors that make both cards and webcams. A card of theirs has to say that it is one.
const MIXED_VENDORS: [&str; 2] = [
    "VendorID_4057", // Elgato
    "VendorID_1994", // AVerMedia
];
/// USB vendors that make webcams and no cards.
const CAMERA_VENDORS: [&str; 2] = [
    "VendorID_1133", // Logitech
    "VendorID_1452", // Apple
];
/// Parts of the names of cards and of cameras.
const CARD_WORDS: [&str; 4] = ["capture", "hagibis", "uhc08", "cam link"];
const CAMERA_WORDS: [&str; 11] = [
    "camera",
    "webcam",
    "facecam",
    "brio",
    "kiyo",
    "insta360",
    "obsbot",
    "iphone",
    "ipad",
    "ptz",
    "conference",
];
/// Whole words in the names of cards of [`MIXED_VENDORS`]. From any other vendor HDMI alone says nothing: cameras
/// and docks have it as well.
const MIXED_CARD_NAMES: [&str; 10] = [
    "hdmi",
    "hd60",
    "4k60",
    "4k x",
    "4k s",
    "4k pro",
    "live gamer",
    "live streamer cap",
    "extremecap",
    "lgp",
];
/// A timestamp further than this from the arrival is not on the clock we think.
const MAX_TRANSPORT_NS: u64 = 1_000_000_000;

/// Nanoseconds on the clock that frames arrive by: the host clock of CoreMedia and Core Animation, which is
/// also that of `Instant`. It stands still while the Mac sleeps.
pub fn now_ns() -> u64 {
    unsafe extern "C" {
        safe fn clock_gettime_nsec_np(clock: u32) -> u64;
    }
    const CLOCK_UPTIME_RAW: u32 = 8;
    clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
}

/// Lets the main thread do for a while what an app does all the time: without it macOS does not tell a
/// command line program about devices that come and go.
pub fn run_main_loop(time: Duration) {
    // SAFETY: a constant that CoreFoundation defines.
    let mode = unsafe { kCFRunLoopDefaultMode };
    let end = Instant::now() + time;
    while let Some(left) = end.checked_duration_since(Instant::now()) {
        let result = CFRunLoop::run_in_mode(mode, left.as_secs_f64(), false);
        if result == CFRunLoopRunResult::Finished {
            // Nothing to wait for, so it returned at once.
            std::thread::sleep(left.min(Duration::from_millis(50)));
        }
    }
}

/// Gets the frames, on the capture queue. Must return quickly and not wait for the GPU or other threads:
/// a frame that arrives meanwhile is dropped. Waiting for the main thread can also hang the app, because
/// closing a capture waits for this.
pub trait FrameSink: Send {
    /// `d` is ready for `Cadence::read`; its grid is [`ChangeMeter::grid_points`].
    ///
    /// Let go of the frame soon. The system has few buffers for a device and stops sending when all are
    /// in use.
    fn frame(&mut self, f: Frame, d: Change);

    /// The next frame does not continue the last one: the video was reopened, or its size is new. Comes before
    /// the first frame. `signal_hz` is the nominal rate of the mode, as `Cadence::new` takes it. Not sent by
    /// [`Capture`](crate::Capture) itself.
    fn reset(&mut self, _size: (u32, u32), _signal_hz: u32) {}
}

/// Whether macOS lets this app use cameras, which capture cards are to it, or microphones, which their sound is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CameraAccess {
    NotAsked,
    Allowed,
    /// Refused by the user, or by a rule on this Mac.
    Denied,
}

pub fn camera_access() -> CameraAccess {
    access(media_type())
}

/// The same for microphones. Asks nobody.
pub(crate) fn microphone_access() -> CameraAccess {
    access(sound_type())
}

fn access(media: Option<&AVMediaType>) -> CameraAccess {
    let Some(media) = media else {
        return CameraAccess::Denied;
    };
    // SAFETY: a plain query with a media type that AVFoundation defines.
    match unsafe { AVCaptureDevice::authorizationStatusForMediaType(media) } {
        AVAuthorizationStatus::Authorized => CameraAccess::Allowed,
        AVAuthorizationStatus::NotDetermined => CameraAccess::NotAsked,
        _ => CameraAccess::Denied,
    }
}

/// Lets macOS ask the user, if it has not before. `then` gets the answer later, on any thread. The app must
/// have a camera usage text in its Info.plist.
pub fn request_camera_access(then: impl Fn(bool) + Send + 'static) {
    request_access(media_type(), then);
}

/// The same for microphones. The usage text is another one.
pub(crate) fn request_microphone_access(then: impl Fn(bool) + Send + 'static) {
    request_access(sound_type(), then);
}

fn request_access(media: Option<&AVMediaType>, then: impl Fn(bool) + Send + 'static) {
    let Some(media) = media else {
        return then(false);
    };
    let handler = RcBlock::new(move |granted: Bool| {
        // A panic must not reach Objective-C.
        guard(|| then(granted.as_bool()));
    });
    // SAFETY: the media type is one of the two allowed. AVFoundation copies the block, so it may outlive
    // this call, and it is Send as it is called on another thread.
    unsafe { AVCaptureDevice::requestAccessForMediaType_completionHandler(media, &handler) };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceKind {
    Card,
    /// Made by software, like the OBS Virtual Camera.
    Virtual,
    /// A known webcam or phone. Never opened unless the user picks it.
    Camera,
    /// A USB video device that is neither known as a card nor as a camera. Opened only when the user says so, see
    /// [`SourceConfig::allowed`](crate::SourceConfig::allowed).
    Unknown,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DeviceInfo {
    /// Belongs to this device in this USB port; another port gives another one.
    pub id: String,
    pub name: String,
    /// The same for all devices of a kind, in any port. What works for a card is best kept by it.
    pub model: String,
    pub kind: DeviceKind,
    pub modes: Vec<CaptureMode>,
}

impl DeviceInfo {
    /// What a choice of the user is remembered by: model and name. Many products have the same generic numbers in
    /// their model, and a choice for one of them is none for the others.
    pub fn choice(&self) -> String {
        // Tabs and line ends are what a list of choices is split at.
        let plain = |text: &str| text.replace(['\t', '\n', '\r'], " ");
        format!("{}\t{}", plain(&self.model), plain(&self.name))
    }
}

/// How a capture went so far.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CaptureStats {
    /// Frames handed on.
    pub delivered: u64,
    /// Those among them whose picture the card damaged, see [`FrameSample::damaged`].
    pub damaged: u64,
    /// Those that took more than 12 ms longer than usual from the card to here, see [`Totals::tardy`](crate::Totals::tardy).
    pub tardy: u64,
    /// Frames the system dropped because the one before was still being handled.
    pub dropped: u64,
    /// Frames that could not be used, for example without a picture.
    pub unusable: u64,
    /// Frames during which the receiver panicked.
    pub panicked: u64,
}

/// A running capture. Dropping it stops the device, waits for a frame that is being handled, and lets go of
/// the device, so do not drop it from inside the receiver of its frames.
pub struct Capture {
    device: Retained<AVCaptureDevice>,
    // `drop` lets go of these two, inside a pool.
    session: ManuallyDrop<Retained<AVCaptureSession>>,
    output: ManuallyDrop<Retained<AVCaptureVideoDataOutput>>,
    // AVFoundation does not retain it, so it must live until `drop` has unset it and drained the queue.
    receiver: Retained<Receiver>,
    queue: DispatchRetained<DispatchQueue>,
    observer: Option<Retained<ProtocolObject<dyn NSObjectProtocol>>>,
    locked: bool,
    started: bool,
}

impl Capture {
    /// External video devices that are connected now, whether or not access is allowed.
    pub fn devices() -> Vec<DeviceInfo> {
        autoreleasepool(|_| external_devices().iter().map(|d| describe(d)).collect())
    }

    /// Starts sending frames to `sink`. Blocks until the device runs, which can take a second or more.
    pub fn open(
        id: &str,
        m: &CaptureMode,
        mut sink: Box<dyn FrameSink>,
    ) -> Result<Capture, MediaError> {
        Capture::watch(id, m, move |frame, sample| {
            if !sample.held {
                sink.frame(frame, sample.change);
            }
        })
    }

    /// Like [`Capture::open`], with everything that is known about each frame. Fails with
    /// [`MediaError::WrongMode`] if the device does not run in the mode it was asked for.
    pub fn watch(
        id: &str,
        m: &CaptureMode,
        on_frame: impl FnMut(Frame, &FrameSample) + Send + 'static,
    ) -> Result<Capture, MediaError> {
        let capture = Capture::watch_unchecked(id, m, on_frame)?;
        match capture.mismatch(m) {
            Some(error) => Err(error),
            None => Ok(capture),
        }
    }

    /// Like [`Capture::watch`], but takes any mode the device ends up in. See [`Capture::mismatch`].
    pub fn watch_unchecked(
        id: &str,
        m: &CaptureMode,
        on_frame: impl FnMut(Frame, &FrameSample) + Send + 'static,
    ) -> Result<Capture, MediaError> {
        let access = camera_access();
        if access != CameraAccess::Allowed {
            return Err(MediaError::NoCameraAccess(access));
        }
        autoreleasepool(|_| {
            let device = external_devices()
                .into_iter()
                // SAFETY: a plain property.
                .find(|d| unsafe { d.uniqueID() }.to_string() == id)
                .ok_or(MediaError::DeviceGone)?;
            let handling = Handling {
                eyes: Eyes::new(m),
                transports: Transports::new(),
                on_frame: Box::new(on_frame),
            };
            let mut capture = caught(|| {
                let attributes =
                    DispatchQueueAttr::with_qos_class(None, DispatchQoS::UserInteractive, 0);
                Ok(Capture {
                    device,
                    // SAFETY: plain constructors.
                    session: ManuallyDrop::new(unsafe { AVCaptureSession::new() }),
                    // SAFETY: as above.
                    output: ManuallyDrop::new(unsafe { AVCaptureVideoDataOutput::new() }),
                    receiver: Receiver::new(handling),
                    queue: DispatchQueue::new("bye30fps.capture", Some(&attributes)),
                    observer: None,
                    locked: false,
                    started: false,
                })
            })?;
            // Whatever fails from here on, dropping `capture` undoes it.
            capture.configure(m)?;
            capture.observe_errors();
            capture.start()?;
            Ok(capture)
        })
    }

    fn configure(&mut self, m: &CaptureMode) -> Result<(), MediaError> {
        // SAFETY: plain calls in the order AVFoundation documents. It throws when it does not accept a value,
        // which `caught` turns into an error.
        caught(|| {
            unsafe { self.session.beginConfiguration() };
            Ok(())
        })?;
        let result = caught(|| self.connect(m));
        // SAFETY: as above. Starting or stopping inside a configuration would throw.
        caught(|| {
            unsafe { self.session.commitConfiguration() };
            Ok(())
        })?;
        result
    }

    fn connect(&mut self, m: &CaptureMode) -> Result<(), MediaError> {
        let (device, session, output) = (&self.device, &self.session, &self.output);
        // SAFETY: see `configure`.
        unsafe {
            let input =
                AVCaptureDeviceInput::deviceInputWithDevice_error(device).map_err(failed)?;
            if !session.canAddInput(&input) {
                return Err(MediaError::DeviceBusy);
            }
            session.addInput(&input);

            let (format, duration) = find_format(device, m).ok_or(MediaError::NoSuchMode(*m))?;
            device.lockForConfiguration().map_err(failed)?;
            // The lock is kept while the capture lives. Without it the session, or another app, may choose
            // another mode.
            self.locked = true;
            device.setActiveFormat(&format);
            device.setActiveVideoMinFrameDuration(duration);
            device.setActiveVideoMaxFrameDuration(duration);

            // The device keeps sending its own format; the system converts to what the GPU code expects.
            output.setAlwaysDiscardsLateVideoFrames(true);
            output.setVideoSettings(Some(&video_settings()));
            // SAFETY: the method takes an object with this protocol, which is not retained, and a serial
            // queue, which is. `drop` unsets the delegate before `receiver` is released.
            let delegate: &ProtocolObject<dyn AVCaptureVideoDataOutputSampleBufferDelegate> =
                ProtocolObject::from_ref(&*self.receiver);
            let () = msg_send![&**output, setSampleBufferDelegate: delegate, queue: &*self.queue];
            if !session.canAddOutput(output) {
                return Err(MediaError::Create("video output for the capture device"));
            }
            session.addOutput(output);
        }
        Ok(())
    }

    fn start(&mut self) -> Result<(), MediaError> {
        self.started = true;
        // SAFETY: the session is configured, and nothing else uses it.
        let (running, clock) = caught(|| unsafe {
            self.session.startRunning();
            Ok((
                self.session.isRunning(),
                self.session.synchronizationClock(),
            ))
        })?;
        if let Some(clock) = clock {
            _ = self.receiver.ivars().clock.set(clock);
        }
        if running {
            Ok(())
        } else if !self.is_connected() {
            Err(MediaError::DeviceGone)
        } else {
            Err(self.problem().unwrap_or(MediaError::DeviceBusy))
        }
    }

    /// Keeps what the session says when it stops by itself.
    fn observe_errors(&mut self) {
        let errors = self.receiver.ivars().errors.clone();
        let block = RcBlock::new(move |notification: NonNull<NSNotification>| {
            // A panic must not reach Objective-C.
            guard(|| {
                // SAFETY: the notification is valid during this call.
                let error = session_error(unsafe { notification.as_ref() });
                errors.lock().session = Some(error);
            });
        });
        // SAFETY: the block may be called on any thread: it holds only an Arc around a lock. The center keeps
        // the block until `drop` removes the observer, and nothing in it refers to this capture.
        self.observer = Some(unsafe {
            NSNotificationCenter::defaultCenter().addObserverForName_object_queue_usingBlock(
                Some(AVCaptureSessionRuntimeErrorNotification),
                Some(&self.session),
                None,
                &block,
            )
        });
    }

    /// Why no usable frames arrive, if there is a known reason: the session stopped, or the last frame could
    /// not be used.
    pub fn problem(&self) -> Option<MediaError> {
        let ivars = self.receiver.ivars();
        let errors = ivars.errors.lock();
        let frame = || {
            ivars
                .last_failed
                .load(Relaxed)
                .then(|| errors.frame.clone())
        };
        errors.session.clone().or_else(|| frame().flatten())
    }

    pub fn stats(&self) -> CaptureStats {
        let counters = &self.receiver.ivars().counters;
        CaptureStats {
            delivered: counters.delivered.load(Relaxed),
            damaged: counters.damaged.load(Relaxed),
            tardy: counters.tardy.load(Relaxed),
            dropped: counters.dropped.load(Relaxed),
            unusable: counters.unusable.load(Relaxed),
            panicked: counters.panicked.load(Relaxed),
        }
    }

    /// False once the device was unplugged. It stays false, also when the device comes back.
    pub fn is_connected(&self) -> bool {
        // SAFETY: a plain property.
        unsafe { self.device.isConnected() }
    }

    /// [`MediaError::WrongMode`] if the device says it is in another mode than `asked`. The session has presets
    /// of its own and may have overruled us.
    pub fn mismatch(&self, asked: &CaptureMode) -> Option<MediaError> {
        check_mode(asked, self.active_mode()).err()
    }

    /// Whether macOS stands ready to draw balloons and the like into the pictures, as it does for any camera in modes that it
    /// can do that in. Then it has loaded what that takes into this process.
    pub fn can_react(&self) -> bool {
        // SAFETY: a plain property.
        unsafe { self.device.canPerformReactionEffects() }
    }

    /// The mode the device says it is in. Its rate is not finite if the device does not tell.
    pub fn active_mode(&self) -> Option<CaptureMode> {
        autoreleasepool(|_| {
            // SAFETY: plain properties.
            let (format, duration) = unsafe {
                (
                    self.device.activeFormat(),
                    self.device.activeVideoMinFrameDuration(),
                )
            };
            let mut mode = *format_modes(&format).first()?;
            // SAFETY: arithmetic on a value.
            mode.fps = 1.0 / unsafe { duration.seconds() };
            Some(mode)
        })
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        autoreleasepool(|_| {
            if let Some(observer) = self.observer.take() {
                let observer: &AnyObject = (*observer).as_ref();
                // SAFETY: this is what the center gave us for the block.
                unsafe { NSNotificationCenter::defaultCenter().removeObserver(observer) };
            }
            // SAFETY: a nil delegate with a nil queue is how one is removed.
            _ = caught(|| unsafe {
                let none: Option<
                    &ProtocolObject<dyn AVCaptureVideoDataOutputSampleBufferDelegate>,
                > = None;
                let queue: Option<&DispatchQueue> = None;
                let () = msg_send![&*self.output, setSampleBufferDelegate: none, queue: queue];
                Ok(())
            });
            if self.started {
                // SAFETY: the session is not being configured.
                _ = caught(|| {
                    unsafe { self.session.stopRunning() };
                    Ok(())
                });
            }
            // A call to the receiver that was already queued is over when this returns, so it can be
            // released, and nothing reaches `on_frame` any more.
            self.queue.exec_sync(|| ());
            if self.locked {
                // SAFETY: `connect` took the lock.
                _ = caught(|| {
                    unsafe { self.device.unlockForConfiguration() };
                    Ok(())
                });
            }
            // A session leaves something in the pool when it goes. The thread that opens and closes captures lives as long as
            // the app, so outside of a pool that would stay: 1.5 KB each time.
            // SAFETY: nothing uses them after this.
            unsafe {
                ManuallyDrop::drop(&mut self.output);
                ManuallyDrop::drop(&mut self.session);
            }
        });
    }
}

pub(crate) type OnFrame = Box<dyn FnMut(Frame, &FrameSample) + Send>;

/// Looks at every frame of one capture before it is handed on.
pub(crate) struct Eyes {
    meter: ChangeMeter,
    levels: LevelMeter,
}

impl Eyes {
    pub(crate) fn new(m: &CaptureMode) -> Eyes {
        Eyes {
            meter: ChangeMeter::new(m.nominal_fps()),
            levels: LevelMeter::new(m.compressed),
        }
    }

    /// The frame with its levels, and what there is to say about it.
    pub(crate) fn see(&mut self, frame: Frame) -> Result<(Frame, FrameSample), MediaError> {
        // What is black goes by the levels. A picture that is all black says nothing about them, so what is known of them before
        // is right for it.
        let before = self.levels.expect(frame.arrival_ns());
        let frame = frame.with_levels(before);
        let sample = self.meter.measure(&frame)?;
        let levels = self.levels.watch(&frame, &sample)?;
        let frame = if levels == before {
            frame
        } else {
            frame.with_levels(levels)
        };
        Ok((frame, sample))
    }
}

/// What the capture queue works with.
struct Handling {
    eyes: Eyes,
    transports: Transports,
    on_frame: OnFrame,
}

#[derive(Default)]
struct Counters {
    delivered: AtomicU64,
    damaged: AtomicU64,
    tardy: AtomicU64,
    dropped: AtomicU64,
    unusable: AtomicU64,
    panicked: AtomicU64,
}

/// What went wrong last. Written only when something does.
#[derive(Default)]
struct Errors {
    session: Option<MediaError>,
    frame: Option<MediaError>,
}

#[derive(Clone, Default)]
struct SharedErrors(Arc<Mutex<Errors>>);

impl SharedErrors {
    fn lock(&self) -> MutexGuard<'_, Errors> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

struct ReceiverIvars {
    // Only the serial capture queue takes this lock, so it never waits.
    handling: Mutex<Handling>,
    /// The clock of the frames' timestamps. Known once the session runs.
    clock: OnceLock<Retained<CMClock>>,
    counters: Counters,
    errors: SharedErrors,
    /// Whether the last frame could not be used, which `errors` then explains.
    last_failed: AtomicBool,
}

define_class!(
    // SAFETY: NSObject has no rules for subclasses, and there is no Drop. AVFoundation calls the methods on
    // the capture queue while other threads read the counters and errors and set `clock`. That is sound because every
    // field may be used from several threads: a lock around Send contents, a CMClock, which CoreMedia lets
    // any thread use, behind a OnceLock, locked errors, and atomics.
    #[unsafe(super(NSObject))]
    #[name = "Bye30FPSCaptureReceiver"]
    #[ivars = ReceiverIvars]
    struct Receiver;

    unsafe impl NSObjectProtocol for Receiver {}

    unsafe impl AVCaptureVideoDataOutputSampleBufferDelegate for Receiver {
        #[unsafe(method(captureOutput:didOutputSampleBuffer:fromConnection:))]
        unsafe fn did_output(
            &self,
            _output: &AVCaptureOutput,
            sample: &CMSampleBuffer,
            _connection: &AVCaptureConnection,
        ) {
            let arrival_ns = now_ns();
            #[cfg(feature = "measure")]
            crate::threads::capturing(|| self.handle(sample, arrival_ns));
            #[cfg(not(feature = "measure"))]
            self.handle(sample, arrival_ns);
        }

        #[unsafe(method(captureOutput:didDropSampleBuffer:fromConnection:))]
        unsafe fn did_drop(
            &self,
            _output: &AVCaptureOutput,
            _sample: &CMSampleBuffer,
            _connection: &AVCaptureConnection,
        ) {
            self.ivars().counters.dropped.fetch_add(1, Relaxed);
        }
    }
);

impl Receiver {
    fn new(handling: Handling) -> Retained<Self> {
        let this: Allocated<Self> = Self::alloc();
        let this = this.set_ivars(ReceiverIvars {
            handling: Mutex::new(handling),
            clock: OnceLock::new(),
            counters: Counters::default(),
            errors: SharedErrors::default(),
            last_failed: AtomicBool::new(false),
        });
        // SAFETY: NSObject's init has this signature.
        unsafe { msg_send![super(this), init] }
    }

    fn handle(&self, sample: &CMSampleBuffer, arrival_ns: u64) {
        // A panic must not reach Objective-C. It costs this frame only.
        let result = guard(|| autoreleasepool(|_| self.receive(sample, arrival_ns)));
        let ivars = self.ivars();
        let counters = &ivars.counters;
        let failed = matches!(result, Some(Err(_)));
        let counter = match result {
            Some(Ok(())) => &counters.delivered,
            Some(Err(error)) => {
                ivars.errors.lock().frame = Some(error);
                &counters.unusable
            }
            None => &counters.panicked,
        };
        counter.fetch_add(1, Relaxed);
        ivars.last_failed.store(failed, Relaxed);
    }

    fn receive(&self, sample: &CMSampleBuffer, arrival_ns: u64) -> Result<(), MediaError> {
        // SAFETY: the sample is valid during this call. The pixels are retained and stay valid after it.
        let (buffer, stamp) = unsafe { (sample.image_buffer(), sample.presentation_time_stamp()) };
        let buffer = buffer.ok_or(MediaError::Create("picture from a captured sample"))?;
        // Until the clock is known a timestamp says nothing. That is so for the first frames at most.
        let clock = self.ivars().clock.get();
        let stamp_ns = clock
            .and_then(|clock| host_ns(stamp, clock))
            .filter(|ns| arrival_ns.abs_diff(*ns) < MAX_TRANSPORT_NS);
        // This is the only frame made from this buffer: the sample holds it once and comes here once.
        #[cfg(feature = "measure")]
        if let Some(surface) = objc2_core_video::CVPixelBufferGetIOSurface(Some(&buffer)) {
            let mut card = crate::held::CARD
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            card.came(surface.id(), arrival_ns);
        }
        let frame = Frame::from_pixel_buffer(buffer, stamp_ns.unwrap_or(arrival_ns), arrival_ns)?;
        // After a panic in `on_frame` its state is its own business; ours is written before it is called.
        let mut handling = self
            .ivars()
            .handling
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let (frame, mut measured) = handling.eyes.see(frame)?;
        if measured.damaged {
            self.ivars().counters.damaged.fetch_add(1, Relaxed);
        }
        measured.transport_ns = stamp_ns.map(|ns| arrival_ns.saturating_sub(ns));
        if let Some(ns) = measured.transport_ns {
            handling.transports.add(ns);
            let tardy = handling.transports.tardy;
            self.ivars().counters.tardy.store(tardy, Relaxed);
        }
        (handling.on_frame)(frame, &measured);
        Ok(())
    }
}

/// What a runtime error notification says.
fn session_error(notification: &NSNotification) -> MediaError {
    let unknown = || MediaError::Capture("the session stopped and gave no reason".to_owned());
    // SAFETY: a constant that AVFoundation defines.
    let key = unsafe { AVCaptureSessionErrorKey };
    let error = notification
        .userInfo()
        .and_then(|info| info.objectForKey(key));
    match error.map(|error| error.downcast::<NSError>()) {
        Some(Ok(error)) => failed(error),
        _ => unknown(),
    }
}

/// A timestamp of `clock` on the host clock.
fn host_ns(time: CMTime, clock: &CMClock) -> Option<u64> {
    // SAFETY: plain functions on valid values and clocks.
    time_ns(unsafe { CMSyncConvertTime(time, clock, &CMClock::host_time_clock()) })
}

fn time_ns(time: CMTime) -> Option<u64> {
    let CMTime {
        value,
        timescale,
        flags,
        ..
    } = time;
    let special = CMTimeFlags::ImpliedValueFlagsMask;
    if !flags.contains(CMTimeFlags::Valid) || flags.intersects(special) || timescale <= 0 {
        return None;
    }
    let ns = i128::from(value) * 1_000_000_000 / i128::from(timescale);
    u64::try_from(ns).ok()
}

fn media_type() -> Option<&'static AVMediaType> {
    // SAFETY: a constant that AVFoundation defines.
    unsafe { AVMediaTypeVideo }
}

fn sound_type() -> Option<&'static AVMediaType> {
    // SAFETY: as above.
    unsafe { AVMediaTypeAudio }
}

/// Devices outside the Mac, without iPhones.
fn external_devices() -> Vec<Retained<AVCaptureDevice>> {
    // SAFETY: constants and plain queries.
    unsafe {
        let types = NSArray::from_slice(&[AVCaptureDeviceTypeExternal]);
        let found =
            AVCaptureDeviceDiscoverySession::discoverySessionWithDeviceTypes_mediaType_position(
                &types,
                media_type(),
                AVCaptureDevicePosition::Unspecified,
            );
        let devices = found.devices();
        devices.iter().filter(|d| !d.isContinuityCamera()).collect()
    }
}

fn describe(device: &AVCaptureDevice) -> DeviceInfo {
    // SAFETY: plain properties.
    let (id, name, model, transport, formats) = unsafe {
        (
            device.uniqueID().to_string(),
            device.localizedName().to_string(),
            device.modelID().to_string(),
            device.transportType(),
            device.formats(),
        )
    };
    let kind = device_kind(&name, &model, transport == USB);
    let mut modes: Vec<CaptureMode> = Vec::new();
    for mode in formats.iter().flat_map(|format| format_modes(&format)) {
        if !modes.iter().any(|known| known.is_same(&mode)) {
            modes.push(mode);
        }
    }
    DeviceInfo {
        id,
        name,
        model,
        kind,
        modes,
    }
}

fn device_kind(name: &str, model: &str, usb: bool) -> DeviceKind {
    let lower = name.to_lowercase();
    let contains = |words: &[&str]| words.iter().any(|word| lower.contains(word));
    // Whole words, because 4057 is not 40571 and a cam is not a capture.
    let has = |text: &str, words: &[&str]| {
        let text = format!(
            " {} ",
            text.split_whitespace().collect::<Vec<_>>().join(" ")
        );
        words.iter().any(|word| text.contains(&format!(" {word} ")))
    };
    let is_cam = has(&lower, &["cam"]) && !has(&lower, &["cam link"]);
    let is_card = if has(model, &MIXED_VENDORS) {
        contains(&CARD_WORDS) || has(&lower, &MIXED_CARD_NAMES)
    } else {
        contains(&CARD_WORDS)
    };
    if !usb {
        DeviceKind::Virtual
    } else if has(model, &CHIPS) {
        DeviceKind::Card
    } else if has(model, &CAMERA_VENDORS) || contains(&CAMERA_WORDS) || is_cam {
        DeviceKind::Camera
    } else if is_card {
        DeviceKind::Card
    } else {
        DeviceKind::Unknown
    }
}

/// One mode for every frame rate of a format that is worth offering.
fn format_modes(format: &AVCaptureDeviceFormat) -> Vec<CaptureMode> {
    timed_modes(format)
        .into_iter()
        .map(|(mode, _)| mode)
        .collect()
}

/// The modes of a format, each with the time between two frames that asks for it.
fn timed_modes(format: &AVCaptureDeviceFormat) -> Vec<(CaptureMode, CMTime)> {
    // SAFETY: plain properties.
    let (description, ranges) = unsafe {
        (
            format.formatDescription(),
            format.videoSupportedFrameRateRanges(),
        )
    };
    // SAFETY: the description belongs to a video format, as only video devices are listed.
    let (size, fourcc) = unsafe {
        (
            CMVideoFormatDescriptionGetDimensions(&description),
            description.media_sub_type(),
        )
    };
    let compressed = is_compressed(&description);
    let mut modes = Vec::new();
    for range in &ranges {
        // SAFETY: plain properties.
        let (slowest, fastest, shortest) = unsafe {
            (
                range.minFrameRate(),
                range.maxFrameRate(),
                range.minFrameDuration(),
            )
        };
        let mode = |fps| CaptureMode {
            width: size.width.max(0) as u32,
            height: size.height.max(0) as u32,
            fps,
            fourcc,
            compressed,
        };
        modes.push((mode(fastest), shortest));
        for fps in rates_inside(slowest, fastest) {
            // SAFETY: a plain constructor.
            modes.push((mode(f64::from(fps)), unsafe { CMTime::new(1, fps) }));
        }
    }
    modes
}

/// Whether the device sends the format compressed. macOS decodes MJPEG before anyone sees it and lists the result as
/// `420v`, next to the real one: only this extension, which names the format it came from, tells them apart.
fn is_compressed(description: &CMFormatDescription) -> bool {
    let key =
        CFString::from_static_str("com.apple.cmio.format_extension.decompressed_from_format_type");
    // SAFETY: plain properties.
    let (fourcc, decoded) = unsafe {
        (
            description.media_sub_type(),
            description.extension(&key).is_some(),
        )
    };
    let compressed = b"jpeg dmb1 mjpg MJPG avc1 hvc1";
    decoded
        || compressed
            .split(|b| *b == b' ')
            .any(|c| c == fourcc.to_be_bytes())
}

/// The rates we want that a range allows besides its fastest. Most cards list single rates, for which this is
/// nothing.
fn rates_inside(slowest: f64, fastest: f64) -> impl Iterator<Item = i32> {
    let inside = move |fps: &i32| {
        let fps = f64::from(*fps);
        slowest <= fps && fps < fastest - 0.5
    };
    [120, 60].into_iter().filter(inside)
}

/// The device's own format for a mode, with the time between two frames.
fn find_format(
    device: &AVCaptureDevice,
    m: &CaptureMode,
) -> Option<(Retained<AVCaptureDeviceFormat>, CMTime)> {
    // SAFETY: a plain property.
    let formats = unsafe { device.formats() };
    formats.iter().find_map(|format| {
        let modes = timed_modes(&format);
        let (_, duration) = modes.into_iter().find(|(mode, _)| mode.is_same(m))?;
        Some((format, duration))
    })
}

/// Whether the device runs in the mode it was asked for. Rates are only compared by their nominal value: a
/// device may round, and one that does not tell its rate is given the benefit of the doubt.
fn check_mode(asked: &CaptureMode, got: Option<CaptureMode>) -> Result<(), MediaError> {
    let what = |m: &CaptureMode| (m.width, m.height, m.fourcc);
    let same_rate =
        |got: &CaptureMode| !got.fps.is_finite() || got.nominal_fps() == asked.nominal_fps();
    match got {
        Some(got) if what(&got) == what(asked) && same_rate(&got) => Ok(()),
        _ => Err(MediaError::WrongMode { asked: *asked, got }),
    }
}

/// `420v` that Metal can use without a copy. No size is asked for: scaling to it would hide that the device
/// sends another one than it should.
fn video_settings() -> Retained<NSDictionary<NSString, AnyObject>> {
    let format = NSNumber::new_u32(kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange);
    let yes = NSNumber::new_bool(true);
    let surface: Retained<NSDictionary<NSString, AnyObject>> = NSDictionary::new();
    // SAFETY: these are constant strings that CoreVideo defines. CFString and NSString are the same type at
    // run time.
    let keys = unsafe {
        [
            kCVPixelBufferPixelFormatTypeKey,
            kCVPixelBufferMetalCompatibilityKey,
            kCVPixelBufferIOSurfacePropertiesKey,
        ]
        .map(|key| &*std::ptr::from_ref(key).cast::<NSString>())
    };
    let values: [&AnyObject; 3] = [format.as_ref(), yes.as_ref(), surface.as_ref()];
    NSDictionary::from_slices(&keys, &values)
}

/// Runs calls into AVFoundation, which throws when it is given something it does not accept.
fn caught<R>(calls: impl FnOnce() -> Result<R, MediaError>) -> Result<R, MediaError> {
    // What the closure changed is used again only to undo it.
    objc2::exception::catch(AssertUnwindSafe(calls)).unwrap_or_else(|exception| {
        let text = exception.map_or("unknown exception".to_owned(), |e| e.to_string());
        Err(MediaError::Capture(text))
    })
}

fn failed(error: Retained<NSError>) -> MediaError {
    match AVError(error.code()) {
        AVError::DeviceWasDisconnected | AVError::DeviceNotConnected => MediaError::DeviceGone,
        AVError::DeviceAlreadyUsedByAnotherSession
        | AVError::DeviceInUseByAnotherApplication
        | AVError::DeviceLockedForConfigurationByAnotherProcess => MediaError::DeviceBusy,
        AVError::ApplicationIsNotAuthorized | AVError::ApplicationIsNotAuthorizedToUseDevice => {
            MediaError::NoCameraAccess(CameraAccess::Denied)
        }
        code => MediaError::Capture(format!("{} ({})", error.localizedDescription(), code.0)),
    }
}

#[cfg(test)]
mod tests {
    use objc2_core_foundation::{CFDictionary, CFNumber, CFRetained};
    use objc2_core_media::{
        CMSampleTimingInfo, CMVideoFormatDescriptionCreate,
        CMVideoFormatDescriptionCreateForImageBuffer, kCMTimeIndefinite, kCMTimeInvalid,
    };

    use objc2_core_video::{CVPixelBuffer, CVPixelBufferCreate};

    use super::*;
    use crate::Levels;

    const MODE: CaptureMode = CaptureMode {
        width: 1920,
        height: 1080,
        fps: 60.0,
        fourcc: 0,
        compressed: false,
    };

    #[test]
    fn mjpeg_that_the_system_decodes_counts_as_compressed() {
        let description = |fourcc: &[u8; 4], from: Option<&[u8; 4]>| {
            let key = CFString::from_static_str(
                "com.apple.cmio.format_extension.decompressed_from_format_type",
            );
            let from = from.map(|from| CFNumber::new_i32(i32::from_be_bytes(*from)));
            let extensions = from
                .map(|from| CFDictionary::<CFString, CFNumber>::from_slices(&[&*key], &[&*from]));
            let mut out = std::ptr::null();
            // SAFETY: `out` is valid, and receives a description that is ours to release.
            unsafe {
                let status = CMVideoFormatDescriptionCreate(
                    None,
                    u32::from_be_bytes(*fourcc),
                    2560,
                    1440,
                    extensions.as_ref().map(|e| e.as_opaque()),
                    std::ptr::NonNull::from(&mut out),
                );
                assert_eq!(status, 0);
                CFRetained::from_raw(std::ptr::NonNull::new(out.cast_mut()).unwrap())
            }
        };
        assert!(!is_compressed(&description(b"420v", None)));
        assert!(!is_compressed(&description(b"yuvs", None)));
        assert!(is_compressed(&description(b"420v", Some(b"dmb1"))));
        assert!(is_compressed(&description(b"dmb1", None)));
    }

    #[test]
    fn devices_are_told_apart() {
        let kind = |name, model, usb| device_kind(name, model, usb);
        let macrosilicon = "UVC Camera VendorID_13407 ProductID_8496";
        assert_eq!(kind("USB3 Video", macrosilicon, true), DeviceKind::Card);
        let unknown = "UVC Camera VendorID_9999 ProductID_1";
        assert_eq!(kind("Hagibis UHC08", unknown, true), DeviceKind::Card);
        assert_eq!(
            kind("HD Pro Webcam C920", unknown, true),
            DeviceKind::Camera
        );
        let longer = "UVC Camera VendorID_40571 ProductID_1";
        assert_eq!(kind("USB Video", longer, true), DeviceKind::Unknown);
        let elgato = "UVC Camera VendorID_4057 ProductID_1";
        assert_eq!(kind("Elgato 4K X", elgato, true), DeviceKind::Card);
        assert_eq!(kind("Elgato Facecam", elgato, true), DeviceKind::Camera);
        assert_eq!(kind("USB Camera", macrosilicon, true), DeviceKind::Card);
        // The Hagibis UHC08 has an MS2130S, and may say no more than this.
        let ms2130s = "UVC Camera VendorID_13407 ProductID_8498";
        for name in ["USB Video", "USB3.0 Video", "USB3 PLUS Video"] {
            assert_eq!(kind(name, ms2130s, true), DeviceKind::Card);
        }
        // Products that nobody has described: the same number may be a camera.
        for other in [
            "VendorID_13407 ProductID_1",
            "VendorID_21325 ProductID_24609",
        ] {
            let model = format!("UVC Camera {other}");
            assert_eq!(device_kind("USB Video", &model, true), DeviceKind::Unknown);
        }
        let avermedia = "UVC Camera VendorID_1994 ProductID_1";
        for (name, vendor, want) in [
            ("Live Streamer CAM 315", avermedia, DeviceKind::Camera),
            ("Live Streamer CAP 4K", avermedia, DeviceKind::Card),
            ("Live Gamer Ultra", avermedia, DeviceKind::Card),
            ("PW513", avermedia, DeviceKind::Unknown),
            ("Cam Link 4K", elgato, DeviceKind::Card),
            ("Game Capture HD60 X", elgato, DeviceKind::Card),
            ("Elgato Something", elgato, DeviceKind::Unknown),
            ("USB2.0 PC CAM", unknown, DeviceKind::Camera),
            ("PTZ Pro 4K", unknown, DeviceKind::Camera),
            ("PTZ HDMI Capture 20x", unknown, DeviceKind::Camera),
            ("Conference Eye", unknown, DeviceKind::Camera),
            // An HDMI output is on cameras and docks too.
            ("USB HDMI", unknown, DeviceKind::Unknown),
            (
                "USB Video HDMI",
                "UVC Camera VendorID_21325 ProductID_24609",
                DeviceKind::Unknown,
            ),
            ("HDMI to USB", avermedia, DeviceKind::Card),
            ("HDMI Video Capture", unknown, DeviceKind::Card),
        ] {
            assert_eq!(kind(name, vendor, true), want, "{name}");
        }
        let logitech = "UVC Camera VendorID_1133 ProductID_1";
        assert_eq!(kind("C920", logitech, true), DeviceKind::Camera);
        assert_eq!(
            kind("OBS Virtual Camera", "OBS Camera Extension", false),
            DeviceKind::Virtual
        );
    }

    #[test]
    fn times_become_nanoseconds() {
        // SAFETY: plain constructors.
        unsafe {
            assert_eq!(time_ns(CMTime::new(3, 2)), Some(1_500_000_000));
            assert_eq!(time_ns(CMTime::new(-1, 1)), None);
            // Weeks of uptime in nanoseconds still fit.
            let long = 5_000_000_000_000_000;
            assert_eq!(time_ns(CMTime::new(long, 1_000_000_000)), Some(long as u64));
            assert_eq!(time_ns(kCMTimeInvalid), None);
            assert_eq!(time_ns(kCMTimeIndefinite), None);
        }
    }

    #[test]
    fn host_times_are_on_our_clock() {
        // SAFETY: plain functions.
        let (clock, time) = unsafe {
            let clock = CMClock::host_time_clock();
            (clock.clone(), clock.time())
        };
        let converted = host_ns(time, &clock).unwrap();
        assert!(now_ns().abs_diff(converted) < 50_000_000);
    }

    #[test]
    fn exceptions_become_errors() {
        let error = caught(|| -> Result<(), MediaError> {
            let array = NSArray::<NSString>::new();
            // SAFETY: the signature is right; the index is what is wrong, so this throws.
            let _: Retained<NSString> = unsafe { msg_send![&array, objectAtIndex: 5_usize] };
            Ok(())
        });
        assert!(matches!(error, Err(MediaError::Capture(_))), "{error:?}");
    }

    /// A sample as AVFoundation makes it.
    fn sample(luma: u8, pts: CMTime) -> CFRetained<CMSampleBuffer> {
        let bytes = [vec![luma; 64 * 64], vec![128; 64 * 32]].concat();
        sample_of(&crate::frame::filled_buffer(64, 64, &bytes).unwrap(), pts)
    }

    /// Without an IOSurface.
    fn plain_buffer() -> CFRetained<CVPixelBuffer> {
        let format = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
        let mut out = std::ptr::null_mut();
        // SAFETY: a valid out-pointer; on success it holds one reference that is ours.
        unsafe {
            let code = CVPixelBufferCreate(None, 64, 64, format, None, NonNull::from(&mut out));
            assert_eq!(code, 0);
            CFRetained::from_raw(NonNull::new(out).unwrap())
        }
    }

    fn sample_of(buffer: &CVPixelBuffer, pts: CMTime) -> CFRetained<CMSampleBuffer> {
        let timing = CMSampleTimingInfo {
            // SAFETY: a constant.
            duration: unsafe { kCMTimeInvalid },
            presentationTimeStamp: pts,
            // SAFETY: as above.
            decodeTimeStamp: unsafe { kCMTimeInvalid },
        };
        let mut format = std::ptr::null();
        let mut out = std::ptr::null_mut();
        // SAFETY: valid buffers, timing and out-pointers. Each successful call hands us one reference.
        unsafe {
            let code = CMVideoFormatDescriptionCreateForImageBuffer(
                None,
                buffer,
                NonNull::from(&mut format),
            );
            assert_eq!(code, 0);
            let format = CFRetained::from_raw(NonNull::new(format.cast_mut()).unwrap());
            let code = CMSampleBuffer::create_ready_with_image_buffer(
                None,
                buffer,
                &format,
                NonNull::from(&timing),
                NonNull::from(&mut out),
            );
            assert_eq!(code, 0);
            CFRetained::from_raw(NonNull::new(out).unwrap())
        }
    }

    #[test]
    fn frames_keep_their_times_and_a_panic_costs_one_frame() {
        let (sender, frames) = std::sync::mpsc::channel();
        let receiver = Receiver::new(Handling {
            eyes: Eyes::new(&MODE),
            transports: Transports::new(),
            on_frame: Box::new(move |frame, sample| {
                assert!(sample.luma < 200.0, "a bug in the receiver");
                sender
                    .send((frame.pts_ns(), frame.arrival_ns(), *sample))
                    .unwrap();
            }),
        });
        // SAFETY: plain constructors and constants.
        let (at_5ms, invalid) = unsafe { (CMTime::new(5, 1000), kCMTimeInvalid) };
        // The session's clock is not known at first.
        receiver.handle(&sample(100, at_5ms), 6_000_000);
        let (pts, _, early) = frames.try_recv().unwrap();
        assert_eq!((pts, early.transport_ns), (6_000_000, None));
        // SAFETY: a plain function.
        let clock = unsafe { CMClock::host_time_clock() };
        assert!(receiver.ivars().clock.set(clock.into()).is_ok());
        receiver.handle(&sample(100, at_5ms), 7_000_000);
        let (pts, arrival, first) = frames.try_recv().unwrap();
        assert_eq!((pts, arrival), (5_000_000, 7_000_000));
        assert_eq!(first.transport_ns, Some(2_000_000));
        assert_eq!(first.luma, 100.0);

        receiver.handle(&sample(250, at_5ms), 8_000_000);
        assert!(frames.try_recv().is_err());

        // Without a usable timestamp the arrival has to do.
        receiver.handle(&sample(100, invalid), 9_000_000);
        let (pts, arrival, last) = frames.try_recv().unwrap();
        assert_eq!(
            (pts, arrival, last.transport_ns),
            (9_000_000, 9_000_000, None)
        );

        let counters = &receiver.ivars().counters;
        assert_eq!(counters.delivered.load(Relaxed), 3);
        assert_eq!(counters.panicked.load(Relaxed), 1);
    }

    #[test]
    fn frames_say_which_levels_they_came_with() {
        for (compressed, expected) in [(false, Levels::Video), (true, Levels::Squeezed)] {
            let (sender, frames) = std::sync::mpsc::channel();
            let receiver = Receiver::new(Handling {
                eyes: Eyes::new(&CaptureMode { compressed, ..MODE }),
                transports: Transports::new(),
                on_frame: Box::new(move |frame, _| sender.send(frame.levels()).unwrap()),
            });
            // SAFETY: a plain constructor.
            receiver.handle(&sample(100, unsafe { CMTime::new(1, 60) }), 0);
            assert_eq!(frames.try_recv(), Ok(expected));
        }
    }

    #[test]
    fn unusable_frames_are_explained_until_a_good_one() {
        let receiver = Receiver::new(Handling {
            eyes: Eyes::new(&MODE),
            transports: Transports::new(),
            on_frame: Box::new(|_, _| ()),
        });
        // SAFETY: a plain constructor.
        let now = unsafe { CMTime::new(1, 60) };
        // This one has a picture, but not in memory the GPU can use.
        receiver.handle(&sample_of(&plain_buffer(), now), 0);
        let ivars = receiver.ivars();
        assert!(ivars.last_failed.load(Relaxed));
        assert_eq!(ivars.errors.lock().frame, Some(MediaError::NoIoSurface));
        assert_eq!(ivars.counters.unusable.load(Relaxed), 1);
        receiver.handle(&sample(100, now), 0);
        assert!(!ivars.last_failed.load(Relaxed));
    }

    #[test]
    fn session_errors_are_passed_on() {
        // SAFETY: a constant, and a dictionary with what AVFoundation puts there.
        let notification = |error: &NSError| unsafe {
            let info: Retained<NSDictionary<NSString, AnyObject>> =
                NSDictionary::from_slices(&[AVCaptureSessionErrorKey], &[error.as_ref()]);
            let info = Retained::cast_unchecked::<NSDictionary>(info);
            NSNotification::notificationWithName_object_userInfo(
                AVCaptureSessionRuntimeErrorNotification,
                None,
                Some(&info),
            )
        };
        let domain = NSString::from_str("AVFoundationErrorDomain");
        let busy = NSError::new(AVError::DeviceInUseByAnotherApplication.0, &domain);
        assert_eq!(session_error(&notification(&busy)), MediaError::DeviceBusy);
        let other = session_error(&notification(&NSError::new(-11800, &domain)));
        assert!(matches!(&other, MediaError::Capture(text) if text.contains("-11800")));
    }

    #[test]
    fn a_range_offers_the_rates_we_want() {
        let inside = |slowest, fastest| rates_inside(slowest, fastest).collect::<Vec<_>>();
        assert_eq!(inside(1.0, 144.0), [120, 60]);
        assert_eq!(inside(24.0, 120.0), [60]);
        assert_eq!(inside(5.0, 60.0), []);
        // The fastest is listed anyway, and these are the same to a card.
        assert_eq!(inside(5.0, 60.000_24), []);
        assert_eq!(inside(120.0, 120.0), []);
        assert_eq!(inside(1.0, 30.0), []);
    }

    #[test]
    fn another_mode_than_asked_is_an_error() {
        let asked = CaptureMode {
            width: 2560,
            height: 1440,
            fps: 60.0,
            fourcc: u32::from_be_bytes(*b"yuvs"),
            compressed: false,
        };
        for fps in [59.94, 60.0, f64::NAN] {
            assert_eq!(
                check_mode(&asked, Some(CaptureMode { fps, ..asked })),
                Ok(())
            );
        }
        for got in [
            Some(CaptureMode {
                height: 1080,
                ..asked
            }),
            Some(CaptureMode { fps: 30.0, ..asked }),
            Some(CaptureMode { fourcc: 0, ..asked }),
            None,
        ] {
            let error = check_mode(&asked, got).unwrap_err();
            assert_eq!(error, MediaError::WrongMode { asked, got });
            assert!(error.to_string().contains("2560x1440@60/yuvs"), "{error}");
        }
    }

    #[test]
    fn unknown_devices_are_gone() {
        let mode = CaptureMode {
            width: 1920,
            height: 1080,
            fps: 60.0,
            fourcc: 0,
            compressed: false,
        };
        let error = Capture::watch("no such device", &mode, |_, _| ()).err();
        assert!(
            matches!(
                error,
                Some(MediaError::DeviceGone | MediaError::NoCameraAccess(_))
            ),
            "{error:?}"
        );
    }
}
