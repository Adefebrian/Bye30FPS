//! CoreAudio: which devices there are, and their real-time callbacks.
//!
//! Listing devices and reading what they say needs no permission. Only [`Io::start`] opens one.

use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::ptr::{NonNull, null};
use std::sync::atomic::{AtomicBool, Ordering::*};
use std::time::{Duration, Instant};

use block2::RcBlock;
use dispatch2::{DispatchQueue, DispatchRetained};
use objc2_core_audio::*;
use objc2_core_audio_types::*;
use objc2_core_foundation::{CFRetained, CFString};

use super::pairing::AudioInput;
use super::ring::Sample;
use crate::{MediaError, guard};

/// Frames per callback, 1.3 ms. The shortest delay has three of these buffers in it. 128 frames cost about 1 % less of a
/// core and add 4 ms, which Direct notices.
const BUFFER: u32 = 64;
const SYSTEM: AudioObjectID = kAudioObjectSystemObject as AudioObjectID;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Side {
    Input,
    Output,
}

impl Side {
    fn scope(self) -> u32 {
        match self {
            Side::Input => kAudioObjectPropertyScopeInput,
            Side::Output => kAudioObjectPropertyScopeOutput,
        }
    }

    fn other(self) -> Side {
        match self {
            Side::Input => Side::Output,
            Side::Output => Side::Input,
        }
    }
}

/// Where sound can go.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioOutput {
    /// CoreAudio's UID, for [`Settings::audio_output`](b30_core::settings::Settings::audio_output).
    pub id: String,
    pub name: String,
}

fn check(call: &'static str, code: i32) -> Result<(), MediaError> {
    if code == 0 {
        Ok(())
    } else {
        Err(MediaError::CoreAudio { call, code })
    }
}

fn address(selector: u32, scope: u32) -> AudioObjectPropertyAddress {
    AudioObjectPropertyAddress {
        mSelector: selector,
        mScope: scope,
        mElement: kAudioObjectPropertyElementMain,
    }
}

const GLOBAL: u32 = kAudioObjectPropertyScopeGlobal;

/// Reads a property that is one `T`.
///
/// # Safety
/// The property must have the type `T`, or `T` be plain numbers of its size.
unsafe fn get<T: Copy>(object: u32, selector: u32, scope: u32) -> Result<T, MediaError> {
    let address = address(selector, scope);
    let mut size = size_of::<T>() as u32;
    let mut value = MaybeUninit::<T>::zeroed();
    // SAFETY: at most `size` bytes are written.
    let code = unsafe {
        AudioObjectGetPropertyData(
            object,
            NonNull::from(&address),
            0,
            null(),
            NonNull::from(&mut size),
            NonNull::from(&mut value).cast(),
        )
    };
    check("AudioObjectGetPropertyData", code)?;
    if size as usize != size_of::<T>() {
        return Err(MediaError::Create("sound property"));
    }
    // SAFETY: all of it was written.
    Ok(unsafe { value.assume_init() })
}

/// Reads a property of any size, in words that are aligned for anything in it.
fn get_words(object: u32, selector: u32, scope: u32) -> Vec<u64> {
    let address = address(selector, scope);
    let mut size = 0;
    // SAFETY: writes one number.
    let code = unsafe {
        AudioObjectGetPropertyDataSize(
            object,
            NonNull::from(&address),
            0,
            null(),
            NonNull::from(&mut size),
        )
    };
    let mut words = vec![0u64; (size as usize).div_ceil(8)];
    let Some(start) = NonNull::new(words.as_mut_ptr()).filter(|_| code == 0 && size > 0) else {
        return Vec::new();
    };
    // SAFETY: at most `size` bytes are written, for which there is room.
    let code = unsafe {
        AudioObjectGetPropertyData(
            object,
            NonNull::from(&address),
            0,
            null(),
            NonNull::from(&mut size),
            start.cast(),
        )
    };
    words.truncate(if code == 0 {
        (size as usize).div_ceil(8)
    } else {
        0
    });
    words
}

/// Reads a list of objects.
fn get_objects(object: u32, selector: u32, scope: u32) -> Vec<u32> {
    let halves = |word: u64| {
        let bytes = word.to_ne_bytes();
        [0, 4].map(|i| u32::from_ne_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]))
    };
    let words = get_words(object, selector, scope);
    // 0 is no object, but what is behind an odd number of them.
    words
        .into_iter()
        .flat_map(halves)
        .filter(|id| *id != 0)
        .collect()
}

fn get_string(object: u32, selector: u32) -> Option<String> {
    // SAFETY: only used for properties that are strings.
    let text: *mut CFString = unsafe { get(object, selector, GLOBAL) }.ok()?;
    // SAFETY: the caller of such a property owns the string.
    let text = unsafe { CFRetained::from_raw(NonNull::new(text)?) };
    Some(text.to_string())
}

fn set<T>(object: u32, selector: u32, scope: u32, value: &T) -> Result<(), MediaError> {
    let address = address(selector, scope);
    // SAFETY: the value is only read, and has this size.
    let code = unsafe {
        AudioObjectSetPropertyData(
            object,
            NonNull::from(&address),
            0,
            null(),
            size_of_val(value) as u32,
            NonNull::from(value).cast(),
        )
    };
    check("AudioObjectSetPropertyData", code)
}

fn streams(device: u32, side: Side) -> Vec<u32> {
    get_objects(device, kAudioDevicePropertyStreams, side.scope())
}

fn devices(side: Side) -> impl Iterator<Item = (u32, String, String)> {
    let all = get_objects(SYSTEM, kAudioHardwarePropertyDevices, GLOBAL);
    all.into_iter()
        .filter(move |device| !streams(*device, side).is_empty())
        .filter_map(|device| {
            let id = get_string(device, kAudioDevicePropertyDeviceUID)?;
            let name = get_string(device, kAudioObjectPropertyName).unwrap_or_default();
            Some((device, id, name))
        })
}

/// Everything that records sound. Nothing is opened for this.
pub(crate) fn inputs() -> Vec<AudioInput> {
    devices(Side::Input)
        .map(|(device, id, name)| AudioInput {
            id,
            name,
            model: get_string(device, kAudioDevicePropertyModelUID).unwrap_or_default(),
            // SAFETY: the property is a u32.
            usb: unsafe { get::<u32>(device, kAudioDevicePropertyTransportType, GLOBAL) }
                == Ok(kAudioDeviceTransportTypeUSB),
            device,
        })
        .collect()
}

/// Everything that plays sound and that the user can choose.
pub(crate) fn outputs() -> Vec<AudioOutput> {
    devices(Side::Output)
        // SAFETY: the property is a u32.
        .filter(|(device, ..)| unsafe {
            get::<u32>(
                *device,
                kAudioDevicePropertyDeviceCanBeDefaultDevice,
                Side::Output.scope(),
            ) != Ok(0)
        })
        .map(|(_, id, name)| AudioOutput { id, name })
        .collect()
}

pub(crate) fn find(id: &str, side: Side) -> Option<u32> {
    devices(side).find(|(_, its, _)| its == id).map(|d| d.0)
}

/// Where the system plays sound now.
pub(crate) fn default_output() -> Option<u32> {
    // SAFETY: the property is the ID of a device.
    let device = unsafe { get(SYSTEM, kAudioHardwarePropertyDefaultOutputDevice, GLOBAL) };
    device.ok().filter(|device| *device != kAudioObjectUnknown)
}

pub(crate) fn uid(device: u32) -> Option<String> {
    get_string(device, kAudioDevicePropertyDeviceUID)
}

pub(crate) fn name(device: u32) -> String {
    get_string(device, kAudioObjectPropertyName).unwrap_or_default()
}

/// What a device says about its own timing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Timing {
    pub(crate) rate: f64,
    /// Between the jack or the air, and the timestamp.
    pub(crate) latency_ns: i64,
    /// How long before or after a timestamp its frame changes hands at the latest.
    pub(crate) safety_ns: i64,
    pub(crate) buffer_ns: i64,
}

pub(crate) fn rate(device: u32) -> f64 {
    // SAFETY: the property is a f64.
    unsafe { get(device, kAudioDevicePropertyNominalSampleRate, GLOBAL) }.unwrap_or(0.0)
}

pub(crate) fn is_alive(device: u32) -> bool {
    // SAFETY: the property is a u32.
    unsafe { get::<u32>(device, kAudioDevicePropertyDeviceIsAlive, GLOBAL) }.is_ok_and(|a| a != 0)
}

/// Asks for short buffers. This is only for our callbacks; other apps keep theirs.
fn prepare(device: u32, side: Side) -> Result<Timing, MediaError> {
    let stream = *streams(device, side)
        .first()
        .ok_or(MediaError::Sound("the device has no channels"))?;
    // SAFETY: these are the types of the properties, all plain numbers.
    unsafe {
        let format: AudioStreamBasicDescription =
            get(stream, kAudioStreamPropertyVirtualFormat, GLOBAL)?;
        if format.mFormatID != kAudioFormatLinearPCM
            || format.mFormatFlags & kAudioFormatFlagIsFloat == 0
            || format.mBitsPerChannel != 32
        {
            return Err(MediaError::Sound("it is not in 32 bit floating point"));
        }
        let rate = rate(device);
        if !(8_000.0..=768_000.0).contains(&rate) {
            return Err(MediaError::Sound("the sample rate is unknown"));
        }
        let range: AudioValueRange = get(device, kAudioDevicePropertyBufferFrameSizeRange, GLOBAL)
            .unwrap_or(AudioValueRange {
                mMinimum: 0.0,
                mMaximum: f64::MAX,
            });
        let wanted = f64::from(BUFFER).max(range.mMinimum).min(range.mMaximum) as u32;
        // If it does not want to, it says so below.
        _ = set(device, kAudioDevicePropertyBufferFrameSize, GLOBAL, &wanted);
        let number = |object, selector, scope| get::<u32>(object, selector, scope).unwrap_or(0);
        let ns = |frames: u32| (f64::from(frames) * 1e9 / rate) as i64;
        let latency = number(device, kAudioDevicePropertyLatency, side.scope());
        Ok(Timing {
            rate,
            latency_ns: ns(latency) + ns(number(stream, kAudioStreamPropertyLatency, GLOBAL)),
            safety_ns: ns(number(
                device,
                kAudioDevicePropertySafetyOffset,
                side.scope(),
            )),
            buffer_ns: ns(get(device, kAudioDevicePropertyBufferFrameSize, GLOBAL)?),
        })
    }
}

/// The buffer of one callback.
pub(crate) struct Block {
    /// When its first frame came in or goes out.
    pub(crate) ns: u64,
    pub(crate) frames: usize,
    left: Channel,
    right: Channel,
}

/// One channel, alone or between others.
#[derive(Clone, Copy)]
struct Channel {
    start: *mut f32,
    stride: usize,
}

impl Block {
    /// # Safety
    /// The list must be valid and hold 32 bit floats, as long as the result is used.
    unsafe fn new(list: NonNull<AudioBufferList>, time: &AudioTimeStamp) -> Option<Block> {
        if !time.mFlags.contains(AudioTimeStampFlags::HostTimeValid) {
            return None;
        }
        // SAFETY: `mNumberBuffers` of them follow the header.
        let buffers = unsafe {
            let count = (*list.as_ptr()).mNumberBuffers as usize;
            let first = (&raw const (*list.as_ptr()).mBuffers).cast::<AudioBuffer>();
            std::slice::from_raw_parts(first, count)
        };
        let mut found = [None; 2];
        let mut frames = usize::MAX;
        for buffer in buffers {
            let (channels, start) = (buffer.mNumberChannels as usize, buffer.mData.cast::<f32>());
            // A stream that is not used has no data.
            if channels == 0 || start.is_null() {
                continue;
            }
            for channel in 0..channels {
                if let Some(free) = found.iter_mut().find(|c| c.is_none()) {
                    *free = Some(Channel {
                        // SAFETY: the buffer has at least one frame of all channels, or none is used.
                        start: unsafe { start.add(channel) },
                        stride: channels,
                    });
                    frames = frames.min(buffer.mDataByteSize as usize / (4 * channels));
                }
            }
        }
        let left = found[0]?;
        Some(Block {
            // SAFETY: arithmetic, which is what the function is for on these threads.
            ns: unsafe { AudioConvertHostTimeToNanos(time.mHostTime) },
            frames,
            left,
            // One channel is for both ears.
            right: found[1].unwrap_or(left),
        })
    }

    pub(crate) fn samples(&self) -> impl Iterator<Item = Sample> {
        (0..self.frames).map(|i| {
            // SAFETY: every channel has `frames` samples.
            [self.left, self.right].map(|c| unsafe { *c.start.add(i * c.stride) })
        })
    }

    pub(crate) fn put(&mut self, i: usize, [left, right]: Sample) {
        if i >= self.frames {
            return;
        }
        // SAFETY: every channel has `frames` samples.
        unsafe {
            if self.left.start == self.right.start {
                *self.left.start.add(i * self.left.stride) = (left + right) / 2.0;
            } else {
                *self.left.start.add(i * self.left.stride) = left;
                *self.right.start.add(i * self.right.stride) = right;
            }
        }
    }
}

type OnBlock = Box<dyn FnMut(Block) + Send>;

struct Callback {
    side: Side,
    /// Only used in the callback, which never runs twice at the same time.
    on_block: UnsafeCell<Option<OnBlock>>,
    /// It is running.
    busy: AtomicBool,
    /// It must not do anything any more.
    closed: AtomicBool,
}

/// Called by CoreAudio on its real-time thread.
///
/// `guard` is free unless there is a panic. It then allocates and prints, which such a thread must not do, but only
/// once: this callback does nothing any more after that. The keeper sees that and starts over.
unsafe extern "C-unwind" fn call(
    _: AudioObjectID,
    _: NonNull<AudioTimeStamp>,
    input: NonNull<AudioBufferList>,
    input_time: NonNull<AudioTimeStamp>,
    output: NonNull<AudioBufferList>,
    output_time: NonNull<AudioTimeStamp>,
    client: *mut c_void,
) -> i32 {
    // SAFETY: `Io` keeps it until no callback runs any more.
    let callback = unsafe { &*client.cast::<Callback>() };
    // This and `Io::drop` each write one flag and then read the other, so one of them sees the other.
    callback.busy.store(true, SeqCst);
    if !callback.closed.load(SeqCst) {
        let (list, time) = match callback.side {
            Side::Input => (input, input_time),
            Side::Output => (output, output_time),
        };
        let done = guard(|| {
            // SAFETY: both are valid during this call, and `prepare` checked the format.
            if let Some(block) = unsafe { Block::new(list, time.as_ref()) } {
                // SAFETY: nobody else uses it, see there.
                if let Some(on_block) = unsafe { &mut *callback.on_block.get() } {
                    on_block(block);
                }
            }
        });
        if done.is_none() {
            callback.closed.store(true, SeqCst);
        }
    }
    callback.busy.store(false, SeqCst);
    0
}

/// A device that is in use. Dropping it closes the device.
pub(crate) struct Io {
    device: u32,
    id: AudioDeviceIOProcID,
    callback: *mut Callback,
}

// SAFETY: CoreAudio may be called from any thread, and the callback is only reached through its flags.
unsafe impl Send for Io {}

impl Io {
    /// Opens one side of a device, and never the other: a headset may have both, and its microphone is none of our
    /// business. Opening an input needs permission, or macOS asks the user for it.
    pub(crate) fn start(
        device: u32,
        side: Side,
        on_block: impl FnOnce(&Timing) -> OnBlock,
    ) -> Result<(Io, Timing), MediaError> {
        let timing = prepare(device, side)?;
        let callback = Box::into_raw(Box::new(Callback {
            side,
            on_block: UnsafeCell::new(Some(on_block(&timing))),
            busy: AtomicBool::new(false),
            closed: AtomicBool::new(false),
        }));
        let mut io = Io {
            device,
            id: None,
            callback,
        };
        // SAFETY: the callback has the right signature, and its data lives until `drop` has removed it.
        let code = unsafe {
            AudioDeviceCreateIOProcID(
                device,
                Some(call),
                callback.cast(),
                NonNull::from(&mut io.id),
            )
        };
        check("AudioDeviceCreateIOProcID", code)?;
        io.leave_out(side.other())?;
        // SAFETY: the ID belongs to this device.
        let code = unsafe { AudioDeviceStart(device, io.id) };
        check("AudioDeviceStart", code)?;
        Ok((io, timing))
    }

    /// Keeps the streams of one side closed.
    fn leave_out(&self, side: Side) -> Result<(), MediaError> {
        let count = streams(self.device, side).len();
        let Some(id) = self.id.filter(|_| count > 0) else {
            return Ok(());
        };
        // `AudioHardwareIOProcStreamUsage` with `count` streams that are all off: the ID, their number, and a
        // zero for each. In words of 8 bytes, for its alignment.
        let size = 12 + 4 * count;
        let mut usage = vec![0u64; size.div_ceil(8)];
        usage[0] = id as usize as u64;
        // The number comes first in its word, as on every Mac this runs on.
        usage[1] = count as u64;
        let address = address(kAudioDevicePropertyIOProcStreamUsage, side.scope());
        // SAFETY: the value is only read, and has this size.
        let code = unsafe {
            AudioObjectSetPropertyData(
                self.device,
                NonNull::from(&address),
                0,
                null(),
                size as u32,
                NonNull::from(usage.as_slice()).cast(),
            )
        };
        check("leaving out the other side of the device", code)
    }
}

impl Drop for Io {
    fn drop(&mut self) {
        let mut removed = true;
        if self.id.is_some() {
            // SAFETY: the ID belongs to this device.
            removed = unsafe {
                let stopped = AudioDeviceStop(self.device, self.id);
                let destroyed = AudioDeviceDestroyIOProcID(self.device, self.id);
                stopped == 0 && destroyed == 0
            };
        }
        // SAFETY: it comes from a box, and is not used here after this.
        unsafe { Callback::retire(self.callback, removed) };
    }
}

impl Callback {
    /// Frees all that the callback used. `removed`: CoreAudio said that it will not call it any more. Otherwise the
    /// flags stay in memory for good, so that a late call finds them. Returns whether they were freed.
    ///
    /// # Safety
    /// `this` must come from a box, and only the callback may use it besides.
    unsafe fn retire(this: *mut Callback, removed: bool) -> bool {
        // SAFETY: it lives until the end of this function.
        let callback = unsafe { &*this };
        callback.closed.store(true, SeqCst);
        // Stopping waits for the callback already, but nobody promises that for a device that is gone.
        let end = Instant::now() + Duration::from_secs(1);
        while callback.busy.load(SeqCst) {
            if Instant::now() > end {
                // Better to lose some memory than to free what is in use.
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        // SAFETY: it does not run now, and does not touch this after `closed`.
        drop(unsafe { (*callback.on_block.get()).take() });
        if removed {
            // SAFETY: it comes from a box, and no callback comes any more.
            drop(unsafe { Box::from_raw(this) });
        }
        removed
    }
}

/// Tells when something changes: which devices there are and which one is the default, or how one of them runs.
pub(crate) struct DeviceWatch {
    object: u32,
    selectors: &'static [u32],
    queue: DispatchRetained<DispatchQueue>,
    block: RcBlock<dyn Fn(u32, NonNull<AudioObjectPropertyAddress>)>,
}

const LIST: [u32; 2] = [
    kAudioHardwarePropertyDevices,
    kAudioHardwarePropertyDefaultOutputDevice,
];
const DEVICE: [u32; 2] = [
    kAudioDevicePropertyNominalSampleRate,
    kAudioDevicePropertyDeviceIsAlive,
];

impl DeviceWatch {
    /// `then` is called on a queue of its own.
    pub(crate) fn list(then: impl Fn() + Send + 'static) -> DeviceWatch {
        DeviceWatch::new(SYSTEM, &LIST, then)
    }

    pub(crate) fn device(device: u32, then: impl Fn() + Send + 'static) -> DeviceWatch {
        DeviceWatch::new(device, &DEVICE, then)
    }

    fn new(
        object: u32,
        selectors: &'static [u32],
        then: impl Fn() + Send + 'static,
    ) -> DeviceWatch {
        let watch = DeviceWatch {
            object,
            selectors,
            queue: DispatchQueue::new("bye30fps.sound-devices", None),
            block: RcBlock::new(move |_: u32, _: NonNull<AudioObjectPropertyAddress>| {
                guard(&then);
            }),
        };
        for selector in selectors {
            // SAFETY: the block is Send, called on one queue, and lives until `drop` has removed it. Without it
            // the keeper finds out by itself, only later.
            _ = unsafe {
                AudioObjectAddPropertyListenerBlock(
                    object,
                    NonNull::from(&address(*selector, GLOBAL)),
                    Some(&watch.queue),
                    RcBlock::as_ptr(&watch.block),
                )
            };
        }
        watch
    }
}

impl Drop for DeviceWatch {
    fn drop(&mut self) {
        for selector in self.selectors {
            // SAFETY: as when it was added.
            _ = unsafe {
                AudioObjectRemovePropertyListenerBlock(
                    self.object,
                    NonNull::from(&address(*selector, GLOBAL)),
                    Some(&self.queue),
                    RcBlock::as_ptr(&self.block),
                )
            };
        }
        self.queue.exec_sync(|| ());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Buffers as CoreAudio passes them, with these many channels each.
    fn block(data: &mut [Vec<f32>], channels: &[u32], test: impl FnOnce(Option<Block>)) {
        #[repr(C)]
        struct List {
            count: u32,
            buffers: [AudioBuffer; 3],
        }
        let empty = AudioBuffer {
            mNumberChannels: 0,
            mDataByteSize: 0,
            mData: std::ptr::null_mut(),
        };
        let mut list = List {
            count: channels.len() as u32,
            buffers: [empty; 3],
        };
        for (i, samples) in data.iter_mut().enumerate() {
            list.buffers[i] = AudioBuffer {
                mNumberChannels: channels[i],
                mDataByteSize: samples.len() as u32 * 4,
                mData: if samples.is_empty() {
                    std::ptr::null_mut()
                } else {
                    samples.as_mut_ptr().cast()
                },
            };
        }
        // SAFETY: all zeros is a valid time.
        let mut time: AudioTimeStamp = unsafe { std::mem::zeroed() };
        time.mFlags = AudioTimeStampFlags::HostTimeValid;
        // SAFETY: the list has the layout of CoreAudio's, and lives long enough.
        test(unsafe { Block::new(NonNull::from(&mut list).cast(), &time) });
    }

    #[test]
    fn channels_are_found_in_any_layout() {
        let read = |mut data: Vec<Vec<f32>>, channels: &[u32]| {
            let mut got = None;
            block(&mut data, channels, |b| {
                got = b.map(|b| b.samples().collect::<Vec<_>>());
            });
            got
        };
        let both = Some(vec![[1.0, 2.0], [3.0, 4.0]]);
        assert_eq!(read(vec![vec![1.0, 2.0, 3.0, 4.0]], &[2]), both);
        assert_eq!(read(vec![vec![1.0, 3.0], vec![2.0, 4.0]], &[1, 1]), both);
        let many = vec![1.0, 2.0, 9.0, 3.0, 4.0, 9.0];
        assert_eq!(read(vec![vec![], many], &[2, 3]), both);
        let one = Some(vec![[1.0, 1.0], [2.0, 2.0]]);
        assert_eq!(read(vec![vec![1.0, 2.0]], &[1]), one);
        assert_eq!(read(vec![vec![]], &[2]), None);
        assert_eq!(read(vec![], &[]), None);
    }

    #[test]
    fn sound_goes_to_the_first_two_channels() {
        let mut data = vec![vec![0.0; 6]];
        block(&mut data, &[3], |b| {
            let mut b = b.unwrap();
            b.put(1, [0.5, 0.25]);
            // More than there is room for.
            b.put(2, [1.0, 1.0]);
        });
        assert_eq!(data[0], [0.0, 0.0, 0.0, 0.5, 0.25, 0.0]);
        let mut data = vec![vec![0.0; 2]];
        block(&mut data, &[1], |b| b.unwrap().put(0, [0.5, 0.25]));
        assert_eq!(data[0], [0.375, 0.0]);
    }

    #[test]
    fn a_late_call_does_no_harm() {
        let used = std::sync::Arc::new(());
        for removed in [true, false] {
            let held = used.clone();
            let callback = Box::into_raw(Box::new(Callback {
                side: Side::Output,
                on_block: UnsafeCell::new(Some(Box::new(move |_| {
                    let _held = &held;
                    panic!("called after it was closed");
                }))),
                busy: AtomicBool::new(false),
                closed: AtomicBool::new(false),
            }));
            // SAFETY: it comes from a box, and nothing else uses it.
            assert_eq!(unsafe { Callback::retire(callback, removed) }, removed);
            // What it held is free in any case, and that is nearly all of it.
            assert_eq!(std::sync::Arc::strong_count(&used), 1);
            if !removed {
                // SAFETY: all zeros is a valid time and an empty list.
                let (mut list, mut time): (AudioBufferList, AudioTimeStamp) =
                    unsafe { std::mem::zeroed() };
                let (list, time) = (NonNull::from(&mut list), NonNull::from(&mut time));
                // SAFETY: all are valid, and the callback was not freed. This is the only leak.
                let code = unsafe { call(0, time, list, time, list, time, callback.cast()) };
                assert_eq!(code, 0);
                // SAFETY: that was the last call.
                drop(unsafe { Box::from_raw(callback) });
            }
        }
    }
}
