//! From one input to one output.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use super::filter;
use super::hal::{self, DeviceWatch, Io, Side, Timing};
use super::mixer::{Closing, Controls, Ends, Mixer, Report};
use super::pairing::AudioInput;
use super::ring::{Ring, Sample};
use crate::display::raise_priority;
use crate::{MediaError, now_ns};

/// On top of what the devices say, for callbacks that come late.
const MARGIN_NS: i64 = 2_000_000;
/// More than the mixer needs to fall silent.
const FADE_NS: i64 = 20_000_000;
const MAX_HELD_NS: i64 = 50_000_000;

/// Sound from an input to an output. Dropping it closes both.
pub(crate) struct AudioRoute {
    // First, so that it stops before what it reads from.
    output: Option<Output>,
    ring: Arc<Ring>,
    controls: Arc<Controls>,
    report: Arc<Report>,
    input: Timing,
    feed: Feed,
    came: Progress,
    played: Progress,
    changed: Changed,
}

/// How long a device may do nothing. Some take a second to start.
const STALLED_NS: u64 = 2_000_000_000;

/// A number that goes up as long as a device works.
#[derive(Clone, Copy, Debug)]
struct Progress {
    count: u64,
    since_ns: u64,
}

impl Progress {
    fn new(now_ns: u64) -> Progress {
        Progress {
            count: 0,
            since_ns: now_ns,
        }
    }

    fn has_stalled(&mut self, count: u64, now_ns: u64) -> bool {
        if count != self.count {
            *self = Progress {
                count,
                since_ns: now_ns,
            };
        }
        now_ns.saturating_sub(self.since_ns) > STALLED_NS
    }
}

struct Output {
    device: u32,
    rate: f64,
    /// `None` only in tests.
    io: Option<Io>,
    _watch: Option<DeviceWatch>,
    closing: Arc<Closing>,
    report: Arc<Report>,
    /// How long it may take until it is silent, and then until that is what is heard.
    fade: [Duration; 2],
}

impl Drop for Output {
    fn drop(&mut self) {
        self.closing.begin();
        let [until_silent, until_heard] = self.fade;
        let end = Instant::now() + until_silent;
        // A device that is gone does not call any more.
        while !self.closing.is_silent() && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(1));
        }
        if self.closing.is_silent() {
            std::thread::sleep(until_heard);
        }
        drop(self.io.take());
        self.report.delay_ms.store(0, Relaxed);
    }
}

/// Tells that a device in use changed.
type Changed = Arc<dyn Fn() + Send + Sync>;

fn watch(device: u32, changed: &Changed) -> DeviceWatch {
    let changed = changed.clone();
    DeviceWatch::device(device, move || changed())
}

/// Where the sound comes from. Held only to be dropped, except for the device.
enum Feed {
    Card {
        device: u32,
        _io: Io,
        _watch: DeviceWatch,
    },
    Clicks(#[allow(dead_code)] Clicks),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Health {
    Good,
    /// Another output is to be used now, or this one changed or stopped.
    Output,
    /// The input is gone, changed or stopped.
    Input,
}

impl AudioRoute {
    /// Opens the input, which must come from [`pair_audio_input`](super::pairing::pair_audio_input) and for which
    /// the app must have permission, and the output with this ID, or the default one if that is not there.
    /// `controls` say how late and how loud it is, at any time. `changed` is called when it is time for
    /// [`AudioRoute::health`]. Without an input there is a quiet click every second, for tests.
    pub(crate) fn open(
        input: Option<&AudioInput>,
        output: Option<&str>,
        controls: Arc<Controls>,
        report: Arc<Report>,
        changed: Changed,
    ) -> Result<AudioRoute, MediaError> {
        let (feed, input, ring) = match input {
            Some(input) => {
                // The number may belong to another device by now, and that could be a microphone.
                let device = input.device;
                if hal::uid(device).as_ref() != Some(&input.id) {
                    return Err(MediaError::DeviceGone);
                }
                let mut made = None;
                let (io, timing) = Io::start(device, Side::Input, |timing| {
                    let ring = new_ring(timing);
                    made = Some(ring.clone());
                    Box::new(move |block| ring.write(block.ns, block.samples()))
                })?;
                let ring = made.ok_or(MediaError::Create("sound buffer"))?;
                let feed = Feed::Card {
                    device,
                    _io: io,
                    _watch: watch(device, &changed),
                };
                (feed, timing, ring)
            }
            None => {
                let timing = Timing {
                    rate: Clicks::RATE,
                    latency_ns: 0,
                    safety_ns: 0,
                    buffer_ns: Clicks::BLOCK_NS as i64,
                };
                let ring = new_ring(&timing);
                (Feed::Clicks(Clicks::start(ring.clone())?), timing, ring)
            }
        };
        let mut route = AudioRoute {
            output: None,
            ring,
            controls,
            report,
            input,
            feed,
            came: Progress::new(now_ns()),
            played: Progress::new(now_ns()),
            changed,
        };
        route.set_output(output)?;
        Ok(route)
    }

    /// Opens the output anew. The input goes on meanwhile.
    pub(crate) fn set_output(&mut self, output: Option<&str>) -> Result<(), MediaError> {
        self.output = None;
        let device = wanted(output).ok_or(MediaError::Sound("there is no output"))?;
        let (ring, controls) = (self.ring.clone(), self.controls.clone());
        let (report, input) = (self.report.clone(), self.input);
        let closing = Arc::<Closing>::default();
        let mixer_closing = closing.clone();
        let (io, timing) = Io::start(device, Side::Output, move |output| {
            let mut mixer = Mixer::new(ring, controls, report, ends(&input, output));
            mixer.closing = mixer_closing;
            Box::new(move |mut block| {
                let (frames, ns) = (block.frames, block.ns);
                mixer.render(frames, ns, |i, sample| block.put(i, sample));
            })
        })?;
        self.output = Some(Output {
            device,
            rate: timing.rate,
            io: Some(io),
            _watch: Some(watch(device, &self.changed)),
            closing,
            report: self.report.clone(),
            fade: fade(&timing),
        });
        self.played.since_ns = now_ns();
        Ok(())
    }

    /// Whether all is as it should be, with the output that should be used. Call it from time to time.
    ///
    /// Only with `look` it finds out which output should be used, for which it lists all devices.
    pub(crate) fn health(&mut self, output: Option<&str>, look: bool) -> Health {
        let now_ns = now_ns();
        let changed = match &self.feed {
            Feed::Card { device, .. } => {
                !hal::is_alive(*device) || hal::rate(*device) != self.input.rate
            }
            Feed::Clicks(_) => false,
        };
        if self.came.has_stalled(self.ring.written(), now_ns) || changed {
            return Health::Input;
        }
        let stalled = (self.played).has_stalled(self.report.callbacks.load(Relaxed), now_ns);
        let right = self.output.as_ref().is_some_and(|out| {
            hal::is_alive(out.device)
                && hal::rate(out.device) == out.rate
                && (!look || wanted(output) == Some(out.device))
        });
        if right && !stalled {
            Health::Good
        } else {
            Health::Output
        }
    }

    pub(crate) fn output_name(&self) -> String {
        let device = self.output.as_ref().map(|output| output.device);
        device.map(hal::name).unwrap_or_default()
    }
}

/// The chosen output while it is there, else what the system uses.
fn wanted(output: Option<&str>) -> Option<u32> {
    let chosen = output.and_then(|id| hal::find(id, Side::Output));
    chosen.or_else(hal::default_output)
}

fn fade(output: &Timing) -> [Duration; 2] {
    let buffers_ns = 2 * output.buffer_ns;
    [
        FADE_NS + 2 * buffers_ns,
        // Bluetooth may need longer, but nobody waits that long to unplug something.
        (buffers_ns + output.safety_ns + output.latency_ns).min(MAX_HELD_NS),
    ]
    .map(|ns| Duration::from_nanos(ns as u64))
}

/// Room for a second.
fn new_ring(timing: &Timing) -> Arc<Ring> {
    Arc::new(Ring::new(timing.rate as usize))
}

fn ends(input: &Timing, output: &Timing) -> Ends {
    // The last frame of a buffer is needed when the callback comes, two buffers and the safety offset before it is
    // due. And the newest frame that is there may have come one buffer and its own safety offset ago. The sound
    // between two frames also needs some that come after them.
    let ahead = filter::ahead(input.rate, output.rate) as f64;
    let least_ns = output.latency_ns
        + output.safety_ns
        + 2 * output.buffer_ns
        + input.latency_ns
        + input.safety_ns
        + input.buffer_ns
        + (ahead * 1e9 / input.rate) as i64
        + MARGIN_NS;
    Ends {
        in_rate: input.rate,
        out_rate: output.rate,
        in_latency_ns: input.latency_ns,
        out_latency_ns: output.latency_ns,
        least_ns,
    }
}

/// Stands in for the card.
struct Clicks {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Clicks {
    const RATE: f64 = 48_000.0;
    const BLOCK: u64 = 480;
    const BLOCK_NS: u64 = 10_000_000;

    fn start(ring: Arc<Ring>) -> Result<Clicks, MediaError> {
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = stop.clone();
        let run = move || {
            raise_priority();
            let start = now_ns();
            for block in 0.. {
                let ns = start + block * Clicks::BLOCK_NS;
                let due = ns + Clicks::BLOCK_NS;
                std::thread::sleep(Duration::from_nanos(due.saturating_sub(now_ns())));
                if stopped.load(Relaxed) {
                    return;
                }
                let first = block * Clicks::BLOCK;
                ring.write(ns, (first..first + Clicks::BLOCK).map(click));
            }
        };
        let thread = std::thread::Builder::new()
            .name("bye30fps.clicks".to_owned())
            .spawn(run)
            .map_err(|_| MediaError::Create("click thread"))?;
        Ok(Clicks {
            stop,
            thread: Some(thread),
        })
    }
}

impl Drop for Clicks {
    fn drop(&mut self) {
        self.stop.store(true, Relaxed);
        if let Some(thread) = self.thread.take() {
            _ = thread.join();
        }
    }
}

/// 5 ms of 1 kHz at the start of every second, at -26 dB.
fn click(frame: u64) -> Sample {
    let at = (frame % 48_000) as f32 / 48_000.0;
    let sound = if at < 0.005 {
        0.05 * (at * 1000.0 * std::f32::consts::TAU).sin()
    } else {
        0.0
    };
    [sound; 2]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shortest_delay_is_what_the_devices_need() {
        let ms = |ms: f64| (ms * 1e6) as i64;
        let card = Timing {
            rate: 48_000.0,
            latency_ns: ms(1.0),
            safety_ns: ms(0.5),
            buffer_ns: ms(3.0),
        };
        let speaker = Timing {
            rate: 44_100.0,
            latency_ns: ms(15.0),
            safety_ns: ms(1.0),
            buffer_ns: ms(3.0),
        };
        let ends = ends(&card, &speaker);
        let devices = 15.0 + 1.0 + 6.0 + 1.0 + 0.5 + 3.0 + 2.0;
        // 18 frames of the card, because this speaker is slower.
        assert_eq!(ends.least_ns, ms(devices + 0.375));
        assert_eq!((ends.in_rate, ends.out_rate), (48_000.0, 44_100.0));
        assert_eq!(
            (ends.in_latency_ns, ends.out_latency_ns),
            (ms(1.0), ms(15.0))
        );
        // It is 5 otherwise, at the rate of the card.
        for (rate, ahead_ns) in [(48_000.0, 104_166), (96_000.0, 104_166)] {
            let ends = super::ends(&card, &Timing { rate, ..speaker });
            assert_eq!(ends.least_ns, ms(devices) + ahead_ns);
        }
    }

    /// Without the margin, for devices that call as late as they say and are never in step.
    #[test]
    fn every_frame_is_there_at_the_shortest_delay() {
        const FRAME_NS: i64 = 20_833;
        for out_rate in [48_000.0, 44_100.0, 96_000.0] {
            let card = Timing {
                rate: 48_000.0,
                latency_ns: 1_000_000,
                safety_ns: 500_000,
                buffer_ns: 3_000_000,
            };
            let speaker = Timing {
                rate: out_rate,
                latency_ns: 15_000_000,
                safety_ns: 1_000_000,
                buffer_ns: (127.0 * 1e9 / out_rate) as i64,
            };
            let starved = |more_ns: i64| {
                let ring = new_ring(&card);
                let report = Arc::<Report>::default();
                let mut ends = ends(&card, &speaker);
                ends.least_ns += more_ns - MARGIN_NS;
                let mut mixer = Mixer::new(ring.clone(), Arc::default(), report.clone(), ends);
                let mut came_ns = 1;
                for now_ns in (0..3_000_000_000).step_by(speaker.buffer_ns as usize) {
                    while came_ns + card.buffer_ns + card.safety_ns <= now_ns {
                        ring.write(came_ns as u64, std::iter::repeat_n([0.5; 2], 144));
                        came_ns += card.buffer_ns;
                    }
                    let out_ns = now_ns + speaker.buffer_ns + speaker.safety_ns;
                    mixer.render(127, out_ns as u64, |_, _| {});
                }
                report.starved.load(Relaxed)
            };
            // Rounding, and what comes while it starts.
            assert_eq!(starved(3 * FRAME_NS), 0, "{out_rate}");
            // Nor is it any more than that.
            assert!(starved(-3 * FRAME_NS) > 0, "{out_rate}");
        }
    }

    #[test]
    fn a_device_may_take_a_moment_but_not_for_ever() {
        const S: u64 = 1_000_000_000;
        let mut progress = Progress::new(10 * S);
        assert!(!progress.has_stalled(0, 11 * S));
        assert!(progress.has_stalled(0, 13 * S));
        // However often one looks.
        for ns in [13 * S, 13 * S + 1, 15 * S] {
            assert!(!progress.has_stalled(5, ns));
        }
        assert!(progress.has_stalled(5, 15 * S + 1));
    }

    fn closed_output(closing: &Arc<Closing>, report: &Arc<Report>) -> Output {
        Output {
            device: 0,
            rate: 0.0,
            io: None,
            _watch: None,
            closing: closing.clone(),
            report: report.clone(),
            fade: [Duration::from_millis(200), Duration::from_millis(5)],
        }
    }

    #[test]
    fn an_output_falls_silent_before_it_closes() {
        let (closing, report) = (Arc::<Closing>::default(), Arc::<Report>::default());
        let output = closed_output(&closing, &report);
        let ring = Arc::new(Ring::new(48_000));
        ring.write(1, std::iter::repeat_n([0.5; 2], 4800));
        let timing = Timing {
            rate: 48_000.0,
            latency_ns: 0,
            safety_ns: 0,
            buffer_ns: 1_000_000,
        };
        let controls = Arc::<Controls>::default();
        let mut mixer = Mixer::new(ring, controls, report.clone(), ends(&timing, &timing));
        mixer.closing = closing.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = stop.clone();
        // It goes on being called as long as it is open.
        let speaker = std::thread::spawn(move || {
            while !stopped.load(Relaxed) {
                mixer.render(48, now_ns(), |_, _| {});
                std::thread::sleep(Duration::from_millis(1));
            }
        });
        std::thread::sleep(Duration::from_millis(10));
        assert!(!closing.is_silent());
        drop(output);
        let silent = closing.is_silent();
        stop.store(true, Relaxed);
        speaker.join().unwrap();
        assert!(silent);
    }

    #[test]
    fn a_closed_output_has_no_delay_and_never_blocks() {
        let (closing, report) = (Arc::<Closing>::default(), Arc::<Report>::default());
        report.delay_ms.store(27.0_f32.to_bits(), Relaxed);
        let start = now_ns();
        // It is not called any more, because the device is gone.
        drop(closed_output(&closing, &report));
        assert!(now_ns() - start < 1_000_000_000);
        assert_eq!(f32::from_bits(report.delay_ms.load(Relaxed)), 0.0);
    }

    #[test]
    fn clicks_are_quiet_and_short() {
        let loud: Vec<u64> = (0..96_000).filter(|i| click(*i)[0] != 0.0).collect();
        assert!(loud.iter().all(|i| i % 48_000 < 240));
        assert!(loud.len() > 400);
        assert!((0..48_000).all(|i| click(i)[0].abs() <= 0.05));
    }
}
