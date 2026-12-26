//! `b30-bench modes`, `capture`, `probe` and `watch`: what a capture card offers and delivers.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use b30_core::cadence::{Cadence, Change, ContentRate};
use b30_media::{
    CameraAccess, Capture, CaptureMode, ChangeMeter, DeviceInfo, DeviceKind, Frame, FrameSample,
    FrameSink, MediaError, ProbeMeter, ProbeResult, Source, SourceConfig, camera_access,
    choose_probed, is_steady, now_ns, probe_candidates, probe_mode, rank_modes,
    request_camera_access, run_main_loop,
};
use objc2_core_foundation::CFRetained;
use objc2_core_video::CVPixelBuffer;

use crate::change::{kind_of_memory, time_to_read, usual};
use crate::memory::{Memory, Reactions};

pub struct Options {
    seconds: u64,
    device: Option<String>,
    modes: Vec<String>,
    hz: Option<u32>,
    raw: bool,
    reactions: bool,
}

impl Options {
    /// Reads the arguments after the command, or says what is wrong with them.
    pub fn parse(args: &[&str]) -> Result<Options, String> {
        let mut options = Options {
            seconds: 10,
            device: None,
            modes: Vec::new(),
            hz: None,
            raw: false,
            reactions: true,
        };
        let mut args = args.iter();
        while let Some(&name) = args.next() {
            let value = *args.next().ok_or(format!("{name} needs a value"))?;
            let wrong = || format!("{name} cannot be {value}");
            match name {
                "--seconds" => {
                    options.seconds = value.parse().ok().filter(|&s| s > 0).ok_or_else(wrong)?;
                }
                "--device" => options.device = Some(value.to_lowercase()),
                "--mode" => options.modes.push(value.to_owned()),
                "--hz" => {
                    options.hz = Some(match value {
                        "60" => 60,
                        "120" => 120,
                        _ => return Err(wrong()),
                    });
                }
                "--raw" => {
                    options.raw = match value {
                        "yes" => true,
                        "no" => false,
                        _ => return Err(wrong()),
                    }
                }
                "--reactions" => {
                    options.reactions = match value {
                        "yes" => true,
                        "no" => false,
                        _ => return Err(wrong()),
                    }
                }
                _ => return Err(format!("unknown option {name}")),
            }
        }
        Ok(options)
    }

    fn device(&self) -> Result<DeviceInfo, MediaError> {
        let matches = |d: &DeviceInfo| match &self.device {
            Some(text) => d.name.to_lowercase().contains(text) || d.id.to_lowercase() == *text,
            None => d.kind == DeviceKind::Card,
        };
        Capture::devices()
            .into_iter()
            .find(matches)
            .ok_or(MediaError::DeviceGone)
    }

    fn modes(&self, device: &DeviceInfo) -> Result<Vec<CaptureMode>, MediaError> {
        let find = |text: &String| find_mode(&device.modes, text).map_err(MediaError::Capture);
        self.modes.iter().map(find).collect()
    }
}

/// Like `2560x1440@60/420v/compressed`. A card may list the same size, rate and format twice, because macOS decodes MJPEG by
/// itself and calls it 420v as well.
fn name(mode: &CaptureMode) -> String {
    let how = if mode.compressed {
        "compressed"
    } else {
        "uncompressed"
    };
    format!("{mode}/{how}")
}

/// The mode with this name, or with the name without its last part if only one mode can be meant by it.
fn find_mode(modes: &[CaptureMode], text: &str) -> Result<CaptureMode, String> {
    let is_it = |m: &&CaptureMode| name(m) == text || m.to_string() == text;
    let mut found = modes.iter().filter(is_it);
    let first = found
        .next()
        .ok_or_else(|| format!("no mode {text}, see `modes`"))?;
    match found.find(|m| m.compressed != first.compressed) {
        Some(other) => Err(format!("{text} can be {} or {}", name(first), name(other))),
        None => Ok(*first),
    }
}

pub fn modes() -> Result<(), MediaError> {
    println!("Camera access: {:?}", camera_access());
    let started = Instant::now();
    let devices = Capture::devices();
    let first = started.elapsed().as_secs_f64() * 1000.0;
    // What `Source` spends every second while it waits for a device.
    let started = Instant::now();
    _ = Capture::devices();
    let again = started.elapsed().as_secs_f64() * 1000.0;
    println!(
        "External video devices: {} (listed in {first:.1} ms, again in {again:.1} ms)",
        devices.len()
    );
    for device in devices {
        println!("\n{} ({:?})", device.name, device.kind);
        println!("  id {}, model {}", device.id, device.model);
        for mode in rank_modes(&device.modes, None) {
            println!("  {}", name(&mode));
        }
    }
    Ok(())
}

/// Asks for camera access if that was never done, and waits for the answer.
fn ensure_access() -> Result<(), MediaError> {
    if camera_access() == CameraAccess::NotAsked {
        println!("macOS asks for camera access now; answer within a minute.");
        request_camera_access(|_| ());
        for _ in 0..240 {
            run_main_loop(Duration::from_millis(250));
            if camera_access() != CameraAccess::NotAsked {
                break;
            }
        }
    }
    match camera_access() {
        CameraAccess::Allowed => Ok(()),
        other => Err(MediaError::NoCameraAccess(other)),
    }
}

struct Recorded {
    size: (u32, u32),
    sample: FrameSample,
    /// From arrival until the frame was measured, which is the cost of the callback.
    measured_ns: u64,
}

/// Holds on to a frame for a while, as the app does, and sees whether its picture is still the same then. If not, the
/// device filled its memory again although it was in use.
#[derive(Default)]
struct Reuse {
    held: Option<(Frame, f32)>,
    later: usize,
    kept: u32,
    overwritten: u32,
}

impl Reuse {
    /// More frames than the app holds on to.
    const FRAMES: usize = 6;

    fn add(&mut self, frame: Frame, luma: f32) {
        let Some((old, before)) = &self.held else {
            (self.held, self.later) = (Some((frame, luma)), 0);
            return;
        };
        self.later += 1;
        if self.later == Self::FRAMES {
            let now = ChangeMeter::new(60).measure(old);
            self.kept += 1;
            self.overwritten += u32::from(now.is_ok_and(|now| now.luma != *before));
            self.held = None;
        }
    }
}

pub fn capture(options: &Options) -> Result<(), MediaError> {
    let device = options.device()?;
    let modes = match options.modes(&device)? {
        modes if modes.is_empty() => rank_modes(&device.modes, None),
        modes => modes,
    };
    let Some(mode) = modes.first() else {
        return Err(MediaError::Capture("the device lists no modes".to_owned()));
    };
    ensure_access()?;
    println!("Device: {}\nMode: {}", device.name, name(mode));
    // What the user chose is put back when this function ends, however it does.
    stop_in_order();
    let reactions = (!options.reactions).then(Reactions::forbid);
    if let Some(reactions) = &reactions {
        println!("{reactions}");
    }
    let compare = usual(mode.width, mode.height)?;
    let before = Memory::now();

    let room = options.seconds as usize * 150 + 300;
    let records = Arc::new(Mutex::new((
        ProbeMeter::with_capacity(room),
        Vec::<Recorded>::with_capacity(room),
    )));
    let reuse = Arc::new(Mutex::new(Reuse::default()));
    let look = Arc::new(Mutex::new(Look::default()));
    let started = Instant::now();
    let capture = {
        let (records, reuse, look) = (records.clone(), reuse.clone(), look.clone());
        let compare = Compare(compare);
        Capture::watch(&device.id, mode, move |frame, sample| {
            let measured_ns = now_ns() - frame.arrival_ns();
            look.lock().unwrap().at(&frame, &compare);
            // Read only after the capture is closed.
            let mut records = records.lock().unwrap();
            let transport = sample.transport_ns;
            records.0.add(frame.arrival_ns(), sample.luma, transport);
            records.1.push(Recorded {
                size: frame.size(),
                sample: *sample,
                measured_ns,
            });
            reuse.lock().unwrap().add(frame, sample.luma);
        })?
    };
    println!("Opened in {:.0} ms", started.elapsed().as_secs_f64() * 1e3);
    wait(options.seconds);
    let active = capture.active_mode();
    let stats = capture.stats();
    let problem = capture.problem();
    let (open, can_react) = (Memory::now(), capture.can_react());
    drop(capture);
    run_main_loop(Duration::from_secs(2));
    let after = Memory::now();
    drop(reactions);

    println!(
        "Active mode: {}",
        active.map_or("unknown".to_owned(), |mode| name(&mode))
    );
    println!(
        "Frames: {} delivered, {} of them damaged, {} over 12 ms later than usual, {} dropped late, {} unusable",
        stats.delivered, stats.damaged, stats.tardy, stats.dropped, stats.unusable
    );
    if let Some(problem) = problem {
        println!("Problem: {problem}");
    }
    println!("Memory before: {before}\nMemory while open: {open}\nMemory after: {after}");
    println!("macOS stands ready to draw into the pictures: {can_react}");
    println!("Memory of the pictures: {}", look.lock().unwrap());
    let reuse = reuse.lock().unwrap();
    println!(
        "Held for {} more frames: {} of {} overwritten meanwhile",
        Reuse::FRAMES,
        reuse.overwritten,
        reuse.kept
    );
    let records = records.lock().unwrap();
    let (meter, frames) = &*records;
    let Some(first) = frames.first() else {
        println!("No frames arrived.");
        return Ok(());
    };
    println!("Size: {}x{}", first.size.0, first.size.1);
    if frames.iter().any(|f| f.size != first.size) {
        println!("The size changed while measuring.");
    }
    println!("Rate: {:.3} fps, {} flashes", meter.fps(), meter.flashes());
    println!("\n{:<34}{:>9}{:>9}{:>9}", "ms", "p50", "p95", "max");
    line("between frames", meter.intervals_ms());
    println!("{:<34}{:>9}{:>9.2}", "jitter", "", meter.jitter_ms());
    line("system timestamp to callback", meter.transports_ms());
    let costs = frames.iter().map(|f| f.measured_ns as f64 / 1e6);
    line("callback until measured", costs.collect());
    let (lowest, highest) = frames.iter().fold((255, 0), |(low, high), f| {
        (low.min(f.sample.lowest), high.max(f.sample.highest))
    });
    let black = frames.iter().filter(|f| f.sample.black).count();
    println!("\nLuma: {lowest} to {highest}, {black} black frames");
    changes(
        frames,
        options.hz.unwrap_or(mode.nominal_fps()),
        options.raw,
    );
    Ok(())
}

/// Set when the user or a script stops this program, which then puts back what it changed.
static STOPPED: AtomicBool = AtomicBool::new(false);

/// Runs the main loop for so long, or until the program is to stop.
fn wait(seconds: u64) {
    let end = Instant::now() + Duration::from_secs(seconds);
    while Instant::now() < end && !STOPPED.load(Relaxed) {
        run_main_loop(Duration::from_millis(100).min(end - Instant::now()));
    }
}

/// From now on being told to stop only ends the waiting.
fn stop_in_order() {
    extern "C" fn stop(_: i32) {
        STOPPED.store(true, Relaxed);
    }
    unsafe extern "C" {
        fn signal(signal: i32, handler: extern "C" fn(i32)) -> usize;
    }
    // SIGHUP, SIGINT and SIGTERM.
    for number in [1, 2, 15] {
        // SAFETY: the handler only stores to an atomic, which is allowed at any moment.
        unsafe { signal(number, stop) };
    }
}

/// A picture of our own that goes to the capture queue.
struct Compare(CFRetained<CVPixelBuffer>);

// SAFETY: a pixel buffer may be used from any thread, and only the queue that it is given to does.
unsafe impl Send for Compare {}

/// How quickly the processor reads the card's pictures, and what their memory says about itself.
#[derive(Default)]
struct Look {
    kind: String,
    frames: u32,
    /// Nanoseconds for each 64 bytes, of the card's pictures and of our own.
    times: Vec<(f64, f64)>,
}

impl Look {
    /// Reads every so many pictures, which takes up to half a millisecond.
    const EVERY: u32 = 30;

    fn at(&mut self, frame: &Frame, compare: &Compare) {
        if self.kind.is_empty() {
            self.kind = kind_of_memory(frame.pixel_buffer());
        }
        self.frames += 1;
        if self.frames.is_multiple_of(Self::EVERY) {
            let own = time_to_read(&compare.0);
            self.times.push((time_to_read(frame.pixel_buffer()), own));
        }
    }
}

impl std::fmt::Display for Look {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.kind)?;
        if self.times.is_empty() {
            return write!(f, ", too few frames to time it");
        }
        let least = |times: &mut dyn Iterator<Item = f64>| times.fold(f64::MAX, f64::min);
        let card = least(&mut self.times.iter().map(|t| t.0));
        let own = least(&mut self.times.iter().map(|t| t.1));
        // Made memory that is not cached takes ten times as long and more.
        let verdict = if card > 4.0 * own {
            "NOT CACHED by the time it takes"
        } else {
            "cached by the time it takes"
        };
        write!(
            f,
            "; {verdict}: at best {card:.2} ns for 64 bytes, {own:.2} in memory of our own"
        )
    }
}

/// How the changes are distributed, for the thresholds in `Cadence`.
fn changes(frames: &[Recorded], hz: u32, raw: bool) {
    let points = ChangeMeter::grid_points(frames[0].size.0, frames[0].size.1).max(1);
    let mut cadence = Cadence::new(hz, points);
    let (mut new, mut duplicate) = (Vec::new(), Vec::new());
    let mut rates: Vec<(ContentRate, usize)> = Vec::new();
    let mut exact = 0;
    for frame in frames {
        let change = frame.sample.change;
        let reading = cadence.read(change);
        exact += usize::from(reading.exact_repeat);
        match rates.iter_mut().find(|(rate, _)| *rate == reading.rate) {
            Some((_, count)) => *count += 1,
            None => rates.push((reading.rate, 1)),
        }
        let rms = (change.strength / points as f64).sqrt();
        let percent = f64::from(change.changed.unwrap_or_default()) * 100.0;
        if raw {
            let kind = if reading.is_new { "new" } else { "dup" };
            println!(
                "{:.0} {rms:.3} {percent:.3} {kind} {:?}",
                change.strength, reading.rate
            );
        }
        if reading.is_new {
            new.push((rms, percent));
        } else {
            duplicate.push((rms, percent));
        }
    }
    println!("\nContent on a {hz} Hz signal, frames per reading: {rates:?}, exact repeats {exact}");
    println!("{:<34}{:>9}{:>9}{:>9}", "", "p50", "p95", "max");
    for (kind, group) in [("new", &new), ("duplicates", &duplicate)] {
        println!("{kind}: {} frames", group.len());
        line(
            "  strength, RMS levels",
            group.iter().map(|g| g.0).collect(),
        );
        line(
            "  changed, % of points",
            group.iter().map(|g| g.1).collect(),
        );
    }
    // A duplicate has to stay below 2%. With a game at half the rate or less, two groups show.
    let limits = [0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0];
    let mut from = -1.0;
    println!("changed, how many frames:");
    for limit in limits {
        let all = new.iter().chain(&duplicate);
        let count = all.filter(|g| g.1 > from && g.1 <= limit).count();
        println!("  up to {limit:>5}%: {count}");
        from = limit;
    }
}

pub fn probe(options: &Options) -> Result<(), MediaError> {
    let device = options.device()?;
    let modes = match options.modes(&device)? {
        modes if modes.is_empty() => probe_candidates(&device.modes, None),
        modes => modes,
    };
    ensure_access()?;
    println!("Device: {}", device.name);
    println!(
        "| Mode | fps | jitter ms | flashes | transport ms | steady | frames |\n|---|---|---|---|---|---|---|"
    );
    let mut results: Vec<ProbeResult> = Vec::new();
    for mode in &modes {
        match probe_mode(&device.id, mode) {
            Ok(trial) => {
                let result = trial.result;
                let size = trial.frame_size.unwrap_or_default();
                let mode = name(mode);
                println!(
                    "| {mode} | {:.2} | {:.2} | {} | {:.2} | {}{}{} | {}x{} |",
                    result.fps,
                    result.jitter_ms,
                    result.flashes,
                    result.transport_ms,
                    is_steady(&result),
                    if trial.picture { "" } else { ", black" },
                    if trial.mismatch.is_some() {
                        ", other mode active"
                    } else {
                        ""
                    },
                    size.0,
                    size.1
                );
                results.push(result);
            }
            Err(error) => println!("| {} | {error} | | | | | |", name(mode)),
        }
    }
    match choose_probed(&results, None) {
        Some(best) => println!("\nAuto takes {}", name(&best)),
        None => println!("\nNo mode sent any video"),
    }
    Ok(())
}

/// Opens each mode in turn, as when the signal changes while the app runs, and says what stays after each. There is no window,
/// no texture and no generator here, so whatever stays was left by macOS or by [`Capture`].
pub fn turns(options: &Options) -> Result<(), MediaError> {
    let device = options.device()?;
    let modes = options.modes(&device)?;
    ensure_access()?;
    stop_in_order();
    let reactions = (!options.reactions).then(Reactions::forbid);
    if let Some(reactions) = &reactions {
        println!("{reactions}");
    }
    println!("{:<44}{}", "At first", Memory::now());
    for mode in &modes {
        let capture = Capture::watch(&device.id, mode, |_, _| ())?;
        wait(options.seconds);
        println!("{:<44}{}", name(mode), Memory::now());
        println!("{:<44}{} frames", "", capture.stats().delivered);
        drop(capture);
        run_main_loop(Duration::from_secs(2));
        println!("{:<44}{}", "  closed", Memory::now());
        if STOPPED.load(Relaxed) {
            break;
        }
    }
    Ok(())
}

/// Counts frames and says when the pipeline would start over.
struct Counter {
    frames: Arc<AtomicU64>,
    resets: mpsc::Sender<String>,
}

impl FrameSink for Counter {
    fn frame(&mut self, _: Frame, _: Change) {
        self.frames.fetch_add(1, Relaxed);
    }

    fn reset(&mut self, size: (u32, u32), _: u32) {
        _ = self.resets.send(format!("reset for {}x{}", size.0, size.1));
    }
}

pub fn watch(options: &Options) -> Result<(), MediaError> {
    let (lines, news) = mpsc::channel();
    let frames = Arc::new(AtomicU64::new(0));
    let mut config = SourceConfig::default();
    if options.device.is_some() || !options.modes.is_empty() {
        let device = options.device()?;
        config.mode = options.modes(&device)?.first().copied();
        config.device = Some((device.id.clone(), device.choice()));
    }
    let sink = Counter {
        frames: frames.clone(),
        resets: lines.clone(),
    };
    let source = Source::start(config, Box::new(sink), move |status| {
        let mut line = format!("{:?}", status.state);
        for (what, mode) in [("mode", status.mode), ("trying", status.trying)] {
            if let Some(mode) = mode {
                line += &format!(", {what} {}", name(&mode));
            }
        }
        if let Some((w, h)) = status.frame_size {
            line += &format!(", frames {w}x{h}");
        }
        for error in status.mismatch.iter().chain(&status.error) {
            line += &format!(", {error}");
        }
        _ = lines.send(line);
    })?;
    let started = Instant::now();
    let mut second = 0;
    while second < options.seconds {
        run_main_loop(Duration::from_millis(100));
        let at = started.elapsed().as_secs_f64();
        for line in news.try_iter() {
            println!("{at:7.1} s  {line}");
        }
        if at as u64 > second {
            second = at as u64;
            println!("{at:7.1} s  {} fps", frames.swap(0, Relaxed));
        }
    }
    drop(source);
    println!("closed");
    Ok(())
}

/// Prints the median, the 95th percentile and the largest.
fn line(name: &str, mut values: Vec<f64>) {
    values.sort_unstable_by(f64::total_cmp);
    let Some(last) = values.len().checked_sub(1) else {
        println!("{name:<34}{:>9}", "none");
        return;
    };
    let at = |percent: usize| values[(values.len() * percent / 100).min(last)];
    println!(
        "{name:<34}{:>9.3}{:>9.3}{:>9.3}",
        at(50),
        at(95),
        values[last]
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// As the Hagibis UHC08 lists them.
    #[test]
    fn a_mode_that_is_listed_twice_has_to_be_named_in_full() {
        let mode = |width, height, compressed| CaptureMode {
            width,
            height,
            fps: 60.0,
            fourcc: u32::from_be_bytes(*b"420v"),
            compressed,
        };
        let raw = mode(2560, 1440, false);
        let jpeg = mode(2560, 1440, true);
        let large = mode(3840, 2160, true);
        let modes = [raw, jpeg, large, large];
        assert_eq!(find_mode(&modes, &name(&jpeg)), Ok(jpeg));
        assert_eq!(find_mode(&modes, &name(&raw)), Ok(raw));
        assert_eq!(find_mode(&modes, "3840x2160@60/420v"), Ok(large));
        assert_eq!(
            find_mode(&modes, "2560x1440@60/420v"),
            Err("2560x1440@60/420v can be 2560x1440@60/420v/uncompressed or 2560x1440@60/420v/compressed".to_owned())
        );
        assert!(find_mode(&modes, "3840x2160@60/420v/uncompressed").is_err());
    }

    #[test]
    fn slow_memory_is_told_by_the_time_it_takes() {
        let look = |card, own| {
            let times = vec![(9.0 * card, own), (card, 9.0 * own)];
            Look {
                kind: "not known".to_owned(),
                frames: 60,
                times,
            }
            .to_string()
        };
        assert!(look(2.4, 0.3).starts_with("not known; NOT CACHED"));
        assert!(look(0.4, 0.3).starts_with("not known; cached"));
        assert_eq!(Look::default().to_string(), ", too few frames to time it");
    }

    #[test]
    fn a_frame_that_is_filled_again_is_noticed() {
        let grey = |luma: u8| {
            let bytes = [vec![luma; 64 * 64], vec![128; 64 * 32]].concat();
            Frame::from_nv12(64, 64, &bytes, 0, 0).unwrap()
        };
        let mut reuse = Reuse::default();
        let frame = grey(90);
        for luma in [90.0, 91.0] {
            for _ in 0..=Reuse::FRAMES {
                reuse.add(frame.clone(), luma);
            }
        }
        assert_eq!((reuse.kept, reuse.overwritten), (2, 1));
    }
}
