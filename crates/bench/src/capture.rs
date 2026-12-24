//! `b30-bench modes`, `capture`, `probe`, `watch` and `change`: what a capture card offers and delivers.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use b30_core::cadence::{Cadence, Change, ContentRate};
use b30_media::{
    CameraAccess, Capture, CaptureMode, ChangeMeter, DeviceInfo, DeviceKind, Frame, FrameSample,
    FrameSink, MediaError, ProbeMeter, ProbeResult, Source, SourceConfig, SyntheticScene,
    camera_access, choose_probed, is_steady, now_ns, probe_candidates, probe_mode, rank_modes,
    request_camera_access, run_main_loop,
};

pub struct Options {
    seconds: u64,
    device: Option<String>,
    modes: Vec<String>,
    hz: Option<u32>,
    raw: bool,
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
        let find = |text: &String| {
            let found = device.modes.iter().find(|m| m.to_string() == *text);
            let missing = || format!("{} has no mode {text}, see `modes`", device.name);
            found.copied().ok_or_else(|| MediaError::Capture(missing()))
        };
        self.modes.iter().map(find).collect()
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
            let note = if mode.compressed { "  compressed" } else { "" };
            println!("  {mode}{note}");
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
    println!("Device: {}\nMode: {mode}", device.name);

    let room = options.seconds as usize * 150 + 300;
    let records = Arc::new(Mutex::new((
        ProbeMeter::with_capacity(room),
        Vec::<Recorded>::with_capacity(room),
    )));
    let reuse = Arc::new(Mutex::new(Reuse::default()));
    let started = Instant::now();
    let capture = {
        let (records, reuse) = (records.clone(), reuse.clone());
        Capture::watch(&device.id, mode, move |frame, sample| {
            let measured_ns = now_ns() - frame.arrival_ns();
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
    run_main_loop(Duration::from_secs(options.seconds));
    let active = capture.active_mode();
    let stats = capture.stats();
    let problem = capture.problem();
    drop(capture);

    println!(
        "Active mode: {}",
        active.map_or("unknown".to_owned(), |mode| mode.to_string())
    );
    println!(
        "Frames: {} delivered, {} of them damaged, {} dropped late, {} unusable",
        stats.delivered, stats.damaged, stats.dropped, stats.unusable
    );
    if let Some(problem) = problem {
        println!("Problem: {problem}");
    }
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
            Err(error) => println!("| {mode} | {error} | | | | | |"),
        }
    }
    match choose_probed(&results, None) {
        Some(best) => println!("\nAuto takes {best}"),
        None => println!("\nNo mode sent any video"),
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
                line += &format!(", {what} {mode}");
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

pub fn change() -> Result<(), MediaError> {
    println!("{:<34}{:>9}{:>9}{:>9}", "ms", "p50", "p95", "max");
    for (w, h) in [(2560, 1440), (3840, 2160)] {
        let scene = SyntheticScene::new(w, h, 7);
        // Enough memory that a frame is not in the CPU's cache when its turn comes, as with new ones.
        let frames: Vec<Frame> = (0..16)
            .map(|i| scene.frame(f64::from(i) / 60.0))
            .collect::<Result<_, _>>()?;
        for (name, pause) in [("back to back", 0), ("at 60 fps", 16)] {
            let mut meter = ChangeMeter::new(60);
            let mut times = Vec::new();
            for frame in frames.iter().cycle().take(320) {
                std::thread::sleep(Duration::from_millis(pause));
                let started = Instant::now();
                meter.measure(frame)?;
                times.push(started.elapsed().as_secs_f64() * 1e3);
            }
            line(&format!("{w}x{h} {name}"), times);
        }
    }
    Ok(())
}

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
