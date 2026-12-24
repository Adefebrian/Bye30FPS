//! For measurements only: writes what came and what was shown, and some generated images, to a folder.

use std::io::Write;
use std::path::Path;

use b30_media::{Captured, Pipeline};

/// Enough for minutes.
const RECORDED: usize = 1 << 15;
/// Generated images to write to disk, from this many seconds after the start.
const PICTURES: usize = 8;
const PICTURES_AFTER: u32 = 6;
/// Frames of the game to write to disk, in a row, every so many seconds. They stay in memory until the end, so
/// there is a limit to them.
const REAL: usize = 6;
const REAL_EVERY: u32 = 7;
const REAL_BURSTS: u32 = 8;

/// Real frames to train a network on: so many in a row, every so many seconds, until they fill so much of the disk.
const SAMPLE: usize = 5;
const SAMPLE_EVERY: u32 = 15;
/// Now and then many in a row instead, for what gathers over time.
const LONG: usize = 45;
const LONG_EVERY: u32 = 75;
const SAMPLED: u64 = 8 << 30;

/// Call it after every second. Writes some frames of the game to `folder`, on a thread of its own. `written` counts the bytes.
pub fn sample(pipeline: &Pipeline, folder: &Path, passed: u32, written: &std::cell::Cell<u64>) {
    if passed % SAMPLE_EVERY == 0 && written.get() < SAMPLED {
        pipeline.keep_real(if passed % LONG_EVERY == 0 { LONG } else { SAMPLE });
        return;
    }
    let frames = pipeline.kept_real();
    if frames.is_empty() {
        return;
    }
    let bytes: u64 = frames.iter().map(|f| f.pixels.len() as u64).sum();
    written.set(written.get() + bytes);
    let folder = folder.to_owned();
    std::thread::spawn(move || {
        _ = std::fs::create_dir_all(&folder);
        for frame in frames {
            _ = std::fs::write(folder.join(name(&frame)), frame.pixels);
        }
    });
}

/// The second number is how long it took from the source to the app, both in microseconds.
fn name(frame: &b30_media::RealFrame) -> String {
    let (w, h) = frame.size;
    let took = frame.arrival_ns.saturating_sub(frame.pts_ns) / 1000;
    format!("real-{}-{took}-{w}x{h}.nv12", frame.arrival_ns / 1000)
}

/// Call it at the start and after every second, of which there are `seconds`.
pub fn tick(pipeline: &Pipeline, folder: &Path, passed: u32, seconds: u32) {
    match passed {
        0 => pipeline.record(RECORDED),
        PICTURES_AFTER => pipeline.keep_generated(PICTURES),
        n if n % REAL_EVERY == 0 && n <= REAL_EVERY * REAL_BURSTS => pipeline.keep_real(REAL),
        _ => (),
    }
    if passed == seconds
        && let Err(error) = write(pipeline, folder)
    {
        _ = writeln!(std::io::stderr(), "{}: {error}", folder.display());
    }
}

/// Every frame from the card, one per line. `changed` is empty where it is not known.
fn frames(captured: &[Captured]) -> String {
    let mut text = String::from("arrival_ns,strength,changed,exact_repeat,is_new,counted,rate\n");
    for frame in captured {
        let (change, reading) = (frame.change, frame.reading);
        let changed = change
            .changed
            .map_or(String::new(), |part| format!("{part:.6}"));
        let [repeat, new, counted] =
            [reading.exact_repeat, reading.is_new, frame.counted].map(u8::from);
        text += &format!(
            "{},{:.0},{changed},{repeat},{new},{counted},{:?}\n",
            frame.arrival_ns, change.strength, reading.rate
        );
    }
    text
}

/// `frames.csv` with every frame that came, `shown.csv` with when each image was shown and which moment of the game it
/// is, and pictures as raw NV12 with their moment and size in the name.
fn write(pipeline: &Pipeline, folder: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(folder)?;
    let mut shown = String::from("ns,moment,generated\n");
    for image in pipeline.recorded() {
        let (ns, moment) = (image.at_ns, image.moment);
        shown += &format!("{ns},{moment:.4},{}\n", u8::from(image.generated));
    }
    std::fs::write(folder.join("shown.csv"), shown)?;
    std::fs::write(folder.join("frames.csv"), frames(&pipeline.captured()))?;
    for (moment, frame) in pipeline.kept() {
        let (w, h) = frame.size();
        let pixels = frame.read_nv12().map_err(std::io::Error::other)?;
        std::fs::write(folder.join(format!("{moment:.4}-{w}x{h}.nv12")), pixels)?;
    }
    for frame in pipeline.kept_real() {
        std::fs::write(folder.join(name(&frame)), frame.pixels)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use b30_core::cadence::{Change, ContentRate, Reading};

    use super::*;

    #[test]
    fn every_frame_has_a_line() {
        let mut frame = Captured {
            arrival_ns: 12,
            change: Change {
                strength: 79_524.4,
                changed: Some(0.25),
            },
            reading: Reading {
                is_new: true,
                rate: ContentRate::F30,
                exact_repeat: false,
            },
            counted: true,
        };
        let new = frame;
        frame.change.changed = None;
        frame.reading.rate = ContentRate::Unknown;
        frame.counted = false;
        let want = "arrival_ns,strength,changed,exact_repeat,is_new,counted,rate\n\
                    12,79524,0.250000,0,1,1,F30\n\
                    12,79524,,0,1,0,Unknown\n";
        assert_eq!(frames(&[new, frame]), want);
    }
}
