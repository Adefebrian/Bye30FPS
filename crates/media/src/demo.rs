//! Stands in for a capture card: feeds a synthetic game to a sink the way a card does.

use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::thread::JoinHandle;
use std::time::Duration;

use objc2_core_foundation::{CFRetained, Type};
use objc2_core_video::CVPixelBuffer;

use crate::capture::now_ns;
use crate::display::raise_priority;
use crate::{ChangeMeter, Frame, FrameSink, MediaError, SyntheticScene};

/// The signal, which is what a console sends whatever the game runs at. 59.94 Hz drifts through every phase
/// of a 120 Hz display in about eight seconds.
const SIGNAL_HZ: u32 = 60;
const PERIOD_NS: u64 = 1_001_000_000 / SIGNAL_HZ as u64;
/// How far frames arrive off that beat, in turn.
pub(crate) const JITTER_US: [u64; 7] = [0, 900, 300, 1500, 100, 700, 1100];

/// Runs until it is dropped.
pub struct Demo {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Demo {
    /// A game at `fps` frames per second, at most 60, in a signal of this size at 59.94 Hz: each picture
    /// comes as often as a card would send it.
    ///
    /// The pictures are drawn beforehand, because that would take the CPU for itself: half a second of them,
    /// which plays forwards and backwards.
    pub fn start(
        fps: u32,
        size: (u32, u32),
        mut sink: Box<dyn FrameSink>,
    ) -> Result<Demo, MediaError> {
        let fps = fps.clamp(1, SIGNAL_HZ);
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = stop.clone();
        let thread = std::thread::Builder::new()
            .name("bye30fps.demo".to_owned())
            .spawn(move || {
                raise_priority();
                if let Err(error) = play(fps, size, sink.as_mut(), &stopped) {
                    _ = writeln!(std::io::stderr(), "demo: {error}");
                }
            })
            .map_err(|_| MediaError::Create("demo thread"))?;
        Ok(Demo {
            stop,
            thread: Some(thread),
        })
    }
}

impl Drop for Demo {
    fn drop(&mut self) {
        self.stop.store(true, Relaxed);
        if let Some(thread) = self.thread.take() {
            _ = thread.join();
        }
    }
}

fn play(
    fps: u32,
    size: (u32, u32),
    sink: &mut dyn FrameSink,
    stop: &AtomicBool,
) -> Result<(), MediaError> {
    let scene = SyntheticScene::new(size.0, size.1, 7);
    let mut pictures: Vec<CFRetained<CVPixelBuffer>> = Vec::new();
    for i in 0..(fps / 2).max(2) {
        if stop.load(Relaxed) {
            return Ok(());
        }
        let frame = scene.frame(f64::from(i) / f64::from(fps))?;
        pictures.push(frame.pixel_buffer().retain());
    }

    let mut meter = ChangeMeter::new(SIGNAL_HZ);
    sink.reset(size, SIGNAL_HZ);
    let start = now_ns();
    for i in 0.. {
        let due = start + i * PERIOD_NS + JITTER_US[i as usize % JITTER_US.len()] * 1000;
        std::thread::sleep(Duration::from_nanos(due.saturating_sub(now_ns())));
        if stop.load(Relaxed) {
            break;
        }
        let picture = &pictures[picture(i, fps, pictures.len())];
        // Only read, so several frames of one buffer do no harm.
        let frame = Frame::from_pixel_buffer(picture.clone(), due, now_ns())?;
        let change = meter.measure(&frame)?.change;
        sink.frame(frame, change);
    }
    Ok(())
}

/// Which of `count` pictures signal frame `i` shows: there and back again, without a jump.
pub(crate) fn picture(i: u64, fps: u32, count: usize) -> usize {
    let game_frame = i * u64::from(fps) / u64::from(SIGNAL_HZ);
    let last = count - 1;
    let at = (game_frame % (2 * last as u64)) as usize;
    last - last.abs_diff(at)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pictures_repeat_like_a_game_in_a_60_hz_signal() {
        let shown = |fps| (0..12).map(|i| picture(i, fps, 5)).collect::<Vec<_>>();
        assert_eq!(shown(60), [0, 1, 2, 3, 4, 3, 2, 1, 0, 1, 2, 3]);
        assert_eq!(shown(30), [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3]);
        assert_eq!(shown(40), [0, 0, 1, 2, 2, 3, 4, 4, 3, 2, 2, 1]);
    }
}
