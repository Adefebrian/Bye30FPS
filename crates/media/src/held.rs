//! Counts what this app holds on the way of a frame to the screen, to tell whose memory grows. Only for measuring.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, PoisonError};

/// One kind of thing. It is held for as long as its [`Token`] lives.
pub(crate) struct Kind(AtomicU32);

pub(crate) static FRAMES: Kind = Kind::new();
/// Planes of frames, wrapped for the GPU.
pub(crate) static TEXTURES: Kind = Kind::new();
/// Work that the GPU has not finished.
pub(crate) static COMMANDS: Kind = Kind::new();

pub(crate) struct Token(&'static Kind);

impl Kind {
    const fn new() -> Kind {
        Kind(AtomicU32::new(0))
    }

    pub(crate) fn token(&'static self) -> Token {
        self.0.fetch_add(1, Relaxed);
        Token(self)
    }

    fn count(&self) -> u32 {
        self.0.load(Relaxed)
    }
}

impl Drop for Token {
    fn drop(&mut self) {
        self.0.0.fetch_sub(1, Relaxed);
    }
}

/// The pictures that the system hands out in turn, by the number of their memory and when they came last.
#[derive(Default)]
pub(crate) struct Surfaces(Vec<(u32, u64)>);

/// Those of the capture card.
pub(crate) static CARD: Mutex<Surfaces> = Mutex::new(Surfaces(Vec::new()));

impl Surfaces {
    /// One that did not come for this long is not in turn any more.
    const GONE_NS: u64 = 2_000_000_000;

    pub(crate) fn came(&mut self, id: u32, now_ns: u64) {
        self.0
            .retain(|(other, then)| *other != id && now_ns.saturating_sub(*then) < Self::GONE_NS);
        self.0.push((id, now_ns));
    }
}

/// What is held at a moment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Held {
    pub frames: u32,
    pub textures: u32,
    /// Work that the GPU has not finished.
    pub commands: u32,
    /// Images that were handed to the display and are not on it yet.
    pub images: u32,
    /// Different pictures that the capture card's came in, in the last two seconds.
    pub card: u32,
    /// Everything that Metal made for this app, in bytes.
    pub metal: u64,
    /// The size of the images, in pixels.
    pub size: (u32, u32),
}

impl Held {
    pub(crate) fn now() -> Held {
        let card = CARD.lock().unwrap_or_else(PoisonError::into_inner);
        Held {
            frames: FRAMES.count(),
            textures: TEXTURES.count(),
            commands: COMMANDS.count(),
            card: card.0.len() as u32,
            ..Default::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_token_counts_until_it_is_dropped() {
        static THINGS: Kind = Kind::new();
        let (one, two) = (THINGS.token(), THINGS.token());
        assert_eq!(THINGS.count(), 2);
        drop(one);
        assert_eq!(THINGS.count(), 1);
        drop(two);
        assert_eq!(THINGS.count(), 0);
    }

    #[test]
    fn pictures_in_turn_are_counted_once() {
        let mut surfaces = Surfaces::default();
        for i in 0..600 {
            surfaces.came(i % 7, u64::from(i) * 16_666_667);
        }
        assert_eq!(surfaces.0.len(), 7);
        // The system took others.
        for i in 600..900 {
            surfaces.came(10 + i % 3, u64::from(i) * 16_666_667);
        }
        assert_eq!(surfaces.0.len(), 3);
    }
}
