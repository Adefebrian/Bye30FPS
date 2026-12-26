//! Room above the white of the desktop, for the setting `glow`: how much of it the display has, and a layer that asks for it.
//!
//! macOS gives none until something on the screen asks, takes about a second over it, and gives less the brighter the user has
//! made the display. While the setting is off the layer is the one of every other day.

use objc2_core_foundation::CGFloat;
use objc2_core_graphics::{CGColorSpace, kCGColorSpaceExtendedSRGB, kCGColorSpaceSRGB};
use objc2_metal::MTLPixelFormat;
use objc2_quartz_core::{CAMetalLayer, CAToneMapModeAutomatic, CAToneMapModeNever};

use crate::renderer::WHITE;
use crate::{Look, Renderer};

/// More light comes slowly enough to be no jump, twice as much in this time. macOS itself takes about as long.
const TWICE_NS: f32 = 0.5e9;
/// The last image with light above white has left the screen by then, and those before it.
const GONE_NS: u64 = 500_000_000;
/// Less than this is nothing that an eye sees.
const NOTHING: f32 = 1.02;

/// How many times the light of white the display with the window can show.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Headroom {
    /// At the moment: `maximumExtendedDynamicRangeColorComponentValue` of the screen.
    pub now: f32,
    /// When something asks for it: `maximumPotentialExtendedDynamicRangeColorComponentValue`.
    pub most: f32,
}

impl Headroom {
    pub const NONE: Headroom = Headroom {
        now: 1.0,
        most: 1.0,
    };

    /// Whether this display can show light above white at all, at a brightness that leaves room for it.
    pub fn is_possible(&self) -> bool {
        self.most > NOTHING
    }

    /// Whether there is any at the moment. Not in the first second either.
    pub fn is_there(&self) -> bool {
        self.now > NOTHING
    }
}

impl Default for Headroom {
    fn default() -> Headroom {
        Headroom::NONE
    }
}

/// Follows the room of the display: less at once, because it cannot show more, and more calmly.
pub(crate) struct Follower {
    room: Headroom,
    /// What a picture at `since_ns` got.
    from: f32,
    since_ns: u64,
    /// When the last image was drawn that has room above white.
    drawn_ns: Option<u64>,
}

impl Follower {
    pub(crate) const fn new() -> Follower {
        Follower {
            room: Headroom::NONE,
            from: 1.0,
            since_ns: 0,
            drawn_ns: None,
        }
    }

    /// Returns whether a picture that stands still would look different now.
    pub(crate) fn follow(&mut self, room: Headroom, now_ns: u64) -> bool {
        let before = self.at(self.since_ns);
        self.from = self.at(now_ns).min(room.now).max(1.0);
        (self.room, self.since_ns) = (room, now_ns);
        self.at(now_ns) != before || self.from < room.now
    }

    pub(crate) fn at(&self, now_ns: u64) -> f32 {
        let passed = now_ns.saturating_sub(self.since_ns) as f32 / TWICE_NS;
        (self.from * passed.exp2()).min(self.room.now).max(1.0)
    }

    /// How a picture looks that is drawn now, and whether into an image with room above white.
    pub(crate) fn look(&self, wanted: Look, now_ns: u64) -> (Look, bool) {
        let bright = self.is_wanted(wanted);
        let room = if bright { self.at(now_ns) } else { 1.0 };
        (wanted.with_room(room), bright)
    }

    fn is_wanted(&self, wanted: Look) -> bool {
        wanted.light > WHITE && self.room.is_possible()
    }

    /// An image with room above white was drawn.
    pub(crate) fn drew(&mut self, now_ns: u64) {
        self.drawn_ns = Some(now_ns);
    }

    /// How far above white the layer has to go. `None` if it has not to: not while there may be an image with such light on the
    /// screen, which would lose it before the next one comes.
    pub(crate) fn asks(&self, wanted: Look, now_ns: u64) -> Option<f32> {
        let last = self.drawn_ns.is_some_and(|at| now_ns < at + GONE_NS);
        let most = f32::from(wanted.light.max(WHITE)) / f32::from(WHITE);
        (self.is_wanted(wanted) || last).then_some(most)
    }
}

/// Has the layer make images with room above white from now on, or the usual ones. Those that are on their way stay what they are.
pub(crate) fn set_format(layer: &CAMetalLayer, bright: bool) {
    let format: MTLPixelFormat = if bright {
        Renderer::BRIGHT
    } else {
        Renderer::TARGET
    };
    if layer.pixelFormat() != format {
        layer.setPixelFormat(format);
    }
}

/// Tells macOS how far above white the images of the layer go, on the main thread. Both ways the same picture is seen for an
/// image of either format, up to white.
pub(crate) fn ask(layer: &CAMetalLayer, most: Option<f32>) {
    let headroom = most.map_or(0.0, CGFloat::from);
    if layer.wantsExtendedDynamicRangeContent() == most.is_some()
        && layer.contentsHeadroom() == headroom
    {
        return;
    }
    // SAFETY: constants that CoreGraphics and Core Animation define.
    let (space, mapping) = unsafe {
        if most.is_some() {
            // Up to white it is the same as the usual one. The renderer does not go above what the display can show, so
            // there is nothing to press down, and pressing would change the whole picture.
            (kCGColorSpaceExtendedSRGB, CAToneMapModeNever)
        } else {
            (kCGColorSpaceSRGB, CAToneMapModeAutomatic)
        }
    };
    layer.setColorspace(CGColorSpace::with_name(Some(space)).as_deref());
    layer.setToneMapMode(mapping);
    layer.setContentsHeadroom(headroom);
    layer.setWantsExtendedDynamicRangeContent(most.is_some());
}

#[cfg(test)]
mod tests {
    use b30_core::settings::{Glow, Settings};

    use super::*;

    const SECOND: u64 = 1_000_000_000;

    fn room(now: f32) -> Headroom {
        Headroom { now, most: 5.0 }
    }

    fn wanted(glow: Glow) -> Look {
        Look::from(&Settings {
            glow,
            ..Settings::default()
        })
    }

    #[test]
    fn light_comes_calmly_and_goes_at_once() {
        let mut follower = Follower::new();
        assert!(!follower.follow(room(1.0), SECOND), "nothing to draw again");
        assert!(follower.follow(room(4.0), 2 * SECOND));
        let at = |follower: &Follower, ms: u64| follower.at(2 * SECOND + ms * 1_000_000);
        assert_eq!(at(&follower, 0), 1.0);
        let steps: Vec<f32> = (0..=1200).step_by(8).map(|ms| at(&follower, ms)).collect();
        assert!(steps.windows(2).all(|w| w[1] >= w[0] && w[1] < w[0] * 1.02));
        assert!((at(&follower, 500) - 2.0).abs() < 0.01);
        assert_eq!(at(&follower, 1000), 4.0);
        // Told again on the way it goes on from there.
        assert!(follower.follow(room(4.0), 2 * SECOND + SECOND / 2));
        assert!((at(&follower, 750) - 2.83).abs() < 0.01);
        assert!(follower.follow(room(4.0), 4 * SECOND));
        assert!(!follower.follow(room(4.0), 5 * SECOND), "it is all there");
        // The user makes the display brighter: there is less room.
        assert!(follower.follow(room(1.5), 6 * SECOND));
        assert_eq!(follower.at(6 * SECOND), 1.5);
        // The window goes to a display that cannot.
        assert!(follower.follow(Headroom::NONE, 7 * SECOND));
        assert_eq!(follower.at(8 * SECOND), 1.0);
    }

    #[test]
    fn only_a_display_with_room_gets_the_larger_images() {
        let mut follower = Follower::new();
        let look = |follower: &Follower, glow| follower.look(wanted(glow), 9 * SECOND);
        assert_eq!(look(&follower, Glow::Kuat), (wanted(Glow::Off), false));
        // It has room, but gives none before the layer asks.
        follower.follow(room(1.0), SECOND);
        assert_eq!(look(&follower, Glow::Kuat), (wanted(Glow::Off), true));
        assert_eq!(look(&follower, Glow::Off), (wanted(Glow::Off), false));
        follower.follow(room(2.0), 2 * SECOND);
        let (kuat, lembut) = (look(&follower, Glow::Kuat), look(&follower, Glow::Lembut));
        assert_eq!((kuat.0.light, lembut.0.light), (200, 160));
        assert!(kuat.1 && lembut.1);
        assert_eq!(look(&follower, Glow::Off), (wanted(Glow::Off), false));
    }

    #[test]
    fn the_layer_goes_back_when_the_last_bright_image_is_gone() {
        let mut follower = Follower::new();
        let (on, off) = (wanted(Glow::Kuat), wanted(Glow::Off));
        assert_eq!(follower.asks(on, 0), None, "the display cannot");
        follower.follow(room(1.0), SECOND);
        assert_eq!(follower.asks(off, SECOND), None);
        assert_eq!(follower.asks(on, SECOND), Some(2.5));
        assert_eq!(follower.asks(wanted(Glow::Lembut), SECOND), Some(1.6));
        follower.drew(2 * SECOND);
        assert!(follower.asks(off, 2 * SECOND + 1).is_some());
        assert_eq!(follower.asks(off, 3 * SECOND), None);
    }

    #[test]
    fn a_layer_asks_and_goes_back() {
        let layer = CAMetalLayer::new();
        ask(&layer, Some(2.5));
        assert!(layer.wantsExtendedDynamicRangeContent());
        assert_eq!(layer.contentsHeadroom(), 2.5);
        // SAFETY: a constant.
        let never = unsafe { CAToneMapModeNever };
        assert!(layer.toneMapMode().isEqualToString(never));
        ask(&layer, None);
        assert!(!layer.wantsExtendedDynamicRangeContent());
        assert_eq!(layer.contentsHeadroom(), 0.0);
        set_format(&layer, true);
        assert_eq!(layer.pixelFormat(), Renderer::BRIGHT);
        set_format(&layer, false);
        assert_eq!(layer.pixelFormat(), Renderer::TARGET);
    }
}
