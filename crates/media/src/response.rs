//! How far the slow pixels of a display are pushed, so that it is sooner where the picture is.
//!
//! The pixels of a MacBook Pro with mini LED need 27 to 44 ms for most changes (measured by Notebookcheck, 10 to 90 %), and
//! a new image comes every 8 to 17 ms. So where something moves the screen shows a good part of the images before. A picture
//! that goes a little further than it should for one image gets them there sooner. Too far is worse than not far enough: it
//! draws light and dark fringes around everything that moves. The strengths here are from a model of the panel, see the
//! tests, and stay below that also where the panel is faster than anyone measured.

use std::ffi::{CStr, c_char, c_int, c_void};

use b30_core::cadence::Change;
use b30_core::settings::Response;

use crate::pipeline::JITTER_NS;

/// Differences up to `LOW` steps of 255 are noise of the compression and left alone. From `HIGH` on they count in full.
pub(crate) const LOW: f32 = 6.0 / 255.0;
pub(crate) const HIGH: f32 = 18.0 / 255.0;
/// No colour gets brighter than by this share of itself. The light of a display rises much faster than the steps do, so on a
/// dark ground a few of them too many are seen.
pub(crate) const RISE: f32 = 0.35;
/// A picture stays pushed no longer than this, whatever comes after it. Most of the way is behind it by then, and what is
/// left would be an overshoot.
pub(crate) const HOLD_NS: u64 = 16_700_000;
const SHORT_NS: f32 = 8_333_333.0;
/// Two pictures are not one motion but a cut or a flash if they differ by this many steps of the luma on average (root of the
/// mean square), and at almost every place. In the recordings two frames in a row differ by 29.5 at most and at 76 % of the
/// places, and scenes by 43 to 62 at 91 %. Rather too few are found than too many: a push that comes and goes while the
/// view turns fast would be seen, and a cut that is pushed is only a little sooner there.
const CUT: f64 = 42.0;
const CUT_PLACES: f32 = 0.85;

/// How far to push.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Strength {
    /// Share of the difference that is added, for a picture that stays 8.3 ms and for one that stays 16.7 ms.
    short: f32,
    long: f32,
    /// Never more than this, of 1.
    pub(crate) cap: f32,
}

impl Strength {
    pub const RINGAN: Strength = Strength {
        short: 0.6,
        long: 0.25,
        cap: 32.0 / 255.0,
    };
    pub const KUAT: Strength = Strength {
        short: 0.8,
        long: 0.3,
        cap: 40.0 / 255.0,
    };

    /// `None` if nothing is to be pushed. `slow_panel` is what [`is_slow_panel`] says of the display.
    pub fn of(response: Response, slow_panel: bool) -> Option<Strength> {
        match response {
            Response::Off => None,
            Response::Auto => slow_panel.then_some(Strength::RINGAN),
            Response::Ringan => Some(Strength::RINGAN),
            Response::Kuat => Some(Strength::KUAT),
        }
    }

    /// The share for a picture that stays pushed for so long.
    pub(crate) fn gain(self, held_ns: u64) -> f32 {
        let held = (held_ns as f32 - SHORT_NS) / (HOLD_NS as f32 - SHORT_NS);
        self.short + (self.long - self.short) * held.clamp(0.0, 1.0)
    }
}

/// What the setting `response` comes to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Responds {
    /// It is off, or left to the app on a display whose pixels are fast.
    #[default]
    Off,
    On,
    /// Images are generated between the real ones, or are about to be. None is pushed then.
    NotToGenerated,
    /// The display could not show the picture as it is soon enough after a pushed one: a signal of 30 on a display of 60 Hz,
    /// or as many pictures as refreshes while macOS takes long to show them.
    NotInTime,
}

/// How pictures come to the screen now, which decides whether one can be pushed.
#[derive(Clone, Copy, Debug)]
pub struct Rhythm {
    /// Images are generated between the real ones, or frames wait for their turn in a schedule.
    pub scheduled: bool,
    /// From one picture to the next, and from one refresh to the next.
    pub image_ns: u64,
    pub period_ns: u64,
    /// After how many refreshes a picture is seen.
    pub way: u32,
    /// Whether pictures wait for a refresh of the display.
    pub synced: bool,
}

impl Rhythm {
    /// How long a pushed picture stays if all goes as it should.
    pub(crate) fn held_ns(&self) -> u64 {
        self.image_ns.max(self.period_ns).min(HOLD_NS)
    }

    /// What comes of a push of this strength.
    pub fn responds(&self, strength: Option<Strength>) -> Responds {
        if strength.is_none() {
            return Responds::Off;
        }
        // Where a generated image is wrong or softer, a push away from the real one before it, and then one of the real one
        // after it away from that, make the change there and back larger: simulated 1.6 to 2.6 times as large. And at 120 the
        // pictures that end a push would take the place of others if the way to the screen is long.
        if self.scheduled {
            return Responds::NotToGenerated;
        }
        let (image_ns, period_ns, held_ns) = (self.image_ns, self.period_ns, self.held_ns());
        // It has to end in time. Either the next picture does that, which comes at every refresh only if the way is short:
        // with two images on a longer one many stay for two refreshes. Or there is a refresh between two frames of a slow
        // signal at which it can be drawn again, see `Engine::settle`, and room for that.
        let has_room = |way: u32| self.way <= way || !self.synced;
        let is_next_in_time =
            image_ns * 2 <= held_ns * 3 && (has_room(1) || image_ns * 2 >= period_ns * 3);
        let is_drawn_again = image_ns >= held_ns + period_ns * 3 / 2 + JITTER_NS && has_room(2);
        if is_next_in_time || is_drawn_again {
            Responds::On
        } else {
            Responds::NotInTime
        }
    }
}

/// Whether a frame has nothing to do with the one before. It was compared at so many points.
pub(crate) fn is_cut(change: &Change, points: usize) -> bool {
    change.strength > CUT * CUT * points as f64
        && change.changed.is_none_or(|places| places >= CUT_PLACES)
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGDisplayIsBuiltin(display: u32) -> u32;
    fn CGGetOnlineDisplayList(max: u32, displays: *mut u32, count: *mut u32) -> i32;
}

unsafe extern "C" {
    fn sysctlbyname(
        name: *const c_char,
        old: *mut c_void,
        old_len: *mut usize,
        new: *const c_void,
        new_len: usize,
    ) -> c_int;
}

/// Whether this display (a `CGDirectDisplayID`) is the built-in one of a MacBook Pro with mini LED, whose pixels are slow.
///
/// macOS says nothing about how fast a panel is, nor of what kind it is. So this goes by the model, and a Mac that is newer
/// than this list counts as fast: a push that is not needed is a flaw, one that is missing is not.
pub fn is_slow_panel(display: u32) -> bool {
    let mut online = [0; 16];
    let mut count = 0;
    // SAFETY: the list has room for so many displays, and the other function takes any number. It says yes for some that do not
    // exist, so the list is asked first.
    let builtin = unsafe {
        CGGetOnlineDisplayList(online.len() as u32, online.as_mut_ptr(), &mut count) == 0
            && online.iter().take(count as usize).any(|id| *id == display)
            && CGDisplayIsBuiltin(display) != 0
    };
    builtin && model().is_some_and(|model| is_mini_led(&model))
}

/// For example "Mac16,8".
fn model() -> Option<String> {
    let mut name = [0_u8; 64];
    let mut len = name.len();
    // SAFETY: the buffer has room for `len` bytes, and nothing is set.
    let failed = unsafe {
        sysctlbyname(
            c"hw.model".as_ptr(),
            name.as_mut_ptr().cast(),
            &mut len,
            std::ptr::null(),
            0,
        )
    };
    let name = CStr::from_bytes_until_nul(&name).ok()?.to_str().ok()?;
    (failed == 0).then(|| name.to_owned())
}

/// The models whose display Apple calls "Liquid Retina XDR", as of December 2026:
/// <https://support.apple.com/en-us/108052> and the technical specifications linked there. Those with "PROLED XDR" have
/// OLED, whose pixels are fast.
fn is_mini_led(model: &str) -> bool {
    matches!(
        model,
        "MacBookPro18,1"
            | "MacBookPro18,2"
            | "MacBookPro18,3"
            | "MacBookPro18,4"
            | "Mac14,5"
            | "Mac14,6"
            | "Mac14,9"
            | "Mac14,10"
            | "Mac15,3"
            | "Mac15,6"
            | "Mac15,7"
            | "Mac15,8"
            | "Mac15,9"
            | "Mac15,10"
            | "Mac15,11"
            | "Mac16,1"
            | "Mac16,5"
            | "Mac16,6"
            | "Mac16,7"
            | "Mac16,8"
            | "Mac17,2"
            | "Mac17,6"
            | "Mac17,7"
            | "Mac17,8"
            | "Mac17,9"
            | "Mac18,1"
    )
}

/// What the shader adds to `new`, for one colour channel of a picture without other colours. Also what the tests on the GPU
/// compare with.
#[cfg(test)]
pub(crate) fn pushed(old: f32, new: f32, gain: f32, cap: f32) -> f32 {
    let difference = new - old;
    let t = ((difference.abs() - LOW) / (HIGH - LOW)).clamp(0.0, 1.0);
    let counts = t * t * (3.0 - 2.0 * t);
    (new + (gain * difference * counts).clamp(-cap, cap.min(RISE * new))).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_pushes_only_a_slow_panel() {
        for slow in [false, true] {
            assert_eq!(Strength::of(Response::Off, slow), None);
            assert_eq!(Strength::of(Response::Ringan, slow), Some(Strength::RINGAN));
            assert_eq!(Strength::of(Response::Kuat, slow), Some(Strength::KUAT));
        }
        assert_eq!(Strength::of(Response::Auto, false), None);
        assert_eq!(Strength::of(Response::Auto, true), Some(Strength::RINGAN));
    }

    #[test]
    fn only_a_macbook_pro_with_mini_led_is_slow() {
        for model in ["MacBookPro18,3", "Mac15,3", "Mac16,8", "Mac17,9"] {
            assert!(is_mini_led(model), "{model}");
        }
        // 13 inches, OLED, Air, mini, Studio, and what nobody knows yet.
        for model in [
            "Mac14,7", "Mac17,10", "Mac17,13", "Mac15,12", "Mac16,10", "Mac16,9", "Mac99,1", "",
        ] {
            assert!(!is_mini_led(model), "{model}");
        }
        assert!(model().is_some_and(|model| model.contains(',')));
        // There is no display with this number.
        assert!(!is_slow_panel(0x7fff_fff0));
    }

    #[test]
    fn a_push_is_only_begun_where_it_ends_in_time() {
        let said = |hz: u64, fps: u64, way, synced| {
            let rhythm = Rhythm {
                scheduled: false,
                image_ns: 1_000_000_000 / fps,
                period_ns: 1_000_000_000 / hz,
                way,
                synced,
            };
            rhythm.responds(Some(Strength::RINGAN))
        };
        use Responds::{NotInTime, On};
        // The usual one: 60 frames per second at 120 Hz. Also if macOS takes two refreshes to show them.
        assert_eq!((said(120, 60, 1, true), said(120, 60, 2, true)), (On, On));
        // As many as refreshes.
        assert_eq!(said(120, 120, 1, true), On);
        assert_eq!(said(120, 120, 2, true), NotInTime);
        assert_eq!(said(120, 120, 2, false), On);
        assert_eq!(
            (said(60, 60, 1, true), said(60, 60, 2, true)),
            (On, NotInTime)
        );
        // Few of them: there has to be a refresh at which one is drawn again.
        assert_eq!(
            (said(120, 30, 2, true), said(60, 30, 1, true)),
            (On, NotInTime)
        );
        // Whatever the signal, not where images wait for their turn, and not where nothing is wanted.
        let scheduled = Rhythm {
            scheduled: true,
            image_ns: 16_666_667,
            period_ns: 8_333_333,
            way: 1,
            synced: true,
        };
        let with = |strength| scheduled.responds(strength);
        assert_eq!(with(Some(Strength::KUAT)), Responds::NotToGenerated);
        assert_eq!(with(None), Responds::Off);
    }

    #[test]
    fn a_picture_that_stays_longer_is_pushed_less() {
        for strength in [Strength::RINGAN, Strength::KUAT] {
            assert_eq!(strength.gain(0), strength.short);
            assert!((strength.gain(8_333_333) - strength.short).abs() < 0.001);
            assert_eq!(strength.gain(HOLD_NS), strength.long);
            assert_eq!(strength.gain(33_000_000), strength.long);
            let between = strength.gain(12_500_000);
            assert!(between > strength.long && between < strength.short);
        }
    }

    #[test]
    fn noise_and_what_stands_still_are_left_alone() {
        for old in 0..=255 {
            let old = old as f32 / 255.0;
            for by in -6..=6 {
                let new = old + by as f32 / 255.0;
                if (0.0..=1.0).contains(&new) {
                    let steps = (pushed(old, new, 0.8, 1.0) - new).abs() * 255.0;
                    assert!(steps < 0.001, "{old} {by}: {steps}");
                }
            }
        }
    }

    /// In linear light, as the liquid crystals may follow it, and back.
    fn light(v: f32) -> f32 {
        v.powf(2.2)
    }
    fn code(v: f32) -> f32 {
        v.max(0.0).powf(1.0 / 2.2)
    }

    /// A pixel that goes from `old` to `new`, on a panel that gets nearer to what it is told by the same share in the same
    /// time (`tau_ms`), either of the code values or of the light. It is pushed for `held_ms`. Returns how long the change
    /// takes in milliseconds, as the area between what is shown and what should be, and how many steps of 255 it goes too far.
    fn panel(
        (old, new): (f32, f32),
        push: Option<Strength>,
        held_ms: f32,
        tau_ms: f32,
        in_light: bool,
    ) -> (f32, f32) {
        let told = push.map_or(new, |s| {
            pushed(old, new, s.gain((held_ms * 1e6) as u64), s.cap)
        });
        let of = |v| if in_light { light(v) } else { v };
        let back = |v| if in_light { code(v) } else { v };
        const STEP: f32 = 0.05;
        let nearer = 1.0 - (-STEP / tau_ms).exp();
        let (mut now, mut area, mut most) = (of(old), 0.0, 0.0_f32);
        for i in 0..4_000 {
            let goal = if (i as f32) * STEP < held_ms {
                told
            } else {
                new
            };
            now += (of(goal) - now) * nearer;
            let off = back(now) - new;
            area += off.abs() * STEP;
            most = most.max(if new > old { off } else { -off });
        }
        (area / (new - old).abs(), most * 255.0)
    }

    fn contrasts() -> impl Iterator<Item = (f32, f32)> {
        let levels = [0.0, 24.0, 64.0, 104.0, 128.0, 160.0, 200.0, 235.0, 255.0];
        let pairs = move |a| levels.into_iter().map(move |b| (a / 255.0, b / 255.0));
        levels.into_iter().flat_map(pairs).filter(|(a, b)| a != b)
    }

    /// The mean time that a change takes without and with a push, the worst of those that get longer (as a factor), and the
    /// largest overshoot.
    fn over_all(push: Strength, held_ms: f32, tau_ms: f32, in_light: bool) -> (f32, f32, f32, f32) {
        let (mut without, mut with, mut worst, mut most) = (0.0, 0.0, 0.0_f32, 0.0_f32);
        for contrast in contrasts() {
            let (plain, _) = panel(contrast, None, held_ms, tau_ms, in_light);
            let (pushed, too_far) = panel(contrast, Some(push), held_ms, tau_ms, in_light);
            without += plain;
            with += pushed;
            worst = worst.max(pushed / plain);
            most = most.max(too_far);
        }
        let count = contrasts().count() as f32;
        (without / count, with / count, worst, most)
    }

    #[test]
    fn a_push_makes_the_panel_faster_and_leaves_no_fringe() {
        // Milliseconds of the panel, whether it follows the light, and how many steps too far are allowed.
        let panels = [
            (20.0, false, (0.5, 0.5)),
            (20.0, true, (0.5, 1.0)),
            (17.0, false, (0.5, 0.5)),
            (17.0, true, (2.0, 7.0)),
            (12.0, false, (0.5, 0.5)),
            (12.0, true, (13.0, 19.0)),
        ];
        for (tau, in_light, (ringan, kuat)) in panels {
            for (push, most) in [(Strength::RINGAN, ringan), (Strength::KUAT, kuat)] {
                for held in [8.333, 16.667] {
                    let (without, with, worst, too_far) = over_all(push, held, tau, in_light);
                    let what = format!("{tau} ms, light {in_light}, {held} ms, {:.2}", push.long);
                    println!("{what}: {without:.1} > {with:.1} ms, worst {worst:.2}, {too_far:.1}");
                    assert!(with < without * 0.95, "{what}: {without} {with}");
                    assert!(worst < 1.01, "{what}: {worst}");
                    assert!(too_far < most, "{what}: {too_far} steps");
                }
            }
        }
    }

    #[test]
    fn a_panel_that_is_faster_than_believed_shows_little_of_it() {
        for in_light in [false, true] {
            for held in [8.333, 16.667] {
                let (without, with, _, too_far) = over_all(Strength::RINGAN, held, 8.0, in_light);
                println!("8 ms, light {in_light}, {held}: {without:.1} > {with:.1}, {too_far:.1}");
                assert!(with < without, "{without} {with}");
                assert!(too_far < 24.0, "{too_far} steps");
            }
        }
    }

    #[test]
    fn only_another_scene_is_a_cut() {
        let is = |steps: f64, changed: f32| {
            let change = Change {
                strength: steps * steps * 1_000.0,
                changed: Some(changed),
            };
            is_cut(&change, 1_000)
        };
        // Of the recordings: the fastest motion, and the two scenes that are most alike.
        assert!(!is(29.5, 0.76) && is(43.1, 0.91));
        // The made-up scene, which moves faster than any game.
        assert!(!is(42.0, 0.83) && !is(39.0, 0.87));
        assert!(!is(0.0, 0.0));
    }
}
