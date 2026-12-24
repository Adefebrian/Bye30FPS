//! When the controls are there. While they are not, nothing lies over the video and no timer runs for them.

use std::time::{Duration, Instant};

/// They stay at least this long with the mouse on them. Not for ever: it may rest there all the time that a game is
/// played with a controller.
const OVER: Duration = Duration::from_secs(6);

/// Why the controls are there or not.
#[derive(Clone, Copy, Debug)]
pub struct Presence {
    /// The user put them away with `H`, until the next `H`.
    pub hidden: bool,
    /// Whether they cover a picture. Without one there is nothing to get out of the way of.
    pub picture: bool,
    /// Who cannot see them needs them to stay.
    pub voice_over: bool,
    /// The last time the mouse moved or something was changed.
    pub used: Instant,
    /// The mouse is on them, so somebody may be about to click.
    pub over: bool,
}

impl Presence {
    /// How long they stay after the last use, if this was chosen.
    pub fn stay(&self, chosen: Duration) -> Duration {
        if self.over { chosen.max(OVER) } else { chosen }
    }

    /// Whether they are there now, and after how long to ask again. `None` if that is not before something happens.
    pub fn at(&self, now: Instant, stay: Duration) -> (bool, Option<Duration>) {
        if self.hidden {
            return (false, None);
        }
        if !self.picture || self.voice_over {
            return (true, None);
        }
        let left = self
            .stay(stay)
            .saturating_sub(now.saturating_duration_since(self.used));
        (!left.is_zero(), (!left.is_zero()).then_some(left))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const STAY: Duration = Duration::from_secs(2);

    #[test]
    fn controls_go_when_the_mouse_rests() {
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let mut p = Presence {
            hidden: false,
            picture: true,
            voice_over: false,
            used: start,
            over: false,
        };
        assert_eq!(p.at(at(0), STAY), (true, Some(STAY)));
        assert_eq!(
            p.at(at(1_500), STAY),
            (true, Some(Duration::from_millis(500)))
        );
        // And then nobody has to look again.
        assert_eq!(p.at(at(2_000), STAY), (false, None));
        assert_eq!(p.at(at(60_000), STAY), (false, None));
        p.used = at(60_000);
        assert_eq!(p.at(at(61_000), STAY), (true, Some(Duration::from_secs(1))));
        // Longer, if so chosen.
        assert!(p.at(at(65_000), Duration::from_secs(10)).0);
        for stays in [
            Presence {
                voice_over: true,
                ..p
            },
            Presence {
                picture: false,
                ..p
            },
        ] {
            assert_eq!(stays.at(at(99_000), STAY), (true, None), "{stays:?}");
        }
    }

    #[test]
    fn under_the_mouse_they_stay_longer_but_not_for_ever() {
        let start = Instant::now();
        let p = Presence {
            hidden: false,
            picture: true,
            voice_over: false,
            used: start,
            over: true,
        };
        let six = Duration::from_secs(6);
        assert_eq!(p.at(start, STAY), (true, Some(six)));
        // It may rest there while a game is played with a controller.
        assert_eq!(p.at(start + six, STAY), (false, None));
        let ten = Duration::from_secs(10);
        assert_eq!(p.at(start, ten), (true, Some(ten)));
    }

    #[test]
    fn h_keeps_them_away_whatever_the_mouse_does() {
        let now = Instant::now();
        for picture in [true, false] {
            let p = Presence {
                hidden: true,
                picture,
                voice_over: true,
                used: now,
                over: true,
            };
            assert_eq!(p.at(now, STAY), (false, None));
        }
    }
}
