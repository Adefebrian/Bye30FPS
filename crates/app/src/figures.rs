//! The numbers about the picture that the corner and the line above the controls show. Both show the same ones, taken at one
//! moment, or nobody who sees both would know which to believe.

use std::time::{Duration, Instant};

use b30_media::{Stats, Totals};

/// How often the numbers are new. The timer that asks for them comes twice in that time, and a little early or late.
const EVERY: Duration = Duration::from_millis(900);
/// Longer than that between two looks nobody looked.
const PAUSE: Duration = Duration::from_secs(3);

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Figures {
    /// When they were taken. `None` before the first time.
    pub at: Option<Instant>,
    /// New pictures of the game per second, see [`Stats::game_fps`].
    pub game_fps: Option<f32>,
    /// The picture stands still, see [`Stats::still`].
    pub still: bool,
    /// Images on the screen per second.
    pub out_fps: f32,
    /// Those of them that were generated.
    pub made_fps: f32,
    /// From the card's stamp on a frame until the screen shows it, in milliseconds. If the card gives none, only what this
    /// app takes. `None` before the first frame.
    pub delay_ms: Option<f32>,
}

impl Figures {
    /// What the game makes and, while images are generated, what the screen shows of it, in whole images per second. Of some
    /// pictures nothing is made, as when they move too fast, however much is planned. Neither in a still picture: how often the
    /// same is drawn says nothing about the game.
    pub fn rates(&self, display_hz: u32) -> (Option<u32>, Option<u32>) {
        if self.still {
            return (None, None);
        }
        // The time between two looks is not exact, and a display shows no more than it can.
        let out = self.out_fps.min(display_hz as f32).round() as u32;
        let game = self.game_fps.map(|game| game.round() as u32);
        match game {
            // A card sends 60 frames per second of a game with 30, each twice. Without generated ones that is still 30.
            Some(game) if self.made_fps < 1.0 => (Some(game.min(out)), None),
            game => (game, Some(out)),
        }
    }
}

/// Takes them, and remembers what it saw the last time.
#[derive(Debug, Default)]
pub struct Counter(Option<(Totals, Instant)>);

impl Counter {
    /// New figures, unless the last ones are of this moment. `totals` counts all images on the screen so far, and
    /// `before_app_ms` is what frames take from the card's stamp until this app has them.
    pub fn look(
        &mut self,
        stats: &Stats,
        before_app_ms: Option<f32>,
        totals: Totals,
        now: Instant,
    ) -> Option<Figures> {
        let before = self.0.as_ref();
        let before = before.map(|(before, then)| (*before, now.saturating_duration_since(*then)));
        if before.is_some_and(|(_, time)| time < EVERY) {
            return None;
        }
        self.0 = Some((totals, now));
        // Counted from one look to the next, so that no moment is left out. After a pause, as when the window was covered,
        // there is nothing to compare with.
        let (out_fps, made_fps) = before.filter(|(_, time)| *time < PAUSE).map_or(
            (stats.out_fps, stats.made_fps),
            |(before, time)| {
                let rate =
                    |now: u64, before| now.saturating_sub(before) as f32 / time.as_secs_f32();
                (
                    rate(totals.shown, before.shown),
                    rate(totals.generated, before.generated),
                )
            },
        );
        let app_ms = stats.delay_ms_p50;
        Some(Figures {
            at: Some(now),
            game_fps: stats.game_fps,
            still: stats.still,
            out_fps,
            made_fps,
            delay_ms: (app_ms > 0.0).then(|| app_ms + before_app_ms.unwrap_or(0.0)),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn images_are_counted_from_one_look_to_the_next() {
        let start = Instant::now();
        let stats = Stats {
            game_fps: Some(30.0),
            out_fps: 77.0,
            made_fps: 60.0,
            ..Stats::default()
        };
        let mut counter = Counter::default();
        let mut rates = |shown, generated, ms| {
            let totals = Totals {
                shown,
                generated,
                ..Totals::default()
            };
            let now = start + Duration::from_millis(ms);
            let figures = counter.look(&stats, None, totals, now)?;
            assert_eq!(figures.at, Some(now));
            Some((figures.out_fps.round(), figures.made_fps.round()))
        };
        // There is nothing to compare with yet.
        assert_eq!(rates(5_000, 2_000, 0), Some((77.0, 60.0)));
        // They stay for a while, or those of a short moment would jump.
        assert_eq!(rates(5_050, 2_020, 500), None);
        assert_eq!(rates(5_118, 2_059, 1_000), Some((118.0, 59.0)));
        assert_eq!(rates(5_190, 2_059, 2_200), Some((60.0, 0.0)));
        assert_eq!(rates(5_190, 2_059, 3_200), Some((0.0, 0.0)));
        // Covered by another window for a minute.
        assert_eq!(rates(5_200, 2_059, 63_200), Some((77.0, 60.0)));
        assert_eq!(rates(5_320, 2_119, 64_200), Some((120.0, 60.0)));
    }

    #[test]
    fn the_delay_has_what_the_card_takes_if_it_says_that() {
        let delay_ms = |delay_ms_p50, before_app_ms| {
            let stats = Stats {
                delay_ms_p50,
                ..Stats::default()
            };
            let now = Instant::now();
            let figures = Counter::default().look(&stats, before_app_ms, Totals::default(), now);
            figures.unwrap().delay_ms
        };
        // No frame was shown yet.
        assert_eq!(delay_ms(0.0, Some(31.0)), None);
        assert_eq!(delay_ms(24.0, Some(31.0)), Some(55.0));
        assert_eq!(delay_ms(24.0, None), Some(24.0));
    }

    #[test]
    fn repeated_frames_are_no_more_images() {
        let rates = |game_fps, out_fps, made_fps| {
            let figures = Figures {
                game_fps,
                out_fps,
                made_fps,
                ..Figures::default()
            };
            figures.rates(120)
        };
        assert_eq!(rates(Some(30.0), 60.0, 0.0), (Some(30), None));
        assert_eq!(rates(Some(30.0), 60.4, 30.2), (Some(30), Some(60)));
        // The screen gets fewer than the game makes.
        assert_eq!(rates(Some(60.0), 41.0, 0.0), (Some(41), None));
        // A few are more than the game makes, and that is what the screen shows.
        assert_eq!(rates(Some(30.0), 34.0, 4.0), (Some(30), Some(34)));
        // Not more than the display can, however it was measured.
        assert_eq!(rates(Some(60.0), 121.3, 60.0), (Some(60), Some(120)));
        assert_eq!(rates(None, 60.0, 0.0), (None, Some(60)));
        let still = Figures {
            still: true,
            out_fps: 120.0,
            made_fps: 60.0,
            ..Figures::default()
        };
        assert_eq!(still.rates(120), (None, None));
    }
}
