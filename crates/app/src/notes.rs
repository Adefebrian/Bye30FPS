//! What the user has to know without having asked. A note covers a part of the video, for which macOS may have to put the
//! window together itself, so there is one at a time, and nothing is said twice.

use std::time::{Duration, Instant};

/// What comes back within this time, as when trying again fails, is still the same. Longer than the longest time between two
/// tries.
const SAME: Duration = Duration::from_secs(70);
/// Whoever had a note before them for so long may have read it.
const READ: Duration = Duration::from_secs(2);

/// What a note is about, in the order in which they are said.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum About {
    Trouble,
    Damage,
    Silence,
    /// The display could show more.
    Display,
    /// What Smooth runs at instead of what was chosen.
    Smooth,
    /// Another signal suits the game better, see [`crate::text::better_signal`].
    Signal,
    /// What this version changed by itself.
    News,
}

impl About {
    const ALL: [About; 7] = [
        About::Trouble,
        About::Damage,
        About::Silence,
        About::Display,
        About::Smooth,
        About::Signal,
        About::News,
    ];

    /// Whether it means nothing to somebody who sees no picture.
    fn needs_picture(self) -> bool {
        !matches!(self, About::Damage | About::Silence)
    }
}

#[derive(Debug, Default)]
struct Topic {
    /// What is so now.
    now: Option<String>,
    /// Whether that is still to be said.
    due: bool,
    /// What was said, and until when it was so.
    said: Vec<(String, Instant)>,
}

impl Topic {
    fn change(&mut self, to: Option<String>, now: Instant) {
        if to == self.now {
            return;
        }
        // All of it went on until now: one step down follows the other.
        if self.now.is_some() {
            self.said.iter_mut().for_each(|(_, until)| *until = now);
        }
        self.now = to;
        self.said
            .retain(|(_, until)| now.saturating_duration_since(*until) <= SAME);
        let is_known = |text| self.said.iter().any(|(said, _)| said == text);
        self.due = self.now.as_ref().is_some_and(|text| !is_known(text));
    }

    fn say(&mut self, now: Instant) {
        self.due = false;
        self.said.extend(self.now.clone().map(|text| (text, now)));
    }
}

/// All that may have to be said. What does not hold any more by the time that there is room for it is not said.
#[derive(Debug, Default)]
pub struct Notes([Topic; About::ALL.len()]);

impl Notes {
    /// What is so now about something. Call it as often as you like.
    pub fn set(&mut self, about: About, what: Option<String>, now: Instant) {
        self.0[about as usize].change(what, now);
    }

    /// What to say next, where there is a picture and a window that can be seen, or not. From then on it counts as said.
    pub fn next(
        &mut self,
        has_picture: bool,
        on_screen: bool,
        now: Instant,
    ) -> Option<(About, String)> {
        let fits = |about: &About| {
            // What comes only once waits for somebody to see it.
            let seen = on_screen || *about != About::News;
            seen && (has_picture || !about.needs_picture())
        };
        let mut all = About::ALL.into_iter();
        let about = all.find(|about| self.0[*about as usize].due && fits(about))?;
        let topic = &mut self.0[about as usize];
        topic.say(now);
        Some((about, topic.now.clone()?))
    }

    /// The user was just told about it in other words.
    pub fn is_told(&mut self, about: About, now: Instant) {
        let topic = &mut self.0[about as usize];
        if topic.due {
            topic.say(now);
        }
    }

    /// Something else took its place after so long. What came right after it is no reason to miss it, and what comes only once
    /// needs all of its time.
    pub fn is_cut_short(&mut self, about: About, after: Duration) {
        if after < READ || about == About::News {
            self.say_again(about);
        }
    }

    fn say_again(&mut self, about: About) {
        let topic = &mut self.0[about as usize];
        let now = topic.now.as_ref();
        topic.said.retain(|(said, _)| Some(said) != now);
        topic.due = now.is_some();
    }
}

/// Tells what has been so for a while from what is so for a moment, like the menu before a game.
#[derive(Debug)]
pub struct Lasting<T>(Option<(T, Instant)>);

impl<T> Default for Lasting<T> {
    fn default() -> Lasting<T> {
        Lasting(None)
    }
}

impl<T: PartialEq> Lasting<T> {
    /// How long this has been so without a break, as far as it was looked at.
    pub fn see(&mut self, what: Option<T>, now: Instant) -> Duration {
        let since = match (&self.0, what) {
            (_, None) => {
                self.0 = None;
                return Duration::ZERO;
            }
            (Some((before, since)), Some(what)) if *before == what => *since,
            (_, Some(what)) => {
                self.0 = Some((what, now));
                now
            }
        };
        now.saturating_duration_since(since)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_so_for_a_moment_does_not_last() {
        let start = Instant::now();
        let at = |s| start + Duration::from_secs(s);
        let mut lasting = Lasting::default();
        assert_eq!(lasting.see(Some(1), at(0)), Duration::ZERO);
        assert_eq!(lasting.see(Some(1), at(20)), Duration::from_secs(20));
        // Something else, and then nothing at all.
        assert_eq!(lasting.see(Some(2), at(30)), Duration::ZERO);
        assert_eq!(lasting.see(Some(2), at(40)), Duration::from_secs(10));
        assert_eq!(lasting.see(None, at(50)), Duration::ZERO);
        assert_eq!(lasting.see(Some(2), at(60)), Duration::ZERO);
        assert_eq!(lasting.see(Some(2), at(95)), Duration::from_secs(35));
    }

    /// Tells one thing about one topic, and hears what is said.
    fn change(notes: &mut Notes, about: About, to: Option<&str>, at: Instant) -> Option<String> {
        notes.set(about, to.map(str::to_owned), at);
        notes.next(true, true, at).map(|(_, text)| text)
    }

    #[test]
    fn trouble_is_told_once() {
        let start = Instant::now();
        let at = |s| start + Duration::from_secs(s);
        let mut notes = Notes::default();
        let mut change = |to, s| change(&mut notes, About::Trouble, to, at(s));
        let said = |text: &str| Some(text.to_owned());
        assert_eq!(change(None, 0), None);
        assert_eq!(change(Some("slower"), 0), said("slower"));
        assert_eq!(change(Some("slower"), 1), None);
        assert_eq!(change(Some("paused"), 2), said("paused"));
        // It lasts for minutes. Trying again, up to a minute later, fails: first one step down, then the next.
        for retry in [400, 430, 490, 555] {
            assert_eq!(change(None, retry - 5), None);
            assert_eq!(change(Some("slower"), retry), None, "{retry}");
            assert_eq!(change(Some("paused"), retry + 1), None, "{retry}");
        }
        // After more than that without trouble it is news.
        assert_eq!(change(None, 600), None);
        assert_eq!(change(Some("slower"), 700), said("slower"));
    }

    #[test]
    fn all_that_is_due_at_once_is_said_one_after_the_other() {
        let start = Instant::now();
        let mut notes = Notes::default();
        let mut set = |about, what: Option<&str>| {
            notes.set(about, what.map(str::to_owned), start);
        };
        // The display is at 60 Hz, Smooth runs at another signal than the chosen one, and there is no sound.
        set(About::Smooth, Some("smooth"));
        set(About::Display, Some("display"));
        set(About::Silence, Some("silence"));
        // Without a picture only what is not about one.
        assert_eq!(notes.next(false, true, start).unwrap().0, About::Silence);
        assert_eq!(notes.next(false, true, start), None);
        assert_eq!(notes.next(true, true, start).unwrap().0, About::Display);
        // Until there is room for the next one it is not so any more.
        notes.set(About::Smooth, None, start);
        assert_eq!(notes.next(true, true, start), None);
        // It was never said, so it is as new as before.
        notes.set(About::Smooth, Some("smooth".to_owned()), start);
        let next = notes.next(true, true, start);
        assert_eq!(next, Some((About::Smooth, "smooth".to_owned())));
        assert_eq!(notes.next(true, true, start), None);
    }

    #[test]
    fn what_was_told_in_other_words_is_not_said() {
        let start = Instant::now();
        let mut notes = Notes::default();
        notes.set(About::Smooth, Some("smooth".to_owned()), start);
        notes.is_told(About::Smooth, start);
        assert_eq!(notes.next(true, true, start), None);
        // Nor is it when there is nothing to say.
        notes.is_told(About::Display, start);
        assert_eq!(notes.next(true, true, start), None);
    }

    /// What an update changed is said once in the life of the app, so not into a covered window, nor for a moment only.
    #[test]
    fn news_waits_for_somebody_to_read_it() {
        let start = Instant::now();
        let mut notes = Notes::default();
        notes.set(About::News, Some("news".to_owned()), start);
        assert_eq!(notes.next(true, false, start), None);
        assert_eq!(notes.next(false, true, start), None);
        for shown in [Duration::from_millis(500), Duration::from_secs(3)] {
            assert_eq!(notes.next(true, true, start).unwrap().0, About::News);
            // A key was pressed, which has a note of its own.
            notes.is_cut_short(About::News, shown);
        }
        assert_eq!(notes.next(true, true, start).unwrap().0, About::News);
        assert_eq!(notes.next(true, true, start), None);
        // Its row in the panel was used meanwhile.
        notes.set(About::News, None, start);
        notes.is_cut_short(About::News, Duration::from_secs(3));
        assert_eq!(notes.next(true, true, start), None);
    }

    #[test]
    fn what_nobody_could_read_is_said_again() {
        let start = Instant::now();
        let mut notes = Notes::default();
        notes.set(About::Display, Some("display".to_owned()), start);
        assert!(notes.next(true, true, start).is_some());
        notes.is_cut_short(About::Display, Duration::from_millis(300));
        assert_eq!(notes.next(true, true, start).unwrap().0, About::Display);
        assert_eq!(notes.next(true, true, start), None);
        // It was there for long enough.
        notes.is_cut_short(About::Display, Duration::from_secs(3));
        assert_eq!(notes.next(true, true, start), None);
        // Unless it is over.
        notes.set(About::Display, None, start);
        notes.is_cut_short(About::Display, Duration::ZERO);
        assert_eq!(notes.next(true, true, start), None);
    }
}
