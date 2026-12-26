//! For comparing, see [`super::Pipeline::compare`]: finds the frame as the card sent it that belongs to the picture which is shown.

use std::collections::VecDeque;

use crate::Frame;

/// More never wait for the screen at a time. Each is a buffer that the card may need again.
const MOST: usize = 8;

/// While nothing is compared it holds no frame.
#[derive(Default)]
pub(super) struct Beside {
    on: bool,
    /// Those that came and were not shown yet, the oldest first.
    came: VecDeque<Frame>,
    shown: Option<Frame>,
}

impl Beside {
    /// Returns what is not needed any more.
    pub(super) fn switch(&mut self, on: bool) -> Beside {
        std::mem::replace(
            self,
            Beside {
                on,
                ..Beside::default()
            },
        )
    }

    /// The card sent this one. Whatever is made of it has the same time of arrival.
    pub(super) fn came(&mut self, frame: &Frame) {
        if !self.on {
            return;
        }
        if self.came.len() == MOST {
            self.came.pop_front();
        }
        self.came.push_back(frame.clone());
    }

    /// The card sent the last picture once more, which goes no further. While the game stands still there is nothing else, so until
    /// another one is shown this one takes its place. Returns whether that is a reason to draw again.
    pub(super) fn repeated(&mut self, frame: &Frame) -> bool {
        let first = self.on && self.shown.is_none();
        if first {
            self.shown = Some(frame.clone());
        }
        first
    }

    /// What to show beside `frame`: the last one that the card sent and that was shown, so that both are at the same moment of the
    /// game. `real` says that `frame` is the next one of those, or made of it. `None` if nothing is compared, and until the first
    /// one that came after it began.
    pub(super) fn next(&mut self, frame: &Frame, real: bool) -> Option<Frame> {
        let is_it = |came: &Frame| came.arrival_ns() == frame.arrival_ns();
        if real && let Some(at) = self.came.iter().position(is_it) {
            self.shown = self.came.drain(..=at).next_back();
        }
        self.shown.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(size: u32, arrival_ns: u64) -> Frame {
        let bytes = vec![128; (size * size * 3 / 2) as usize];
        Frame::from_nv12(size, size, &bytes, 0, arrival_ns).unwrap()
    }

    #[test]
    fn it_finds_what_the_card_sent_for_what_is_shown() {
        let mut beside = Beside::default();
        let shows = |beside: &mut Beside, at, real| {
            let shown = beside.next(&frame(8, at), real);
            shown.map(|frame| (frame.size().0, frame.arrival_ns()))
        };
        beside.came(&frame(4, 1));
        assert_eq!(shows(&mut beside, 1, true), None, "nothing is compared");
        assert!(beside.came.is_empty());

        beside.switch(true);
        // It came before.
        assert_eq!(shows(&mut beside, 1, true), None);
        for at in 2..=5 {
            beside.came(&frame(4, at));
        }
        assert_eq!(shows(&mut beside, 2, true), Some((4, 2)));
        // An image between two frames has the time of the second one, which is not there yet.
        assert_eq!(shows(&mut beside, 3, false), Some((4, 2)));
        // One was left out.
        assert_eq!(shows(&mut beside, 4, true), Some((4, 4)));
        assert_eq!(beside.came.len(), 1);
        // The same once more, after a setting changed.
        assert_eq!(shows(&mut beside, 4, true), Some((4, 4)));

        // Only until there is one.
        assert!(!beside.repeated(&frame(4, 5)));
        assert_eq!(shows(&mut beside, 4, false), Some((4, 4)));

        // However long nothing is shown, it does not keep more.
        for at in 6..=40 {
            beside.came(&frame(4, at));
        }
        assert_eq!(beside.came.len(), MOST);
        let before = beside.switch(false);
        assert_eq!(before.came.len(), MOST);
        assert_eq!(shows(&mut beside, 40, true), None);
    }

    #[test]
    fn a_picture_that_stands_still_is_compared_too() {
        let mut beside = Beside::default();
        assert!(!beside.repeated(&frame(4, 1)), "nothing is compared");
        beside.switch(true);
        assert!(beside.next(&frame(8, 1), false).is_none());
        assert!(beside.repeated(&frame(4, 2)));
        assert!(!beside.repeated(&frame(4, 3)), "it is the same");
        let shown = beside.next(&frame(8, 1), false);
        assert_eq!(shown.map(|frame| frame.arrival_ns()), Some(2));
    }
}
