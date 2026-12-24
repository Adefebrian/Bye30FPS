//! Closing the window while it goes into fullscreen or comes out of it. Closed in fullscreen it would leave an empty
//! screen behind, and macOS takes no such wish while the animation runs, so it has to wait for the end of that.

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Stage {
    #[default]
    Window,
    Entering,
    Full,
    Leaving,
}

/// What the window is to do now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Next {
    Close,
    LeaveFullscreen,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Closing {
    stage: Stage,
    /// The window is to close as soon as it can.
    wanted: bool,
}

impl Closing {
    /// The user wants to close it.
    pub fn ask(&mut self) -> Option<Next> {
        if self.stage == Stage::Window {
            return Some(Next::Close);
        }
        self.wanted = true;
        (self.stage == Stage::Full).then_some(Next::LeaveFullscreen)
    }

    /// The user wants it after all.
    pub fn forget(&mut self) {
        self.wanted = false;
    }

    /// An animation starts.
    pub fn moves(&mut self, to_fullscreen: bool) {
        self.stage = if to_fullscreen {
            Stage::Entering
        } else {
            Stage::Leaving
        };
    }

    /// An animation is over, and the window is in fullscreen or not.
    pub fn arrived(&mut self, fullscreen: bool) -> Option<Next> {
        if fullscreen {
            self.stage = Stage::Full;
            return self.wanted.then_some(Next::LeaveFullscreen);
        }
        self.stage = Stage::Window;
        std::mem::take(&mut self.wanted).then_some(Next::Close)
    }

    /// It could not leave fullscreen.
    pub fn failed_to_leave(&mut self) {
        self.stage = Stage::Full;
        self.wanted = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_window_closes_at_once() {
        assert_eq!(Closing::default().ask(), Some(Next::Close));
    }

    #[test]
    fn fullscreen_ends_first() {
        let mut c = Closing::default();
        c.moves(true);
        assert_eq!(c.arrived(true), None);
        assert_eq!(c.ask(), Some(Next::LeaveFullscreen));
        c.moves(false);
        // Pressed again meanwhile: it must not go back in.
        assert_eq!(c.ask(), None);
        assert_eq!(c.arrived(false), Some(Next::Close));
        // Opened again, it is a window like before.
        c.moves(true);
        assert_eq!(c.arrived(true), None);
    }

    #[test]
    fn closing_on_the_way_into_fullscreen_waits() {
        let mut c = Closing::default();
        c.moves(true);
        assert_eq!(c.ask(), None);
        assert_eq!(c.arrived(true), Some(Next::LeaveFullscreen));
        c.moves(false);
        assert_eq!(c.arrived(false), Some(Next::Close));
        // Or it does not get there at all.
        c.moves(true);
        assert_eq!(c.ask(), None);
        assert_eq!(c.arrived(false), Some(Next::Close));
    }

    #[test]
    fn failing_to_leave_fullscreen_ends_the_wish() {
        let mut c = Closing::default();
        c.moves(true);
        c.arrived(true);
        c.ask();
        c.moves(false);
        c.failed_to_leave();
        // Later, only to leave fullscreen.
        c.moves(false);
        assert_eq!(c.arrived(false), None);
        assert_eq!(c.ask(), Some(Next::Close));
    }

    #[test]
    fn opening_it_ends_the_wish() {
        let mut c = Closing::default();
        c.moves(true);
        c.arrived(true);
        c.ask();
        c.moves(false);
        c.forget();
        assert_eq!(c.arrived(false), None);
    }
}
