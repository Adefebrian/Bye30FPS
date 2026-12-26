//! What is in the window: the game, the test picture, a message in place of them, or a question. It decides what else may be
//! there, as nothing that is said about the game may stand on a picture that is not the game.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scene {
    /// There is a picture of the game.
    pub live: bool,
    /// The test picture "Tes gerak" is shown, also instead of the game.
    pub testing: bool,
    /// Something is to be asked.
    pub asked: bool,
}

impl Scene {
    /// Whether the video is there, so that something has to be drawn.
    pub fn draws(self) -> bool {
        self.live || self.testing
    }

    /// Whether the game can be seen: its numbers, and notes about it, are for that only.
    pub fn plays(self) -> bool {
        self.live && !self.testing
    }

    /// The question waits for the end of the test, which has nothing to do with a card.
    pub fn asks(self) -> bool {
        self.asked && !self.testing
    }

    /// Whether it says in the middle what is wrong.
    pub fn tells(self) -> bool {
        !self.draws() && !self.asked
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_test_picture_is_there_without_a_card_and_nothing_about_the_game_is() {
        for (live, asked) in [(false, false), (true, false), (false, true), (true, true)] {
            let without = Scene {
                live,
                testing: false,
                asked,
            };
            let test = Scene {
                testing: true,
                ..without
            };
            assert!(test.draws(), "{test:?}");
            assert!(!test.plays() && !test.asks() && !test.tells(), "{test:?}");
            // And after it all is as it was.
            assert_eq!((without.draws(), without.plays()), (live, live));
            assert_eq!(without.asks(), asked);
            assert_eq!(without.tells(), !live && !asked);
        }
    }
}
