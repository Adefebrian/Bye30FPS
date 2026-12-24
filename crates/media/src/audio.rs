//! The sound of the capture card, as late as its picture.
//!
//! A real-time callback of the card writes into a buffer and one of the speaker reads from it, see mixer.rs. A
//! thread of its own opens and closes the devices, see keeper.rs. The video knows nothing of all this.

mod filter;
mod hal;
mod keeper;
mod mixer;
mod pairing;
mod ring;
mod route;
mod spare;

pub use hal::AudioOutput;
pub use keeper::{Sound, SoundLink, SoundState, SoundStats, SoundStatus};
pub use mixer::Controls;
pub use pairing::{AudioInput, pair_audio_input};
