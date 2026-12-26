//! The setting "Cahaya HDR" in words: what it does, and why it does nothing on this display or at this brightness.

use std::time::Duration;

pub use b30_core::settings::Glow;
use b30_core::settings::Settings;
use b30_media::{Headroom, Look};
use objc2_app_kit::NSScreen;

use crate::text::Facts;

/// How many seconds there are between two questions to the display, and how long macOS may take to make room.
pub const ASK: f64 = 1.0;
pub const COMES: Duration = Duration::from_millis(2500);

/// In the order of [`Glow::ALL`].
pub const TITLES: [&str; 3] = ["Mati", "Lembut", "Kuat"];

/// Says which one is on, where there is no title beside it.
pub fn title(choice: Glow) -> String {
    let at = Glow::ALL.iter().position(|g| *g == choice);
    format!("Cahaya HDR: {}", TITLES[at.unwrap_or(0)])
}

/// How much light above white the display has now, and how much when something asks for it.
pub fn headroom(screen: &NSScreen) -> Headroom {
    Headroom {
        now: screen.maximumExtendedDynamicRangeColorComponentValue() as f32,
        most: screen.maximumPotentialExtendedDynamicRangeColorComponentValue() as f32,
    }
}

/// How many times the light of white the sun of a game gets.
fn most(settings: &Settings, facts: &Facts) -> f32 {
    f32::from(Look::from(settings).with_room(facts.headroom.now).light) / 100.0
}

/// With one place, as it is written in Indonesian.
fn times(light: f32) -> String {
    format!("{light:.1} kali putih").replace('.', ",")
}

/// The card sends no such light, so nothing here may sound as if it did.
pub fn hint(settings: &Settings, facts: &Facts) -> String {
    if settings.glow == Glow::Off {
        return "Matahari, lampu, dan kilau tampil seterang putih biasa. Tombol C.".to_owned();
    }
    let most = times(most(settings, facts));
    format!(
        "Matahari, lampu, dan kilau dibuat lebih terang, sampai {most}. Bagian lain tidak berubah. Tombol C."
    )
}

/// Why it does nothing, or no more than a smaller choice.
pub fn idle(settings: &Settings, facts: &Facts) -> Option<String> {
    let room = facts.headroom;
    if settings.glow == Glow::Off {
        None
    } else if !room.is_possible() {
        Some("Layar ini tidak bisa lebih terang dari putih.".to_owned())
    } else if !room.is_there() {
        Some("Layar sedang tidak punya sisa terang. Turunkan kecerahan layar.".to_owned())
    } else {
        let less = Settings {
            glow: Glow::Lembut,
            ..settings.clone()
        };
        let light = most(settings, facts);
        let same = settings.glow == Glow::Kuat && light <= most(&less, facts);
        same.then(|| {
            let most = times(light);
            format!("Sama dengan Lembut selama layar hanya bisa {most}. Turunkan kecerahan layar.")
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_says_how_far_it_goes_on_this_display() {
        let facts = |now, most| Facts {
            headroom: Headroom { now, most },
            ..Facts::default()
        };
        let with = |glow| Settings {
            glow,
            ..Settings::default()
        };
        let (good, dim) = (facts(5.0, 5.0), facts(1.4, 1.4));
        assert!(hint(&with(Glow::Lembut), &good).contains("sampai 1,6 kali putih"));
        assert!(hint(&with(Glow::Kuat), &good).contains("sampai 2,5 kali putih"));
        assert!(hint(&with(Glow::Lembut), &dim).contains("sampai 1,4 kali putih"));
        assert!(!hint(&with(Glow::Off), &good).contains("kali"));
        for glow in [Glow::Lembut, Glow::Kuat] {
            assert_eq!(idle(&with(glow), &good), None);
            let why = |facts| idle(&with(glow), &facts).unwrap();
            assert!(why(facts(1.0, 1.0)).starts_with("Layar ini tidak bisa"));
            assert!(why(facts(1.0, 5.0)).contains("Turunkan kecerahan"));
            assert_eq!(idle(&with(Glow::Off), &facts(1.0, 1.0)), None);
        }
        // It could go further, but not here.
        assert_eq!(idle(&with(Glow::Lembut), &dim), None);
        let why = idle(&with(Glow::Kuat), &dim).unwrap();
        assert!(why.contains("Lembut") && why.contains("1,4 kali"), "{why}");
        assert_eq!(title(Glow::Kuat), "Cahaya HDR: Kuat");
    }
}
