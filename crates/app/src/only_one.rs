//! One running copy: a second one would take the capture card and the sound from the first.

use std::fs::{File, TryLockError};
use std::path::{Path, PathBuf};

use objc2_foundation::{NSDistributedNotificationCenter, NSString};

/// What a second copy asks the first one for: to show its window.
pub const OPEN: &str = "id.brian.bye30fps.open";

/// Held as long as this copy runs. macOS lets go of it when a copy crashes.
pub struct Lock(#[expect(dead_code, reason = "closing it unlocks")] Option<File>);

impl Lock {
    /// Not the folder for temporary files, which macOS clears after some days.
    pub fn place() -> PathBuf {
        let home = std::env::home_dir().unwrap_or_default();
        home.join("Library/Caches/id.brian.bye30fps.lock")
    }

    /// `None` if another copy has it. If there can be no file, the app has to work all the same.
    pub fn take(place: &Path) -> Option<Lock> {
        let file = File::options().create(true).append(true).open(place).ok();
        match file.as_ref().map(File::try_lock) {
            Some(Err(TryLockError::WouldBlock)) => None,
            _ => Some(Lock(file)),
        }
    }
}

/// Asks the first copy for its window.
pub fn call_first() {
    let center = NSDistributedNotificationCenter::defaultCenter();
    let name = NSString::from_str(OPEN);
    // SAFETY: without an object and more information there is nothing to be wrong about.
    unsafe {
        center.postNotificationName_object_userInfo_deliverImmediately(&name, None, None, true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_one_has_the_lock() {
        let name = format!("bye30fps-test-{}.lock", std::process::id());
        let place = std::env::temp_dir().join(name);
        let first = Lock::take(&place);
        assert!(first.is_some());
        assert!(Lock::take(&place).is_none());
        // The first one quits, and leaves the file behind.
        drop(first);
        let next = Lock::take(&place);
        assert!(next.is_some() && Lock::take(&place).is_none());
        std::fs::remove_file(place).unwrap();
    }

    #[test]
    fn without_a_place_for_the_lock_the_app_starts() {
        assert!(Lock::take(Path::new("/nowhere/bye30fps.lock")).is_some());
    }
}
