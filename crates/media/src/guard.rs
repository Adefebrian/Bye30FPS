//! Where macOS calls us.

use std::panic::{AssertUnwindSafe, catch_unwind};

/// Runs what macOS called us for. `None` if it panicked: a panic that reached Objective-C or C would end the
/// process. The panic is reported as usual, and costs this one call.
///
/// What `f` works with may be left half done. Locks are taken in spite of that everywhere here.
pub fn guard<T>(f: impl FnOnce() -> T) -> Option<T> {
    catch_unwind(AssertUnwindSafe(f)).ok()
}
