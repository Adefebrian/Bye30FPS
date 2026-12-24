//! What a display could do beyond what it is set to.

use std::ffi::c_void;

use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2_app_kit::NSScreen;
use objc2_foundation::{NSArray, NSNumber, ns_string};

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGDisplayIsBuiltin(display: u32) -> u32;
    fn CGDisplayCopyAllDisplayModes(display: u32, options: *const c_void) -> *mut NSArray;
    fn CGDisplayModeGetRefreshRate(mode: *const c_void) -> f64;
}

/// Whether this is the Mac's own display with ProMotion, set to a fixed rate below 120 Hz in System Settings.
pub fn is_promotion_off(screen: &NSScreen) -> bool {
    if screen.maximumFramesPerSecond() >= 120 {
        return false;
    }
    let number = screen
        .deviceDescription()
        .objectForKey(ns_string!("NSScreenNumber"))
        .and_then(|number| number.downcast::<NSNumber>().ok());
    // SAFETY: a display that is gone has no modes, and the caller owns the array.
    number.is_some_and(|id| unsafe {
        let id = id.as_u32();
        let modes = Retained::from_raw(CGDisplayCopyAllDisplayModes(id, std::ptr::null()));
        CGDisplayIsBuiltin(id) != 0
            && modes.is_some_and(|modes| {
                let rate = |mode: &Retained<AnyObject>| {
                    CGDisplayModeGetRefreshRate(Retained::as_ptr(mode).cast())
                };
                modes.iter().any(|mode| rate(&mode) > 119.0)
            })
    })
}
