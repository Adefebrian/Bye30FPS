//! Which of Apple's two engines makes the images.

/// Apple's engines.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AppleWay {
    /// The low latency interpolation: one image, in the middle of the pair. It takes less time and memory than the other,
    /// but its images are softer and show a fast thing at both its places. So only for measurements.
    Quick,
    /// The frame rate conversion: images anywhere, with motion from a copy 640 pixels wide.
    #[default]
    Conversion,
}
