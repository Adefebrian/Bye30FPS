//! Whether levels and colours survive the system's conversion from what a card sends to `420v`.
//!
//! This uses VideoToolbox's converter. AVFoundation is expected to convert the same way, but only a real
//! device can show that: compare `b30-bench capture` between modes of the card.

use std::ptr::NonNull;

use b30_media::Frame;
use objc2_core_foundation::CFRetained;
use objc2_core_video::*;
use objc2_video_toolbox::VTPixelTransferSession;

const SIZE: usize = 64;

fn buffer(format: u32) -> CFRetained<CVPixelBuffer> {
    let mut out = std::ptr::null_mut();
    // SAFETY: a valid out-pointer; on success it holds one reference that is ours.
    unsafe {
        let code = CVPixelBufferCreate(None, SIZE, SIZE, format, None, NonNull::from(&mut out));
        assert_eq!(code, kCVReturnSuccess);
        CFRetained::from_raw(NonNull::new(out).unwrap())
    }
}

/// A flat picture in `format`, with BT.709 tags like an HDMI signal.
fn picture(format: u32, luma: u8, cb: u8, cr: u8) -> CFRetained<CVPixelBuffer> {
    let buffer = buffer(format);
    let fill = |plane: usize, pattern: &[u8]| {
        let base = CVPixelBufferGetBaseAddressOfPlane(&buffer, plane).cast::<u8>();
        let len = CVPixelBufferGetBytesPerRowOfPlane(&buffer, plane)
            * CVPixelBufferGetHeightOfPlane(&buffer, plane);
        for i in 0..len {
            // SAFETY: inside the plane, which is locked below while this runs.
            unsafe { base.add(i).write(pattern[i % pattern.len()]) };
        }
    };
    // SAFETY: the buffer is new and only used here; tags are constants CoreVideo defines for each other.
    unsafe {
        CVPixelBufferLockBaseAddress(&buffer, CVPixelBufferLockFlags(0));
        match &format.to_be_bytes() {
            b"yuvs" => fill(0, &[luma, cb, luma, cr]),
            b"2vuy" => fill(0, &[cb, luma, cr, luma]),
            _ => {
                fill(0, &[luma]);
                fill(1, &[cb, cr]);
            }
        }
        CVPixelBufferUnlockBaseAddress(&buffer, CVPixelBufferLockFlags(0));
        buffer.set_attachment(
            kCVImageBufferYCbCrMatrixKey,
            kCVImageBufferYCbCrMatrix_ITU_R_709_2,
            CVAttachmentMode::ShouldPropagate,
        );
    }
    buffer
}

/// Luma, Cb and Cr in the middle of the converted picture.
fn converted(source: &CVPixelBuffer) -> [u8; 3] {
    // A frame owns its buffer, which is what the converter writes to.
    let grey = vec![128; SIZE * SIZE * 3 / 2];
    let target = Frame::from_nv12(SIZE as u32, SIZE as u32, &grey, 0, 0).unwrap();
    let mut out = std::ptr::null_mut();
    // SAFETY: a valid out-pointer, and two valid buffers that nothing else uses.
    unsafe {
        assert_eq!(
            VTPixelTransferSession::create(None, NonNull::from(&mut out)),
            0
        );
        let session = CFRetained::from_raw(NonNull::new(out).unwrap());
        assert_eq!(session.transfer_image(source, target.pixel_buffer()), 0);
        session.invalidate();
    }
    let bytes = target.read_nv12().unwrap();
    let luma = SIZE * SIZE / 2 + SIZE / 2;
    let chroma = SIZE * SIZE + SIZE * SIZE / 4 + SIZE / 2;
    [bytes[luma], bytes[chroma], bytes[chroma + 1]]
}

fn assert_near(got: [u8; 3], expected: [u8; 3], what: &str) {
    let near = got.iter().zip(expected).all(|(a, b)| a.abs_diff(b) <= 1);
    assert!(near, "{what}: got {got:?}, expected {expected:?}");
}

#[test]
fn uncompressed_formats_keep_their_levels() {
    for format in [
        kCVPixelFormatType_422YpCbCr8_yuvs,
        kCVPixelFormatType_422YpCbCr8,
    ] {
        for [luma, cb, cr] in [
            [16, 128, 128],
            [235, 128, 128],
            [63, 102, 240],
            [120, 200, 60],
        ] {
            let got = converted(&picture(format, luma, cb, cr));
            assert_near(got, [luma, cb, cr], "422");
        }
    }
}

/// Decoded MJPEG and `420f` use all 256 levels, which must become 16 to 235.
#[test]
fn full_range_is_scaled_to_video_range() {
    let format = kCVPixelFormatType_420YpCbCr8BiPlanarFullRange;
    for (luma, expected) in [(0, 16), (255, 235), (128, 126)] {
        let got = converted(&picture(format, luma, 128, 128));
        assert_near(got, [expected, 128, 128], "420f");
    }
}
