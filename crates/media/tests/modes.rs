use b30_media::{
    CaptureMode, ProbeMeter, ProbeResult, choose_probed, is_steady, probe_candidates, rank_modes,
};

const YUVS: &[u8; 4] = b"yuvs";
const UYVY: &[u8; 4] = b"2vuy";
const NV12: &[u8; 4] = b"420v";
const MJPEG: &[u8; 4] = b"dmb1";

fn mode(width: u32, height: u32, fps: f64, format: &[u8; 4]) -> CaptureMode {
    CaptureMode {
        width,
        height,
        fps,
        fourcc: u32::from_be_bytes(*format),
        compressed: format == MJPEG,
    }
}

fn qhd(fps: f64, format: &[u8; 4]) -> CaptureMode {
    mode(2560, 1440, fps, format)
}

fn fhd(fps: f64, format: &[u8; 4]) -> CaptureMode {
    mode(1920, 1080, fps, format)
}

fn uhd(fps: f64, format: &[u8; 4]) -> CaptureMode {
    mode(3840, 2160, fps, format)
}

fn result(mode: CaptureMode, fps: f64, flashes: u32) -> ProbeResult {
    ProbeResult {
        mode,
        fps,
        jitter_ms: 0.5,
        flashes,
        transport_ms: 5.0,
    }
}

#[test]
fn rank_prefers_uncompressed_then_order() {
    let order = |format| {
        [
            qhd(120.0, format),
            qhd(60.0, format),
            fhd(120.0, format),
            uhd(60.0, format),
            fhd(60.0, format),
        ]
    };
    let mut expected = [order(YUVS), order(MJPEG)].concat();
    let mut shuffled = expected.clone();
    shuffled.reverse();
    shuffled.swap(1, 7);
    assert_eq!(rank_modes(&shuffled, None), expected);

    // Uncompressed at 2, compressed at 7.
    let compressed = expected.remove(7);
    let uncompressed = expected.remove(2);
    expected.splice(..0, [uncompressed, compressed]);
    assert_eq!(rank_modes(&shuffled, Some((1920, 1080, 120))), expected);
}

#[test]
fn other_modes_come_last() {
    let small = mode(1280, 720, 60.0, YUVS);
    let odd = mode(1280, 1024, 60.0, YUVS);
    let slow = qhd(30.0, YUVS);
    let ranked = rank_modes(&[slow, odd, small, fhd(60.0, MJPEG)], None);
    assert_eq!(ranked, [fhd(60.0, MJPEG), small, odd, slow]);
}

#[test]
fn what_needs_no_conversion_comes_first() {
    let ranked = rank_modes(
        &[
            qhd(60.0, MJPEG),
            fhd(60.0, YUVS),
            fhd(60.0, NV12),
            qhd(60.0, UYVY),
            qhd(60.0, YUVS),
            qhd(60.0, NV12),
        ],
        None,
    );
    assert_eq!(
        ranked,
        [
            qhd(60.0, NV12),
            qhd(60.0, UYVY),
            qhd(60.0, YUVS),
            fhd(60.0, NV12),
            fhd(60.0, YUVS),
            qhd(60.0, MJPEG),
        ]
    );
    // The size still counts for more.
    let ranked = rank_modes(&[fhd(60.0, NV12), qhd(60.0, YUVS)], None);
    assert_eq!(ranked, [qhd(60.0, YUVS), fhd(60.0, NV12)]);
}

/// A card of this family flickered when it was asked for `420v`.
#[test]
fn one_that_flickers_loses_to_one_that_is_converted() {
    let flickers = result(fhd(60.0, NV12), 60.0, 3);
    let slow = result(fhd(60.0, NV12), 40.0, 0);
    let steady = result(fhd(60.0, YUVS), 60.0, 0);
    for bad in [flickers, slow] {
        for wanted in [None, Some((1920, 1080, 60))] {
            assert_eq!(choose_probed(&[bad, steady], wanted), Some(steady.mode));
        }
    }
}

#[test]
fn counts_59_94_as_60() {
    let ntsc = qhd(60_000.0 / 1001.0, NV12);
    let ntsc_120 = fhd(120_000.0 / 1001.0, NV12);
    assert_eq!(ntsc.nominal_fps(), 60);
    assert_eq!(ntsc_120.nominal_fps(), 120);
    assert_eq!(fhd(50.0, NV12).nominal_fps(), 50);
    assert_eq!(
        rank_modes(&[fhd(60.0, YUVS), ntsc_120, ntsc], None),
        [ntsc, ntsc_120, fhd(60.0, YUVS)]
    );
    // It is not a slow 60 either.
    let ntsc = qhd(60_000.0 / 1001.0, YUVS);
    let results = [result(qhd(60.0, NV12), 59.94, 0), result(ntsc, 59.9, 0)];
    assert_eq!(choose_probed(&results, None), Some(qhd(60.0, NV12)));
}

#[test]
fn probe_rejects_liars() {
    let slow = result(uhd(60.0, YUVS), 18.0, 0);
    let flashing = result(qhd(60.0, NV12), 60.0, 3);
    let steady = result(fhd(60.0, YUVS), 59.9, 0);
    let compressed = result(qhd(60.0, MJPEG), 60.0, 0);
    let results = [slow, flashing, steady, compressed];
    assert_eq!(choose_probed(&results, None), Some(steady.mode));
    // With nothing steady, the one that comes closest.
    assert_eq!(choose_probed(&[slow, flashing], None), Some(flashing.mode));
    // A mode that sent nothing is no choice at all.
    let silent = result(fhd(60.0, YUVS), 0.0, 0);
    assert_eq!(choose_probed(&[silent], None), None);
    assert_eq!(choose_probed(&[], None), None);
}

#[test]
fn probe_follows_the_order_and_not_the_input() {
    let results = [
        result(fhd(60.0, YUVS), 60.0, 0),
        result(fhd(120.0, YUVS), 119.9, 0),
        result(qhd(60.0, NV12), 60.0, 0),
    ];
    assert_eq!(choose_probed(&results, None), Some(qhd(60.0, NV12)));
    assert_eq!(
        choose_probed(&results, Some((1920, 1080, 120))),
        Some(fhd(120.0, YUVS))
    );
}

#[test]
fn uneven_arrivals_are_not_steady() {
    let mut uneven = result(qhd(60.0, YUVS), 60.0, 0);
    uneven.jitter_ms = 14.0;
    let steady = result(fhd(60.0, YUVS), 60.0, 0);
    assert_eq!(choose_probed(&[uneven, steady], None), Some(steady.mode));
}

#[test]
fn candidates_are_few_and_keep_a_safe_one() {
    let mut modes = Vec::new();
    for size in [qhd, fhd, uhd] {
        for fps in [120.0, 60.0, 30.0] {
            for format in [YUVS, NV12, MJPEG] {
                modes.push(size(fps, format));
            }
        }
    }
    let candidates = probe_candidates(&modes, None);
    assert_eq!(candidates.len(), 6);
    assert_eq!(candidates[0], qhd(120.0, NV12));
    assert_eq!(candidates[5], fhd(60.0, YUVS), "{candidates:?}");
    // A card without any `yuvs` keeps one as well.
    for mode in modes
        .iter_mut()
        .filter(|m| m.fourcc == fhd(60.0, YUVS).fourcc)
    {
        mode.fourcc = u32::from_be_bytes(*b"420f");
    }
    assert_eq!(probe_candidates(&modes, None)[5], fhd(60.0, NV12));
    assert_eq!(
        probe_candidates(&[fhd(60.0, MJPEG)], None),
        [fhd(60.0, MJPEG)]
    );
}

fn metered(arrivals_ms: impl IntoIterator<Item = f64>, luma: impl Fn(usize) -> f32) -> ProbeMeter {
    let mut meter = ProbeMeter::default();
    for (i, ms) in arrivals_ms.into_iter().enumerate() {
        meter.add((ms * 1e6) as u64, luma(i), Some(4_000_000));
    }
    meter
}

#[test]
fn meter_measures_rate_and_jitter() {
    let steady = metered((0..120).map(|i| i as f64 * 1000.0 / 60.0), |_| 90.0);
    let result = steady.result(qhd(60.0, YUVS));
    assert!((result.fps - 60.0).abs() < 0.01, "{result:?}");
    assert!(result.jitter_ms < 0.01, "{result:?}");
    assert_eq!(result.transport_ms, 4.0);
    assert_eq!(result.flashes, 0);

    // Pairs of frames arriving together have the right rate and still wait half a beat.
    let bunched = metered(
        (0..120).map(|i| (i / 2) as f64 * 2000.0 / 60.0 + (i % 2) as f64),
        |_| 90.0,
    );
    assert!(bunched.result(qhd(60.0, YUVS)).jitter_ms > 14.0);

    let empty = ProbeMeter::default().result(qhd(60.0, YUVS));
    assert_eq!((empty.fps, empty.jitter_ms), (0.0, 0.0));
}

#[test]
fn meter_counts_dark_flashes_only() {
    let flashes = |luma: fn(usize) -> f32| {
        let meter = metered((0..200).map(|i| i as f64 * 16.0), luma);
        meter.result(qhd(60.0, YUVS)).flashes
    };
    const BLACK: f32 = 16.0;
    // One to three dark frames that come back.
    assert_eq!(flashes(|i| if i % 50 == 20 { BLACK } else { 90.0 }), 4);
    assert_eq!(
        flashes(|i| if (20..23).contains(&i) { BLACK } else { 90.0 }),
        1
    );
    // A cut to a dark scene, a longer fade to black, and a dark game do not count.
    assert_eq!(flashes(|i| if i > 20 { 20.0 } else { 90.0 }), 0);
    assert_eq!(
        flashes(|i| if (20..60).contains(&i) { BLACK } else { 90.0 }),
        0
    );
    assert_eq!(flashes(|i| 17.0 + (i % 3) as f32), 0);
}

#[test]
fn a_card_that_lists_59_94_and_60_offers_both_and_tries_one() {
    let ntsc = qhd(60_000.0 / 1001.0, YUVS);
    let full = qhd(60.0, YUVS);
    assert!(!ntsc.is_same(&full));
    assert_ne!(ntsc.to_string(), full.to_string());
    // As saved with two decimals.
    assert!(ntsc.is_same(&qhd(59.94, YUVS)));
    assert_eq!(rank_modes(&[ntsc, full], None).len(), 2);
    assert_eq!(probe_candidates(&[ntsc, full], None), [full]);
    assert_eq!(probe_candidates(&[ntsc], None), [ntsc]);
}

/// The rate up to the last frame looks perfect; the silence after it is what counts.
#[test]
fn a_mode_that_stops_is_not_steady() {
    let mut meter = metered((0..12).map(|i| i as f64 * 1000.0 / 60.0), |_| 90.0);
    assert!(is_steady(&meter.result(qhd(60.0, YUVS))));
    meter.stopped(1_600_000_000);
    let result = meter.result(qhd(60.0, YUVS));
    assert!(result.fps < 10.0, "{result:?}");
    assert!(!is_steady(&result));
}

#[test]
fn a_mode_survives_as_text() {
    let mode = CaptureMode {
        width: 2560,
        height: 1440,
        fps: 60_000.0 / 1001.0,
        fourcc: u32::from_be_bytes(*b"yuvs"),
        compressed: true,
    };
    assert_eq!(CaptureMode::from_text(&mode.to_text()), Some(mode));
    for wrong in [
        "",
        "1920 1080",
        "1920 1080 x 1 false",
        "1920 1080 60 1 false 2",
    ] {
        assert_eq!(CaptureMode::from_text(wrong), None, "{wrong}");
    }
}

/// What the Hagibis UHC08 (MS2130S) lists. macOS decodes MJPEG by itself and then calls it 420v as well.
#[test]
fn a_decoded_mode_is_not_taken_for_an_uncompressed_one() {
    let decoded = |mode: CaptureMode| CaptureMode {
        compressed: true,
        ..mode
    };
    let modes = [
        fhd(60.0, YUVS),
        fhd(60.0, NV12),
        decoded(fhd(240.0, NV12)),
        decoded(fhd(120.0, NV12)),
        decoded(fhd(60.0, NV12)),
        qhd(50.0, YUVS),
        qhd(60.0, NV12),
        decoded(qhd(120.0, NV12)),
        decoded(qhd(60.0, NV12)),
        decoded(uhd(60.0, NV12)),
        uhd(30.0, NV12),
    ];
    let candidates = probe_candidates(&modes, None);
    assert_eq!(candidates[..3], [modes[6], modes[1], modes[0]]);
    assert!(!modes[6].is_same(&modes[8]));

    let mut reversed = modes;
    reversed.reverse();
    assert_eq!(probe_candidates(&reversed, None), candidates);
}

/// Figures of the UHC08, whose compressed mode swung between 44 and 120 fps.
#[test]
fn an_uncompressed_mode_near_its_rate_beats_a_swinging_compressed_one() {
    let near = result(qhd(60.0, NV12), 56.0, 0);
    let swinging = result(
        CaptureMode {
            compressed: true,
            ..qhd(120.0, NV12)
        },
        90.0,
        0,
    );
    assert!(!is_steady(&near) && !is_steady(&swinging));
    for results in [[near, swinging], [swinging, near]] {
        assert_eq!(choose_probed(&results, None), Some(near.mode));
    }
}

/// 4K at 60 fps only comes compressed from the UHC08, and the user may prefer it all the same.
#[test]
fn what_is_wanted_comes_first_even_if_compressed() {
    let modes = [
        qhd(60.0, NV12),
        fhd(60.0, YUVS),
        qhd(120.0, MJPEG),
        uhd(60.0, MJPEG),
    ];
    let wanted = Some((3840, 2160, 60));
    assert_eq!(probe_candidates(&modes, wanted)[..2], [modes[3], modes[0]]);
    let results = modes.map(|mode| result(mode, mode.fps, 0));
    assert_eq!(choose_probed(&results, wanted), Some(modes[3]));
    // What the card cannot do takes nothing away from the rest.
    let odd = Some((640, 480, 60));
    assert_eq!(rank_modes(&modes, odd), rank_modes(&modes, None));
}
