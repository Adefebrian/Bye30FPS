//! What becomes of a tone, wherever between two frames it is read.

use std::f64::consts::TAU;
use std::time::Instant;

use super::*;

const FRAMES: u64 = 1 << 14;
const LOUD: f64 = 0.5;
/// The limits for how much louder or softer a tone may become, in dB.
const LEVELS: [(f64, f64); 9] = [
    (100.0, 0.1),
    (1_000.0, 0.1),
    (5_000.0, 0.1),
    (10_000.0, 0.1),
    (12_000.0, 0.5),
    (14_000.0, 0.5),
    (16_000.0, 0.5),
    (17_000.0, 1.0),
    (18_000.0, 1.0),
];

fn mixer(in_rate: f64, out_rate: f64, sound: impl Fn(u64) -> f32) -> Mixer {
    let ring = Arc::new(Ring::new(FRAMES as usize));
    // The other way round on the right, so that the channels are not mistaken for each other.
    ring.write(1, (0..FRAMES).map(|i| [sound(i), -sound(i)]));
    let ends = Ends {
        in_rate,
        out_rate,
        in_latency_ns: 0,
        out_latency_ns: 0,
        least_ns: 0,
    };
    Mixer::new(ring, Arc::default(), Arc::default(), ends)
}

fn with_tone(in_rate: f64, out_rate: f64, hz: f64) -> Mixer {
    mixer(in_rate, out_rate, |i| {
        ((i as f64 * hz / in_rate * TAU).sin() * LOUD) as f32
    })
}

/// Positions that are `step` apart, away from both ends.
fn positions(first: f64, step: f64) -> impl Iterator<Item = f64> + Clone {
    let last = (FRAMES - 200) as f64;
    (0..)
        .map(move |i| 200.0 + first + f64::from(i) * step)
        .take_while(move |at| *at < last)
}

fn db(share: f64) -> f64 {
    20.0 * share.log10()
}

/// The level of the tone, and of all that is not the tone at exactly these positions. In dB of what it was and of
/// what it is.
fn heard(mixer: &Mixer, hz: f64, at: impl Iterator<Item = f64> + Clone) -> (f64, f64) {
    let per_frame = hz / mixer.ends.in_rate * TAU;
    let sound = |at: f64| {
        let [left, right] = mixer.read(at).expect("this is in the buffer");
        assert_eq!(left, -right);
        (f64::from(left), (at * per_frame).sin_cos())
    };
    let [mut ss, mut sc, mut cc, mut xs, mut xc] = [0.0; 5];
    for (x, (s, c)) in at.clone().map(sound) {
        ss += s * s;
        sc += s * c;
        cc += c * c;
        xs += x * s;
        xc += x * c;
    }
    let whole = ss * cc - sc * sc;
    let (sin, cos) = ((xs * cc - xc * sc) / whole, (xc * ss - xs * sc) / whole);
    // Without `cos`: a tone that comes too early or too late is not the same one.
    let rest: f64 = at.map(sound).map(|(x, (s, _))| (x - sin * s).powi(2)).sum();
    (
        db(sin.hypot(cos) / LOUD),
        db((rest / ss).sqrt() / sin.abs()),
    )
}

/// The worst change of the level at any position between two frames.
fn change_db(in_rate: f64, out_rate: f64, hz: f64) -> f64 {
    let mixer = with_tone(in_rate, out_rate, hz);
    let changes = (0..=40).map(|i| {
        let every_frame = positions(f64::from(i) / 40.0, 1.0).take(4800);
        heard(&mixer, hz, every_frame).0.abs()
    });
    changes.fold(0.0, f64::max)
}

#[test]
fn a_tone_keeps_its_level_wherever_it_is_read() {
    let changes = LEVELS.map(|(hz, most)| (hz, most, change_db(48e3, 48e3, hz)));
    for (hz, most, change) in changes {
        println!("{hz} Hz: {change:.3} dB of {most}");
    }
    assert!(changes.iter().all(|(_, most, change)| change <= most));
}

#[test]
fn a_tone_keeps_its_level_at_other_rates() {
    for (in_rate, out_rate) in [
        (48e3, 44.1e3),
        (48e3, 96e3),
        (96e3, 48e3),
        (96e3, 44.1e3),
        (96e3, 96e3),
    ] {
        let changes = LEVELS.map(|(hz, most)| (hz, most, change_db(in_rate, out_rate, hz)));
        println!("{in_rate} to {out_rate}: {changes:.3?}");
        assert!(changes.iter().all(|(_, most, change)| change <= most));
    }
}

/// The frequencies between those that the figures are for count as well, or it would be tuned to these two.
#[test]
fn nothing_else_is_heard_while_the_clocks_differ() {
    let mut worst = Vec::new();
    for hz in [
        200.0, 500.0, 1e3, 2e3, 3e3, 4e3, 5e3, 6e3, 7e3, 8e3, 9e3, 10e3,
    ] {
        let mixer = with_tone(48e3, 48e3, hz);
        let rest = [1.003, 1.0005, 0.9995, 0.997]
            .map(|step| heard(&mixer, hz, positions(0.3, step)).1)
            .into_iter()
            .fold(f64::NEG_INFINITY, f64::max);
        println!("{hz} Hz: {rest:.1} dB");
        worst.push((rest, if hz <= 1e3 { -70.0 } else { -60.0 }));
    }
    assert!(worst.iter().all(|(rest, most)| rest <= most));
}

#[test]
fn nothing_else_is_heard_at_other_rates() {
    for (in_rate, out_rate) in [
        (48e3, 44.1e3),
        (48e3, 96e3),
        (96e3, 48e3),
        (96e3, 44.1e3),
        (44.1e3, 48e3),
    ] {
        for (hz, most) in [(1e3, -70.0), (5e3, -60.0), (9e3, -60.0)] {
            let mixer = with_tone(in_rate, out_rate, hz);
            let step = in_rate / out_rate * 1.0005;
            let (_, rest) = heard(&mixer, hz, positions(0.3, step));
            println!("{in_rate} to {out_rate}, {hz} Hz: {rest:.1} dB");
            assert!(rest <= most);
        }
    }
}

/// A slower output cannot play the highest tones. They would come back as other ones.
#[test]
fn what_the_output_cannot_play_does_not_come_back() {
    let mut worst = Vec::new();
    for (in_rate, out_rate, hz) in [
        (96e3, 48e3, 30e3),
        (96e3, 48e3, 24.1e3),
        (96e3, 48e3, 40e3),
        (48e3, 44.1e3, 22.1e3),
        (48e3, 44.1e3, 23.5e3),
        (96e3, 44.1e3, 22.1e3),
        (96e3, 44.1e3, 35e3),
        (48e3, 16e3, 8.1e3),
        (48e3, 16e3, 15e3),
    ] {
        let mixer = with_tone(in_rate, out_rate, hz);
        for (first, drift) in [(0.0, 1.0), (0.25, 1.0), (0.5, 1.0), (0.0, 1.0005)] {
            let (mut sum, mut count) = (0.0, 0.0);
            for at in positions(first, in_rate / out_rate * drift) {
                sum += f64::from(mixer.read(at).unwrap()[0]).powi(2);
                count += 1.0;
            }
            let level = db((sum / count).sqrt() / (LOUD * 0.5_f64.sqrt()));
            worst.push((in_rate, out_rate, hz, level));
        }
    }
    for (in_rate, out_rate, hz, level) in &worst {
        println!("{in_rate} to {out_rate}, {hz} Hz: {level:.1} dB");
    }
    assert!(worst.iter().all(|(.., level)| *level <= -50.0));
}

#[test]
fn a_frame_stays_what_it_is() {
    let noise = |i: u64| ((i * 7919 % 2003) as f32 / 1001.0 - 1.0).clamp(-1.0, 1.0);
    for (in_rate, out_rate) in [(48e3, 48e3), (48e3, 96e3), (44.1e3, 48e3)] {
        let mixer = mixer(in_rate, out_rate, noise);
        for frame in 200..1200 {
            let [left, right] = mixer.read(frame as f64).unwrap();
            let want = noise(frame);
            assert!((left - want).abs() < 1e-6 && (right + want).abs() < 1e-6);
        }
    }
}

#[test]
fn what_does_not_move_is_as_loud_everywhere() {
    for (in_rate, out_rate) in [
        (48e3, 48e3),
        (48e3, 44.1e3),
        (96e3, 48e3),
        (44.1e3, 48e3),
        (48e3, 16e3),
    ] {
        let mixer = mixer(in_rate, out_rate, |_| 0.5);
        for at in positions(0.0, 1.0 / 1024.0 + 1.0).take(1025) {
            let [left, right] = mixer.read(at).unwrap();
            let off = (left - 0.5).abs().max((right + 0.5).abs());
            assert!(off < 1e-6, "{in_rate} to {out_rate} at {at}: {off}");
        }
    }
}

#[test]
fn it_is_silent_where_a_frame_that_counts_is_missing() {
    let last = (FRAMES - 1) as f64;
    for (in_rate, out_rate, behind, ahead) in [(48e3, 48e3, 4.0, 5.0), (48e3, 44.1e3, 17.0, 18.0)] {
        let mixer = mixer(in_rate, out_rate, |_| 0.5);
        for (at, there) in [
            (-1.0, false),
            (behind - 0.01, false),
            (behind, true),
            (last - ahead + 0.99, true),
            (last - ahead + 1.0, false),
            (last + 100.0, false),
        ] {
            assert_eq!(mixer.read(at).is_some(), there, "{at}");
        }
    }
}

/// How long the callback takes. Run it alone, with `--release`.
#[test]
#[ignore = "measures time"]
fn how_long_a_buffer_takes() {
    const BUFFER: usize = 64;
    for (in_rate, out_rate) in [(48e3, 48e3), (48e3, 44.1e3), (48e3, 96e3), (96e3, 48e3)] {
        let mut mixer = with_tone(in_rate, out_rate, 1e3);
        mixer.controls.set_volume(1.0);
        let delay_ms = 20.0;
        mixer.controls.set_delay_ms(delay_ms);
        // A speaker that is 100 ppm faster than it says.
        let buffer_ns = BUFFER as f64 * 1e9 / out_rate * (1.0 - 1e-4);
        let mut best_us = f64::INFINITY;
        let mut played = 0.0;
        for _ in 0..400 {
            mixer.playing = false;
            let buffers = 50;
            // It starts in the newer half only, and all that these need is in there.
            let first = (FRAMES / 2 + 100) as f64;
            let first_ns = 1.0 + f64::from(delay_ms) * 1e6 + first * 1e9 / in_rate;
            let start = Instant::now();
            for i in 0..buffers {
                let out_ns = (first_ns + f64::from(i) * buffer_ns) as u64;
                mixer.render(BUFFER, out_ns, |_, [left, _]| played += left);
            }
            best_us = best_us.min(start.elapsed().as_secs_f64() * 1e6 / f64::from(buffers));
        }
        assert!(mixer.playing && mixer.report.starved.load(Relaxed) == 0);
        std::hint::black_box(played);
        println!(
            "{in_rate} to {out_rate}: {best_us:.3} us for {BUFFER} frames, {:.4} % of a core",
            best_us * 1e5 / buffer_ns
        );
    }
}
