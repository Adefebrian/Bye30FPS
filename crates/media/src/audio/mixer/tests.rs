use b30_core::drift::DelayFollower;

use super::*;

const MS: u64 = 1_000_000;
const RATE: f64 = 48_000.0;
/// As the built-in speaker of a MacBook Pro says, and a card without a latency of its own.
const OUT_LATENCY_MS: f64 = 15.6;
const LEAST_MS: f64 = 27.0;
/// The sound says which frame it is, up to this many, exactly enough for a thousandth of a frame.
const LOOP: u64 = 1 << 14;

/// A card, a speaker, and a wire between them, with clocks that differ.
struct Sim {
    ring: Arc<Ring>,
    controls: Arc<Controls>,
    report: Arc<Report>,
    mixer: Mixer,
    in_rate: f64,
    out_rate: f64,
    now_ns: u64,
    next_in_ns: f64,
    next_out_ns: f64,
    block: usize,
    came: u64,
    calls: u64,
    sound: fn(u64) -> f32,
    /// The card sends nothing.
    silent: bool,
    /// How long before the card's frames come, at this time.
    late_ns: fn(u64) -> f64,
    /// When each frame was heard, and what.
    heard: Vec<(f64, f32)>,
}

fn number(frame: u64) -> f32 {
    (frame % LOOP) as f32 / LOOP as f32
}

fn sine(frame: u64) -> f32 {
    (frame as f64 * 440.0 / RATE * std::f64::consts::TAU).sin() as f32
}

fn constant(_: u64) -> f32 {
    0.5
}

impl Sim {
    fn new(ppm: f64, out_rate: f64, sound: fn(u64) -> f32) -> Sim {
        let ring = Arc::new(Ring::new(RATE as usize));
        let (controls, report) = (Arc::<Controls>::default(), Arc::<Report>::default());
        controls.set_volume(1.0);
        let ends = Ends {
            in_rate: RATE,
            out_rate,
            in_latency_ns: 0,
            out_latency_ns: (OUT_LATENCY_MS * 1e6) as i64,
            least_ns: (LEAST_MS * 1e6) as i64,
        };
        Sim {
            mixer: Mixer::new(ring.clone(), controls.clone(), report.clone(), ends),
            ring,
            controls,
            report,
            in_rate: RATE * (1.0 + ppm / 1e6),
            out_rate,
            now_ns: 1000 * MS,
            next_in_ns: 1e9,
            next_out_ns: 1e9,
            block: 128,
            came: 0,
            calls: 0,
            sound,
            silent: false,
            late_ns: |_| 0.0,
            heard: Vec::new(),
        }
    }

    /// Both ends call when a block is due, up to 0.5 ms late, with timestamps that jitter by 0.05 ms.
    fn run(&mut self, ms: u64) {
        let end = self.now_ns + ms * MS;
        while self.now_ns < end {
            self.now_ns += MS / 4;
            self.calls += 1;
            let late = [0.0, 0.3e6, 0.1e6, 0.5e6][self.calls as usize % 4];
            let jitter = [0.0, 40e3, -50e3, 20e3, -10e3][self.calls as usize % 5];
            let block_ns = self.block as f64 * 1e9 / self.in_rate;
            let in_late = late + (self.late_ns)(self.now_ns);
            while self.next_in_ns + block_ns + in_late < self.now_ns as f64 {
                let (first, sound) = (self.came, self.sound);
                self.came += self.block as u64;
                if !self.silent {
                    let frames = (first..self.came).map(|i| [sound(i); 2]);
                    self.ring.write((self.next_in_ns + jitter) as u64, frames);
                }
                self.next_in_ns += block_ns;
            }
            let block_ns = self.block as f64 * 1e9 / self.out_rate;
            while self.next_out_ns + late < self.now_ns as f64 {
                // It is played a buffer and a safety offset of 1 ms later.
                let out_ns = self.next_out_ns + block_ns + 1e6;
                let air_ns = out_ns + OUT_LATENCY_MS * 1e6;
                let (out_rate, heard) = (self.out_rate, &mut self.heard);
                self.mixer
                    .render(self.block, (out_ns + jitter) as u64, |i, [left, right]| {
                        assert_eq!(left, right);
                        heard.push((air_ns + i as f64 * 1e9 / out_rate, left));
                    });
                self.next_out_ns += block_ns;
            }
        }
    }

    /// How late each frame was heard since the last call, by the numbers in the sound. Without the ones that are
    /// mixed, and those in which the mixer also sees a new start of the numbers or what was heard in another call.
    fn delays_ms(&mut self) -> Vec<f64> {
        let heard = std::mem::take(&mut self.heard);
        let loop_ns = LOOP as f64 * 1e9 / self.in_rate;
        let sees = self.mixer.filter.ahead() as f64 * self.out_rate / self.in_rate;
        let sees = sees.ceil() as usize + 1;
        let starts = heard.windows(4).enumerate();
        let starts = starts
            .filter(|(_, w)| w[0].1 - w[3].1 > 0.7)
            .map(|(i, _)| i);
        let mut clear = vec![true; heard.len()];
        for from in starts.chain([0, heard.len()]) {
            let to = (from + 3 + sees).min(heard.len());
            clear[from.saturating_sub(sees)..to].fill(false);
        }
        heard
            .windows(2)
            .zip(clear)
            .filter(|(w, clear)| *clear && (0.0..0.01).contains(&(w[1].1 - w[0].1)) && w[0].1 > 0.0)
            .map(|(w, _)| {
                let came_ns = 1e9 + f64::from(w[0].1) * loop_ns;
                (w[0].0 - came_ns).rem_euclid(loop_ns) / 1e6
            })
            .collect()
    }

    fn starved(&self) -> u64 {
        self.report.starved.load(Relaxed)
    }
}

fn worst(delays: &[f64], want: f64) -> f64 {
    assert!(
        delays.len() > 1000,
        "only {} frames were heard",
        delays.len()
    );
    delays.iter().map(|d| (d - want).abs()).fold(0.0, f64::max)
}

#[test]
fn sound_is_as_late_as_the_picture() {
    for (video, offset, want) in [
        (45.0, 0.0, 45.0),
        (45.0, 150.0, 195.0),
        (45.0, -10.0, 35.0),
        // Sooner is not possible.
        (13.0, 0.0, LEAST_MS),
        (45.0, -50.0, LEAST_MS),
        (0.0, 0.0, LEAST_MS),
    ] {
        let mut sim = Sim::new(0.0, RATE, number);
        sim.controls.set_delay_ms(video);
        sim.controls.set_offset_ms(offset);
        sim.run(300);
        sim.delays_ms();
        sim.run(1000);
        let worst = worst(&sim.delays_ms(), want);
        assert!(worst < 0.2, "{video} + {offset}: {worst} ms off");
        assert_eq!(sim.starved(), 0);
    }
}

#[test]
fn what_the_card_needs_itself_counts_as_well() {
    let mut sim = Sim::new(0.0, RATE, number);
    // Sound was in the card for 3 ms when it got its timestamp.
    sim.mixer.ends.in_latency_ns = 3 * MS as i64;
    sim.controls.set_delay_ms(45.0);
    sim.run(300);
    sim.delays_ms();
    sim.run(300);
    assert!(worst(&sim.delays_ms(), 42.0) < 0.2);
}

#[test]
fn it_stays_there_although_the_clocks_differ() {
    for (ppm, out_rate) in [
        (100.0, RATE),
        (-100.0, RATE),
        (100.0, 44_100.0),
        (-300.0, 96_000.0),
    ] {
        let mut sim = Sim::new(ppm, out_rate, number);
        sim.controls.set_delay_ms(40.0);
        let mut worst_ms = 0.0_f64;
        sim.run(300);
        sim.delays_ms();
        for _ in 0..60 {
            sim.run(1000);
            worst_ms = worst_ms.max(worst(&sim.delays_ms(), 40.0));
        }
        println!("{ppm} ppm to {out_rate}: {worst_ms} ms");
        assert!(worst_ms < 2.0, "{ppm} ppm to {out_rate}: {worst_ms} ms");
        assert_eq!(sim.starved(), 0);
    }
}

/// They drift through all positions between two frames, and that must not be heard.
#[test]
fn treble_does_not_fade_while_the_clocks_differ() {
    let treble = |i: u64| (i as f64 / 3.2 * std::f64::consts::TAU).sin() as f32 * 0.5;
    let mut sim = Sim::new(100.0, RATE, treble);
    sim.controls.set_delay_ms(40.0);
    sim.run(300);
    sim.heard.clear();
    sim.run(3000);
    let (mut least, mut most) = (f64::MAX, 0.0_f64);
    for part in sim.heard.as_chunks::<480>().0 {
        let loud = part.iter().map(|h| f64::from(h.1).powi(2)).sum();
        (least, most) = (least.min(loud), most.max(loud));
    }
    let change = 10.0 * (most / least).log10();
    println!("15 kHz: {change:.3} dB");
    assert!(change < 0.5, "{change} dB");
}

#[test]
fn delay_changes_without_a_click() {
    let mut sim = Sim::new(0.0, RATE, sine);
    sim.controls.set_delay_ms(28.0);
    sim.run(200);
    sim.heard.clear();
    // A sine at full volume never moves by more than this from one frame to the next.
    let steepest = 440.0 * std::f64::consts::TAU / RATE;
    for delay in [45.0, 28.0, 31.3, 190.0, 40.0] {
        sim.controls.set_delay_ms(delay);
        sim.run(200);
        let steps = sim
            .heard
            .windows(2)
            .map(|w| f64::from(w[1].1 - w[0].1).abs());
        let step = steps.fold(0.0, f64::max);
        // Mixing adds at most the whole range in the time that it takes.
        let most = steepest + std::f64::consts::PI / (FADE_S * RATE);
        assert!(step < most, "to {delay}: {step} of {most}");
        let loudest = sim.heard.iter().map(|h| h.1.abs()).fold(0.0, f32::max);
        assert!((0.99..=1.0).contains(&loudest), "{loudest}");
        sim.heard.clear();
    }
    assert_eq!(sim.starved(), 0);
}

#[test]
fn a_change_takes_20_ms() {
    let mut sim = Sim::new(0.0, RATE, number);
    sim.controls.set_delay_ms(30.0);
    sim.run(300);
    sim.delays_ms();
    sim.controls.set_delay_ms(45.0);
    sim.run(30);
    sim.delays_ms();
    sim.run(300);
    assert!(worst(&sim.delays_ms(), 45.0) < 0.2);
}

/// With the delays of a real stream of frames, spikes and changes of mode included.
#[test]
fn video_delay_spike_never_underruns() {
    let mut sim = Sim::new(100.0, RATE, number);
    let mut follower = DelayFollower::new();
    let mut at_ns = sim.now_ns;
    let mut video = |sim: &mut Sim, frames: usize, delay: &dyn Fn(usize) -> f32| {
        for i in 0..frames {
            at_ns += 16_666_667;
            if let Some(ms) = follower.add(delay(i), at_ns) {
                sim.controls.set_delay_ms(ms);
            }
            sim.run(16 + u64::from(i % 3 > 0));
        }
    };
    let jitter = |i: usize| [0.0, 1.5, 0.4, 0.9][i % 4];
    video(&mut sim, 60, &|i| 13.0 + jitter(i));
    sim.delays_ms();
    // Hitches of up to 100 ms: single, for a while, and for good.
    for spike in [30.0, 60.0, 99.0] {
        for frames in [1, 6, 20] {
            video(&mut sim, frames, &|i| 13.0 + spike + jitter(i));
            video(&mut sim, 60, &|i| 13.0 + jitter(i));
            let worst = worst(&sim.delays_ms(), LEAST_MS);
            assert!(
                worst < 2.0,
                "{frames} frames of {spike} ms moved the sound by {worst} ms"
            );
        }
    }
    for (mode, want) in [(112.0, 112.7), (38.0, 38.7), (13.0, LEAST_MS), (45.0, 45.7)] {
        video(&mut sim, 60, &|i| mode + jitter(i));
        sim.delays_ms();
        video(&mut sim, 120, &|i| mode + jitter(i));
        let worst = worst(&sim.delays_ms(), want);
        assert!(worst < 2.0, "at {mode} ms: {worst} ms off");
    }
    assert_eq!(sim.starved(), 0);
}

#[test]
fn when_the_card_falls_silent_so_does_the_speaker_without_a_click() {
    let mut sim = Sim::new(0.0, RATE, constant);
    sim.controls.set_delay_ms(40.0);
    sim.run(200);
    assert_eq!(sim.heard.last().unwrap().1, 0.5);
    sim.silent = true;
    sim.run(200);
    assert!(sim.heard.last().unwrap().1.abs() < 1e-3);
    assert_eq!(sim.starved(), 1);
    sim.silent = false;
    // The clock of the card went on, its numbers of frames did not.
    sim.run(300);
    assert!((sim.heard.last().unwrap().1 - 0.5).abs() < 1e-3);
    let steps = sim.heard.windows(2).map(|w| (w[1].1 - w[0].1).abs());
    assert!(steps.fold(0.0, f32::max) < 0.01);
}

#[test]
fn a_device_that_is_slower_than_it_says_gets_more_time() {
    let mut sim = Sim::new(0.0, RATE, number);
    // Far too little.
    sim.mixer.ends.least_ns = 17 * MS as i64;
    sim.run(5000);
    let starved = sim.starved();
    assert!(starved < 10, "{starved}");
    sim.delays_ms();
    sim.run(5000);
    assert_eq!(sim.starved(), starved);
    let delays = sim.delays_ms();
    assert!(worst(&delays, delays[0]) < 0.5);
    // Not much more than it needs either.
    assert!((22.0..30.0).contains(&delays[0]), "{}", delays[0]);
}

#[test]
fn volume_changes_smoothly() {
    let mut sim = Sim::new(0.0, RATE, constant);
    sim.run(200);
    sim.heard.clear();
    for (volume, want) in [(0.0, 0.0), (1.0, 0.5), (0.2, 0.1)] {
        sim.controls.set_volume(volume);
        sim.run(200);
        assert!((sim.heard.last().unwrap().1 - want).abs() < 1e-3);
    }
    let steps = sim.heard.windows(2).map(|w| (w[1].1 - w[0].1).abs());
    assert!(steps.fold(0.0, f32::max) < 0.01);
    // Really nothing, not just very little.
    sim.controls.set_volume(0.0);
    sim.run(500);
    assert_eq!(sim.heard.last().unwrap().1, 0.0);
}

/// Sound may be louder between two frames than at any of them. A speaker cannot play more than 1, but what the
/// volume brings below that is not to be cut.
#[test]
fn a_lower_volume_leaves_room_for_the_peaks_between_two_frames() {
    let full = |i: u64| if i % 4 < 2 { 1.0 } else { -1.0 };
    let mut sim = Sim::new(100.0, RATE, full);
    for (volume, want) in [(1.0, 1.0), (0.5, 0.5 * 2.0_f32.sqrt())] {
        sim.controls.set_volume(volume);
        sim.run(300);
        sim.heard.clear();
        sim.run(3000);
        let loudest = sim.heard.iter().map(|h| h.1.abs()).fold(0.0, f32::max);
        assert!((loudest - want).abs() < 0.01, "{loudest} at {volume}");
    }
}

/// From the shortest delay on.
fn delay_ms(sim: &Sim) -> f64 {
    f64::from(f32::from_bits(sim.report.delay_ms.load(Relaxed)))
}

/// In milliseconds since a full second.
fn in_second(ns: u64) -> u64 {
    ns / MS % 1000
}

#[test]
fn a_single_spike_costs_no_delay() {
    let mut sim = Sim::new(0.0, RATE, number);
    sim.run(5000);
    sim.late_ns = |ns| if in_second(ns) < 100 { 15e6 } else { 0.0 };
    sim.run(500);
    sim.late_ns = |_| 0.0;
    sim.run(500);
    assert_eq!(sim.starved(), 1);
    assert!(
        (delay_ms(&sim) - LEAST_MS).abs() < 0.01,
        "{}",
        delay_ms(&sim)
    );
    // Nor one every now and then.
    for _ in 0..3 {
        sim.run(40_000);
        sim.late_ns = |ns| if in_second(ns) < 100 { 15e6 } else { 0.0 };
        sim.run(1000);
        sim.late_ns = |_| 0.0;
        sim.run(500);
        assert!(
            (delay_ms(&sim) - LEAST_MS).abs() < 0.01,
            "{}",
            delay_ms(&sim)
        );
    }
}

#[test]
fn spikes_that_go_on_raise_the_delay_until_they_stop() {
    type Late = fn(u64) -> f64;
    let short: Late = |ns| if in_second(ns) < 20 { 8e6 } else { 0.0 };
    let long: Late = |ns| if in_second(ns) < 100 { 15e6 } else { 0.0 };
    for (name, late, most) in [
        ("8 ms for 20 ms", short, LEAST_MS + 9.0),
        ("15 ms for 100 ms", long, LEAST_MS + 16.0),
    ] {
        let mut sim = Sim::new(0.0, RATE, number);
        sim.run(5000);
        sim.late_ns = late;
        sim.run(5000);
        let (starved, delay) = (sim.starved(), delay_ms(&sim));
        println!("{name}: {starved} times, then {delay} ms");
        assert!((1..=3).contains(&starved), "{name}: {starved}");
        assert!(delay > LEAST_MS + 1.0 && delay < most, "{name}: {delay} ms");
        // It stays there while they go on, without trying again and again.
        sim.run(180_000);
        assert_eq!(sim.starved(), starved, "{name}");
        assert!(
            (delay_ms(&sim) - delay).abs() < 1.0,
            "{name}: {}",
            delay_ms(&sim)
        );
        // And returns within a clean minute, without a gap or a click.
        sim.late_ns = |_| 0.0;
        sim.run(60_000);
        assert!(
            (delay_ms(&sim) - LEAST_MS).abs() < 0.01,
            "{name}: {}",
            delay_ms(&sim)
        );
        assert_eq!(sim.starved(), starved, "{name}");
        // The next ones are met in the same way.
        sim.late_ns = late;
        sim.run(10_000);
        assert!(
            sim.starved() <= 2 * starved + 1,
            "{name}: {}",
            sim.starved()
        );
        assert!(
            (delay_ms(&sim) - delay).abs() < 1.5,
            "{name}: {}",
            delay_ms(&sim)
        );
    }
}

#[test]
fn a_card_that_stops_for_a_while_does_not_raise_the_delay() {
    let mut sim = Sim::new(0.0, RATE, number);
    for _ in 0..4 {
        sim.run(3000);
        sim.silent = true;
        sim.run(700);
        sim.silent = false;
    }
    sim.run(1000);
    assert!(
        (delay_ms(&sim) - LEAST_MS).abs() < 0.01,
        "{}",
        delay_ms(&sim)
    );
}

#[test]
fn nonsense_from_the_card_does_not_stay_nor_hurt() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e20, -1e20, 3.0] {
        let mut sim = Sim::new(0.0, RATE, constant);
        sim.run(300);
        sim.ring
            .write(sim.next_in_ns as u64, [[bad; 2]; 64].into_iter());
        sim.run(20);
        // The delay changes in the middle of it, too.
        sim.controls.set_delay_ms(60.0);
        sim.run(500);
        let all_fine = |(_, s): &(f64, f32)| s.is_finite() && s.abs() <= 1.0;
        assert!(sim.heard.iter().all(all_fine), "{bad}");
        assert!((sim.heard.last().unwrap().1 - 0.5).abs() < 1e-3, "{bad}");
    }
}

#[test]
fn it_fades_out_before_it_is_closed() {
    let mut sim = Sim::new(0.0, RATE, constant);
    sim.run(300);
    sim.heard.clear();
    assert!(!sim.mixer.closing.is_silent());
    sim.mixer.closing.begin();
    sim.run(30);
    assert!(sim.mixer.closing.is_silent());
    assert_eq!(sim.heard.last().unwrap().1, 0.0);
    let steps = sim.heard.windows(2).map(|w| (w[1].1 - w[0].1).abs());
    assert!(steps.fold(0.0, f32::max) < 0.01);
}
