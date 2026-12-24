//! Measurements of each stage, from the command line.

mod capture;
mod framegen;
mod games;
mod recorded;

use std::process::ExitCode;

use b30_media::{Gpu, MediaError};

const USAGE: &str = "usage: b30-bench <command>

commands:
  gpu         print the GPU name and the shader compile time
  framegen    time our own frame generation on a moving scene; `recorded` times Apple's
      --size WxH                         default 2560x1440
      --factor 2|3|4                     output frames per game frame, at 120 fps; default 2
      --quality hemat|seimbang|tinggi    default seimbang
      --mode burst|paced|both            back to back, or at game speed; default both
  games       compare settings of our own frame generation on scenes that move like types of games, see the presets
      pictures [TEXT]                    against the true frame; only scenes with TEXT in their name
      hard-hud [TEXT]                    the same with text that has no soft edges and no shadow
      times [TEXT]                       until the first generated frame, at game speed
  recorded    make images between frames of a real game: how close they are to a left-out one, and times
      FOLDER                             frames as real-MICROSECONDS-...-WxH.nv12
      --images 1..7                      per pair, for the times; default 3
      --engine apple|carry|own           default the one that the app uses; carry: only the motion is Apple's
      --way conversion|quick             one of Apple's engines, default conversion
      --fps 30|60                        how quickly the frames follow each other, for the times; default 30
      --out FOLDER                       also save the images there
  change      time the change measurement of the capture callback, at 2560x1440 and 3840x2160
  modes       list external video devices and their modes
  capture     open a device and measure what arrives
      --seconds N                        default 10
      --device TEXT                      part of its name or ID; default the first capture card
      --mode MODE                        as `modes` prints it; default the best one on paper
      --hz 60|120                        rate of the signal, if not that of the mode
      --raw yes                          also print every frame: change, RMS levels, new or duplicate
  probe       try modes for two seconds each and compare them
      --device TEXT                      as above
      --mode MODE                        instead of the candidates of Auto; repeatable
  watch       keep a source running and print what happens, to test unplugging
      --seconds N, --device TEXT, --mode MODE    as above; the default mode is found by trying";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["gpu"] => gpu(),
        ["change"] => capture::change(),
        ["games", "pictures", ref only @ ..] => games::pictures(&only.join(" "), true),
        ["games", "hard-hud", ref only @ ..] => games::pictures(&only.join(" "), false),
        ["games", "times", ref only @ ..] => games::times(&only.join(" ")),
        ["modes"] => capture::modes(),
        [command @ ("capture" | "probe" | "watch"), ref options @ ..] => {
            match capture::Options::parse(options) {
                Ok(options) if command == "capture" => capture::capture(&options),
                Ok(options) if command == "probe" => capture::probe(&options),
                Ok(options) => capture::watch(&options),
                Err(message) => {
                    eprintln!("{message}\n\n{USAGE}");
                    return ExitCode::from(2);
                }
            }
        }
        ["recorded", ref options @ ..] => match recorded::Options::parse(options) {
            Ok(options) => recorded::run(&options),
            Err(message) => {
                eprintln!("{message}\n\n{USAGE}");
                return ExitCode::from(2);
            }
        },
        ["framegen", ref options @ ..] => match framegen::Options::parse(options) {
            Ok(options) => framegen::run(&options),
            Err(message) => {
                eprintln!("{message}\n\n{USAGE}");
                return ExitCode::from(2);
            }
        },
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn gpu() -> Result<(), MediaError> {
    let gpu = Gpu::new()?;
    println!("GPU: {}", gpu.name());
    println!(
        "Shader compile: {:.1} ms",
        gpu.compile_time().as_secs_f64() * 1000.0
    );
    Ok(())
}
