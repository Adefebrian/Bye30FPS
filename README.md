<div align="center">

<img src="docs/images/icon.png" width="128" alt="Bye30FPS app icon">

# Bye30FPS

**Your PS5 on your Mac. 30 fps games at 60, live.**<br>
A native Mac app in Rust. It takes the picture from an HDMI capture card<br>and adds a generated frame between the real ones.

![Rust 1.99](https://img.shields.io/badge/Rust-1.99-CE422B?style=flat-square&logo=rust&logoColor=white)
![macOS 26 or later](https://img.shields.io/badge/macOS-26%2B-555555?style=flat-square)
![GPU: Metal](https://img.shields.io/badge/GPU-Metal-555555?style=flat-square)
![App size: 3.2 MB](https://img.shields.io/badge/app-3.2_MB-555555?style=flat-square)

<img src="docs/images/split-screen.jpg" width="100%" alt="The Bye30FPS window with GTA VI in split screen: the original at 30 fps on the left, the result at 60 fps on the right, the control bar below">

<sub>GTA VI on a PS5, split live with <kbd>B</kbd>: original on the left, Bye30FPS on the right.<br>The sharper look comes from the optional Upscale (<kbd>U</kbd>), not from the extra frames. Trial build of 24 December 2026:<br>the current one sharpens less, looks different, and its delay is higher than the 55 ms shown.</sub>

</div>

## See it move

<img src="docs/images/slow-motion.webp" width="100%" alt="Animation of the same GTA VI scene twice: 30 fps as recorded on the left, 60 fps with generated frames on the right">

<p align="center"><sub>Recorded GTA VI frames, about 7 times slower. On the right, a frame from Bye30FPS sits between each pair.<br>This is a clean stretch. Harder moments still show faults, see <a href="#not-there-yet">Not there yet</a>.</sub></p>

## What makes it different

- **It works on the picture, not the game.** Nothing is installed on the PS5.
- **It finds the real frame rate.** The card sends 60 frames a second even when the game draws 30. Bye30FPS tells new frames from noisy repeats.
- **It protects the HUD.** Text and icons that stand still are taken out before a frame is generated, then put back from the real ones.
- **It knows when to stop.** Scene cuts and 60 fps menus show real frames only, and a real frame never waits for a late generated one.
- **You can check it live.** <kbd>B</kbd> puts the original next to the result while you play.

Apple's VideoToolbox makes the raw in-between frame. Bye30FPS decides when to ask for one, restores fine detail with its own shaders, and times every frame.

## Pick your game, play

<p align="center"><img src="docs/images/settings.png" width="560" alt="The settings of Bye30FPS: six presets for types of game, and below them mode, resolution, AI upscale, volume and statistics"></p>

Six presets, each for a type of game. The card says what you get before you click it, worked out from your capture card and your screen. Everything else is folded away under **Lanjutan** (Advanced).

| Preset | What it does with a 1080p, 2K and 4K card |
| :--- | :--- |
| GTA VI & open world, RPG & story | 4K, 30 fps shown at 60 |
| Racing | 1080p enlarged by AI, 30 fps shown at 60 |
| Sports | 4K, up to 60 fps, no added frames |
| Shooter | 1080p, up to 120 fps, no added frames |
| Fighting | 1080p, up to 60 fps, no added frames |

## Built in Rust

**72,000 lines of Rust, tests included. A 2.4 MB binary.**

- **From the window to the GPU.** AppKit, Metal, AVFoundation, CoreAudio and VideoToolbox, called directly through [`objc2`](https://github.com/madsmtm/objc2). No Swift, JavaScript or web view in the app. Only the shaders are written in Metal.
- **A core without `unsafe`.** Frame rate detection, pacing and settings live in a crate that forbids it and has no dependencies.
- **About 55% of one CPU core** while it doubles GTA VI at 1080p60 on an M4 Pro.

## One of these frames was never in the game

| A | B |
| :---: | :---: |
| <img src="docs/images/frame-a.jpg" alt="Frame A: a motorcyclist passes a truck on a sunny street in GTA VI"> | <img src="docs/images/frame-b.jpg" alt="Frame B: the same motorcyclist, truck and street at the same moment"> |

<details>
<summary><b>Which one is real?</b></summary>
<br>

B. It was held back, and A was made from the frames before and after it. The overhead wires and the rider's hair give A away.

</details>

The same test on 12 held-back frames from three GTA VI driving scenes:

| In place of the missing frame | Closeness to the real one |
| :--- | ---: |
| **Bye30FPS** | **32.1 dB** |
| Blend of the two neighbours | 28.3 dB |
| Repeat of the frame before | 25.4 dB |

<sub>Mean PSNR of brightness at 1080p, higher is better. The neighbours are 66 ms apart, twice the gap of normal play. The weakest of the three scenes, a fast turn, scores 23 to 25 dB.</sub>

## Install

1. Download **[Bye30FPS.dmg](https://github.com/Adefebrian/Bye30FPS/releases/latest/download/Bye30FPS.dmg)** and open it.
2. Drag Bye30FPS onto Applications.
3. Start it. The first time, macOS stops it, because the app is not notarized by Apple. Open System Settings, Privacy & Security, and click **Open Anyway**.

You need an Apple silicon Mac with macOS 26 or later and an HDMI capture card. On the PS5, turn off HDCP, the copy protection that blocks capture. macOS asks for the camera and the microphone, because it sees a capture card as both. The interface is in Indonesian.

No card? Quit the app and try the built-in test scene:

```sh
/Applications/Bye30FPS.app/Contents/MacOS/Bye30FPS --demo 30 --mode smooth
```

<details>
<summary>Build it yourself</summary>

With a current Rust (built with 1.99) and Xcode's command line tools:

```sh
bash scripts/bundle.sh   # dist/Bye30FPS.app
bash scripts/dmg.sh      # dist/Bye30FPS.dmg
```

</details>

| Key | | Key | |
| :---: | :--- | :---: | :--- |
| <kbd>G</kbd> | Smooth (30 to 60 fps) / Direct (least delay) | <kbd>F</kbd> | Fullscreen |
| <kbd>B</kbd> | Compare with the original | <kbd>I</kbd> | Statistics |
| <kbd>U</kbd> | Upscale: off, fast, AI | <kbd>H</kbd> | Hide the controls |
| <kbd>T</kbd> | Output 60 / 120 | <kbd>⌘</kbd> <kbd>,</kbd> | Settings |

## Not there yet

The figures here and above were measured with the first version, of 25 December 2026. This one has not been measured on a console yet.

- **Fast turns and sudden light** still leave visible faults in generated frames.
- **Not every frame is ready in time.** In 22 minutes of GTA VI, 9% of the planned ones were left out.
- **Smooth costs delay.** At 1080p60 a picture reaches the screen about 95 ms after the card's time stamp. Direct, which adds no frames, took about 40 ms in an earlier build.
- **30 fps becomes 60, not 120,** whatever <kbd>T</kbd> says.
- **AI upscale needs a 1080p signal to work with frame generation.** It enlarges the picture to the size of the window, so a 4K signal has nothing to gain.
- **Tested on one setup:** an M4 Pro and a Hagibis UHC08. Other USB video (UVC) cards should work, but are untested.

---

<sub>Frame rate detection and parts of the capture code adapted from [GTAVI-FRAMEGEN-MACOS](https://github.com/Th3-W6rst/GTAVI-FRAMEGEN-MACOS) (MIT). The AI upscale network is our own. It learned from pictures made with [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) (BSD 3-Clause), none of which ships. Notices: [THIRD_PARTY.md](THIRD_PARTY.md). GTA VI pictures belong to Rockstar Games. Not affiliated with Sony, Rockstar Games or Apple.</sub>
