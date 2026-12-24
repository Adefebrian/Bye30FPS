Code and data adapted from other projects are listed in this file.

## GTAVI-FRAMEGEN-MACOS

- URL: https://github.com/Th3-W6rst/GTAVI-FRAMEGEN-MACOS
- Commit: 736128c
- License: MIT
- Adapted: the cadence detection approach (noise floor, margins, duplicate clustering, back-to-back rule) in
  `crates/core/src/cadence.rs`, several of its test series in `crates/core/tests/cadence.rs`, and four
  capture card recordings copied unchanged to `crates/core/tests/data/` (`game-30fps.txt`,
  `game-card-repeats.txt`, `game-slow.txt`, `menu-60fps.txt`).
- Also adapted: the test for dark flashes and the preference for `yuvs` over `420v` in
  `crates/media/src/modes.rs`, the 8 px luma grid in `crates/media/src/change.rs`, and holding the
  configuration lock while capturing in `crates/media/src/capture.rs`.

```text
MIT License

Copyright (c) 2026 Th3-W6rst

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## AMD FidelityFX Super Resolution 1

- URL: https://github.com/GPUOpen-Effects/FidelityFX-FSR
- License: MIT
- Adapted: the enlarging along edges (EASU) in `crates/media/shaders/enhance.metal`.

```text
Copyright (c) 2021 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```
