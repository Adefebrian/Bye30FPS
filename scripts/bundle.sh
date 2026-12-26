#!/bin/bash
# Builds dist/Bye30FPS.app and signs it. With the same identity every time, macOS keeps the camera permission
# from one build to the next.
set -euo pipefail
cd "$(dirname "$0")/.."

app=dist/Bye30FPS.app
export MACOSX_DEPLOYMENT_TARGET=26.0
# Without this the paths of this Mac, with the name of its user, are in every copy of the app.
export RUSTFLAGS="--remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo --remap-path-prefix=$PWD=/bye30fps"
# With arguments for cargo, such as `--features measure` for --record and --act.
cargo build --release -p b30-app "$@"

rm -rf "$app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
cp assets/Info.plist "$app/Contents/Info.plist"
# Drawn by scripts/icon.swift.
cp assets/AppIcon.icns "$app/Contents/Resources/AppIcon.icns"
cp target/release/Bye30FPS "$app/Contents/MacOS/Bye30FPS"

# Signs with $1. The keychain may ask on the screen for permission to use the key: that is for the user to
# answer, so do not wait for it for long.
sign() {
    codesign --force --timestamp=none --sign "$1" "$app" >/dev/null 2>&1 &
    local job=$!
    for _ in $(seq 100); do
        if ! kill -0 "$job" 2>/dev/null; then
            wait "$job"
            return
        fi
        sleep 0.2
    done
    kill "$job" 2>/dev/null || true
    wait "$job" 2>/dev/null || true
    return 1
}

# IDENTITY=- signs without a name. A certificate carries the name and the e-mail address of its owner.
identity=${IDENTITY:-$(security find-identity -v -p codesigning | awk '$1 == "1)" { print $2 }')}
if [[ "$identity" == - ]]; then
    sign -
    echo "signed without a name"
elif [[ -n "$identity" ]] && sign "$identity"; then
    echo "signed with the first identity in the keychain"
else
    sign -
    echo "signed ad hoc: macOS asks for the camera again after every build"
fi
codesign --verify --strict "$app"
echo "$app, $(du -sh "$app" | cut -f1)"
