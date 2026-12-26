#!/bin/bash
# Builds dist/Bye30FPS.dmg: open it, drag the app onto Applications, done.
#
# The app in it is signed without a name (see bundle.sh), so macOS stops it once on every other Mac, until the user
# allows it in System Settings, Privacy & Security. Only a paid Developer ID and Apple's notary would change that.
set -euo pipefail
cd "$(dirname "$0")/.."

name=Bye30FPS
volume=/Volumes/$name
if [[ -e "$volume" ]]; then
    echo "$volume is in use: eject it first" >&2
    exit 1
fi

IDENTITY=- bash scripts/bundle.sh "$@"

work=$(mktemp -d)
mounted=
finish() {
    if [[ -n "$mounted" ]]; then hdiutil detach -quiet "$volume" || true; fi
    rm -rf "$work"
}
trap finish EXIT

mkdir -p "$work/files/.background"
ditto "dist/$name.app" "$work/files/$name.app"
ln -s /Applications "$work/files/Applications"
# Drawn by scripts/dmg.swift.
cp assets/installer.tiff "$work/files/.background/background.tiff"

hdiutil create -quiet -srcfolder "$work/files" -volname "$name" -fs HFS+ -format UDRW "$work/raw.dmg"
hdiutil attach -quiet -nobrowse -noautoopen "$work/raw.dmg"
mounted=yes
swift scripts/dmg.swift arrange "$volume" "$name.app"
rm -rf "$volume/.fseventsd" "$volume/.Trashes"
sync
hdiutil detach -quiet "$volume"
mounted=

rm -f "dist/$name.dmg"
hdiutil convert -quiet "$work/raw.dmg" -format ULFO -o "dist/$name.dmg"
hdiutil verify -quiet "dist/$name.dmg"
echo "dist/$name.dmg, $(du -h "dist/$name.dmg" | cut -f1)"
