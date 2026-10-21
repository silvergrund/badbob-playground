#!/bin/sh
set -eu
cd "$(dirname "$0")"
playground_build_root=${PLAYGROUND_BUILD_ROOT:-"$PWD/.build"}
swift build --configuration release --scratch-path "$playground_build_root" -Xswiftc -warnings-as-errors
playground_bin_dir=$(swift build --configuration release --scratch-path "$playground_build_root" --show-bin-path)
playground_app="$playground_build_root/BadBob Playground.app"
mkdir -p "$playground_app/Contents/MacOS"
cp "$playground_bin_dir/BadBobPlayground" "$playground_app/Contents/MacOS/BadBobPlayground"
cp Info.plist "$playground_app/Contents/Info.plist"
codesign --force --sign - "$playground_app"
printf 'Built locally: %s\n' "$playground_app"
printf 'Open the app yourself, choose a model, then select Start camera.\n'
