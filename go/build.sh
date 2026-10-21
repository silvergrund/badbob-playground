#!/bin/sh
# Build the original reference; keep caches/output on a volume of your choice.
set -eu

sample_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
output=${1:-"$sample_dir/build/badbob-camera"}
case "$output" in
    /*) ;;
    *) output="$PWD/$output" ;;
esac
tags=gocv_specific_modules,gocv_dnn,gocv_imgproc,gocv_imgcodecs,gocv_videoio
if [ "${CUSTOM_OPENCV:-0}" = 1 ]; then
    tags=customenv,$tags
fi
mkdir -p -- "$(dirname -- "$output")"

if [ "$(uname -s)" = Darwin ]; then
    # An embedded usage description is required by macOS camera permission APIs.
    # Pass it to the external linker, rather than disabling cgo flag validation.
    # Go does not track files named only in linker flags. A fresh input path
    # forces relinking after plist edits while retaining compiled package caches.
    plist=$(mktemp "$(dirname -- "$output")/.badbob-camera.Info.XXXXXX")
    trap 'rm -f -- "$plist"' EXIT
    cp -- "$sample_dir/Info.plist" "$plist"
    # Both Go's build flag list and the external linker flag list need quoting.
    linker_flags="-extldflags '\"-Wl,-sectcreate,__TEXT,__info_plist,$plist\"'"
    "${GO:-go}" -C "$sample_dir" build -tags "$tags" -ldflags "$linker_flags" -o "$output" ./cmd/badbob-camera
    exit 0
fi

exec "${GO:-go}" -C "$sample_dir" build -tags "$tags" -o "$output" ./cmd/badbob-camera
