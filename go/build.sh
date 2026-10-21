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
    exec "${GO:-go}" -C "$sample_dir" build -tags "$tags" -ldflags "-extldflags=-Wl,-sectcreate,__TEXT,__info_plist,$sample_dir/Info.plist" -o "$output" .
fi

exec "${GO:-go}" -C "$sample_dir" build -tags "$tags" -o "$output" .
