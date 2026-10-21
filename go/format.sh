#!/bin/sh
# gofmt handles Go syntax; expand renders its standard output at width four.
set -eu
sample_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
for source in "$sample_dir"/*.go; do
    "${GOFMT:-gofmt}" "$source" | expand -t 4 > "$source.formatted"
    mv -- "$source.formatted" "$source"
done
