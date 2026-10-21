#!/bin/sh
# gofmt handles Go syntax; expand renders its standard output at width four.
set -eu
sample_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
find "$sample_dir/cmd" "$sample_dir/internal" -type f -name '*.go' -exec sh -eu -c '
    for source do
        "${GOFMT:-gofmt}" -w "$source"
        expand -t 4 "$source" > "$source.formatted"
        mv -- "$source.formatted" "$source"
    done
' sh {} +
