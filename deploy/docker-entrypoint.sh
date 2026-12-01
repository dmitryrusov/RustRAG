#!/bin/sh
# Create the default workspace once, then run the binary unchanged.
#
# `serve` is started against the default workspace so that the WebUI-compatible
# endpoints (`/documents/*`, `/query`, `/graph/*`) work without a workspace
# header. Every other workspace under RUSTRAG_DATA_DIR stays reachable through
# the scoped `/workspaces/{name}` API.
set -eu

data="${RUSTRAG_DATA_DIR:-/data/workspaces}"
name="${RUSTRAG_DEFAULT_WORKSPACE:-docs}"

if [ "$#" -eq 0 ]; then
    set -- serve
fi

if [ "$1" = "serve" ]; then
    shift
    mkdir -p "$data"
    rustrag workspace create --root "$data" --name "$name" >/dev/null 2>&1 || true
    set -- serve --workspace "$data/$name" "$@"
fi

exec rustrag "$@"
