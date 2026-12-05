#!/usr/bin/env bash
# Cross-compile for Windows x64 and produce a portable zip.
#
# Requires the mingw-w64 target: rustup target add x86_64-pc-windows-gnu, and a
# mingw linker on PATH. Falls back to a native build when run on Windows.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

version="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -n1)"
target="${TARGET:-x86_64-pc-windows-gnu}"
stage="dist/windows"

rustup target add "$target" >/dev/null 2>&1 || true
cargo build --release --locked --features migrate-mongodb,migrate-parquet --target "$target"

rm -rf "$stage"
mkdir -p "$stage/data"
install -m 0755 "target/$target/release/rustrag.exe" "$stage/rustrag.exe"
install -m 0644 README.md LICENSE "$stage/"
install -m 0644 data/README.md "$stage/data/README.md"
install -m 0644 data/ru.lrdict.gz "$stage/data/ru.lrdict.gz"
install -m 0644 data/ru_context.tsv.gz "$stage/data/ru_context.tsv.gz"
install -m 0644 data/ru_context_perceptron.tsv.gz \
    "$stage/data/ru_context_perceptron.tsv.gz"

( cd dist && zip -9 -r "rustrag_${version}_windows_x64.zip" windows >/dev/null )
echo "built dist/rustrag_${version}_windows_x64.zip"
