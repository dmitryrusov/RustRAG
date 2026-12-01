#!/usr/bin/env bash
# Profile-guided optimization with the rustup llvm-tools.
#
#   rustup component add llvm-tools-preview
#   bash scripts/pgo.sh [cargo test args...]
#
# Artifacts stay under target/pgo.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

sysroot="$(rustc --print sysroot)"
host="$(rustc -vV | sed -n 's/^host: //p')"
llvm="$sysroot/lib/rustlib/$host/bin"
profdata="$llvm/llvm-profdata"
[ -x "$profdata" ] || { echo "missing $profdata; run: rustup component add llvm-tools-preview" >&2; exit 1; }

out="target/pgo"
rm -rf "$out"
mkdir -p "$out/data"

export RUSTFLAGS="-Cprofile-generate=$PWD/$out/data"
export LLVM_PROFILE_FILE="$PWD/$out/data/%m.profraw"
export CARGO_TARGET_DIR="$PWD/$out/instrumented"

echo "building the instrumented training workload"
cargo test --offline "$@"

mapfile -t profiles < <(find "$out/data" -name '*.profraw')
[ "${#profiles[@]}" -gt 0 ] || { echo "no .profraw files" >&2; exit 1; }
"$profdata" merge -sparse "${profiles[@]}" -o "$out/merged.profdata"

echo "building the optimized binary"
# A lib-only profile has no data for main.rs; do not ask LLVM to warn per function.
export RUSTFLAGS="-Cprofile-use=$PWD/$out/merged.profdata"
export CARGO_TARGET_DIR="$PWD/$out/release"
cargo build --offline --release

binary="$out/release/release/rustrag"
[ -x "$binary" ] || binary="$out/release/rustrag"
[ -x "$binary" ] || { echo "cannot find the PGO binary" >&2; exit 1; }
"$binary" --version
ls -lh "$binary"
echo "profile: $out/merged.profdata"
