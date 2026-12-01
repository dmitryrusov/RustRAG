#!/usr/bin/env bash
# Line coverage for the offline test suite using the rustup llvm-tools.
#
# No cargo-llvm-cov: rebuild with `-C instrument-coverage`, run the tests,
# merge the profiles with llvm-profdata and report with llvm-cov. Everything
# lives under target/coverage.
#
#   rustup component add llvm-tools-preview
#   bash scripts/coverage.sh [cargo test args...]
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

sysroot="$(rustc --print sysroot)"
host="$(rustc -vV | sed -n 's/^host: //p')"
llvm="$sysroot/lib/rustlib/$host/bin"
profdata="$llvm/llvm-profdata"
cov="$llvm/llvm-cov"
for tool in "$profdata" "$cov"; do
  [ -x "$tool" ] || { echo "missing $tool; run: rustup component add llvm-tools-preview" >&2; exit 1; }
done

out="target/coverage"
rm -rf "$out"
mkdir -p "$out/raw"

export RUSTFLAGS="-C instrument-coverage"
export LLVM_PROFILE_FILE="$PWD/$out/raw/%p-%m.profraw"
export CARGO_TARGET_DIR="$PWD/$out/build"

echo "building the instrumented test binaries"
cargo test --offline --no-run --message-format=json "$@" \
  | sed -n 's/.*"executable":"\([^"]*\)".*/\1/p' \
  | sort -u > "$out/objects.txt"

echo "running the test suite"
cargo test --offline "$@"

mapfile -t profiles < <(find "$out/raw" -name '*.profraw')
[ "${#profiles[@]}" -gt 0 ] || { echo "no .profraw files" >&2; exit 1; }
"$profdata" merge -sparse "${profiles[@]}" -o "$out/rustrag.profdata"

mapfile -t objects < <(while read -r exe; do
  [ -n "$exe" ] && [ -x "$exe" ] && printf -- '-object=%s\n' "$exe"
done < "$out/objects.txt")
[ "${#objects[@]}" -gt 0 ] || { echo "no test executables" >&2; exit 1; }

"$cov" report "--instr-profile=$out/rustrag.profdata" \
  "--ignore-filename-regex=(\\.cargo/|/rustc/)" "${objects[@]}" > "$out/report.txt"

total="$(awk '/^TOTAL/ { line=$0 } END { print line }' "$out/report.txt")"
echo "report: $out/report.txt"
echo "$total"
line="$(awk '/^TOTAL/ { print $10 }' "$out/report.txt" | tail -n1)"
if [ -n "$line" ]; then
  echo "line coverage: ${line}%"
  echo "${line}" > "$out/line-coverage.txt"
fi
