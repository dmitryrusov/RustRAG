#!/usr/bin/env bash
# Build an RPM package with rpmbuild from a prebuilt release binary.
#
# Using a prebuilt binary keeps the spec independent of the target distribution's
# Rust toolchain (RHEL and Debian ship different versions and vendor policies).
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

version="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -n1)"
topdir="dist/rpmbuild"
target="${CARGO_TARGET_DIR:-target}"

cargo build --release --locked --features migrate-mongodb,migrate-parquet

rm -rf "$topdir"
mkdir -p "$topdir"/{BUILD,RPMS,SOURCES,SPECS,SRPMS}
install -m 0755 "$target/release/rustrag" "$topdir/SOURCES/rustrag"
strip --strip-all "$topdir/SOURCES/rustrag"
install -m 0644 data/ru.lrdict.gz "$topdir/SOURCES/ru.lrdict.gz"
install -m 0644 data/ru_context.tsv.gz "$topdir/SOURCES/ru_context.tsv.gz"
install -m 0644 data/ru_context_perceptron.tsv.gz \
    "$topdir/SOURCES/ru_context_perceptron.tsv.gz"
install -m 0644 data/README.md "$topdir/SOURCES/data-README.md"

rpmbuild -bb \
  --define "_topdir $root/$topdir" \
  --define "lr_version $version" \
  packaging/rustrag.spec

find "$topdir/RPMS" -name '*.rpm' -exec cp {} dist/ \;
ls -1 dist/*.rpm
