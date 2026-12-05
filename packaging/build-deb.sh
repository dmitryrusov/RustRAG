#!/usr/bin/env bash
# Build a Debian package for the current host architecture.
#
# Produces dist/rustrag_<version>_<arch>.deb containing a single binary at
# /usr/bin/rustrag and the README. No daemon, no config files: the tool is
# CLI-first, so the package is deliberately minimal.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

version="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -n1)"
arch="$(dpkg --print-architecture)"
target="${CARGO_TARGET_DIR:-target}"
stage="dist/deb"
pkgdir="$stage/rustrag_${version}_${arch}"

cargo build --release --locked --features migrate-mongodb,migrate-parquet
rm -rf "$pkgdir"
mkdir -p "$pkgdir/DEBIAN" "$pkgdir/usr/bin" "$pkgdir/usr/share/doc/rustrag" \
         "$pkgdir/usr/share/rustrag"

install -m 0755 "$target/release/rustrag" "$pkgdir/usr/bin/rustrag"
strip --strip-all "$pkgdir/usr/bin/rustrag"
install -m 0644 data/ru.lrdict.gz "$pkgdir/usr/share/rustrag/ru.lrdict.gz"
install -m 0644 data/ru_context.tsv.gz "$pkgdir/usr/share/rustrag/ru_context.tsv.gz"
install -m 0644 data/ru_context_perceptron.tsv.gz \
    "$pkgdir/usr/share/rustrag/ru_context_perceptron.tsv.gz"
install -m 0644 README.md "$pkgdir/usr/share/doc/rustrag/README.md"
install -m 0644 data/README.md "$pkgdir/usr/share/doc/rustrag/data.md"
gzip -9n -c README.md > "$pkgdir/usr/share/doc/rustrag/README.md.gz"
install -m 0644 LICENSE "$pkgdir/usr/share/doc/rustrag/copyright"

installed_size="$(du -sk "$pkgdir/usr" | cut -f1)"
cat > "$pkgdir/DEBIAN/control" <<EOF
Package: rustrag
Version: ${version}
Section: utils
Priority: optional
Architecture: ${arch}
Installed-Size: ${installed_size}
Maintainer: rusovda <rusovda@gmail.com>
Description: RustRAG text core in Safe Rust
 Chunking, tokenizing and sentence segmentation, with BM25, citation checks,
 file/PostgreSQL workspace storage, optional Qdrant vectors and a Neo4j graph,
 a REST API with the bundled WebUI, and migration from supported source
 stores and GraphRAG.
 One CLI binary with subcommands: index, query, serve, workspace, migrate,
 dict, chunk, jobs, tokenize, segment, normalize, bench.
EOF

dpkg-deb --root-owner-group --build "$pkgdir" "dist/rustrag_${version}_${arch}.deb"
echo "built dist/rustrag_${version}_${arch}.deb"
