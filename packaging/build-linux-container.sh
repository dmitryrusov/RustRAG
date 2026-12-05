#!/usr/bin/env bash
# Build and smoke-test the Linux .deb and .rpm in disposable containers.
#
# The build container is Debian bookworm (the same libc as the packages target),
# installs a pinned Rust toolchain and packaging tools, and builds offline from
# the host cargo registry. Packages are then installed into clean Debian and
# Fedora containers and asked for their version.
#
# Requirements: Docker, a populated cargo registry (CARGO_HOME or ~/.cargo),
# network access for the toolchain and the two base images. Runs from Linux,
# WSL or Git Bash; paths are converted for Docker Desktop.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

version="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -n1)"
cargo_home="${CARGO_HOME:-$HOME/.cargo}"
if [ ! -d "$cargo_home/registry" ]; then
  # WSL/Git Bash: the Windows toolchain lives in a PATH entry like
  # /mnt/c/Users/<user>/.cargo/bin or /c/Users/<user>/.cargo/bin.
  cargo_bin="$(printf '%s' "$PATH" | tr ':' '\n' | grep -F '/.cargo/bin' | head -n1 || true)"
  if [ -n "$cargo_bin" ] && [ -d "$(dirname "$cargo_bin")/registry" ]; then
    cargo_home="$(dirname "$cargo_bin")"
  fi
fi
if [ ! -d "$cargo_home/registry" ]; then
  echo "cargo registry not found; set CARGO_HOME or build once on the host" >&2
  exit 1
fi

# Docker Desktop expects Windows paths when the CLI runs from WSL/Git Bash.
to_host_path() {
  if command -v wslpath >/dev/null 2>&1; then
    wslpath -w "$1"
  elif command -v cygpath >/dev/null 2>&1; then
    cygpath -w "$1"
  else
    printf '%s' "$1"
  fi
}

mkdir -p dist
src="$(to_host_path "$root")"
registry="$(to_host_path "$cargo_home/registry")"

docker run --rm --name rustrag-linux-build \
  -v "$src:/src" \
  -v "$registry:/root/.cargo/registry" \
  -w /src \
  -e CARGO_TARGET_DIR=/tmp/target \
  -e CARGO_NET_OFFLINE=true \
  debian:bookworm-slim bash -lc '
    set -euo pipefail
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
      curl build-essential pkg-config dpkg-dev rpm >/dev/null
    curl --proto "=https" --tlsv1.2 -sSf https://sh.rustup.rs \
      | sh -s -- -y --profile minimal --default-toolchain 1.99.1 >/dev/null
    . /root/.cargo/env
    cargo build --offline --release --locked --features migrate-mongodb,migrate-parquet
    packaging/build-deb.sh
    packaging/build-rpm.sh
  '

deb="$(ls -1 dist/rustrag_"${version}"_*.deb | head -n1)"
rpm="$(ls -1 dist/rustrag-"${version}"-*.rpm | head -n1)"
echo "built $deb and $rpm"

dist="$(to_host_path "$root/dist")"
docker run --rm -v "$dist:/dist:ro" debian:bookworm-slim \
  bash -lc "dpkg -i /dist/$(basename "$deb") >/dev/null && rustrag --version \
    && rustrag lemma документами | grep -q 'документ'"
# The packages are unsigned, so `rpm -i` needs `--nosignature` on newer Fedora.
docker run --rm -v "$dist:/dist:ro" fedora:latest \
  bash -lc "rpm -i --nosignature /dist/$(basename "$rpm") && rustrag --version \
    && rustrag lemma документами | grep -q 'документ'"
