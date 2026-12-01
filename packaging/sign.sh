#!/usr/bin/env bash
# Write dist/SHA256SUMS and, when a key is configured, its detached signature.
#
# The key is never read from a tracked file: set GPG_KEY_ID (or RUSTRAG_GPG_KEY)
# to a key id/fingerprint available in the local GPG keyring. With no key the
# checksums are still written, so an unsigned build remains verifiable; set
# RUSTRAG_REQUIRE_SIGNING=1 on a release build to make a missing key an error.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root/dist"

key="${GPG_KEY_ID:-${RUSTRAG_GPG_KEY:-}}"
shopt -s nullglob
files=(*.deb *.rpm *.zip)
if [ "${#files[@]}" -eq 0 ]; then
  echo "no packages in dist/" >&2
  exit 1
fi

sha256sum "${files[@]}" > SHA256SUMS
echo "wrote dist/SHA256SUMS (${#files[@]} files)"

if [ -z "$key" ]; then
  if [ "${RUSTRAG_REQUIRE_SIGNING:-0}" = "1" ]; then
    echo "RUSTRAG_REQUIRE_SIGNING=1 but GPG_KEY_ID is not set" >&2
    exit 1
  fi
  echo "GPG_KEY_ID is not set; skipping the detached signature"
  exit 0
fi

gpg --batch --yes --armor --local-user "$key" \
    --detach-sign --output SHA256SUMS.asc SHA256SUMS
gpg --verify SHA256SUMS.asc SHA256SUMS
echo "signed dist/SHA256SUMS.asc"
