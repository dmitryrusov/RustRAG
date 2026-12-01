#!/usr/bin/env python3
"""Pack a built reference WebUI into one deterministic gzip bundle.

The bundle is embedded into the `rustrag` binary, so the server ships a single
artifact. Format (all integers little-endian):

    b"SDWEB1\\n"
    u32 file_count
    repeat file_count:
        u32 path_len, path (UTF-8, `/` separators)
        u32 data_len, data

Usage: python harness/gen_webui_bundle.py <dist-dir> <out.gz>
"""
import gzip
import io
import os
import struct
import sys


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    root, out = sys.argv[1], sys.argv[2]
    files = []
    for directory, _, names in os.walk(root):
        for name in names:
            full = os.path.join(directory, name)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            files.append(rel)
    files.sort()

    body = io.BytesIO()
    body.write(b"SDWEB1\n")
    body.write(struct.pack("<I", len(files)))
    for rel in files:
        full = os.path.join(root, rel)
        with open(full, "rb") as handle:
            data = handle.read()
        encoded = rel.encode("utf-8")
        body.write(struct.pack("<I", len(encoded)))
        body.write(encoded)
        body.write(struct.pack("<I", len(data)))
        body.write(data)

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
            gz.write(body.getvalue())
    print(f"{len(files)} files -> {out} ({os.path.getsize(out)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
