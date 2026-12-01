#!/usr/bin/env python3
"""Evaluate a `.lrdict` against Universal Dependencies treebanks.

Usage:
    python harness/eval_ru_dict.py --dict data/ru.lrdict --conllu vendor/ud
    python harness/eval_ru_dict.py --dict data/ru.lrdict.gz --conllu vendor/ud --out vendor/eval.json

The treebanks are not part of the repository. Download them into `vendor/ud`:

    for repo in UD_Russian-GSD UD_Russian-SynTagRus UD_Russian-PUD UD_Russian-Taiga; do
        curl -L https://codeload.github.com/UniversalDependencies/$repo/tar.gz/refs/heads/master |
            tar -xz --wildcards '*.conllu' --strip-components=1 -C vendor/ud
    done

Reads `.lrdict` v1 directly (the format is documented in `src/ru_dict.rs`) and
applies the same normalization as `rustrag` (`Normalizer::key`): NFC, lowercase,
`ё`→`е`, punctuation removed, spaces collapsed.

This script is a measurement harness; the product code path is the Rust reader.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import struct
import sys
import unicodedata

MAGIC = b"LRD1"

# `Normalizer::map_char` in key mode.
_DROP = set(",;:!?.[]{}()\"'\\/|*#@&^~`+=<>«»„“”‟‘’‚″′…")
_DASHES = {"\u2013": "-", "\u2014": "-", "\u2015": "-", "\u2212": "-"}


def key(text: str) -> str:
    out = []
    pending_space = False
    for c in unicodedata.normalize("NFC", text):
        if c in ("\t", "\n", "\r", "\u00a0"):
            c = " "
        if c in ("\u0451", "\u0401"):
            c = "\u0435"
        if c in _DASHES:
            c = "-"
        if c in _DROP:
            continue
        if c == " ":
            pending_space = bool(out)
            continue
        if pending_space:
            out.append(" ")
            pending_space = False
        out.extend(c.lower())
    return "".join(out)


class Dict:
    def __init__(self, path: str):
        if path.endswith(".gz"):
            with gzip.open(path, "rb") as f:
                data = f.read()
        else:
            with open(path, "rb") as f:
                data = f.read()
        if data[:4] != MAGIC:
            raise SystemExit(f"{path}: not a .lrdict file")
        _, self.count, lemma_count, block_count, arena_len = struct.unpack_from(
            "<IIIII", data, 4
        )
        cursor = 24
        self.offsets = struct.unpack_from(f"<{lemma_count + 1}I", data, cursor)
        cursor += 4 * (lemma_count + 1)
        self.arena_start = cursor
        cursor += arena_len
        self.index = []
        for _ in range(block_count):
            (n,) = struct.unpack_from("<H", data, cursor)
            cursor += 2
            first = data[cursor : cursor + n].decode("utf-8")
            cursor += n
            off, cnt = struct.unpack_from("<IH", data, cursor)
            cursor += 6
            self.index.append((first, off, cnt))
        self.data = data
        self.data_start = cursor

    def lemma_at(self, lemma_id: int) -> str:
        start = self.arena_start + self.offsets[lemma_id]
        end = self.arena_start + self.offsets[lemma_id + 1]
        return self.data[start:end].decode("utf-8")

    def lookup(self, word: str):
        target = key(word)
        if not target:
            return []
        lo, hi = 0, len(self.index)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.index[mid][0] <= target:
                lo = mid + 1
            else:
                hi = mid
        if lo == 0:
            return []
        _, offset, count = self.index[lo - 1]
        out = []
        # Front coding shares bytes, not characters: `а` and `б` share `D0`.
        target_bytes = target.encode("utf-8")
        previous = b""
        for _ in range(count):
            base = self.data_start + offset
            shared = self.data[base]
            suffix_len = self.data[base + 1]
            suffix = self.data[base + 2 : base + 2 + suffix_len]
            lemma_id, pos = struct.unpack_from("<IB", self.data, base + 2 + suffix_len)
            form = previous[:shared] + suffix
            if form > target_bytes:
                break
            if form == target_bytes:
                out.append((self.lemma_at(lemma_id), pos))
            previous = form
            offset = base + 2 + suffix_len + 5 - self.data_start
        return out


def read_conllu(path: str):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 4 or "-" in cols[0] or "." in cols[0]:
                continue
            form, lemma, upos = cols[1], cols[2], cols[3]
            if upos in ("PUNCT", "SYM", "X"):
                continue
            yield form, lemma, upos


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dict", required=True)
    ap.add_argument("--conllu", default="vendor/ud")
    ap.add_argument("--out")
    args = ap.parse_args()

    db = Dict(args.dict)
    print(f"{args.dict}: {db.count} entries, {len(db.offsets) - 1} lemmas")

    files = sorted(glob.glob(os.path.join(args.conllu, "*.conllu")))
    if not files:
        raise SystemExit(f"no .conllu files under {args.conllu}")

    report = {}
    for path in files:
        name = os.path.basename(path)
        total = covered = top1 = anycand = 0
        oov_top1 = oov_any = 0
        for form, lemma, _ in read_conllu(path):
            total += 1
            gold = key(lemma)
            got = db.lookup(form)
            texts = [t for t, _ in got]
            if texts:
                covered += 1
                if texts[0] == gold:
                    top1 += 1
                if gold in texts:
                    anycand += 1
            else:
                # Without a dictionary hit the product falls back to the suffix
                # guesser; report the ceiling it has to beat.
                if key(form) == gold:
                    oov_top1 += 1
                oov_any += 1
        entry = {
            "tokens": total,
            "coverage": covered / total if total else 0.0,
            "top1": top1 / covered if covered else 0.0,
            "any_candidate": anycand / covered if covered else 0.0,
            "oov_tokens": total - covered,
            "oov_identity": oov_top1 / (total - covered) if total > covered else 0.0,
        }
        report[name] = entry
        print(
            f"{name:52s} tokens={total:7d} cover={entry['coverage']:.4f} "
            f"top1={entry['top1']:.4f} any={entry['any_candidate']:.4f} "
            f"oov={entry['oov_tokens']:6d}"
        )

    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
            f.write("\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
