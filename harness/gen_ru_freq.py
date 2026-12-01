#!/usr/bin/env python3
"""Build a homonym-frequency TSV from Universal Dependencies train sets.

The output is fed to `rustrag dict build --freq`. Counts are only used to order
lemmas of the same surface form, never to drop entries.

Usage:
    python harness/gen_ru_freq.py --conllu vendor/ud --out vendor/ru_freq.tsv
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_ru_dict import key, read_conllu  # noqa: E402

HEADER = """\
# Homonym frequencies for `rustrag dict build --freq`.
# Source: Universal Dependencies train splits (CC BY-SA 4.0).
# form<TAB>lemma<TAB>count, normalized like Normalizer::key.
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conllu", default="vendor/ud")
    ap.add_argument("--out", default="vendor/ru_freq.tsv")
    args = ap.parse_args()

    counts: Counter[tuple[str, str]] = Counter()
    files = [
        path
        for path in sorted(glob.glob(os.path.join(args.conllu, "*.conllu")))
        if "train" in os.path.basename(path)
    ]
    if not files:
        raise SystemExit(f"no train .conllu files under {args.conllu}")
    for path in files:
        for form, lemma, _ in read_conllu(path):
            form_key, lemma_key = key(form), key(lemma)
            if not form_key or not lemma_key:
                continue
            counts[(form_key, lemma_key)] += 1

    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(HEADER)
        for (form, lemma), count in sorted(counts.items()):
            f.write(f"{form}\t{lemma}\t{count}\n")
    print(f"{args.out}: {len(counts)} pairs from {len(files)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
