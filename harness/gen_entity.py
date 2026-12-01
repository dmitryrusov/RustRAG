#!/usr/bin/env python3
"""Golden vectors for the entity-name normalization contract.

Expected values come from the real ``normalize_extracted_info`` extracted by
``pyref.Legacy``. The corpus is built from fragments rather than single
characters so that tags, quote pairs, CJK spacing and numeric filters are
exercised together.

One known difference is out of scope here: ``normalize_entity_name`` upstream
also runs ``sanitize_text_for_encoding`` (HTML unescaping, surrogate and
control-character removal), which is not ported. These vectors therefore
compare against ``normalize_extracted_info`` directly and avoid HTML entities.

Run after changing the corpus::

    python harness/gen_entity.py --out tests/golden --count 300
"""

from __future__ import annotations

import json
from pathlib import Path

from gen_golden import Rng

SEED = 0xE171_2026_1129

FRAGMENTS = [
    "Москва",
    "москвы",
    "ООО",
    "«Ромашка»",
    "Иванов И. И.",
    "Москва—столица",
    "ёлка",
    "Acme",
    "Corp",
    "Apple",
    "<br>",
    "<br/>",
    "<br />",
    "<BR >",
    "<p>",
    "</p>",
    "<P />",
    "</br>",
    "苹果",
    "公司",
    "知识图谱",
    "ＡＢＣ",
    "１２３",
    "－",
    "＋",
    "／",
    "＊",
    "（",
    "）",
    "—",
    "　",
    '"',
    "'",
    "“",
    "”",
    "‘",
    "’",
    "《",
    "》",
    " ",
    "  ",
    "\t",
    "\n",
    "\r\n",
    "\v",
    "\f",
    "\u0085",
    "\u2028",
    "\u2029",
    "\u00a0",
    "\u202f",
    ".",
    "4",
    "42",
    "4.2",
    "4.2.1",
    "4.2.10",
    "🙂",
    "\u200b",
    "-",
    "_",
    "@",
]

CJK_ONLY = ["苹果", "公司", "知识图谱", "数据", "系统"]

HTML_FRAGMENTS = [
    "&amp;", "&amp", "&lt;", "&gt;", "&quot;", "&apos;", "&nbsp;", "&laquo;",
    "&raquo;", "&notit;", "&not", "&copy", "&COPY;", "&#65;", "&#x42;", "&#1040;",
    "&#x411;", "&#128;", "&#xD800;", "&#1114112;", "&#1;", "&#;", "&#x;", "&bogus;",
    "&amp;amp;", "&abcdefghijklmnopqrstuvwxyz0123456789;", "&", "a", "Москва", "苹果",
    " ", "&;#", "&lt", "&gt", "&quot", "&#x1F600;", "&#x20AC;",
]

SANITIZE_FRAGMENTS = [
    "&amp;", "&#0;", "\x00", "\x07", "\x0b", "\x0c", "\x1f", "\x7f", "\ufffe",
    "\uffff", "a", "Москва", "苹果", " ", "\n", "\t", "\u00a0", "&lt;", "&#x41;",
]


def make_text(rng: Rng) -> str:
    if rng.randint(0, 9) == 0:
        # Random CJK/Latin mix with spaces, to stress the spacing rules.
        parts = [rng.pick(CJK_ONLY + ["Apple", "data", "123"]) for _ in range(rng.randint(2, 5))]
        return rng.pick([" ", "", "\u00a0"]).join(parts)
    return "".join(rng.pick(FRAGMENTS) for _ in range(rng.randint(0, 6)))


OPTION_COMBOS = [
    (True, False, True),
    (True, False, False),
    (False, False, True),
    (False, True, True),
    (True, True, True),
    (True, True, False),
]

# Hand-picked cases for the paths a random fragment mix can miss: tag edge
# forms, quote nesting, narrow non-breaking space next to digits, numeric
# filters at their boundaries, and every line-break spelling.
CURATED = [
    "<p>",
    "</p >",
    "<p/ >",
    "<b>bold</b>",
    "<br/>x",
    "ＡＢＣ－１２３",
    "Ａ！",
    "“\"a\"”",
    "《书》",
    "《书《》》",
    "'a'",
    "'a'b'",
    "苹果\n公司",
    "Apple\u00a0苹果",
    "Иванов\u202fИ.",
    "5\u202f5",
    "\u202f5",
    "4.2.1",
    "4.2.10",
    "123",
    "12.3",
    "12.3.4.5",
    "  a  b  ",
    "a\r\nb",
    "a\vb\fc",
    "a\u0085b\u2028c\u2029d",
    "Ａｐｐｌｅ 苹果",
    "\u3000a\u3000b",
    "\u2014lead",
    "x“y”z",
    "x\"苹果\"y",
    "苹果\"x\"",
    "",
    " ",
    "\u00a0",
    "a\u200bb",
    "ООО «Ромашка»",
    "ООО\t«Ромашка»",
    "<P>a</P>",
    "<p />",
    "  42  ",
    "a-b_c@d",
]


def generate(legacy, out_dir: Path, count: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = Rng(SEED)
    rows = []
    with (out_dir / "entity.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for index in range(count):
            remove_inner, multiline, final_pass = (
                OPTION_COMBOS[index % len(OPTION_COMBOS)]
                if index < len(OPTION_COMBOS) * 4
                else rng.pick(OPTION_COMBOS)
            )
            text = make_text(rng)
            out = legacy.normalize_extracted_info(
                text,
                remove_inner_quotes=remove_inner,
                multiline=multiline,
                final_space_pass=final_pass,
            )
            row = {
                "text": text,
                "remove_inner_quotes": remove_inner,
                "multiline": multiline,
                "final_space_pass": final_pass,
                "out": out,
            }
            rows.append(row)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

        for text in CURATED:
            for remove_inner, multiline, final_pass in OPTION_COMBOS:
                out = legacy.normalize_extracted_info(
                    text,
                    remove_inner_quotes=remove_inner,
                    multiline=multiline,
                    final_space_pass=final_pass,
                )
                row = {
                    "text": text,
                    "remove_inner_quotes": remove_inner,
                    "multiline": multiline,
                    "final_space_pass": final_pass,
                    "out": out,
                    "curated": True,
                }
                rows.append(row)
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "seed": SEED,
        "rows": len(rows),
        "python": f"{__import__('sys').version_info.major}.{__import__('sys').version_info.minor}",
    }
    (out_dir / "entity_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(rows)} entity vectors to {out_dir}")

    write_html(legacy, out_dir, count)
    write_sanitized(legacy, out_dir, count)


def write_html(legacy, out_dir: Path, count: int) -> None:
    rng = Rng(SEED + 1)
    rows = []
    with (out_dir / "html.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for _ in range(count):
            text = "".join(rng.pick(HTML_FRAGMENTS) for _ in range(rng.randint(1, 6)))
            row = {"text": text, "out": legacy.html_unescape(text)}
            rows.append(row)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        for text in HTML_FRAGMENTS:
            row = {"text": text, "out": legacy.html_unescape(text), "curated": True}
            rows.append(row)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} html vectors to {out_dir}")


def write_sanitized(legacy, out_dir: Path, count: int) -> None:
    rng = Rng(SEED + 2)
    rows = []
    with (out_dir / "entity_sanitized.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for index in range(count):
            text = "".join(rng.pick(SANITIZE_FRAGMENTS) for _ in range(rng.randint(1, 7)))
            final_pass = index % 2 == 0
            out = legacy.normalize_entity_name(text, final_space_pass=final_pass)
            row = {"text": text, "final_space_pass": final_pass, "out": out}
            rows.append(row)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} sanitized entity vectors to {out_dir}")


def main() -> int:
    import argparse

    from pyref import Legacy

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="tests/golden")
    parser.add_argument("--count", type=int, default=300)
    args = parser.parse_args()

    generate(Legacy(), Path(args.out), args.count)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
