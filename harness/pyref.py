#!/usr/bin/env python3
"""A/B reference driver for the Rust text core.

This harness does **not** re-implement the algorithms it compares against. It
loads the real reference sources from ``main/lightrag`` and runs them:

* ``constants.py`` is imported as-is (it is literal configuration);
* ``utils.Tokenizer`` (with ``TokenSpan`` and ``TokenBudgetError``) is extracted
  from ``utils.py`` by AST, because importing the whole module would pull in
  tiktoken, numpy, tenacity and the network stack;
* ``chunker/token_size.py`` and ``chunker/recursive_character.py`` are imported
  as modules; only their missing plumbing is stubbed (``logger``, exceptions,
  and the LangChain splitter class, which is unavailable offline).

The tokenizer is the **spec profile**: a deterministic, documented rule set that
``src/tokenizer.rs`` implements identically. That is what makes a byte-for-byte
comparison of chunk boundaries possible without a BPE vocabulary.

Usage::

    python harness/pyref.py run    --in jobs.jsonl --out expected.jsonl
    python harness/pyref.py golden --out tests/golden --count 120
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import hashlib
import html
import importlib.util
import json
import logging
import os
import re
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PY_ROOT = Path(os.environ.get("RUSTRAG_PY_ROOT", ROOT / "main"))

# ---------------------------------------------------------------------------
# Spec tokenizer — must stay byte-exact with src/tokenizer.rs (RateBpe::SPEC).
# ---------------------------------------------------------------------------

SPEC_ASCII_WIDTH = 4
SPEC_CYRILLIC_WIDTH = 6


def _is_cyrillic(ch: str) -> bool:
    o = ord(ch)
    return (
        0x0400 <= o <= 0x052F
        or 0x2DE0 <= o <= 0x2DFF
        or 0xA640 <= o <= 0xA69F
    )


def spec_count(text: str, ascii_width: int = SPEC_ASCII_WIDTH, cyrillic_width: int = SPEC_CYRILLIC_WIDTH) -> int:
    """Deterministic token estimator shared with the Rust implementation."""
    tokens = 0
    run_class = None
    run_len = 0
    in_space = False

    def flush(cls, length):
        if length == 0:
            return 0
        if cls == "ascii":
            return -(-length // ascii_width)
        if cls == "cyr":
            return -(-length // cyrillic_width)
        return 0

    for ch in text:
        if ch.isascii() and (ch.isalnum() or ch == "_"):
            cls = "ascii"
        elif _is_cyrillic(ch):
            cls = "cyr"
        elif ch.isspace():
            cls = "space"
        else:
            cls = "unit"

        if cls in ("ascii", "cyr"):
            in_space = False
            if run_class == cls:
                run_len += 1
            else:
                tokens += flush(run_class, run_len)
                run_class = cls
                run_len = 1
        elif cls == "space":
            tokens += flush(run_class, run_len)
            run_class = None
            run_len = 0
            if not in_space:
                tokens += 1
                in_space = True
        else:
            tokens += flush(run_class, run_len)
            run_class = None
            run_len = 0
            in_space = False
            tokens += 1
    tokens += flush(run_class, run_len)
    return tokens


class _SpecEncoding:
    """``encode`` only — the reference ``Tokenizer`` contract needs nothing else."""

    def __init__(self, ascii_width: int, cyrillic_width: int) -> None:
        self._a = ascii_width
        self._c = cyrillic_width

    def encode(self, text: str, **_: object) -> list[int]:
        return [0] * spec_count(text, self._a, self._c)

    def decode(self, tokens: list[int]) -> str:  # pragma: no cover - never used
        return ""


# ---------------------------------------------------------------------------
# Legacy module loading
# ---------------------------------------------------------------------------


def _new_module(name: str, package: bool = False) -> types.ModuleType:
    mod = types.ModuleType(name)
    if package:
        mod.__path__ = []  # type: ignore[attr-defined]
    sys.modules[name] = mod
    return mod


def _load_file(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _exec_defs(path: Path, names: set[str], namespace: dict) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    body: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            body.append(node)
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            body.append(node)
        elif isinstance(node, ast.Assign):
            targets = [t for t in node.targets if isinstance(t, ast.Name)]
            if any(t.id in names for t in targets):
                body.append(node)
    module = ast.Module(body=body, type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)


class Legacy:
    """The real chunker modules, wired to a stubbed runtime."""

    def __init__(self) -> None:
        if not (PY_ROOT / "lightrag" / "chunker").is_dir():
            raise SystemExit(
                f"reference sources not found under {PY_ROOT}; set RUSTRAG_PY_ROOT"
            )

        pkg = _new_module("lightrag", package=True)
        _new_module("lightrag.chunker", package=True)
        utils = _new_module("lightrag.utils")
        _new_module("lightrag.exceptions")

        self.constants = _load_file(
            "lightrag.constants", PY_ROOT / "lightrag" / "constants.py"
        )

        ns = utils.__dict__
        ns["dataclass"] = dataclasses.dataclass
        ns["md5"] = hashlib.md5
        ns["re"] = re
        ns["html"] = html
        _exec_defs(
            PY_ROOT / "lightrag" / "utils.py",
            {
                "TokenBudgetError",
                "TokenSpan",
                "Tokenizer",
                "compute_args_hash",
                "compute_mdhash_id",
                "split_string_by_multi_markers",
                "remove_spaces_next_to_chinese",
                "normalize_extracted_info",
                "_SURROGATE_PATTERN",
                "_CONTROL_CHAR_PATTERN_ALL",
                "sanitize_text_for_encoding",
                "sanitize_and_normalize_extracted_text",
                "normalize_entity_name",
            },
            ns,
        )
        ns["logger"] = logging.getLogger("lightrag")
        self.utils = utils
        self.compute_mdhash_id = utils.compute_mdhash_id
        self.compute_args_hash = utils.compute_args_hash
        self.split_string_by_multi_markers = utils.split_string_by_multi_markers
        self.remove_spaces_next_to_chinese = utils.remove_spaces_next_to_chinese
        self.normalize_extracted_info = utils.normalize_extracted_info
        self.normalize_entity_name = utils.normalize_entity_name
        self.html_unescape = html.unescape

        exc = sys.modules["lightrag.exceptions"]
        exc.ChunkTokenLimitExceededError = _chunk_limit_error_class()
        exc.TokenBudgetError = utils.TokenBudgetError

        self.token_size = _load_file(
            "lightrag.chunker.token_size",
            PY_ROOT / "lightrag" / "chunker" / "token_size.py",
        )
        self.recursive = _load_file(
            "lightrag.chunker.recursive_character",
            PY_ROOT / "lightrag" / "chunker" / "recursive_character.py",
        )

        # LangChain is unavailable offline. The fake mirrors the attributes the
        # real function reads off the splitter; the algorithm lives in
        # `_split_text_with_spans`, which is the code under test.
        self.recursive.RecursiveCharacterTextSplitter = _FakeSplitter
        self.recursive._LANGCHAIN_TEXT_SPLITTERS_AVAILABLE = True

        self._pkg = pkg

    def tokenizer(self, profile: str):
        widths = {"spec": (SPEC_ASCII_WIDTH, SPEC_CYRILLIC_WIDTH), "en": (4, 3), "ru": (4, 3)}
        ascii_width, cyr_width = widths.get(profile, (SPEC_ASCII_WIDTH, SPEC_CYRILLIC_WIDTH))
        return self.utils.Tokenizer(profile, _SpecEncoding(ascii_width, cyr_width))


def _chunk_limit_error_class():
    class ChunkTokenLimitExceededError(ValueError):
        def __init__(self, chunk_tokens, chunk_token_limit, chunk_preview=None, limit_name="chunk_token_size"):
            preview = chunk_preview.strip() if chunk_preview else None
            truncated = preview[:80] if preview else None
            note = f" Preview: '{truncated}'" if truncated else ""
            super().__init__(
                f"Chunk token length {chunk_tokens} exceeds {limit_name} {chunk_token_limit}.{note}"
            )
            self.chunk_tokens = chunk_tokens
            self.chunk_token_limit = chunk_token_limit
            self.chunk_preview = truncated

    return ChunkTokenLimitExceededError


class _FakeSplitter:
    """Minimal stand-in for ``RecursiveCharacterTextSplitter``."""

    def __init__(
        self,
        chunk_size: int,
        chunk_overlap: int,
        length_function,
        strip_whitespace: bool = True,
        separators=None,
        keep_separator=True,
        is_separator_regex: bool = False,
        **_ignored,
    ) -> None:
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._length_function = length_function
        self._separators = list(separators) if separators is not None else ["\n\n", "\n", " ", ""]
        self._keep_separator = keep_separator
        self._is_separator_regex = is_separator_regex
        self._strip_whitespace = strip_whitespace
        self._add_start_index = False


# ---------------------------------------------------------------------------
# Job execution
# ---------------------------------------------------------------------------


def run_job(legacy: Legacy, job: dict) -> dict:
    try:
        tok = legacy.tokenizer(job.get("profile") or "spec")
        strategy = str(job.get("strategy", "r")).lower()
        size = int(job["size"])
        overlap = int(job["overlap"])
        if strategy in ("f", "fixed"):
            rows = legacy.token_size.chunking_by_token_size(
                tok,
                job["text"],
                split_by_character=job.get("split_by_character"),
                split_by_character_only=bool(job.get("split_by_character_only")),
                chunk_overlap_token_size=overlap,
                chunk_token_size=size,
                _emit_source_span=bool(job.get("emit_source_span")),
            )
        elif strategy in ("r", "recursive"):
            rows = legacy.recursive.chunking_by_recursive_character(
                tok,
                job["text"],
                size,
                chunk_overlap_token_size=overlap,
                separators=job.get("separators"),
            )
        else:
            raise ValueError(f"unknown strategy: {strategy} (expected f or r)")
        return {"chunks": rows}
    except Exception as exc:  # noqa: BLE001 - the reference must report, not crash
        return {"error": str(exc)}


def load_jobs(path: Path) -> list[dict]:
    jobs = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                jobs.append(json.loads(line))
    return jobs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="run a JSONL job file")
    run.add_argument("--in", dest="inp", required=True)
    run.add_argument("--out", dest="out", required=True)

    golden = sub.add_parser("golden", help="generate corpus + expectations")
    golden.add_argument("--out", default="tests/golden")
    golden.add_argument("--count", type=int, default=120)

    args = parser.parse_args(argv)

    if args.cmd == "run":
        legacy = Legacy()
        jobs = load_jobs(Path(args.inp))
        with Path(args.out).open("w", encoding="utf-8", newline="\n") as fh:
            for job in jobs:
                fh.write(json.dumps(run_job(legacy, job), ensure_ascii=False) + "\n")
        return 0

    if args.cmd == "golden":
        from gen_golden import generate  # local module

        legacy = Legacy()
        generate(legacy, Path(args.out), args.count)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
