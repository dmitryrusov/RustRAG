#!/usr/bin/env python3
"""Deterministic golden-corpus generator for the Rust parity suite.

Every text and every job parameter comes from a fixed-seed LCG, so the corpus is
reproducible on any machine. The expected outputs are produced by the **real**
reference chunker code (see ``pyref.Legacy``), never by this script.

Run it after changing the corpus or the reference implementation::

    python harness/pyref.py golden --out tests/golden --count 120
"""

from __future__ import annotations

import json
from pathlib import Path

SEED = 0x5EED_2026_1129

RU_PLACES = ["Москве", "Санкт-Петербурге", "Казани", "Новосибирске", "Екатеринбурге"]
RU_NOUNS = ["документ", "протокол", "договор", "отчёт", "запрос", "регламент"]
RU_ADJS = ["подробный", "итоговый", "финальный", "рабочий", "технический"]
RU_VERBS = ["подписали", "согласовали", "утвердили", "направили", "опубликовали"]
RU_PHRASES = [
    "система работает штатно",
    "данные переданы в архив",
    "срок продлён до конца квартала",
    "показатель вырос на 12,5 процента",
]

EN_SENTENCES = [
    "The quick brown fox jumps over the lazy dog.",
    "Version 2.4.1 shipped on 2025-03-14; see section 3.2 for details.",
    "An e.g. example with abbreviations follows, i.e. this one.",
]
ZH_SENTENCES = [
    "知识图谱将实体和关系组织成网络。",
    "系统运行正常！数据已经归档？",
]

NOISE = ["\u200b", "\u00a0", "\u001c", "\ufeff", "\u00ad"]


class Rng:
    """Small deterministic LCG — identical everywhere, unlike `random`."""

    def __init__(self, seed: int) -> None:
        self.state = seed & ((1 << 64) - 1)

    def next(self) -> int:
        self.state = (self.state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        return self.state >> 11

    def pick(self, seq):
        return seq[self.next() % len(seq)]

    def randint(self, lo: int, hi: int) -> int:
        return lo + self.next() % (hi - lo + 1)


def ru_sentence(rng: Rng) -> str:
    kind = rng.randint(0, 9)
    n = rng.randint(2, 9999)
    if kind == 0:
        return f"В {rng.pick(RU_PLACES)} {rng.pick(RU_VERBS)} {rng.pick(RU_ADJS)} {rng.pick(RU_NOUNS)}."
    if kind == 1:
        return f"Цена составила {n},{rng.randint(10, 99)} рубля (рост {rng.randint(1, 9)},{rng.randint(10, 99)} %)."
    if kind == 2:
        return f"Согласно ГОСТ {n}-{rng.randint(1990, 2025)}, т.е. по стандарту, параметр равен {n}."
    if kind == 3:
        return f"Он сказал: «{rng.pick(RU_PHRASES)}» — и вышел."
    if kind == 4:
        return f"См. рис. {rng.randint(1, 20)}, табл. {rng.randint(1, 9)} и прил. {rng.randint(1, 4)}."
    if kind == 5:
        return "А. С. Пушкин писал об этом в 1836 г., но текст был издан позже."
    if kind == 6:
        return f"Объём выборки — {n} наблюдений; ошибка не превышает 0.05%."
    if kind == 7:
        return "Это т.д. и т.п., а не конец предложения"
    if kind == 8:
        return f"Ёлка, ещё раз ёлка — и снова ёлка. Всё это её не смутило!"
    return f"Показатель {n} вырос. Затем упал! И снова вырос?"


def make_text(rng: Rng, kind: str) -> str:
    if kind == "ru":
        count = rng.randint(1, 18)
        parts = []
        for _ in range(count):
            parts.append(ru_sentence(rng))
            if rng.randint(0, 5) == 0:
                parts.append("\n\n")
            elif rng.randint(0, 3) == 0:
                parts.append(" ")
        return "".join(parts).strip()

    if kind == "en":
        count = rng.randint(1, 10)
        return " ".join(rng.pick(EN_SENTENCES) for _ in range(count))

    if kind == "zh":
        count = rng.randint(1, 10)
        return "".join(rng.pick(ZH_SENTENCES) for _ in range(count))

    if kind == "mixed":
        chunks = []
        for _ in range(rng.randint(1, 6)):
            chunks.append(rng.pick([ru_sentence, lambda r: r.pick(EN_SENTENCES), lambda r: r.pick(ZH_SENTENCES)])(rng))
            chunks.append(rng.pick(["\n", "\n\n", " ", ""]))
        return "".join(chunks).strip()

    if kind == "noise":
        base = ru_sentence(rng)
        out = []
        for ch in base:
            out.append(ch)
            if rng.randint(0, 12) == 0:
                out.append(rng.pick(NOISE))
        return "".join(out)

    if kind == "nopunct":
        return " ".join(rng.pick(RU_NOUNS) for _ in range(rng.randint(5, 80)))

    if kind == "repeats":
        return rng.pick(["a" * 400, "\n" * 40, " " * 60, "—" * 120, "。" * 50])

    if kind == "tiny":
        return rng.pick(["", " ", "\n", "я", "Ё", "0", "🙂", "а\u0301"])

    if kind == "longword":
        return "ы" * rng.randint(50, 900)

    raise ValueError(kind)


KINDS = ["ru", "ru", "ru", "en", "zh", "mixed", "noise", "nopunct", "repeats", "tiny", "longword"]

CASCADES = [
    None,
    ["\n\n", "\n", " ", ""],
    ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    ["\n\n", "\n", ". ", "! ", "? ", "… ", "» ", " — ", "; ", ": ", ", ", " ", ""],
    ["\n\n", "\n", "的", " ", ""],
]

SIZES = [1, 2, 3, 5, 8, 12, 20, 40, 120, 480]


def build_jobs(rng: Rng, count: int) -> list[dict]:
    jobs: list[dict] = []
    for index in range(count):
        kind = KINDS[index % len(KINDS)]
        text = make_text(rng, kind)
        size = rng.pick(SIZES)
        overlap = rng.randint(0, max(0, size - 1))

        # Recursive jobs: cascades, including the explicit LangChain default.
        jobs.append(
            {
                "id": f"r-{index}",
                "strategy": "r",
                "text": text,
                "size": size,
                "overlap": overlap,
                "profile": "spec",
                "separators": rng.pick(CASCADES),
                "emit_source_span": True,
            }
        )

        # Fixed jobs: with and without a delimiter.
        split_by = None
        only = False
        if rng.randint(0, 3) == 0:
            split_by = rng.pick(["\n\n", "\n", "。", ",", " ", "—"])
            only = rng.randint(0, 6) == 0
        jobs.append(
            {
                "id": f"f-{index}",
                "strategy": "f",
                "text": text,
                "size": size,
                "overlap": overlap,
                "profile": "spec",
                "emit_source_span": rng.randint(0, 1) == 1,
                "split_by_character": split_by,
                "split_by_character_only": only,
            }
        )

        # One profile check every so often (formula is shared, so it must agree).
        if index % 7 == 0:
            jobs.append(
                {
                    "id": f"p-{index}",
                    "strategy": "f",
                    "text": text,
                    "size": max(2, size),
                    "overlap": max(0, size - 3),
                    "profile": rng.pick(["ru", "en"]),
                    "emit_source_span": True,
                }
            )

    # Error parity: exact messages, exact ordering of validations.
    edge = make_text(Rng(SEED + 1), "ru")
    jobs.extend(
        [
            {"id": "e-size0", "strategy": "f", "text": edge, "size": 0, "overlap": 0},
            {"id": "e-size0-r", "strategy": "r", "text": edge, "size": 0, "overlap": 0},
            {"id": "e-overlap", "strategy": "f", "text": edge, "size": 4, "overlap": 4},
            {"id": "e-overlap-r", "strategy": "r", "text": edge, "size": 4, "overlap": 4},
            {"id": "e-neg", "strategy": "f", "text": edge, "size": 8, "overlap": -1},
            {"id": "e-neg-r", "strategy": "r", "text": edge, "size": 8, "overlap": -1},
            {"id": "e-blank", "strategy": "f", "text": "   \n ", "size": 0, "overlap": 0},
            {"id": "e-blank-r", "strategy": "r", "text": "   \n ", "size": 0, "overlap": 0},
            {"id": "e-only", "strategy": "f", "text": "аааааааааа,,,,б", "size": 1,
             "overlap": 0, "split_by_character": ",,", "split_by_character_only": True},
        ]
    )
    return jobs


def generate(legacy, out_dir: Path, count: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = Rng(SEED)
    jobs = build_jobs(rng, count)

    with (out_dir / "jobs.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for job in jobs:
            fh.write(json.dumps(job, ensure_ascii=False) + "\n")

    mismatches = 0
    with (out_dir / "expected.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for job in jobs:
            result = legacy_run(legacy, job)
            if "error" in result:
                mismatches += 1
            fh.write(json.dumps(result, ensure_ascii=False) + "\n")

    manifest = {
        "seed": SEED,
        "jobs": len(jobs),
        "error_jobs": mismatches,
        "python": f"{__import__('sys').version_info.major}.{__import__('sys').version_info.minor}",
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(jobs)} jobs to {out_dir} ({mismatches} expected errors)")


def legacy_run(legacy, job: dict) -> dict:
    # Imported lazily to keep this module importable without pyref on the path.
    from pyref import run_job

    return run_job(legacy, job)
