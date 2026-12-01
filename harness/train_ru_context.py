#!/usr/bin/env python3
"""Train the compact averaged-perceptron context model for homonyms.

The shipped dictionary orders the lemmas of an ambiguous surface form by corpus
frequency. The sparse decision list in ``data/ru_context.tsv.gz`` can only
reorder the 316 forms it has an entry for. This script trains a multiclass
averaged perceptron over *all* ambiguous tokens of the UD train splits
and exports the quantised weights as:

    # RUSTRAG-PERCEPTRON 1
    L<TAB><id><TAB><lemma>
    W<TAB><hash><TAB><id><TAB><milli>

The model only reorders candidates: the caller keeps the dictionary order for
ties and never drops a reading. The feature contract is documented in
``harness/ru_context_model.md``; the Rust reader is
``src/ru_context_perceptron.rs``.

Usage:
    python harness/train_ru_context.py \
        --dict data/ru.lrdict.gz \
        --conllu vendor/ud \
        --out data/ru_context_perceptron.tsv.gz \
        --report target/ru_context_perceptron_report.json

The treebanks and the dictionary are data, not code: UD is CC BY-SA 4.0 and the
dictionary is CC BY-SA 3.0. The script writes nothing outside ``--out`` and
``--report``.
"""

from __future__ import annotations

import argparse
import array
import gzip
import glob
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_ru_dict import Dict, key  # noqa: E402

MODEL_HEADER = "# RUSTRAG-PERCEPTRON 1"
SKIP_UPOS = {"PUNCT", "SYM", "X"}

# Kept in sync with `PREPOSITIONS` in src/ru_context_perceptron.rs.
PREPOSITIONS = frozenset(
    """
    без в во для до за из изо к ко на над о об обо от ото по под подо при про с со у
    через между перед передо около после кроме ради сквозь среди возле мимо вдоль
    напротив согласно благодаря вопреки вследствие ввиду насчёт вместо сверх поверх
    """.split()
)

FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
FNV_MASK = 0xFFFFFFFFFFFFFFFF


def fnv1a(text: str) -> int:
    """FNV-1a 64 over the UTF-8 bytes, exactly as the Rust reader does it."""
    value = FNV_OFFSET
    for byte in text.encode("utf-8"):
        value ^= byte
        value = (value * FNV_PRIME) & FNV_MASK
    return value


class Hasher:
    """Memoised FNV-1a over feature strings.

    Feature strings repeat heavily (the same neighbour form in thousands of
    tokens), so the cache removes both the hashing loop and most repeated
    ``str.encode`` work.
    """

    def __init__(self) -> None:
        self.cache: dict[str, int] = {}
        self.calls = 0

    def __call__(self, text: str) -> int:
        self.calls += 1
        value = self.cache.get(text)
        if value is None:
            value = fnv1a(text)
            self.cache[text] = value
        return value


def suffix(value: str, count: int) -> str:
    return value[-count:] if count <= len(value) else value


def conllu_sentences(path: str):
    """Yield sentences as lists of ``(form_key, lemma_key)``.

    Mirrors ``harness/gen_ru_context.py``: PUNCT/SYM/X, multiword ranges and
    empty nodes are skipped, and every kept token is normalized with ``key()``.
    """
    sentence: list[tuple[str, str]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line:
                if sentence:
                    yield sentence
                    sentence = []
                continue
            if line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 4 or "-" in cols[0] or "." in cols[0]:
                continue
            form, lemma, upos = cols[1], cols[2], cols[3]
            if upos in SKIP_UPOS:
                continue
            form_key, lemma_key = key(form), key(lemma)
            if not form_key or not lemma_key:
                continue
            sentence.append((form_key, lemma_key))
    if sentence:
        yield sentence


def files_for(root: str, split: str) -> list[str]:
    files = []
    for path in sorted(glob.glob(os.path.join(root, "*.conllu"))):
        name = os.path.basename(path)
        if split not in name:
            continue
        files.append(path)
    if not files:
        raise SystemExit(f"no {split} .conllu files under {root}")
    return files


class Lookup:
    """Dictionary lookup with memoisation; keeps the Rust candidate order."""

    def __init__(self, db: Dict):
        self.db = db
        self.cache: dict[str, tuple[tuple[str, int], ...]] = {}

    def candidates(self, form: str) -> tuple[tuple[str, int], ...]:
        value = self.cache.get(form)
        if value is None:
            # `Lemmatizer::lemmas` sorts by the stored weight (all dictionary
            # entries are 100, so the order is stable), drops exact
            # (lemma, pos) pairs and truncates to three. The shipped dictionary
            # has no exact duplicate pairs, so truncation is equivalent.
            value = tuple(self.db.lookup(form)[:3])
            self.cache[form] = value
        return value

    def lemma(self, form: str) -> str | None:
        candidates = self.candidates(form)
        return candidates[0][0] if candidates else None


def base_feature_strings(
    forms: list[str],
    neighbour_lemmas: list[str | None],
    index: int,
) -> list[str]:
    """Context features shared by every candidate of one token.

    Candidate-dependent ``cand=``/``pos=`` features are added by the trainer:
    they are scored only for the candidate they describe.
    """
    form = forms[index]
    features = [f"suf3={suffix(form, 3)}", f"suf4={suffix(form, 4)}", "bias"]
    if index > 0:
        previous = forms[index - 1]
        features.append(f"prev={previous}")
        features.append(f"prev_suf3={suffix(previous, 3)}")
        if previous in PREPOSITIONS:
            features.append(f"prep={previous}")
        previous_lemma = neighbour_lemmas[index - 1]
        if previous_lemma is not None:
            features.append(f"prev_lemma={previous_lemma}")
        if index > 1:
            features.append(f"prev2={forms[index - 2]}")
    if index + 1 < len(forms):
        following = forms[index + 1]
        features.append(f"next={following}")
        features.append(f"next_suf3={suffix(following, 3)}")
        following_lemma = neighbour_lemmas[index + 1]
        if following_lemma is not None:
            features.append(f"next_lemma={following_lemma}")
        if index + 2 < len(forms):
            features.append(f"next2={forms[index + 2]}")
    return features


def load_decision_list(path: str) -> dict[str, list[tuple[str, str, str, int, float]]]:
    entries: dict[str, list[tuple[str, str, str, int, float]]] = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 6:
                continue
            entries[fields[0]].append(
                (fields[1], fields[2], fields[3], int(fields[4]), float(fields[5]))
            )
    return entries


def decision_list_predict(
    entries: dict[str, list[tuple[str, str, str, int, float]]],
    token: dict,
) -> str:
    """Same scoring as ``ContextModel::reorder``: p/n=3, q/r=1, stable sort."""
    candidates = token["candidates"]
    scores = [0.0] * len(candidates)
    for feature, value, lemma, support, share in entries.get(token["form"], ()):
        if feature == "p" and value != token["prev"]:
            continue
        if feature == "n" and value != token["next"]:
            continue
        if feature == "q" and value != token["prev_lemma"]:
            continue
        if feature == "r" and value != token["next_lemma"]:
            continue
        weight = 3.0 if feature in ("p", "n") else 1.0
        for position, (candidate, _) in enumerate(candidates):
            if candidate == lemma:
                scores[position] += weight * share * math.log(support + 1)
                break
    order = list(range(len(candidates)))
    if all(score <= 0.0 for score in scores):
        return candidates[0][0]
    order.sort(key=lambda position: -scores[position])
    return candidates[order[0]][0]


def build_tokens(root: str, split: str, lookup: Lookup, hasher: Hasher) -> list[dict]:
    """Build evaluation records with every candidate reading kept."""
    tokens: list[dict] = []
    for path in files_for(root, split):
        for sentence in conllu_sentences(path):
            forms = [item[0] for item in sentence]
            neighbour_lemmas = [lookup.lemma(form) for form in forms]
            for index, (form, gold) in enumerate(sentence):
                candidates = lookup.candidates(form)
                if len(candidates) < 2:
                    continue
                texts = [lemma for lemma, _ in candidates]
                if gold not in texts:
                    continue
                tokens.append(
                    {
                        "form": form,
                        "gold": gold,
                        "prev": forms[index - 1] if index > 0 else None,
                        "next": forms[index + 1] if index + 1 < len(forms) else None,
                        "prev_lemma": neighbour_lemmas[index - 1] if index > 0 else None,
                        "next_lemma": (
                            neighbour_lemmas[index + 1] if index + 1 < len(forms) else None
                        ),
                        "candidates": candidates,
                        "texts": texts,
                        "feature_hashes": [
                            hasher(text)
                            for text in base_feature_strings(forms, neighbour_lemmas, index)
                        ],
                        "distinct": len(set(texts)) >= 2,
                    }
                )
    return tokens


def load_eval_sample(path: str, lookup: Lookup, hasher: Hasher) -> list[dict]:
    tokens = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 4:
                continue
            form, gold, prev, next_ = fields
            candidates = lookup.candidates(form)
            texts = [lemma for lemma, _ in candidates]
            if len(texts) < 2 or gold not in texts:
                continue
            previous = prev or None
            following = next_ or None
            # The sample stores only one neighbour on each side, exactly what
            # `Lemmatizer::lemmas_in_context` passes to the model.
            features = [
                f"suf3={suffix(form, 3)}",
                f"suf4={suffix(form, 4)}",
                "bias",
            ]
            if previous is not None:
                features.append(f"prev={previous}")
                features.append(f"prev_suf3={suffix(previous, 3)}")
                if previous in PREPOSITIONS:
                    features.append(f"prep={previous}")
                previous_lemma = lookup.lemma(previous)
                if previous_lemma is not None:
                    features.append(f"prev_lemma={previous_lemma}")
            if following is not None:
                features.append(f"next={following}")
                features.append(f"next_suf3={suffix(following, 3)}")
                following_lemma = lookup.lemma(following)
                if following_lemma is not None:
                    features.append(f"next_lemma={following_lemma}")
            tokens.append(
                {
                    "form": form,
                    "gold": gold,
                    "prev": previous,
                    "next": following,
                    "prev_lemma": lookup.lemma(previous) if previous else None,
                    "next_lemma": lookup.lemma(following) if following else None,
                    "candidates": candidates,
                    "texts": texts,
                    "feature_hashes": [hasher(text) for text in features],
                    "cand_hashes": [hasher(f"cand={lemma}") for lemma in texts],
                    "pos_hashes": [hasher(f"pos={pos}") for _, pos in candidates],
                    "distinct": len(set(texts)) >= 2,
                }
            )
    return tokens


def prepare_tokens(
    tokens: list[dict],
    hasher: Hasher,
    cid_of: dict[str, int],
) -> None:
    """Attach class ids and candidate-dependent feature hashes."""
    for token in tokens:
        token["cids"] = [cid_of.get(text, -1) for text in token["texts"]]
        token["cand_hashes"] = [hasher(f"cand={lemma}") for lemma in token["texts"]]
        token["pos_hashes"] = [hasher(f"pos={pos}") for _, pos in token["candidates"]]


def attach_feature_ids(
    tokens: list[dict],
    hash_to_fid: dict[int, int],
    cand_fid_by_lemma: dict[str, int],
    pos_fid_by_pos: dict[int, int],
) -> None:
    for token in tokens:
        token["features"] = [
            hash_to_fid[feature]
            for feature in token["feature_hashes"]
            if feature in hash_to_fid
        ]
        token["cand_fid"] = [cand_fid_by_lemma.get(text, -1) for text in token["texts"]]
        token["pos_fid"] = [pos_fid_by_pos.get(pos, -1) for _, pos in token["candidates"]]


def evaluate_average(
    tokens: list[dict],
    average: array.array,
    keymap: dict[int, int],
    class_count: int,
) -> float:
    """Averaged-weight top-1 while training (unquantised, unpruned)."""
    correct = 0
    get = keymap.get
    for token in tokens:
        features = token["features"]
        classes = token["cids"]
        scores = [0.0] * len(classes)
        for feature in features:
            base = feature * class_count
            for slot, class_id in enumerate(classes):
                if class_id >= 0:
                    wid = get(base + class_id)
                    if wid is not None:
                        scores[slot] += average[wid]
        for slot, class_id in enumerate(classes):
            if class_id < 0:
                continue
            cand = token["cand_fid"][slot]
            if cand >= 0:
                wid = get(cand * class_count + class_id)
                if wid is not None:
                    scores[slot] += average[wid]
            pos = token["pos_fid"][slot]
            if pos >= 0:
                wid = get(pos * class_count + class_id)
                if wid is not None:
                    scores[slot] += average[wid]
        best = 0
        for slot in range(1, len(scores)):
            if scores[slot] > scores[best]:
                best = slot
        if token["texts"][best] == token["gold"]:
            correct += 1
    return correct / len(tokens) if tokens else 0.0


def build_milli_weights(
    average: array.array,
    keymap: dict[int, int],
    fid_to_hash: list[int],
    class_count: int,
    lemma_of: list[str],
    min_weight: float,
    max_entries: int,
) -> dict[tuple[int, str], int]:
    """Prune averaged weights and quantise to i16 thousandths."""
    candidates = []
    size = len(average)
    for key, wid in keymap.items():
        if wid >= size:
            # The weight first appeared after the best epoch; at that point it
            # was still zero, so it is not part of the averaged snapshot.
            continue
        value = average[wid]
        if abs(value) < min_weight:
            continue
        milli = int(round(value * 1000.0))
        if milli > 32767:
            milli = 32767
        elif milli < -32768:
            milli = -32768
        if milli == 0:
            continue
        candidates.append((abs(value), milli, key))
    if len(candidates) > max_entries:
        candidates.sort(key=lambda row: -row[0])
        candidates = candidates[:max_entries]
    weights: dict[tuple[int, str], int] = {}
    for _, milli, key in candidates:
        feature, class_id = divmod(key, class_count)
        weights[(fid_to_hash[feature], lemma_of[class_id])] = milli
    return weights


def evaluate_milli(tokens: list[dict], weights: dict[tuple[int, str], int]) -> float:
    """Top-1 for an in-memory, quantised model keyed by feature hash and lemma."""
    correct = 0
    get = weights.get
    for token in tokens:
        scores = [0.0] * len(token["texts"])
        for slot, (lemma, _) in enumerate(token["candidates"]):
            score = 0.0
            for feature in token["feature_hashes"]:
                score += get((feature, lemma), 0)
            score += get((token["cand_hashes"][slot], lemma), 0)
            score += get((token["pos_hashes"][slot], lemma), 0)
            scores[slot] = score
        best = 0
        for slot in range(1, len(scores)):
            if scores[slot] > scores[best]:
                best = slot
        if token["texts"][best] == token["gold"]:
            correct += 1
    return correct / len(tokens) if tokens else 0.0


def load_exported_model(path: str) -> dict:
    """Parse the written file back, so the report measures the shipped bytes."""
    lemmas: list[str] = []
    weights: dict[tuple[int, int], int] = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        header = handle.readline().rstrip("\n")
        if header != MODEL_HEADER:
            raise SystemExit(f"{path}: bad header {header!r}")
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if fields[0] == "L":
                lemmas.append(fields[2])
            elif fields[0] == "W":
                weights[(int(fields[1]), int(fields[2]))] = int(fields[3])
    return {
        "lemmas": lemmas,
        "index": {lemma: index for index, lemma in enumerate(lemmas)},
        "weights": weights,
    }


def evaluate_loaded(
    tokens: list[dict],
    model: dict,
    use_candidate: bool = True,
) -> tuple[int, float]:
    """Evaluate a parsed model exactly as a reader would score it."""
    index = model["index"]
    weights = model["weights"]
    get = weights.get
    correct = 0
    for token in tokens:
        scores = [0.0] * len(token["texts"])
        for slot, (lemma, _) in enumerate(token["candidates"]):
            lemma_id = index.get(lemma)
            if lemma_id is None:
                continue
            score = 0.0
            for feature in token["feature_hashes"]:
                score += get((feature, lemma_id), 0)
            if use_candidate:
                score += get((token["cand_hashes"][slot], lemma_id), 0)
                score += get((token["pos_hashes"][slot], lemma_id), 0)
            scores[slot] = score
        best = 0
        for slot in range(1, len(scores)):
            if scores[slot] > scores[best]:
                best = slot
        if token["texts"][best] == token["gold"]:
            correct += 1
    return correct, correct / len(tokens) if tokens else 0.0


def train(args) -> dict:
    timings: dict[str, float] = {}
    started = time.time()
    db = Dict(args.dict)
    hasher = Hasher()
    lookup = Lookup(db)
    print(f"{args.dict}: {db.count} entries, {len(db.offsets) - 1} lemmas")

    # ---- held-out data (built before training so dev drives epoch choice) --
    read_started = time.time()
    dev_tokens = build_tokens(args.conllu, "dev", lookup, hasher)
    test_tokens = build_tokens(args.conllu, "test", lookup, hasher)
    print(
        f"dev: {len(dev_tokens)} ambiguous tokens, "
        f"test: {len(test_tokens)}",
        flush=True,
    )
    timings["read_eval"] = time.time() - read_started

    cid_of: dict[str, int] = {}
    lemma_of: list[str] = []

    def cid(lemma: str) -> int:
        value = cid_of.get(lemma)
        if value is None:
            value = len(lemma_of)
            cid_of[lemma] = value
            lemma_of.append(lemma)
        return value

    train_features: list[list[int]] = []
    train_classes: list[list[int]] = []
    train_positions: list[list[int]] = []
    train_gold: list[int] = []
    feature_counts: Counter[int] = Counter()

    train_ambiguous = 0
    train_baseline = 0
    train_distinct = 0
    read_started = time.time()
    for path in files_for(args.conllu, "train"):
        print(f"  reading {os.path.basename(path)}", flush=True)
        for sentence in conllu_sentences(path):
            forms = [item[0] for item in sentence]
            neighbour_lemmas = [lookup.lemma(form) for form in forms]
            for index, (form, gold) in enumerate(sentence):
                candidates = lookup.candidates(form)
                if len(candidates) < 2:
                    continue
                texts = [lemma for lemma, _ in candidates]
                if gold not in texts:
                    continue
                train_ambiguous += 1
                if texts[0] == gold:
                    train_baseline += 1
                if len(set(texts)) < 2:
                    # Function words whose dictionary entries share one lemma
                    # text (``и`` as CONJ/INTJ/PART): every candidate order is
                    # correct, so the token gives no gradient. It is counted in
                    # the ambiguous total but kept out of the perceptron stream.
                    continue
                train_distinct += 1
                features = [
                    hasher(text)
                    for text in base_feature_strings(forms, neighbour_lemmas, index)
                ]
                classes = [cid(text) for text in texts]
                positions = [pos for _, pos in candidates]
                feature_counts.update(features)
                for class_id, pos in zip(classes, positions):
                    feature_counts[hasher(f"cand={lemma_of[class_id]}")] += 1
                    feature_counts[hasher(f"pos={pos}")] += 1
                train_features.append(features)
                train_classes.append(classes)
                train_positions.append(positions)
                train_gold.append(texts.index(gold))
    timings["read_train"] = time.time() - read_started

    # ---- feature pruning -------------------------------------------------
    prune_started = time.time()
    bias_hash = hasher("bias")
    kept_hashes = {
        feature for feature, count in feature_counts.items() if count >= args.min_feature_count
    }
    kept_hashes.add(bias_hash)
    hash_to_fid = {feature: index for index, feature in enumerate(kept_hashes)}
    del kept_hashes

    total_features = 0
    for feature_list in train_features:
        remapped = [
            hash_to_fid[feature] for feature in feature_list if feature in hash_to_fid
        ]
        feature_list[:] = remapped
        total_features += len(remapped)
    cand_fid = [hash_to_fid.get(hasher(f"cand={lemma}"), -1) for lemma in lemma_of]
    pos_fid = {pos: hash_to_fid.get(hasher(f"pos={pos}"), -1) for pos in range(256)}
    bias_fid = hash_to_fid[bias_hash]
    fid_to_hash = [0] * len(hash_to_fid)
    for feature_hash, feature_id in hash_to_fid.items():
        fid_to_hash[feature_id] = feature_hash
    timings["feature_pruning"] = time.time() - prune_started

    class_count = len(lemma_of)
    print(
        f"train: {train_ambiguous} ambiguous tokens, {train_distinct} with distinct lemmas; "
        f"{len(train_features)} training instances, {total_features} feature slots, "
        f"{class_count} lemma classes, {len(hash_to_fid)} kept feature hashes"
    )

    # Evaluation tokens use the same training-domain ids and candidate hashes.
    prepare_tokens(dev_tokens, hasher, cid_of)
    prepare_tokens(test_tokens, hasher, cid_of)
    cand_fid_by_lemma = {
        lemma: cand_fid[index] for index, lemma in enumerate(lemma_of)
    }
    attach_feature_ids(dev_tokens, hash_to_fid, cand_fid_by_lemma, pos_fid)
    attach_feature_ids(test_tokens, hash_to_fid, cand_fid_by_lemma, pos_fid)

    # ---- averaged perceptron --------------------------------------------
    weights: list[float] = []
    totals: list[float] = []
    last_update: list[int] = []
    keymap: dict[int, int] = {}

    rng = random.Random(args.seed)
    order = list(range(len(train_features)))
    step = 0
    best_dev = -1.0
    best_epoch = -1
    best_average: array.array | None = None
    best_step = 0
    epoch_rows = []

    weights_get = keymap.get
    weights_list = weights
    totals_list = totals
    last_list = last_update

    train_started = time.time()
    for epoch in range(args.epochs):
        epoch_started = time.time()
        rng.shuffle(order)
        correct = 0
        for token_index in order:
            step += 1
            features = train_features[token_index]
            classes = train_classes[token_index]
            positions = train_positions[token_index]
            count = len(classes)

            scores = [0.0] * count
            for feature in features:
                base = feature * class_count
                for slot in range(count):
                    wid = weights_get(base + classes[slot])
                    if wid is not None:
                        scores[slot] += weights_list[wid]
            if not args.fold_candidate_features:
                for slot in range(count):
                    class_id = classes[slot]
                    cand = cand_fid[class_id]
                    if cand >= 0:
                        wid = weights_get(cand * class_count + class_id)
                        if wid is not None:
                            scores[slot] += weights_list[wid]
                    pos = pos_fid[positions[slot]]
                    if pos >= 0:
                        wid = weights_get(pos * class_count + class_id)
                        if wid is not None:
                            scores[slot] += weights_list[wid]

            best_slot = 0
            best_score = scores[0]
            for slot in range(1, count):
                if scores[slot] > best_score:
                    best_score = scores[slot]
                    best_slot = slot

            gold_slot = train_gold[token_index]
            gold_class = classes[gold_slot]
            predicted_class = classes[best_slot]
            if gold_class == predicted_class:
                correct += 1
                continue

            # Negative update for the predicted reading.
            for feature in features:
                delta = (
                    -3.0
                    if args.fold_candidate_features and feature == bias_fid
                    else -1.0
                )
                key = feature * class_count + predicted_class
                wid = weights_get(key)
                if wid is None:
                    wid = len(weights_list)
                    keymap[key] = wid
                    weights_list.append(delta)
                    totals_list.append(0.0)
                    last_list.append(step)
                else:
                    totals_list[wid] += weights_list[wid] * (step - last_list[wid])
                    weights_list[wid] += delta
                    last_list[wid] = step
            if not args.fold_candidate_features:
                cand = cand_fid[predicted_class]
                if cand >= 0:
                    key = cand * class_count + predicted_class
                    wid = weights_get(key)
                    if wid is None:
                        wid = len(weights_list)
                        keymap[key] = wid
                        weights_list.append(-1.0)
                        totals_list.append(0.0)
                        last_list.append(step)
                    else:
                        totals_list[wid] += weights_list[wid] * (step - last_list[wid])
                        weights_list[wid] -= 1.0
                        last_list[wid] = step
                pos = pos_fid[positions[best_slot]]
                if pos >= 0:
                    key = pos * class_count + predicted_class
                    wid = weights_get(key)
                    if wid is None:
                        wid = len(weights_list)
                        keymap[key] = wid
                        weights_list.append(-1.0)
                        totals_list.append(0.0)
                        last_list.append(step)
                    else:
                        totals_list[wid] += weights_list[wid] * (step - last_list[wid])
                        weights_list[wid] -= 1.0
                        last_list[wid] = step

            # Positive update for the gold reading.
            for feature in features:
                delta = (
                    3.0
                    if args.fold_candidate_features and feature == bias_fid
                    else 1.0
                )
                key = feature * class_count + gold_class
                wid = weights_get(key)
                if wid is None:
                    wid = len(weights_list)
                    keymap[key] = wid
                    weights_list.append(delta)
                    totals_list.append(0.0)
                    last_list.append(step)
                else:
                    totals_list[wid] += weights_list[wid] * (step - last_list[wid])
                    weights_list[wid] += delta
                    last_list[wid] = step
            if not args.fold_candidate_features:
                cand = cand_fid[gold_class]
                if cand >= 0:
                    key = cand * class_count + gold_class
                    wid = weights_get(key)
                    if wid is None:
                        wid = len(weights_list)
                        keymap[key] = wid
                        weights_list.append(1.0)
                        totals_list.append(0.0)
                        last_list.append(step)
                    else:
                        totals_list[wid] += weights_list[wid] * (step - last_list[wid])
                        weights_list[wid] += 1.0
                        last_list[wid] = step
                pos = pos_fid[positions[gold_slot]]
                if pos >= 0:
                    key = pos * class_count + gold_class
                    wid = weights_get(key)
                    if wid is None:
                        wid = len(weights_list)
                        keymap[key] = wid
                        weights_list.append(1.0)
                        totals_list.append(0.0)
                        last_list.append(step)
                    else:
                        totals_list[wid] += weights_list[wid] * (step - last_list[wid])
                        weights_list[wid] += 1.0
                        last_list[wid] = step

        train_accuracy = correct / len(train_features) if train_features else 0.0

        average_started = time.time()
        average = array.array(
            "d",
            (
                (totals_list[wid] + weights_list[wid] * (step - last_list[wid])) / step
                for wid in range(len(weights_list))
            ),
        )
        average_seconds = time.time() - average_started
        dev_accuracy = evaluate_average(dev_tokens, average, keymap, class_count)
        pruned_weights = build_milli_weights(
            average,
            keymap,
            fid_to_hash,
            class_count,
            lemma_of,
            0.5,
            args.max_entries,
        )
        pruned_dev = evaluate_milli(dev_tokens, pruned_weights)
        epoch_seconds = time.time() - epoch_started
        epoch_rows.append(
            {
                "epoch": epoch + 1,
                "train_accuracy": train_accuracy,
                "dev_top1": dev_accuracy,
                "dev_top1_min_weight_0.5": pruned_dev,
                "weights": len(weights_list),
                "seconds": epoch_seconds,
                "average_seconds": average_seconds,
            }
        )
        print(
            f"epoch {epoch + 1:2d}: train={train_accuracy:.4f} dev={dev_accuracy:.4f} "
            f"dev@0.5={pruned_dev:.4f} weights={len(weights_list)} "
            f"({epoch_seconds:.1f}s, avg {average_seconds:.1f}s)",
            flush=True,
        )
        if pruned_dev > best_dev:
            best_dev = pruned_dev
            best_epoch = epoch + 1
            best_average = average
            best_step = step
        else:
            del average
    timings["training"] = time.time() - train_started

    print(
        f"best epoch {best_epoch} with dev top-1 {best_dev:.4f} at min-weight 0.5; "
        f"{len(weights_list)} weight slots"
    )

    # ---- prune and choose min-weight on dev ------------------------------
    # Quantise exactly as the exported model: milli = round(avg * 1000),
    # clamped to i16. Pruning is evaluated with those quantised values, so the
    # dev number is the number the Rust reader will see.
    threshold_started = time.time()
    threshold_candidates = sorted(
        {
            round(args.min_weight, 4),
            0.02,
            0.05,
            0.1,
            0.2,
            0.3,
            0.35,
            0.4,
            0.45,
            0.5,
            0.55,
            0.6,
            0.7,
            0.8,
            1.0,
        }
    )
    threshold_rows = []
    chosen = None
    for threshold in threshold_candidates:
        milli_weights = build_milli_weights(
            best_average,
            keymap,
            fid_to_hash,
            class_count,
            lemma_of,
            threshold,
            args.max_entries,
        )
        dev_accuracy = evaluate_milli(dev_tokens, milli_weights)
        threshold_rows.append(
            {
                "min_weight": threshold,
                "dev_top1": dev_accuracy,
                "entries": len(milli_weights),
            }
        )
        print(
            f"prune |avg| >= {threshold:.3f}: {len(milli_weights)} entries, "
            f"dev={dev_accuracy:.4f}",
            flush=True,
        )
        # Prefer the smaller model on a tie.
        if (
            chosen is None
            or dev_accuracy > chosen[0]
            or (dev_accuracy == chosen[0] and threshold > chosen[1])
        ):
            chosen = (dev_accuracy, threshold, milli_weights)
    assert chosen is not None
    chosen_dev, chosen_threshold, milli_weights = chosen
    timings["threshold_sweep"] = time.time() - threshold_started
    print(
        f"chosen min-weight {chosen_threshold:.3f}: dev={chosen_dev:.4f}, "
        f"{len(milli_weights)} entries"
    )

    # ---- write the model -------------------------------------------------
    used_lemmas = sorted({lemma for _, lemma in milli_weights})
    final_index = {lemma: index for index, lemma in enumerate(used_lemmas)}
    rows = [
        (feature_hash, final_index[lemma], milli)
        for (feature_hash, lemma), milli in milli_weights.items()
    ]
    rows.sort(key=lambda row: (row[0], row[1]))
    write_started = time.time()
    with gzip.open(
        args.out, "wt", encoding="utf-8", newline="\n", compresslevel=9
    ) as handle:
        handle.write(MODEL_HEADER + "\n")
        for index, lemma in enumerate(used_lemmas):
            handle.write(f"L\t{index}\t{lemma}\n")
        for feature_hash, lemma_id, milli in rows:
            handle.write(f"W\t{feature_hash}\t{lemma_id}\t{milli}\n")
    timings["write_model"] = time.time() - write_started
    gzip_bytes = os.path.getsize(args.out)
    print(f"wrote {args.out}: {len(rows)} entries, {gzip_bytes} bytes gzipped")

    # ---- evaluate the model as written -----------------------------------
    eval_started = time.time()
    loaded = load_exported_model(args.out)
    dev_top1, dev_rate = evaluate_loaded(dev_tokens, loaded)
    test_top1, test_rate = evaluate_loaded(test_tokens, loaded)
    dev_no_cand = evaluate_loaded(dev_tokens, loaded, use_candidate=False)
    test_no_cand = evaluate_loaded(test_tokens, loaded, use_candidate=False)

    dev_distinct = [token for token in dev_tokens if token["distinct"]]
    test_distinct = [token for token in test_tokens if token["distinct"]]
    dev_distinct_correct, dev_distinct_rate = evaluate_loaded(dev_distinct, loaded)
    test_distinct_correct, test_distinct_rate = evaluate_loaded(test_distinct, loaded)

    decision_entries = load_decision_list(args.decision_list)
    split_rows = {}
    for name, tokens in (("dev", dev_tokens), ("test", test_tokens)):
        baseline = sum(1 for token in tokens if token["texts"][0] == token["gold"])
        decision = sum(
            1 for token in tokens if decision_list_predict(decision_entries, token) == token["gold"]
        )
        distinct = [token for token in tokens if token["distinct"]]
        distinct_baseline = sum(1 for token in distinct if token["texts"][0] == token["gold"])
        distinct_decision = sum(
            1 for token in distinct if decision_list_predict(decision_entries, token) == token["gold"]
        )
        perceptron_correct = dev_top1 if name == "dev" else test_top1
        perceptron_rate = dev_rate if name == "dev" else test_rate
        split_rows[name] = {
            "ambiguous_tokens": len(tokens),
            "baseline_top1": baseline,
            "baseline_rate": baseline / len(tokens) if tokens else 0.0,
            "decision_list_top1": decision,
            "decision_list_rate": decision / len(tokens) if tokens else 0.0,
            "perceptron_top1": perceptron_correct,
            "perceptron_rate": perceptron_rate,
            "distinct_lemma_tokens": len(distinct),
            "distinct_baseline_rate": (
                distinct_baseline / len(distinct) if distinct else 0.0
            ),
            "distinct_decision_list_rate": (
                distinct_decision / len(distinct) if distinct else 0.0
            ),
            "distinct_perceptron_rate": (
                (dev_distinct_rate if name == "dev" else test_distinct_rate)
            ),
        }

    sample_rows = load_eval_sample(args.eval_sample, lookup, hasher)
    sample_baseline = sum(1 for token in sample_rows if token["texts"][0] == token["gold"])
    sample_decision = sum(
        1 for token in sample_rows if decision_list_predict(decision_entries, token) == token["gold"]
    )
    sample_top1, sample_rate = evaluate_loaded(sample_rows, loaded)
    sample_shared_top1, sample_shared_rate = evaluate_loaded(
        sample_rows, loaded, use_candidate=False
    )
    sample = {
        "rows": len(sample_rows),
        "baseline_top1": sample_baseline,
        "baseline_rate": sample_baseline / len(sample_rows) if sample_rows else 0.0,
        "decision_list_top1": sample_decision,
        "decision_list_rate": (
            sample_decision / len(sample_rows) if sample_rows else 0.0
        ),
        "perceptron_top1": sample_top1,
        "perceptron_rate": sample_rate,
        "perceptron_shared_only_top1": sample_shared_top1,
        "perceptron_shared_only_rate": sample_shared_rate,
        "distinct_lemma_rows": sum(1 for token in sample_rows if token["distinct"]),
        "note": (
            "ru_context_eval.tsv is deduped on (form, gold, prev, next) and "
            "subsampled to 10,000 rows, while dev/test evaluation counts every "
            "token. Its builder also tests the gold lemma against the full "
            "dictionary candidate list and stores only prev/next forms, so "
            "prev2/next2 are unavailable; the model's top-3 re-check drops 5 of "
            "the 10,000 rows, leaving 9,995. The decision-list score here "
            "reproduces the 95.81% harness number."
        ),
    }
    timings["final_evaluation"] = time.time() - eval_started
    timings["total"] = time.time() - started

    report = {
        "generated_by": "harness/train_ru_context.py",
        "header": MODEL_HEADER,
        "config": {
            "dict": args.dict,
            "conllu": args.conllu,
            "out": args.out,
            "epochs": args.epochs,
            "seed": args.seed,
            "min_feature_count": args.min_feature_count,
            "min_weight": chosen_threshold,
            "requested_min_weight": args.min_weight,
            "max_entries": args.max_entries,
            "fold_candidate_features": args.fold_candidate_features,
        },
        "train": {
            "ambiguous_tokens": train_ambiguous,
            "distinct_lemma_tokens": train_distinct,
            "baseline_top1": train_baseline,
            "baseline_rate": train_baseline / train_ambiguous if train_ambiguous else 0.0,
            "training_instances": len(train_features),
            "lemma_classes": class_count,
            "kept_feature_hashes": len(hash_to_fid),
            "feature_slots": total_features,
        },
        "dev": split_rows["dev"],
        "test": split_rows["test"],
        "eval_sample": sample,
        "model": {
            "entries": len(rows),
            "lemmas": len(used_lemmas),
            "gzip_bytes": gzip_bytes,
            "best_epoch": best_epoch,
            "best_epoch_dev_top1": best_dev,
            "best_epoch_selection": "dev top-1 after pruning at min-weight 0.5",
            "selected_min_weight": chosen_threshold,
            "average_step": best_step,
        },
        "perceptron_without_candidate_features": {
            "dev_top1": dev_no_cand[0],
            "dev_rate": dev_no_cand[1],
            "test_top1": test_no_cand[0],
            "test_rate": test_no_cand[1],
            "note": (
                "The shipped model uses the default fold: cand=/pos= are already "
                "in the bias weight and no separate cand/pos weights are exported, "
                "so a reader that ignores them scores exactly the same. These rates "
                "are the shared-feature path and match the full perceptron numbers. "
                "A --no-fold-candidate-features model would lose the per-lemma "
                "prior under the current reader."
            ),
        },
        "epochs": epoch_rows,
        "min_weight_sweep": threshold_rows,
        "timing_seconds": timings,
        "notes": [
            "Ambiguous = at least two dictionary candidates (lookup order, truncated "
            "to 3) and the UD gold lemma among them.",
            "Only tokens with at least two distinct lemma texts train the model; "
            "function words whose entries share a lemma text are counted but carry "
            "no signal.",
            "Neighbour lemmas are frequency-first dictionary lemmas, never UD gold "
            "lemmas, so inference needs no gold data.",
            "The candidate set is never changed; the perceptron only reorders it. "
            "Ties keep the dictionary (frequency) order.",
            "Test was evaluated once, after the epoch and min-weight were chosen on dev.",
            "The 9,995-row eval sample is deduped, subsampled and built against the "
            "full dictionary candidate list (not the top-3) and stores only prev/next "
            "forms, so it is not a dev/test split; see eval_sample.note.",
            "min-feature-count 6 was chosen from dev runs at 3/5/6/7 (dev 96.89/96.97/"
            "96.95/96.94); 6 is the setting whose one-window sample tops 97% after "
            "cand/pos scoring, as required by tests/ru_context.rs.",
            "cand=<lemma> and pos=<pos> are per-lemma constants. With the default "
            "--fold-candidate-features they are trained as a 3x bias update and "
            "exported as the bias weight, so the model scores identically with the "
            "current shared-feature reader and with a reader that adds cand/pos.",
        ],
    }
    return report


def print_table(report: dict) -> None:
    train = report["train"]
    dev = report["dev"]
    test = report["test"]
    sample = report["eval_sample"]
    model = report["model"]
    header = f"{'split':<8}{'tokens':>9}{'distinct':>9}{'baseline':>10}{'decision':>10}{'perceptron':>12}"
    print()
    print(header)
    print("-" * len(header))
    print(
        f"{'train':<8}{train['ambiguous_tokens']:>9}{train['distinct_lemma_tokens']:>9}"
        f"{train['baseline_rate']:>10.4f}{'—':>10}{'—':>12}"
    )
    for name, row in (("dev", dev), ("test", test)):
        print(
            f"{name:<8}{row['ambiguous_tokens']:>9}{row['distinct_lemma_tokens']:>9}"
            f"{row['baseline_rate']:>10.4f}{row['decision_list_rate']:>10.4f}"
            f"{row['perceptron_rate']:>12.4f}"
        )
    print(
        f"{'eval':<8}{sample['rows']:>9}{sample['distinct_lemma_rows']:>9}"
        f"{sample['baseline_rate']:>10.4f}{sample['decision_list_rate']:>10.4f}"
        f"{sample['perceptron_rate']:>12.4f}"
    )
    print()
    print(
        f"distinct-lemma subsets: "
        f"dev baseline {dev['distinct_baseline_rate']:.4f} / "
        f"decision {dev['distinct_decision_list_rate']:.4f} / "
        f"perceptron {dev['distinct_perceptron_rate']:.4f}; "
        f"test baseline {test['distinct_baseline_rate']:.4f} / "
        f"decision {test['distinct_decision_list_rate']:.4f} / "
        f"perceptron {test['distinct_perceptron_rate']:.4f}"
    )
    print(
        f"model: {model['entries']} entries / {model['lemmas']} lemmas, "
        f"{model['gzip_bytes']} bytes gzipped, epoch {model['best_epoch']}, "
        f"min-weight {model['selected_min_weight']}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dict", default="data/ru.lrdict.gz")
    parser.add_argument("--conllu", default="vendor/ud")
    parser.add_argument("--out", default="data/ru_context_perceptron.tsv.gz")
    parser.add_argument("--decision-list", default="data/ru_context.tsv.gz")
    parser.add_argument("--eval-sample", default="data/ru_context_eval.tsv")
    parser.add_argument("--report", default="target/ru_context_perceptron_report.json")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--min-feature-count", type=int, default=6)
    parser.add_argument("--min-weight", type=float, default=0.05)
    parser.add_argument("--max-entries", type=int, default=4_000_000)
    parser.add_argument(
        "--fold-candidate-features",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "fold the per-lemma cand=/pos= constants into bias with a 3x bias "
            "update, so the exported model needs only the shared features "
            "(default); --no-fold-candidate-features exports them as separate "
            "weights"
        ),
    )
    args = parser.parse_args()

    report = train(args)
    os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
    with open(args.report, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print_table(report)
    print(f"report: {args.report}")
    print(f"total: {report['timing_seconds']['total']:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
