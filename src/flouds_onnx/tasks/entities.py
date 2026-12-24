# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""
flouds_onnx.tasks.entities
~~~~~~~~~~~~~~~~~~~~~~~~~~
Named entities from a token classifier (``tc``): per-token tags joined into spans.

1. Each text gets the config's ``cleanup`` (and lowercasing when the tokenizer wants
   it); offsets refer to the cleaned text, which is returned with the entities.
2. The text is tokenized with character offsets in windows of ``tokenizer.max_tokens``
   that overlap by a quarter of a window (at most 128 tokens), so a long text is read
   whole; the graph gives one score row per token, ``score.activation`` turns it into
   probabilities. Windows run ``batch_size`` at a time. A word seen in two windows
   keeps the tags of the window where it sits furthest from an edge.
3. Sub-tokens are grouped into words (the fast tokenizer's word ids); a word's
   scores are its first sub-token's, their average or their maximum (``aggregation``);
   its tag is the best one.
4. Words become spans by ``scheme`` (``bio`` or ``io``); tags in ``outside_labels``
   end a span. A span's score is the mean of its words' scores.

Needs a fast tokenizer (offsets and word ids). No request overrides.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from flouds_onnx.tasks._common import (
    TaskError,
    check_overrides,
    encoder_feed,
    length_batches,
    prepare_tokenizer,
    require_resolved,
    run_encoder,
    serving_for,
)
from flouds_onnx.tasks.score import _activate
from flouds_onnx.tasks.text import clean_text


@dataclass(frozen=True)
class Entity:
    """One span: its entity type (the tag without ``B-``/``I-``), the text and the
    ``[start, end)`` character offsets in the cleaned text, and its score."""

    label: str
    text: str
    start: int
    end: int
    score: float


@dataclass(frozen=True)
class Entities:
    """The entities of one input and the cleaned text their offsets refer to."""

    text: str
    entities: List[Entity]


@dataclass(frozen=True)
class _Word:
    start: int
    end: int
    tag: str
    score: float


def extract_entities(
    loaded: Any,
    texts: Sequence[str],
    *,
    serving: Any = None,
    overrides: Optional[Mapping[str, Any]] = None,
) -> List[Entities]:
    """The entities of each text, in order."""
    config = serving_for(loaded, serving, ("tc",))
    require_resolved(config)
    check_overrides(config, overrides)
    tokenizer = prepare_tokenizer(loaded, config)
    if not getattr(tokenizer, "is_fast", False):
        raise TaskError("Entity extraction needs a fast tokenizer (offsets); set tokenizer.legacy false")
    cleaned = [clean_text(t, config.cleanup) for t in texts]
    max_tokens = config.tokenizer.max_tokens
    stride = window_stride(max_tokens)
    results: List[Optional[Entities]] = [None] * len(cleaned)
    for positions, batch in length_batches(cleaned, config.batch_size, len):
        inputs = [t.lower() if config.tokenizer.lowercase else t for t in batch]
        encoded = tokenizer(
            inputs,
            padding=True,
            truncation=True,
            max_length=max_tokens,
            stride=stride,
            return_overflowing_tokens=stride > 0,
            return_offsets_mapping=True,
            return_tensors="np",
        )
        offsets = np.asarray(encoded["offset_mapping"])
        mask = np.asarray(encoded.get("attention_mask", np.ones(offsets.shape[:2], dtype=np.int64)))
        samples = np.asarray(encoded.get("overflow_to_sample_mapping", np.arange(len(batch))))
        probs = _window_probs(loaded, config, encoded, len(samples))
        labels = list(config.labels) or [f"LABEL_{i}" for i in range(probs.shape[-1])]
        if len(labels) != probs.shape[-1]:
            raise TaskError(f"The model gives {probs.shape[-1]} scores per token for {len(labels)} labels")
        best: List[Dict[int, Tuple[int, _Word]]] = [{} for _ in batch]
        for window, sample in enumerate(samples):
            kept = best[int(sample)]
            for word_id, margin, word in _words(config, labels, probs[window], offsets[window], mask[window], encoded.word_ids(window)):
                if word_id not in kept or margin > kept[word_id][0]:
                    kept[word_id] = (margin, word)
        for sample, (position, text) in enumerate(zip(positions, batch)):
            words = [kept[1] for _, kept in sorted(best[sample].items())]
            results[position] = Entities(text=text, entities=_spans(config, text, words))
    return [result for result in results if result is not None]


def window_stride(max_tokens: int) -> int:
    """Tokens two windows of a long text share: a quarter of a window, at most 128."""
    return min(128, max(0, max_tokens // 4))


def _window_probs(loaded: Any, config: Any, encoded: Any, windows: int) -> np.ndarray:
    """Tag probabilities of every window, ``(windows, tokens, labels)``; ``batch_size`` windows a run."""
    feed = encoder_feed(config, encoded)
    step = max(1, int(config.batch_size))
    parts = []
    for start in range(0, windows, step):
        logits = np.asarray(
            run_encoder(loaded, config, {name: value[start : start + step] for name, value in feed.items()}),
            dtype=np.float64,
        )
        if logits.ndim != 3:
            raise TaskError(f"A token classifier output must be (batch, tokens, labels), not rank {logits.ndim}")
        parts.append(logits)
    return _activate(np.concatenate(parts, axis=0), config.score.activation)


def _words(
    config: Any, labels: List[str], probs: np.ndarray, offsets: np.ndarray, mask: np.ndarray, word_ids: List[Optional[int]]
) -> List[Tuple[int, int, _Word]]:
    """``(word id, margin, word)`` per tokenizer word id in one window (special and padding
    tokens dropped); the margin is how many of the window's tokens lie between the word
    and the nearer edge."""
    groups: List[Tuple[Optional[int], List[int]]] = []
    for index, word in enumerate(word_ids):
        start, end = int(offsets[index][0]), int(offsets[index][1])
        if word is None or not mask[index] or end <= start:
            continue
        if groups and groups[-1][0] == word:
            groups[-1][1].append(index)
        else:
            groups.append((word, [index]))
    content = [index for _, tokens in groups for index in tokens]
    first, last = (content[0], content[-1]) if content else (0, 0)
    words: List[Tuple[int, int, _Word]] = []
    for word_id, tokens in groups:
        rows = probs[tokens]
        if config.aggregation == "first":
            scores = rows[0]
        elif config.aggregation == "average":
            scores = rows.mean(axis=0)
        else:  # max: the sub-token with the most confident tag
            scores = rows[int(np.argmax(rows.max(axis=1)))]
        best = int(np.argmax(scores))
        margin = min(tokens[0] - first, last - tokens[-1])
        tagged = _Word(int(offsets[tokens[0]][0]), int(offsets[tokens[-1]][1]), labels[best], float(scores[best]))
        words.append((int(word_id or 0), margin, tagged))
    return words


def _split(tag: str) -> Tuple[str, str]:
    """``(prefix, type)``: ``B-PER`` -> ``("B", "PER")``; a plain tag has no prefix."""
    if len(tag) > 2 and tag[1] in "-_" and tag[0].upper() in "BIES":
        return tag[0].upper(), tag[2:]
    return "", tag


def _spans(config: Any, text: str, words: List[_Word]) -> List[Entity]:
    outside = set(config.outside_labels)
    spans: List[Entity] = []
    current: Optional[Tuple[str, List[_Word]]] = None

    def close() -> None:
        nonlocal current
        if current is not None:
            label, members = current
            start, end = members[0].start, members[-1].end
            score = float(np.mean([w.score for w in members]))
            spans.append(Entity(label=label, text=text[start:end], start=start, end=end, score=score))
        current = None

    for word in words:
        if word.tag in outside:
            close()
            continue
        prefix, label = _split(word.tag) if config.scheme == "bio" else ("", word.tag)
        starts = prefix in ("B", "S")  # I-, E- and a plain tag continue a span of their type
        if current is not None and not starts and current[0] == label:
            current[1].append(word)
        else:
            close()
            current = (label, [word])
        if prefix in ("E", "S"):
            close()
    close()
    return spans
