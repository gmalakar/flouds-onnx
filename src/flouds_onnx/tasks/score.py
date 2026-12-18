# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""
flouds_onnx.tasks.score
~~~~~~~~~~~~~~~~~~~~~~~
Cross-encoder scores (``ranker``) and class probabilities (``sc``), from the logits
the serving config names: ``score.logit_index`` picks the score, ``score.activation``
(none, sigmoid, softmax) turns logits into scores or probabilities. Inputs are
truncated to ``tokenizer.max_tokens``; for a ranker the passage is cut before the query.
Queries, passages and texts get the config's ``cleanup`` (NFKC, dashes, HTML, whitespace)
before lowercasing, like the text an embedding model stored.

A classifier also scores text pairs (``text_pairs``), encoded as the model's two segments:
an NLI model gives entailment / neutral / contradiction for (premise, hypothesis). A pair
too long for ``tokenizer.max_tokens`` is cut from its longer side (the premise, usually).

Request overrides (D4): ``batch_size`` for a ranker, when the version allows it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence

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
from flouds_onnx.tasks.text import clean_text


@dataclass(frozen=True)
class Classification:
    label: str
    scores: Dict[str, float]


def rerank(
    loaded: Any,
    query: str,
    passages: Sequence[str],
    *,
    serving: Any = None,
    overrides: Optional[Mapping[str, Any]] = None,
) -> List[float]:
    """One relevance score per passage, in the passages' order."""
    config = serving_for(loaded, serving, ("ranker",))
    require_resolved(config)
    accepted = check_overrides(config, overrides)
    if not passages:
        return []
    query = _prepare(config, query)
    tokenizer = prepare_tokenizer(loaded, config)
    batch_size = int(accepted.get("batch_size") or config.batch_size)
    scores: List[float] = [0.0] * len(passages)
    for positions, batch in length_batches([_prepare(config, p) for p in passages], batch_size, len):
        encoded = _encode_pairs(tokenizer, config, [query] * len(batch), batch)
        logits = run_encoder(loaded, config, encoder_feed(config, encoded))
        for position, score in zip(positions, _scores(logits, config.score)):
            scores[position] = float(score)
    return scores


def classify(
    loaded: Any,
    texts: Sequence[str],
    *,
    text_pairs: Optional[Sequence[str]] = None,
    serving: Any = None,
    overrides: Optional[Mapping[str, Any]] = None,
) -> List[Classification]:
    """The label and per-label scores of each text, or of each (text, text_pairs[i]) pair."""
    config = serving_for(loaded, serving, ("sc",))
    require_resolved(config)
    check_overrides(config, overrides)
    if text_pairs is not None and len(text_pairs) != len(texts):
        raise TaskError(f"{len(texts)} texts but {len(text_pairs)} text_pairs")
    tokenizer = prepare_tokenizer(loaded, config)
    firsts = [_prepare(config, t) for t in texts]
    seconds = [_prepare(config, t) for t in text_pairs] if text_pairs is not None else None
    kwargs: Dict[str, Any] = {"padding": True, "max_length": config.tokenizer.max_tokens, "return_tensors": "np"}
    results: List[Optional[Classification]] = [None] * len(firsts)

    def pair_length(i: int) -> int:
        return len(firsts[i]) + (len(seconds[i]) if seconds is not None else 0)

    for _positions, batch in length_batches(list(range(len(firsts))), config.batch_size, pair_length):
        if seconds is None:
            encoded = tokenizer([firsts[i] for i in batch], truncation=True, **kwargs)
        else:
            encoded = tokenizer([firsts[i] for i in batch], [seconds[i] for i in batch], truncation="longest_first", **kwargs)
        logits = np.asarray(run_encoder(loaded, config, encoder_feed(config, encoded)), dtype=np.float64)
        if logits.ndim == 1:
            logits = logits[:, None]
        probs = _activate(logits, config.score.activation)
        labels = list(config.labels) or [f"LABEL_{i}" for i in range(probs.shape[1])]
        if len(labels) != probs.shape[1]:
            raise TaskError(f"The model gives {probs.shape[1]} scores for {len(labels)} labels")
        for position, row in zip(batch, probs):
            scores = {label: float(value) for label, value in zip(labels, row)}
            results[position] = Classification(label=labels[int(np.argmax(row))], scores=scores)
    return [result for result in results if result is not None]


def _prepare(config: Any, text: str) -> str:
    """*text* after the config's cleanup, then lowercased when the tokenizer wants it."""
    text = clean_text(text, config.cleanup)
    return text.lower() if config.tokenizer.lowercase else text


def _encode_pairs(tokenizer: Any, config: Any, queries: List[str], passages: List[str]) -> Any:
    kwargs: Dict[str, Any] = {"padding": True, "max_length": config.tokenizer.max_tokens, "return_tensors": "np"}
    try:
        return tokenizer(queries, passages, truncation="only_second", **kwargs)
    except Exception:
        # The query alone is longer than max_tokens: cut both.
        return tokenizer(queries, passages, truncation="longest_first", **kwargs)


def _activate(logits: np.ndarray, activation: str) -> np.ndarray:
    if activation == "sigmoid":
        return 1.0 / (1.0 + np.exp(-logits))
    if activation == "softmax":
        shifted = logits - logits.max(axis=-1, keepdims=True)
        exp = np.exp(shifted)
        return exp / exp.sum(axis=-1, keepdims=True)
    return logits


def _scores(logits: Any, score: Any) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2:
        raise TaskError(f"A ranker output must be (batch, labels), not rank {values.ndim}")
    index = score.logit_index
    if not -values.shape[1] <= index < values.shape[1]:
        raise TaskError(f"score.logit_index {index} is out of range for {values.shape[1]} logits")
    return _activate(values, score.activation)[:, index]
