# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""
flouds_onnx.tasks.embed
~~~~~~~~~~~~~~~~~~~~~~~
Embeddings from an ``fe`` version, exactly as its serving config says:

1. cleanup (NFKC, HTML, whitespace, optional emoji / non-ASCII removal), then
   lowercasing when ``tokenizer.lowercase`` is set;
2. chunking by tokens: ``token`` windows (with overlap), or ``sentence`` /
   ``paragraph`` units packed into chunks of at most ``size_tokens`` (a unit longer
   than that is split into token windows), or ``none`` (one chunk, truncated); the
   tokens of the prompt (below) count toward each chunk's size;
3. the prompt for the caller's ``input_type`` (``prompts.query`` or
   ``prompts.passage``, e.g. e5's ``query: ``) before every chunk; none when the
   caller gives no ``input_type`` or the config has no such prompt. The returned
   chunk texts are without it;
4. one ``session.run`` per ``batch_size`` chunks across all texts, chunks of similar
   length together (less padding), results back in order;
5. pooling over the attention mask, then ``output_dimension`` (matryoshka) and L2
   normalisation;
6. ``join``: the chunk vectors' mean or max (normalised again), or none.

Request overrides (D4): ``chunk_size_tokens`` and ``output_dimension``, when the
version allows them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import numpy as np

from flouds_onnx.serving.compile import l2_normalize, pool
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
from flouds_onnx.tasks.text import clean_text, split_units

InputType = Literal["query", "passage"]
INPUT_TYPES: Tuple[str, ...] = ("query", "passage")


@dataclass(frozen=True)
class EmbeddedChunk:
    text: str
    vector: List[float]


@dataclass(frozen=True)
class Embedding:
    """One input text: its chunks and, unless ``join`` is ``none``, one vector for all."""

    chunks: List[EmbeddedChunk]
    vector: Optional[List[float]]
    dimension: int


def embed(
    loaded: Any,
    texts: Sequence[str],
    *,
    serving: Any = None,
    overrides: Optional[Mapping[str, Any]] = None,
    input_type: Optional[InputType] = None,
) -> List[Embedding]:
    """Embed *texts* with the version's serving config (or *serving*).

    *input_type* says what the texts are: ``query`` (a search query) or ``passage``
    (a document to index); the config's prompt for it goes before every chunk. None:
    no prompt.

    Raises:
        TaskError: An empty text, an unknown input_type, a refused override or a
            config that cannot run.
    """
    if input_type is not None and input_type not in INPUT_TYPES:
        raise TaskError(f"input_type must be one of {list(INPUT_TYPES)}, not '{input_type}'")
    config = serving_for(loaded, serving, ("fe",))
    require_resolved(config)
    accepted = check_overrides(config, overrides)
    output_dimension = _output_dimension(config, accepted.get("output_dimension"))
    tokenizer = prepare_tokenizer(loaded, config)
    prompt = getattr(config.prompts, input_type) if input_type else ""
    reserved = len(_ids(tokenizer, prompt)) if prompt else 0

    chunked: List[List[str]] = []
    for text in texts:
        cleaned = clean_text(text, config.cleanup)
        if config.tokenizer.lowercase:
            cleaned = cleaned.lower()
        if not cleaned:
            raise TaskError("Nothing to embed: the text is empty after cleanup")
        chunked.append(_chunks(tokenizer, config, cleaned, accepted.get("chunk_size_tokens"), reserved))

    flat = [chunk for chunks in chunked for chunk in chunks]
    if prompt:
        flat = [prompt + _fit(tokenizer, config, chunk, reserved) for chunk in flat]
    vectors: List[np.ndarray] = [np.empty(0)] * len(flat)
    for positions, batch in length_batches(flat, config.batch_size, len):
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=config.tokenizer.max_tokens,
            return_tensors="np",
        )
        hidden = run_encoder(loaded, config, encoder_feed(config, encoded))
        pooled = pool(hidden, encoded.get("attention_mask"), config.pooling)
        if output_dimension is not None:
            pooled = pooled[:, :output_dimension]
        if config.normalize:
            pooled = l2_normalize(pooled)
        for position, vector in zip(positions, pooled):
            vectors[position] = vector

    results: List[Embedding] = []
    position = 0
    for chunks in chunked:
        own = np.stack(vectors[position : position + len(chunks)])
        position += len(chunks)
        joined = _join(own, config.chunking.join, config.normalize)
        results.append(
            Embedding(
                chunks=[EmbeddedChunk(text=t, vector=v.tolist()) for t, v in zip(chunks, own)],
                vector=joined.tolist() if joined is not None else None,
                dimension=int(own.shape[1]),
            )
        )
    return results


def _output_dimension(config: Any, requested: Optional[int]) -> Optional[int]:
    if requested is None:
        return None
    requested = int(requested)
    if requested == config.dimension:
        return None
    if requested not in config.matryoshka_dims:
        allowed = sorted({*config.matryoshka_dims, *([config.dimension] if config.dimension else [])})
        raise TaskError(f"output_dimension {requested} is not one this model was trained for ({allowed})")
    return requested


def _join(vectors: np.ndarray, how: str, normalize: bool) -> Optional[np.ndarray]:
    if how == "none":
        return None
    joined = vectors.max(axis=0) if how == "max" else vectors.mean(axis=0)
    return l2_normalize(joined) if normalize else joined


# ---------------------------------------------------------------- chunking


def _chunks(tokenizer: Any, config: Any, text: str, size_override: Optional[int], reserved: int) -> List[str]:
    """*text* in chunks that fit with *reserved* (the prompt's) tokens added."""
    strategy = config.chunking.strategy
    if strategy == "none":
        return [text]
    size = int(size_override or config.chunking.size_tokens or config.tokenizer.max_tokens)
    size = min(size, config.tokenizer.max_tokens)
    budget = max(1, size - _special_count(tokenizer) - reserved)
    if strategy == "token":
        return _token_windows(tokenizer, text, budget, config.chunking.overlap_tokens)
    chunks: List[str] = []
    current: List[str] = []
    used = 0
    for unit in split_units(text, strategy):
        count = len(_ids(tokenizer, unit))
        if count > budget:
            if current:
                chunks.append(" ".join(current))
                current, used = [], 0
            chunks.extend(_token_windows(tokenizer, unit, budget, 0))
            continue
        if current and used + count > budget:
            chunks.append(" ".join(current))
            current, used = [], 0
        current.append(unit)
        used += count
    if current:
        chunks.append(" ".join(current))
    return chunks or [text]


def _fit(tokenizer: Any, config: Any, chunk: str, reserved: int) -> str:
    """*chunk* cut to the tokens left after the prompt, from the side the config
    truncates, so the tokenizer's own truncation never cuts the prompt off (only
    chunking ``none`` gives chunks that can be too long)."""
    budget = max(1, config.tokenizer.max_tokens - _special_count(tokenizer) - reserved)
    left = config.tokenizer.truncation == "left"
    spans = _offsets(tokenizer, chunk)
    if spans is not None:
        if len(spans) <= budget:
            return chunk
        part = spans[-budget:] if left else spans[:budget]
        return chunk[part[0][0] : part[-1][1]]
    ids = _ids(tokenizer, chunk)
    if len(ids) <= budget:
        return chunk
    return str(tokenizer.decode(ids[-budget:] if left else ids[:budget]))


def _special_count(tokenizer: Any) -> int:
    try:
        return int(tokenizer.num_special_tokens_to_add(pair=False))
    except Exception:
        return 0


def _ids(tokenizer: Any, text: str) -> List[int]:
    return list(tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"])


def _token_windows(tokenizer: Any, text: str, budget: int, overlap: int) -> List[str]:
    """*text* in windows of *budget* tokens, *overlap* tokens shared between windows;
    the windows are cut from the original text when the tokenizer gives offsets."""
    spans = _offsets(tokenizer, text)
    step = max(1, budget - min(overlap, budget - 1))
    windows: List[str] = []
    if spans is not None:
        for start in range(0, len(spans), step):
            part = spans[start : start + budget]
            windows.append(text[part[0][0] : part[-1][1]].strip())
            if start + budget >= len(spans):
                break
    else:
        ids = _ids(tokenizer, text)
        for start in range(0, len(ids), step):
            windows.append(str(tokenizer.decode(ids[start : start + budget])).strip())
            if start + budget >= len(ids):
                break
    return [w for w in windows if w] or [text]


def _offsets(tokenizer: Any, text: str) -> Optional[List[Tuple[int, int]]]:
    if not getattr(tokenizer, "is_fast", False):
        return None
    encoded: Dict[str, Any] = tokenizer(text, add_special_tokens=False, truncation=False, return_offsets_mapping=True)
    spans = [(int(a), int(b)) for a, b in encoded["offset_mapping"] if b > a]
    return spans or None
