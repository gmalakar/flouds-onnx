# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""
flouds_onnx.tasks._common
~~~~~~~~~~~~~~~~~~~~~~~~~
What every task shares: the serving config to apply, the request-override check
(D4: only the fields the version allows, within its bounds), the encoder feed built
from the config's ``inputs`` map, and batching.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, TypeVar

import numpy as np

from flouds_onnx.serving.schemas import parse_serving

T = TypeVar("T")


class TaskError(ValueError):
    """The request cannot be served as asked (bad input or a refused override)."""


class OverrideError(TaskError):
    """A request field the serving config does not allow, or a value out of its bounds."""


def serving_for(loaded: Any, serving: Any, kinds: Sequence[str]) -> Any:
    """The serving config to apply: the one given (a model or a dict, e.g. from a
    deployment spec) or the loaded model's own; its kind must be one of *kinds*."""
    config = serving if serving is not None else getattr(loaded, "serving", None)
    if config is None:
        raise TaskError(f"'{getattr(loaded, 'model_name', '?')}' has no serving config (serving.json)")
    if isinstance(config, (dict, str, bytes)):
        config = parse_serving(config)
    if config.kind not in kinds:
        raise TaskError(f"A '{config.kind}' model cannot do this (needs {', '.join(kinds)})")
    return config


def check_overrides(serving: Any, overrides: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """The request overrides the serving config allows (unset values dropped).

    Raises:
        OverrideError: A field the version does not allow, or a value out of bounds.
    """
    accepted: Dict[str, Any] = {}
    rules = serving.request_overrides
    for name, value in (overrides or {}).items():
        if value is None:
            continue
        rule = rules.get(name)
        if rule is None:
            allowed = ", ".join(sorted(rules)) or "none"
            raise OverrideError(f"'{name}' cannot be set per request for this model (allowed: {allowed})")
        if not rule.allows(value):
            if rule.choices is not None:
                raise OverrideError(f"'{name}' must be one of {rule.choices}")
            raise OverrideError(f"'{name}' must be between {rule.min} and {rule.max}")
        accepted[name] = value
    return accepted


def require_resolved(serving: Any) -> None:
    if not serving.resolved:
        raise TaskError("The serving config has no graph inputs/output (it was never resolved)")


def encoder_feed(serving: Any, encoded: Mapping[str, Any]) -> Dict[str, np.ndarray]:
    """The graph inputs, each from its source in ``serving.inputs``."""
    ids = np.asarray(encoded["input_ids"], dtype=np.int64)
    feed: Dict[str, np.ndarray] = {}
    for name, source in serving.inputs.items():
        if source == "input_ids":
            value = ids
        elif source == "attention_mask":
            value = np.asarray(encoded.get("attention_mask", np.ones_like(ids)), dtype=np.int64)
        elif source == "token_type_ids":
            value = np.asarray(encoded.get("token_type_ids", np.zeros_like(ids)), dtype=np.int64)
        elif source == "position_ids":
            value = np.broadcast_to(np.arange(ids.shape[1], dtype=np.int64), ids.shape).copy()
        elif source == "ones":
            value = np.ones_like(ids)
        else:
            value = np.zeros_like(ids)
        feed[name] = value
    return feed


def run_encoder(loaded: Any, serving: Any, feed: Mapping[str, np.ndarray]) -> np.ndarray:
    if getattr(loaded, "session", None) is None:
        raise TaskError(f"'{getattr(loaded, 'model_name', '?')}' has no encoder session")
    return np.asarray(loaded.session.run([serving.output], dict(feed))[0])


def prepare_tokenizer(loaded: Any, serving: Any) -> Any:
    """This thread's tokenizer, truncating on the side the config says."""
    tokenizer = loaded.thread_tokenizer() if hasattr(loaded, "thread_tokenizer") else loaded.tokenizer
    side = serving.tokenizer.truncation
    if getattr(tokenizer, "truncation_side", side) != side:
        tokenizer.truncation_side = side
    return tokenizer


def length_batches(items: Sequence[T], size: int, length: Callable[[T], int]) -> Iterator[Tuple[List[int], List[T]]]:
    """``(positions, batch)`` of at most *size* items of similar *length*, shortest first.

    A batch is padded to its longest item, so grouping items of similar length avoids
    running the model over padding; *positions* puts each result back in input order.
    The sort is stable, so equal lengths keep their order.
    """
    order = sorted(range(len(items)), key=lambda i: length(items[i]))
    step = max(1, size)
    for start in range(0, len(order), step):
        positions = order[start : start + step]
        yield positions, [items[i] for i in positions]
