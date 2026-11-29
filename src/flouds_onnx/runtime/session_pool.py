# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""
flouds_onnx.runtime.session_pool
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Thread-safe LRU caches for loaded sessions.

Two caches:
  encoders   - ort.InferenceSession   (fe, ranker, sc)
  generators - ORTModelForSeq2SeqLM   (s2s, seq2seq llm) and
               ORTModelForCausalLM    (decoder llm)

Cache keys start with the normalised model folder followed by "#", then what else
decides the session: the strategy, the execution settings (provider, thread limits)
and, for encoders, the ONNX file. Double-checked locking per key prevents duplicate
loads under concurrency.
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Any, Callable, Dict

import onnxruntime as ort

from flouds_onnx.runtime.execution import ExecutionSettings
from flouds_onnx.runtime.ort_seq2seq import load_causal, load_seq2seq
from flouds_onnx.runtime.ort_session import load_inference_session
from flouds_onnx.utils.concurrent_dict import ConcurrentDict

log = logging.getLogger(__name__)

ENCODER_CACHE_MAX = 8
GENERATOR_CACHE_MAX = 4


def normalize_dir(path: Any) -> str:
    return os.path.realpath(os.path.abspath(str(path)))


class SessionPool:

    def __init__(self, encoder_max: int = ENCODER_CACHE_MAX, generator_max: int = GENERATOR_CACHE_MAX) -> None:
        self._encoders: ConcurrentDict[ort.InferenceSession] = ConcurrentDict("encoders", encoder_max)
        self._generators: ConcurrentDict[Any] = ConcurrentDict("generators", generator_max)
        self._load_locks: Dict[str, threading.Lock] = {}
        self._lock_registry = threading.Lock()

    def get_or_load_encoder(self, model_dir: str, onnx_file: str, execution: ExecutionSettings) -> ort.InferenceSession:
        key = f"{normalize_dir(model_dir)}#encoder#{execution.cache_key()}#{onnx_file}"
        return self._get_or_load(self._encoders, key, lambda: load_inference_session(model_dir, onnx_file, execution))

    def get_or_load_seq2seq(self, model_dir: str, execution: ExecutionSettings) -> Any:
        key = f"{normalize_dir(model_dir)}#seq2seq#{execution.cache_key()}"
        return self._get_or_load(self._generators, key, lambda: load_seq2seq(model_dir, execution))

    def get_or_load_causal(self, model_dir: str, execution: ExecutionSettings) -> Any:
        key = f"{normalize_dir(model_dir)}#causal#{execution.cache_key()}"
        return self._get_or_load(self._generators, key, lambda: load_causal(model_dir, execution))

    def evict(self, model_dir: str) -> int:
        """Evict every cached session of exactly *model_dir*. Returns the count removed."""
        # "<dir>#" keeps "all-MiniLM-L6" from also evicting "all-MiniLM-L6-v2".
        return self._evict_prefix(normalize_dir(model_dir) + "#")

    def evict_under(self, root: Any) -> int:
        """Evict every cached session of a model folder below *root*. Returns the count removed."""
        return self._evict_prefix(normalize_dir(root) + os.sep)

    def contains(self, model_dir: str) -> bool:
        """True if any session of exactly *model_dir* is cached."""
        prefix = normalize_dir(model_dir) + "#"
        return any(key.startswith(prefix) for cache in (self._encoders, self._generators) for key in cache.keys())

    def stats(self) -> dict:
        return {"encoder": self._encoders.stats(), "generator": self._generators.stats()}

    def clear(self) -> int:
        return self._encoders.clear() + self._generators.clear()

    def _evict_prefix(self, prefix: str) -> int:
        total = self._encoders.remove_prefix(prefix) + self._generators.remove_prefix(prefix)
        if total:
            log.info("session_pool: evicted %d session(s) under '%s'", total, prefix)
        return total

    def _get_or_load(self, cache: ConcurrentDict[Any], key: str, load: Callable[[], Any]) -> Any:
        cached = cache.get(key)
        if cached is not None:
            return cached
        with self._load_lock(key):
            cached = cache.get(key)
            if cached is not None:
                return cached
            log.debug("session_pool: MISS - loading %s", key)
            value = load()
            cache.put(key, value)
            return value

    def _load_lock(self, key: str) -> threading.Lock:
        with self._lock_registry:
            if key not in self._load_locks:
                self._load_locks[key] = threading.Lock()
            return self._load_locks[key]
