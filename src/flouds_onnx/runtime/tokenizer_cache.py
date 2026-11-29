# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""
flouds_onnx.runtime.tokenizer_cache
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Per-thread tokenizer cache.

Tokenizers are kept per thread because fast (Rust) tokenizers are not safe to use from
several threads at once when padding or truncation settings change between calls.

Two things are shared between threads:

* a generation number per model folder. ``evict()`` increases it, and a thread whose
  cached tokenizer carries an older generation reloads on next use, so an unload
  reaches every thread, not only the one that asked for it.
* the per-thread size limit, so a long-lived worker thread does not accumulate one
  tokenizer for every model it has ever served.

Tokenizers load from the model folder only (``local_files_only``): the requested mode
first, then legacy (slow) mode. Nothing is downloaded.

Cache key: "<abs_model_dir>#legacy=<0|1>"
"""
from __future__ import annotations

import logging
import os
import threading
from collections import OrderedDict
from typing import Any, Callable, Dict, Set, Tuple

from flouds_onnx.exceptions import TokenizerError

log = logging.getLogger(__name__)

TOKENIZER_CACHE_MAX = 16


class TokenizerCache:

    def __init__(self, max_per_thread: int = TOKENIZER_CACHE_MAX) -> None:
        if max_per_thread < 1:
            raise ValueError("max_per_thread must be >= 1")
        self._local = threading.local()
        self._max_per_thread = max_per_thread
        self._generations: Dict[str, int] = {}
        self._loaded: Set[str] = set()
        self._lock = threading.Lock()

    def get_or_load(self, model_dir: str, use_legacy: bool = False) -> Any:
        prefix = self._dir_prefix(model_dir)
        key = f"{prefix}legacy={int(use_legacy)}"
        with self._lock:
            generation = self._generations.get(prefix, 0)
        store = self._store()
        cached = store.get(key)
        if cached is not None and cached[0] == generation:
            store.move_to_end(key)
            return cached[1]
        tokenizer = self._load(model_dir, use_legacy)
        with self._lock:
            self._loaded.add(prefix)
        store[key] = (generation, tokenizer)
        store.move_to_end(key)
        while len(store) > self._max_per_thread:
            store.popitem(last=False)
        return tokenizer

    def evict(self, model_dir: str) -> bool:
        """Drop every thread's tokenizers for exactly *model_dir*. True if any thread had loaded one."""
        target = self._dir_prefix(model_dir)
        return self._evict(lambda prefix: prefix == target) > 0

    def evict_under(self, root: Any) -> int:
        """Drop every thread's tokenizers of the model folders below *root*. Returns how many folders."""
        root_prefix = os.path.realpath(os.path.abspath(str(root))) + os.sep
        return self._evict(lambda prefix: prefix.startswith(root_prefix))

    def _evict(self, matches: Callable[[str], bool]) -> int:
        # Other threads notice the new generation and reload the next time they ask;
        # this thread's entries are removed now.
        with self._lock:
            known = {p for p in self._loaded if matches(p)}
            self._loaded -= known
            for prefix in known:
                self._generations[prefix] = self._generations.get(prefix, 0) + 1
        store = self._store()
        for k in [k for k in list(store.keys()) if matches(k.rsplit("legacy=", 1)[0])]:
            del store[k]
        return len(known)

    def _store(self) -> "OrderedDict[str, Tuple[int, Any]]":
        if not hasattr(self._local, "tokenizers"):
            self._local.tokenizers = OrderedDict()
        return self._local.tokenizers

    @staticmethod
    def _dir_prefix(model_dir: str) -> str:
        return os.path.realpath(os.path.abspath(model_dir)) + "#"

    @staticmethod
    def _load(model_dir: str, use_legacy: bool) -> Any:
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise TokenizerError("transformers is required for tokenizer loading.") from exc

        errors = []
        modes = [use_legacy] if use_legacy else [False, True]
        for legacy in modes:
            try:
                tok = AutoTokenizer.from_pretrained(
                    model_dir, local_files_only=True, use_fast=not legacy
                )  # nosec B615 - local files only, no download
                log.info("TokenizerCache: ready%s - %s", " (legacy)" if legacy else "", os.path.basename(model_dir))
                return tok
            except Exception as exc:
                errors.append(f"{'legacy' if legacy else 'fast'}: {type(exc).__name__}: {exc}")
                log.warning("TokenizerCache: %s load failed for '%s' (%s)", "legacy" if legacy else "fast", model_dir, exc)
        raise TokenizerError(f"Could not load tokenizer from '{model_dir}'", detail="; ".join(errors))
