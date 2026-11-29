# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""
flouds_onnx.runtime.loader
~~~~~~~~~~~~~~~~~~~~~~~~~~
ModelLoader — main orchestrator.
LoadedModel — the object returned to all callers.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, List, Optional

import onnxruntime as ort

from flouds_onnx.config.model_config import ModelConfig
from flouds_onnx.config.settings import FloudsOnnxSettings
from flouds_onnx.exceptions import ModelNotFoundError
from flouds_onnx.runtime.session_pool import SessionPool
from flouds_onnx.runtime.strategy import SessionStrategy, resolve_strategy, strategy_for_serving
from flouds_onnx.runtime.tokenizer_cache import TokenizerCache
from flouds_onnx.serving.schemas import SERVING_FILE, parse_serving
from flouds_onnx.store.manifest import ModelManifest
from flouds_onnx.store.registry import ModelRegistry

log = logging.getLogger(__name__)


@dataclass
class LoadedModel:
    """
    Returned by create_model() / load_model().

    ORT_INFERENCE_SESSION:  session is set, seq2seq_model is None.
    ORT_SEQ2SEQ_LM:         seq2seq_model is set, session is None.
    ORT_CAUSAL_LM:          seq2seq_model is the ORTModelForCausalLM, session is None.

    ``serving`` is the version's frozen serving config (``serving.json`` at the store
    root, flouds-platform ADR-031) when there is one; ``flouds_onnx.tasks`` apply it.
    Use :meth:`thread_tokenizer` from request threads: a tokenizer is not safe to share
    across threads.

    model.run(output_names, input_feed)   — encoder models only.
    model.seq2seq_model.generate(...)     — seq2seq models.
    """

    model_name: str
    model_for: str
    model_dir: str
    config: ModelConfig
    tokenizer: Any
    session_strategy: SessionStrategy
    session: Optional[ort.InferenceSession] = field(default=None)
    seq2seq_model: Optional[Any] = field(default=None)
    serving: Optional[Any] = field(default=None)
    tokenizer_loader: Optional[Callable[[], Any]] = field(default=None, repr=False, compare=False)

    @property
    def is_seq2seq(self) -> bool:
        return self.session_strategy == SessionStrategy.ORT_SEQ2SEQ_LM

    @property
    def is_causal(self) -> bool:
        return self.session_strategy == SessionStrategy.ORT_CAUSAL_LM

    def thread_tokenizer(self) -> Any:
        """This thread's tokenizer for the model (loaded once per thread)."""
        return self.tokenizer_loader() if self.tokenizer_loader is not None else self.tokenizer

    def run(self, output_names: Any, input_feed: Any, run_options: Any = None) -> Any:
        """Proxy to session.run(). For seq2seq use model.seq2seq_model.generate() instead."""
        if self.session is not None:
            return self.session.run(output_names, input_feed, run_options)
        raise TypeError(
            f"'{self.model_name}' uses ORTModelForSeq2SeqLM (strategy={self.session_strategy}). "
            "Use model.seq2seq_model.generate(...) for generation."
        )

    def __repr__(self) -> str:
        return (
            f"LoadedModel(model_name={self.model_name!r}, model_for={self.model_for!r}, "
            f"strategy={self.session_strategy.value}, "
            f"session={'ready' if self.session else 'n/a'}, "
            f"seq2seq={'ready' if self.seq2seq_model else 'n/a'})"
        )


class ModelLoader:
    """Orchestrates ModelRegistry + SessionPool + TokenizerCache."""

    def __init__(self, settings: Optional[FloudsOnnxSettings] = None) -> None:
        self._settings = settings or FloudsOnnxSettings()
        self._registry = ModelRegistry(self._settings)
        self._pool = SessionPool(
            encoder_max=self._settings.encoder_cache_max,
            seq2seq_max=self._settings.seq2seq_cache_max,
            strict_provider=self._settings.strict_provider,
            intra_op_num_threads=self._settings.intra_op_num_threads,
            inter_op_num_threads=self._settings.inter_op_num_threads,
        )
        self._tokenizers = TokenizerCache(
            max_per_thread=self._settings.tokenizer_cache_max,
            allow_hub_fallback=self._settings.allow_hub_tokenizer_fallback,
        )

    # ── Store verbs ───────────────────────────────────────────────────────────

    def pull(
        self,
        model_name: str,
        model_for: str = "fe",
        task: Optional[str] = None,
        force: bool = False,
        config: Optional[ModelConfig] = None,
        **kwargs: Any,
    ) -> ModelManifest:
        """Ensure artifact is on disk; export if missing. kwargs forwarded to ExporterBridge."""
        return self._registry.pull(
            model_name=model_name,
            model_for=model_for,
            task=task,
            force=force,
            config=config,
            **kwargs,
        )

    def list(self) -> List[ModelManifest]:
        return self._registry.list()

    def get_manifest(self, model_name: str, model_for: str = "fe") -> Optional[ModelManifest]:
        return self._registry.get_manifest(model_name, model_for)

    def remove(self, model_name: str, model_for: str = "fe") -> bool:
        model_dir = self._registry.model_dir_path(model_name, model_for)
        self._pool.evict(model_dir)
        self._tokenizers.evict(model_dir)
        return self._registry.remove(model_name, model_for)

    # ── Runtime verbs ─────────────────────────────────────────────────────────

    def create_model(
        self,
        model_name: str,
        model_for: str = "fe",
        task: Optional[str] = None,
        force_pull: bool = False,
        config: Optional[ModelConfig] = None,
        **kwargs: Any,
    ) -> LoadedModel:
        """Pull (auto-export if missing) then load session. Idempotent."""
        manifest = self._registry.pull(
            model_name=model_name,
            model_for=model_for,
            task=task,
            force=force_pull,
            config=config,
            **kwargs,
        )
        return self._build(manifest)

    def load_model(self, model_name: str, model_for: str = "fe", serving: Any = None) -> LoadedModel:
        """Load a model already on disk. No auto-pull. Raises ModelNotFoundError if absent.

        *serving* (a serving config, or its dict) is used instead of ``serving.json``."""
        if not self._registry.exists(model_name, model_for):
            raise ModelNotFoundError(f"Model '{model_name}' (model_for={model_for}) not in local store. " "Use create_model() to auto-pull.")
        manifest = self._registry.get_manifest(model_name, model_for)
        if manifest is None:
            raise ModelNotFoundError(f"Manifest for '{model_name}' (model_for={model_for}) could not be read.")
        return self._build(manifest, serving=serving)

    def reload(self, model_name: str, model_for: str = "fe") -> LoadedModel:
        """Evict session from RAM and re-load from disk (hot-reload)."""
        if not self._registry.exists(model_name, model_for):
            raise ModelNotFoundError(f"Cannot reload '{model_name}' — not in local store.")
        model_dir = self._registry.model_dir_path(model_name, model_for)
        self._pool.evict(model_dir)
        self._tokenizers.evict(model_dir)
        manifest = self._registry.get_manifest(model_name, model_for)
        if manifest is None:
            raise ModelNotFoundError(f"Manifest for '{model_name}' (model_for={model_for}) could not be read.")
        log.info("reload: re-loading '%s/%s'", model_for, model_name)
        return self._build(manifest)

    def unload(self, model_name: str, model_for: str = "fe") -> bool:
        """Evict session from RAM; keep files on disk."""
        model_dir = self._registry.model_dir_path(model_name, model_for)
        evicted = self._pool.evict(model_dir)
        self._tokenizers.evict(model_dir)
        return evicted > 0

    def is_loaded(self, model_name: str, model_for: str = "fe") -> bool:
        model_dir = self._registry.model_dir_path(model_name, model_for)
        return self._pool.contains(model_dir)

    def cache_stats(self) -> dict[str, Any]:
        return self._pool.stats()

    # ── Internal ──────────────────────────────────────────────────────────────

    def read_serving(self) -> Optional[Any]:
        """The serving config at the store root (``serving.json``), or None."""
        path = Path(self._settings.models_root) / SERVING_FILE
        if not path.is_file():
            return None
        return parse_serving(path.read_text(encoding="utf-8"))

    def _build(self, manifest: ModelManifest, serving: Any = None) -> LoadedModel:
        config = manifest.config or ModelConfig(model_name=manifest.model_name, model_for=manifest.model_for)
        if serving is None:
            serving = self.read_serving()
            if serving is not None and serving.kind != manifest.model_for:
                serving = None  # the store root holds another kind's version
        elif isinstance(serving, (dict, str, bytes)):
            serving = parse_serving(serving)
        strategy = strategy_for_serving(serving) if serving is not None else resolve_strategy(config)
        model_dir = self._registry.model_dir_path(manifest.model_name, manifest.model_for)
        provider = self._settings.session_provider
        tok_settings = getattr(serving, "tokenizer", None)
        legacy = bool(tok_settings.legacy) if tok_settings is not None else config.legacy_tokenizer
        tokenizer = self._tokenizers.get_or_load(model_dir, use_legacy=legacy)
        cache = self._tokenizers

        def tokenizer_loader() -> Any:
            return cache.get_or_load(model_dir, use_legacy=legacy)

        common = {
            "model_name": manifest.model_name,
            "model_for": manifest.model_for,
            "model_dir": model_dir,
            "config": config,
            "tokenizer": tokenizer,
            "session_strategy": strategy,
            "serving": serving,
            "tokenizer_loader": tokenizer_loader,
        }
        if strategy == SessionStrategy.ORT_INFERENCE_SESSION:
            onnx_file = getattr(serving, "onnx_file", None)
            session = self._pool.get_or_load_encoder(model_dir, config, provider, onnx_file=onnx_file)
            return LoadedModel(session=session, seq2seq_model=None, **common)
        if strategy == SessionStrategy.ORT_CAUSAL_LM:
            causal = self._pool.get_or_load_causal(model_dir, provider)
            return LoadedModel(session=None, seq2seq_model=causal, **common)
        seq2seq = self._pool.get_or_load_seq2seq(model_dir, config, provider)
        return LoadedModel(session=None, seq2seq_model=seq2seq, **common)
