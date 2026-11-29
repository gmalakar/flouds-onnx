# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""
flouds_onnx.runtime.loader
~~~~~~~~~~~~~~~~~~~~~~~~~~
load_version() / unload_version(): load a model version prepared by flouds-models.

A version folder::

    <version_root>/serving.json                          the frozen serving config
    <version_root>/<kind>/<folder>/manifest.json + files  ONNX, tokenizer, config.json

Sessions and tokenizers are cached process-wide, so loading the same version again is
cheap; unload_version() evicts them.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, List, Optional

import onnxruntime as ort

from flouds_onnx.exceptions import ModelLoadError
from flouds_onnx.runtime.execution import ExecutionSettings
from flouds_onnx.runtime.session_pool import SessionPool
from flouds_onnx.runtime.strategy import SessionStrategy, strategy_for_serving
from flouds_onnx.runtime.tokenizer_cache import TokenizerCache
from flouds_onnx.serving.schemas import ENCODER_KINDS, GENERATOR_KINDS, SERVING_FILE, parse_serving
from flouds_onnx.store.manifest import MANIFEST_FILENAME, ModelManifest

log = logging.getLogger(__name__)

# Process-wide caches shared by every load_version() call.
_POOL = SessionPool()
_TOKENIZERS = TokenizerCache()


@dataclass
class LoadedModel:
    """
    Returned by load_version().

    ORT_INFERENCE_SESSION:  session is set, seq2seq_model is None.
    ORT_SEQ2SEQ_LM:         seq2seq_model is the ORTModelForSeq2SeqLM, session is None.
    ORT_CAUSAL_LM:          seq2seq_model is the ORTModelForCausalLM, session is None.

    ``serving`` is the version's serving config; ``flouds_onnx.tasks`` apply it. Use
    :meth:`thread_tokenizer` from request threads: a tokenizer is not safe to share
    across threads.

    model.run(output_names, input_feed)   - encoder models only.
    model.seq2seq_model.generate(...)     - generation models.
    """

    model_name: str
    model_for: str
    model_dir: str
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
        """Proxy to session.run(). For generation models use model.seq2seq_model.generate()."""
        if self.session is not None:
            return self.session.run(output_names, input_feed, run_options)
        raise TypeError(
            f"'{self.model_name}' has no InferenceSession (strategy={self.session_strategy.value}). "
            "Use model.seq2seq_model.generate(...) for generation."
        )

    def __repr__(self) -> str:
        return (
            f"LoadedModel(model_name={self.model_name!r}, model_for={self.model_for!r}, "
            f"strategy={self.session_strategy.value}, "
            f"session={'ready' if self.session else 'n/a'}, "
            f"seq2seq={'ready' if self.seq2seq_model else 'n/a'})"
        )


def load_version(version_root: Any, *, serving: Any = None, execution: Optional[ExecutionSettings] = None) -> LoadedModel:
    """Load the model of the version at *version_root*.

    Args:
        version_root: The version folder.
        serving: A serving config (object, dict or JSON text) used instead of
            ``<version_root>/serving.json``, e.g. to validate a version before its
            config is frozen.
        execution: Provider and thread limits; the default runs on CPU with ONNX
            Runtime's thread defaults.

    Raises:
        ModelLoadError: no or invalid serving config, a bundle kind (nothing to load),
            no or several model folders, a missing or escaping ``onnx_file``, or a
            session that fails to load (OptimumNotInstalledError for generation
            models without the ``seq2seq`` extra).
        ManifestError: the model folder's manifest.json is invalid.
        TokenizerError: the model folder has no usable tokenizer.
    """
    root = Path(version_root)
    config = _serving_config(root, serving)
    kind = str(getattr(config, "kind", ""))
    if kind not in ENCODER_KINDS and kind not in GENERATOR_KINDS:
        raise ModelLoadError(f"A '{kind}' version has no model to load", detail=str(root))
    model_dir = _model_dir(root, kind)
    manifest = ModelManifest.load(model_dir)
    if manifest.model_for != kind:
        raise ModelLoadError(f"'{model_dir}' holds a '{manifest.model_for}' model, the serving config a '{kind}' one")

    strategy = strategy_for_serving(config)
    execution = execution or ExecutionSettings()
    legacy = bool(config.tokenizer.legacy)
    tokenizer = _TOKENIZERS.get_or_load(model_dir, use_legacy=legacy)

    def tokenizer_loader() -> Any:
        return _TOKENIZERS.get_or_load(model_dir, use_legacy=legacy)

    common = {
        "model_name": manifest.model_name,
        "model_for": kind,
        "model_dir": model_dir,
        "tokenizer": tokenizer,
        "session_strategy": strategy,
        "serving": config,
        "tokenizer_loader": tokenizer_loader,
    }
    if strategy == SessionStrategy.ORT_INFERENCE_SESSION:
        session = _POOL.get_or_load_encoder(model_dir, config.onnx_file, execution)
        return LoadedModel(session=session, **common)
    if strategy == SessionStrategy.ORT_CAUSAL_LM:
        return LoadedModel(seq2seq_model=_POOL.get_or_load_causal(model_dir, execution), **common)
    return LoadedModel(seq2seq_model=_POOL.get_or_load_seq2seq(model_dir, execution), **common)


def unload_version(version_root: Any) -> bool:
    """Evict every cached session and tokenizer of the version at *version_root*.

    True if anything was evicted. Files on disk are not touched; LoadedModel objects
    still held by callers keep working until they are dropped.
    """
    sessions = _POOL.evict_under(version_root)
    tokenizers = _TOKENIZERS.evict_under(version_root)
    return sessions + tokenizers > 0


def _serving_config(root: Path, serving: Any) -> Any:
    if serving is None:
        path = root / SERVING_FILE
        if not path.is_file():
            raise ModelLoadError(f"No serving config: '{path}' does not exist and none was given")
        serving = path.read_text(encoding="utf-8")
    if isinstance(serving, (dict, str, bytes)):
        try:
            return parse_serving(serving)
        except ValueError as exc:  # pydantic.ValidationError is a ValueError
            raise ModelLoadError("Invalid serving config", detail=str(exc)) from exc
    return serving


def _model_dir(root: Path, kind: str) -> str:
    kind_dir = root / kind
    found: List[Path] = []
    if kind_dir.is_dir():
        found = sorted(d for d in kind_dir.iterdir() if d.is_dir() and (d / MANIFEST_FILENAME).is_file())
    if len(found) != 1:
        names = [d.name for d in found]
        what = "no model folder" if not found else f"several model folders {names}"
        raise ModelLoadError(f"'{kind_dir}' has {what} with a {MANIFEST_FILENAME}; a version has exactly one")
    return str(found[0])
