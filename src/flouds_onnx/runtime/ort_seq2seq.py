# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""
flouds_onnx.runtime.ort_seq2seq
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Loads optimum's ORTModelForSeq2SeqLM (``s2s`` and seq2seq ``llm`` versions, without the
KV cache) and ORTModelForCausalLM (decoder ``llm`` versions; optimum uses the KV cache
when the export has one) from a local model folder. Needs the ``seq2seq`` extra.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

from flouds_onnx.exceptions import ModelLoadError, OptimumNotInstalledError
from flouds_onnx.runtime.execution import CPU_PROVIDER, ExecutionSettings

log = logging.getLogger(__name__)

# The graph optimum's ORTModelForCausalLM loads first: a merged decoder with KV cache.
CAUSAL_GRAPH = "model.onnx"


def _load_kwargs(execution: ExecutionSettings) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {"local_files_only": True}
    provider = execution.resolved_provider()
    if provider != CPU_PROVIDER:
        # Optimum's own default is CPU; only name the provider when it differs.
        kwargs["provider"] = provider
    options = execution.session_options()
    if options is not None:
        kwargs["session_options"] = options
    return kwargs


def load_seq2seq(model_dir: str, execution: ExecutionSettings) -> Any:
    """An ORTModelForSeq2SeqLM (``use_cache=False``). Raises OptimumNotInstalledError or ModelLoadError."""
    try:
        from optimum.onnxruntime import ORTModelForSeq2SeqLM
    except ImportError as exc:
        raise OptimumNotInstalledError() from exc

    kwargs = {"use_cache": False, **_load_kwargs(execution)}
    try:
        model = ORTModelForSeq2SeqLM.from_pretrained(model_dir, **kwargs)
    except Exception as exc:
        raise ModelLoadError(f"ORTModelForSeq2SeqLM failed for '{model_dir}'", detail=str(exc)) from exc

    # Compatibility patch: absent in some optimum builds.
    if not hasattr(model, "_supports_cache_class"):
        model._supports_cache_class = False
    log.info("ort_seq2seq: seq2seq model ready - %s", model_dir)
    return model


def load_causal(model_dir: str, execution: ExecutionSettings) -> Any:
    """An ORTModelForCausalLM from the folder's ``model.onnx`` (or its only graph).
    Raises OptimumNotInstalledError, or ModelLoadError (also when several graphs and
    no ``model.onnx`` leave the choice open)."""
    try:
        from optimum.onnxruntime import ORTModelForCausalLM
    except ImportError as exc:
        raise OptimumNotInstalledError() from exc

    graphs = sorted(p.relative_to(model_dir).as_posix() for p in Path(model_dir).rglob("*.onnx"))
    if CAUSAL_GRAPH not in graphs and len(graphs) > 1:
        # optimum would load the first match and only log a warning.
        raise ModelLoadError(
            f"A decoder llm folder holds one graph, {CAUSAL_GRAPH}; '{model_dir}' has several",
            detail=", ".join(graphs),
        )
    try:
        model = ORTModelForCausalLM.from_pretrained(model_dir, **_load_kwargs(execution))
    except Exception as exc:
        raise ModelLoadError(f"ORTModelForCausalLM failed for '{model_dir}'", detail=str(exc)) from exc
    log.info("ort_seq2seq: decoder model ready - %s", model_dir)
    return model
