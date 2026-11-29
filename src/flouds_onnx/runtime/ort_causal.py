# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""
flouds_onnx.runtime.ort_causal
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Loads an ORTModelForCausalLM from a local model directory: decoder-only ``llm``
versions (serving ``strategy: decoder``). The KV cache is used when the export has
one (optimum decides from the graph).
"""
from __future__ import annotations

import logging
from typing import Any

from flouds_onnx.exceptions import ModelLoadError, OptimumNotInstalledError

log = logging.getLogger(__name__)


class OrtCausalLMLoader:
    @staticmethod
    def load(model_dir: str, provider: str = "CPUExecutionProvider", *, strict_provider: bool = False) -> Any:
        """Returns an ORTModelForCausalLM. Raises OptimumNotInstalledError or ModelLoadError."""
        try:
            from optimum.onnxruntime import ORTModelForCausalLM
        except ImportError as exc:
            raise OptimumNotInstalledError() from exc

        from flouds_onnx.runtime.ort_session import resolve_provider

        resolved_provider = resolve_provider(provider, strict_provider)
        kwargs: dict[str, Any] = {"local_files_only": True}
        if resolved_provider != "CPUExecutionProvider":
            kwargs["provider"] = resolved_provider
        try:
            model = ORTModelForCausalLM.from_pretrained(model_dir, **kwargs)
        except Exception as exc:
            raise ModelLoadError(f"ORTModelForCausalLM failed for '{model_dir}'", detail=str(exc)) from exc
        log.info("OrtCausalLMLoader: decoder model ready — %s", model_dir)
        return model
