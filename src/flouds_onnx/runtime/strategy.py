# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""
flouds_onnx.runtime.strategy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
SessionStrategy and strategy_for_serving(): how a version is loaded follows from its
serving config alone.

  kind fe | ranker | sc | tc            -> ORT_INFERENCE_SESSION (one graph, onnx_file)
  kind s2s, or llm with strategy seq2seq -> ORT_SEQ2SEQ_LM (ORTModelForSeq2SeqLM)
  kind llm with strategy decoder         -> ORT_CAUSAL_LM (ORTModelForCausalLM)
  anything else (docling bundles)        -> ValueError, nothing to load
"""
from __future__ import annotations

from enum import Enum
from typing import Any

_ENCODER_ONLY_TYPES = {"fe", "sc", "tc", "ranker"}


class SessionStrategy(str, Enum):
    ORT_INFERENCE_SESSION = "ort_inference_session"
    ORT_SEQ2SEQ_LM = "ort_seq2seq_lm"
    ORT_CAUSAL_LM = "ort_causal_lm"


def strategy_for_serving(serving: Any) -> SessionStrategy:
    """The strategy a serving config asks for: encoders run one graph, ``s2s`` and a
    seq2seq ``llm`` load ORTModelForSeq2SeqLM, a decoder ``llm`` ORTModelForCausalLM."""
    kind = str(getattr(serving, "kind", ""))
    if kind == "s2s":
        return SessionStrategy.ORT_SEQ2SEQ_LM
    if kind == "llm":
        if getattr(serving, "strategy", "decoder") == "seq2seq":
            return SessionStrategy.ORT_SEQ2SEQ_LM
        return SessionStrategy.ORT_CAUSAL_LM
    if kind in _ENCODER_ONLY_TYPES:
        return SessionStrategy.ORT_INFERENCE_SESSION
    raise ValueError(f"Kind '{kind}' has no ONNX session (bundles are not loaded)")
