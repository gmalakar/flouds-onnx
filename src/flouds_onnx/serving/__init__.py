# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""
flouds_onnx.serving
~~~~~~~~~~~~~~~~~~~
How a model version is served: the serving config schemas (one per kind), the
defaults a new version starts with, resolution against the graph's IO signature,
pooling and normalisation, embedding prompts, and ``serving.json`` (flouds-platform ADR-031).
"""
from flouds_onnx.serving.compile import (
    default_serving,
    l2_normalize,
    pool,
    read_serving,
    resolve_serving,
    serving_hash,
    write_serving,
)
from flouds_onnx.serving.schemas import (
    ENCODER_KINDS,
    GENERATOR_KINDS,
    KINDS,
    OVERRIDABLE,
    SCHEMA_VERSION,
    SERVING_FILE,
    BundleServing,
    Chunking,
    ClassifierServing,
    Cleanup,
    EmbeddingServing,
    Generation,
    LlmServing,
    OverrideRule,
    Prompts,
    RankerServing,
    Score,
    Seq2SeqServing,
    ServingConfig,
    TokenClassifierServing,
    TokenizerSettings,
    parse_serving,
    serving_json_schema,
)

__all__ = [
    "BundleServing",
    "Chunking",
    "ClassifierServing",
    "Cleanup",
    "ENCODER_KINDS",
    "EmbeddingServing",
    "GENERATOR_KINDS",
    "Generation",
    "KINDS",
    "LlmServing",
    "OVERRIDABLE",
    "OverrideRule",
    "Prompts",
    "RankerServing",
    "SCHEMA_VERSION",
    "SERVING_FILE",
    "Score",
    "Seq2SeqServing",
    "ServingConfig",
    "TokenClassifierServing",
    "TokenizerSettings",
    "default_serving",
    "l2_normalize",
    "parse_serving",
    "pool",
    "read_serving",
    "resolve_serving",
    "serving_hash",
    "serving_json_schema",
    "write_serving",
]
