# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""
flouds_onnx.tasks
~~~~~~~~~~~~~~~~~
Inference driven by a version's serving config (flouds-platform ADR-031): the one
implementation the runtimes serve with and flouds-models validates with.

    from flouds_onnx.tasks import embed, rerank, classify, extract_entities, generate

    vectors = embed(loaded, ["some text"], overrides={"chunk_size_tokens": 128})
    [query] = embed(loaded, ["what is flouds?"], input_type="query")
    scores = rerank(loaded, "query", ["passage 1", "passage 2"])
    reply = generate(loaded, [{"role": "user", "content": "Hello"}])
    found = extract_entities(loaded, ["Ada Lovelace lived in London."])  # kind tc

Each task takes a :class:`~flouds_onnx.runtime.loader.LoadedModel` (its ``serving``
is used unless one is passed) and the request overrides, which must be allowed by
the config's ``request_overrides`` (anything else raises :class:`OverrideError`).
Tasks are synchronous and thread-safe: run them in a thread pool, not on an event loop.
"""
from flouds_onnx.tasks._common import OverrideError, TaskError, check_overrides
from flouds_onnx.tasks.embed import INPUT_TYPES, EmbeddedChunk, Embedding, InputType, embed
from flouds_onnx.tasks.entities import Entities, Entity, extract_entities
from flouds_onnx.tasks.generate import Generated, format_prompt, generate, generation_kwargs, to_messages
from flouds_onnx.tasks.score import Classification, classify, rerank
from flouds_onnx.tasks.text import clean_text, normalize_dashes, split_units

__all__ = [
    "Classification",
    "EmbeddedChunk",
    "Embedding",
    "INPUT_TYPES",
    "InputType",
    "Entities",
    "Entity",
    "Generated",
    "OverrideError",
    "TaskError",
    "check_overrides",
    "classify",
    "clean_text",
    "embed",
    "extract_entities",
    "format_prompt",
    "generate",
    "generation_kwargs",
    "normalize_dashes",
    "rerank",
    "split_units",
    "to_messages",
]
