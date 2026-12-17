# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""
flouds_onnx.serving.compile
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Build the serving config a new version starts with (from the Hugging Face
``config.json``, the sentence-transformers ``config_sentence_transformers.json`` and
fixed defaults, plus caller overrides), resolve it against the
graph's IO signature, and the small numeric steps every runtime applies the same way (pooling,
L2 normalisation). Also reading/writing ``serving.json`` and its hash.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from flouds_onnx.serving.schemas import (
    ENCODER_KINDS,
    SERVING_FILE,
    BundleServing,
    Chunking,
    ClassifierServing,
    EmbeddingServing,
    Generation,
    LlmServing,
    Prompts,
    RankerServing,
    Score,
    Seq2SeqServing,
    TokenClassifierServing,
    TokenizerSettings,
    parse_serving,
)

_KNOWN_INPUTS = ("input_ids", "attention_mask", "token_type_ids", "position_ids")
_EMBEDDING_OUTPUTS = ("last_hidden_state", "token_embeddings", "sentence_embedding")
_SCORE_OUTPUTS = ("logits", "scores")
# sentence-transformers prompt names that mean "a passage to index", in order of preference
_PASSAGE_PROMPTS = ("passage", "document", "doc")


def _max_positions(hf_config: Dict[str, Any]) -> Optional[int]:
    for key in ("max_position_embeddings", "n_positions", "max_sequence_length", "n_ctx"):
        value = hf_config.get(key)
        if isinstance(value, int) and value > 0:
            return value
    return None


def _cap(value: int, hf_config: Dict[str, Any]) -> int:
    limit = _max_positions(hf_config)
    return min(value, limit) if limit else value


def _deep_merge(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _default_request_overrides(kind: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """The request overrides a new version allows, bounded by its own limits."""
    if kind == "fe":
        max_tokens = int(data["tokenizer"]["max_tokens"])
        return {"chunk_size_tokens": {"min": min(16, max_tokens), "max": max_tokens}}
    if kind in ("s2s", "llm"):
        return {
            "max_new_tokens": {"min": 1, "max": int(data["generation"]["max_new_tokens"])},
            "temperature": {"min": 0.0, "max": 2.0},
        }
    return {}


def _prompts(st_config: Dict[str, Any]) -> Prompts:
    """The query/passage prompts of a sentence-transformers config (its ``prompts``)."""
    prompts = st_config.get("prompts")
    if not isinstance(prompts, dict):
        return Prompts()

    def text(name: str) -> str:
        value = prompts.get(name)
        return value if isinstance(value, str) else ""

    passage = next((text(name) for name in _PASSAGE_PROMPTS if text(name)), "")
    return Prompts(query=text("query"), passage=passage)


def _base_serving(kind: str, hf: Dict[str, Any], st: Dict[str, Any], bundle: Optional[List[str]]) -> Any:
    if kind == "fe":
        max_tokens = _cap(256, hf)
        dimension = hf.get("hidden_size") or hf.get("d_model")
        return EmbeddingServing(
            onnx_file="model.onnx",
            pooling="mean",
            normalize=True,
            dimension=int(dimension) if dimension else None,
            tokenizer=TokenizerSettings(max_tokens=max_tokens),
            chunking=Chunking(strategy="sentence"),
            prompts=_prompts(st),
        )
    if kind in ("ranker", "sc", "tc"):
        tokenizer = TokenizerSettings(max_tokens=_cap(512, hf))
        if kind == "ranker":
            single = int(hf.get("num_labels") or len(hf.get("id2label") or {}) or 1) == 1
            return RankerServing(onnx_file="model.onnx", tokenizer=tokenizer, score=Score(logit_index=0 if single else -1))
        id2label = hf.get("id2label") or {}
        labels = [str(id2label[k]) for k in sorted(id2label, key=lambda k: int(k))] if id2label else []
        if kind == "tc":
            # Tags with a B-/I- prefix are BIO; plain tags join adjacent equal words.
            bio = any(label[:2] in ("B-", "I-") for label in labels)
            return TokenClassifierServing(onnx_file="model.onnx", tokenizer=tokenizer, labels=labels, scheme="bio" if bio else "io")
        return ClassifierServing(onnx_file="model.onnx", tokenizer=tokenizer, labels=labels)
    if kind in ("s2s", "llm"):
        tokenizer = TokenizerSettings(max_tokens=_cap(512, hf))
        if kind == "s2s":
            return Seq2SeqServing(tokenizer=tokenizer, generation=Generation())
        strategy = "seq2seq" if hf.get("is_encoder_decoder") else "decoder"
        return LlmServing(strategy=strategy, tokenizer=tokenizer, generation=Generation())
    if kind == "docling":
        return BundleServing(bundle=sorted(bundle or []))
    raise ValueError(f"Unknown model kind '{kind}'")


def default_serving(
    kind: str,
    *,
    hf_config: Optional[Dict[str, Any]] = None,
    st_config: Optional[Dict[str, Any]] = None,
    bundle: Optional[List[str]] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Any:
    """The serving config a new version starts with.

        Defaults come from the Hugging Face ``config.json`` (*hf_config*: max tokens capped
        by the model's positions, the embedding dimension, ranker logits, classifier
        labels, the llm strategy), the sentence-transformers config (*st_config*, the
        model's ``config_sentence_transformers.json``: an ``fe`` model's ``prompts.query``
        and ``prompts.passage`` from its ``query`` and ``passage`` / ``document`` / ``doc``
        prompts) and fixed values. *overrides*, a partial serving config of
        this kind (``{"tokenizer": {"max_tokens": 128}, "pooling": "cls"}``), is merged over
        them, nested objects field by field (``request_overrides``, when given, replaces the
    defaults as a whole). When it changes ``tokenizer.max_tokens`` or
        ``generation.max_new_tokens`` without setting ``request_overrides``, the default
        request-override bounds follow the new values.

        ``inputs``/``output`` of encoder kinds stay empty until :func:`resolve_serving`
        reads the IO signature. Raises ``pydantic.ValidationError`` for unknown fields, a
        different kind or invalid values, and ValueError for an unknown kind.
    """
    base = _base_serving(kind, dict(hf_config or {}), dict(st_config or {}), bundle)
    data = base.model_dump(mode="json")
    data["request_overrides"] = _default_request_overrides(kind, data)
    if overrides:
        data = _deep_merge(data, overrides)
        if "request_overrides" in overrides:
            data["request_overrides"] = overrides["request_overrides"]  # replaced, not merged
        else:
            data["request_overrides"] = _default_request_overrides(kind, data)
    # Validated as this kind's schema, so an override cannot switch the kind.
    return type(base).model_validate(data)


def _pick(names: List[str], preferred: Tuple[str, ...]) -> str:
    for name in preferred:
        if name in names:
            return name
    return names[0] if names else ""


def resolve_serving(config: Any, io_signature: Dict[str, Any]) -> Tuple[Any, List[str]]:
    """Fill the encoder graph's ``inputs`` and ``output`` from the IO signature
    (``{"main", "files": {name: {"inputs", "outputs"}}}``) and check what was set.
    Returns the resolved config and the problems found (empty: usable)."""
    if config.kind not in ENCODER_KINDS:
        return config, []
    files: Dict[str, Any] = (io_signature or {}).get("files") or {}
    problems: List[str] = []
    onnx_file = config.onnx_file
    if onnx_file not in files:
        main = (io_signature or {}).get("main")
        if main in files:
            onnx_file = main
        else:
            return config, [f"onnx_file '{config.onnx_file}' is not in the version"]
    graph = files[onnx_file]
    graph_inputs = [i["name"] for i in graph.get("inputs", [])]
    outputs = {o["name"]: o for o in graph.get("outputs", [])}
    updates: Dict[str, Any] = {"onnx_file": onnx_file}

    inputs = dict(config.inputs)
    if not inputs:
        inputs = {name: (name if name in _KNOWN_INPUTS else "zeros") for name in graph_inputs}
    missing = [name for name in graph_inputs if name not in inputs]
    extra = [name for name in inputs if name not in graph_inputs]
    if missing:
        problems.append(f"Graph inputs without a source: {missing}")
    if extra:
        problems.append(f"inputs names not in the graph: {extra}")
    if "input_ids" not in inputs.values():
        problems.append("No graph input takes input_ids")
    updates["inputs"] = inputs

    output = config.output
    auto_output = not output
    if auto_output:
        preferred = _EMBEDDING_OUTPUTS if config.kind == "fe" else _SCORE_OUTPUTS
        output = _pick(list(outputs), preferred)
    if output not in outputs:
        problems.append(f"output '{output}' is not a graph output ({sorted(outputs)})")
    updates["output"] = output

    if config.kind == "fe" and output in outputs:
        rank = len(outputs[output].get("shape") or [])
        if rank == 2 and config.pooling != "none":
            if auto_output:
                updates["pooling"] = "none"
            else:
                problems.append(f"output '{output}' is already pooled (rank 2): set pooling to none")
        if rank == 3 and config.pooling == "none":
            problems.append(f"output '{output}' has one vector per token (rank 3): choose a pooling")
    if config.kind == "tc" and output in outputs:
        rank = len(outputs[output].get("shape") or [])
        if rank and rank != 3:
            problems.append(f"output '{output}' must have one score row per token (rank 3), not rank {rank}")
    return config.model_copy(update=updates), problems


# ---------------------------------------------------------------- numeric steps


def pool(hidden: Any, attention_mask: Any, strategy: str) -> np.ndarray:
    """``(batch, dim)`` vectors from an encoder output: ``(batch, tokens, dim)`` pooled
    by ``strategy`` over the unmasked tokens, or ``(batch, dim)`` with ``none``."""
    values = np.asarray(hidden, dtype=np.float32)
    if values.ndim == 2:
        if strategy != "none":
            raise ValueError("The output is already pooled: pooling must be none")
        return values
    if values.ndim != 3:
        raise ValueError(f"Cannot pool an output of rank {values.ndim}")
    if strategy == "none":
        raise ValueError("The output has one vector per token: choose a pooling")
    mask = np.ones(values.shape[:2], dtype=np.float32) if attention_mask is None else np.asarray(attention_mask, dtype=np.float32)
    if strategy == "cls":
        return values[:, 0, :]
    if strategy == "last":
        last = np.maximum(mask.sum(axis=1).astype(np.int64) - 1, 0)
        return values[np.arange(values.shape[0]), last, :]
    weights = mask[:, :, None]
    if strategy == "max":
        masked = np.where(weights > 0, values, -np.inf)
        return masked.max(axis=1)
    summed = (values * weights).sum(axis=1)
    counts = np.clip(weights.sum(axis=1), 1e-9, None)
    return summed / counts


def l2_normalize(vectors: Any) -> np.ndarray:
    values = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    return values / np.clip(norms, 1e-12, None)


# ---------------------------------------------------------------- files


def serving_hash(config: Any) -> str:
    """``sha256:<hex>`` of the canonical JSON of a serving config."""
    text = json.dumps(config.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_serving(folder: Any, config: Any) -> Path:
    path = Path(folder) / SERVING_FILE
    path.write_text(
        json.dumps(config.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def read_serving(folder: Any) -> Any:
    return parse_serving((Path(folder) / SERVING_FILE).read_text(encoding="utf-8"))
