# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""
flouds_onnx.serving.compile
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Build a serving config from what a version folder already says (the manifest's
model config, the Hugging Face ``config.json``), resolve it against the graph's IO
signature, and the small numeric steps every runtime applies the same way (pooling,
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
    ChunkStrategy,
    ClassifierServing,
    Cleanup,
    EmbeddingServing,
    Generation,
    LlmServing,
    OverrideRule,
    Pooling,
    RankerServing,
    Score,
    Seq2SeqServing,
    TokenizerSettings,
    parse_serving,
)

_KNOWN_INPUTS = ("input_ids", "attention_mask", "token_type_ids", "position_ids")
_EMBEDDING_OUTPUTS = ("last_hidden_state", "token_embeddings", "sentence_embedding")
_SCORE_OUTPUTS = ("logits", "scores")
_POOLING_ALIASES: Dict[str, Pooling] = {"first": "cls", "cls": "cls", "mean": "mean", "max": "max", "last": "last", "none": "none"}
_CHUNK_ALIASES: Dict[str, ChunkStrategy] = {"sentence": "sentence", "paragraph": "paragraph", "fixed": "token", "token": "token"}


def _max_positions(hf_config: Dict[str, Any]) -> Optional[int]:
    for key in ("max_position_embeddings", "n_positions", "max_sequence_length", "n_ctx"):
        value = hf_config.get(key)
        if isinstance(value, int) and value > 0:
            return value
    return None


def _cap(value: int, hf_config: Dict[str, Any]) -> int:
    limit = _max_positions(hf_config)
    return min(value, limit) if limit else value


def default_serving(
    kind: str,
    *,
    model_config: Optional[Dict[str, Any]] = None,
    hf_config: Optional[Dict[str, Any]] = None,
    bundle: Optional[List[str]] = None,
) -> Any:
    """The serving config a new version starts with. ``inputs``/``output`` of encoder
    kinds stay empty until :func:`resolve_serving` reads the IO signature."""
    mc = dict(model_config or {})
    hf = dict(hf_config or {})
    if kind == "fe":
        max_tokens = _cap(int(mc.get("max_length") or 256), hf)
        chunk_logic = _CHUNK_ALIASES.get(str(mc.get("chunk_logic") or "sentence"), "sentence")
        overlap = int(mc.get("chunk_overlap") or 0) if chunk_logic == "token" else 0
        dimension = mc.get("dimension") or hf.get("hidden_size") or hf.get("d_model")
        return EmbeddingServing(
            onnx_file=str(mc.get("encoder_onnx_model") or "model.onnx"),
            pooling=_POOLING_ALIASES.get(str(mc.get("pooling_strategy") or "mean"), "mean"),
            normalize=bool(mc.get("normalize", True)),
            dimension=int(dimension) if dimension else None,
            tokenizer=TokenizerSettings(
                max_tokens=max_tokens,
                lowercase=bool(mc.get("lowercase", False)),
                legacy=bool(mc.get("legacy_tokenizer", False)),
            ),
            cleanup=Cleanup(remove_emojis=bool(mc.get("remove_emojis", False))),
            chunking=Chunking(strategy=chunk_logic, overlap_tokens=min(overlap, 64)),
            request_overrides={"chunk_size_tokens": OverrideRule(min=16, max=max_tokens)},
        )
    if kind in ("ranker", "sc"):
        max_tokens = _cap(512, hf)
        tokenizer = TokenizerSettings(max_tokens=max_tokens, legacy=bool(mc.get("legacy_tokenizer", False)))
        onnx_file = str(mc.get("encoder_onnx_model") or "model.onnx")
        if kind == "ranker":
            single = int(hf.get("num_labels") or len(hf.get("id2label") or {}) or 1) == 1
            return RankerServing(
                onnx_file=onnx_file,
                tokenizer=tokenizer,
                score=Score(logit_index=0 if single else -1),
            )
        id2label = hf.get("id2label") or {}
        labels = [str(id2label[k]) for k in sorted(id2label, key=lambda k: int(k))] if id2label else []
        return ClassifierServing(onnx_file=onnx_file, tokenizer=tokenizer, labels=labels)
    if kind in ("s2s", "llm"):
        temperature = float(mc.get("temperature") or 0.0)
        generation = Generation(
            max_new_tokens=int(mc.get("max_new_tokens") or 256),
            temperature=temperature,
            top_p=float(mc.get("top_p") or 1.0),
            top_k=mc.get("top_k") or None,
            num_beams=int(mc.get("num_beams") or 1),
            repetition_penalty=float(mc.get("repetition_penalty") or 1.0),
            do_sample=temperature > 0,
        )
        tokenizer = TokenizerSettings(
            max_tokens=_cap(int(mc.get("max_length") or 512), hf),
            legacy=bool(mc.get("legacy_tokenizer", False)),
        )
        overrides = {
            "max_new_tokens": OverrideRule(min=1, max=generation.max_new_tokens),
            "temperature": OverrideRule(min=0.0, max=2.0),
        }
        if kind == "s2s":
            return Seq2SeqServing(
                tokenizer=tokenizer,
                prompt_prefix=str(mc.get("prepend_text") or ""),
                chat_template=mc.get("chat_template") or None,
                generation=generation,
                request_overrides=overrides,
            )
        extra = mc.get("extra") or {}
        seq2seq = bool(mc.get("use_seq2seqlm") or extra.get("use_seq2seqlm"))
        return LlmServing(
            strategy="seq2seq" if seq2seq else "decoder",
            tokenizer=tokenizer,
            chat_template=mc.get("chat_template") or None,
            generation=generation,
            request_overrides=overrides,
        )
    if kind == "docling":
        return BundleServing(bundle=sorted(bundle or []))
    raise ValueError(f"Unknown model kind '{kind}'")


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
