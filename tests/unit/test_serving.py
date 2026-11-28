# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
import json

import numpy as np
import pytest
from pydantic import ValidationError

from flouds_onnx.serving import (
    SERVING_FILE,
    EmbeddingServing,
    LlmServing,
    OverrideRule,
    default_serving,
    l2_normalize,
    parse_serving,
    pool,
    read_serving,
    resolve_serving,
    serving_hash,
    serving_json_schema,
    write_serving,
)


def _signature(inputs, outputs, file="model.onnx"):
    return {
        "main": file,
        "files": {
            file: {
                "inputs": [{"name": n, "type": "tensor(int64)", "shape": ["b", "s"]} for n in inputs],
                "outputs": [{"name": n, "type": "tensor(float)", "shape": s} for n, s in outputs],
            }
        },
    }


class TestSchemas:
    def test_every_kind_parses_and_round_trips(self):
        for kind in ("fe", "ranker", "sc", "s2s", "llm", "docling"):
            config = default_serving(kind, hf_config={"max_position_embeddings": 512})
            again = parse_serving(json.loads(json.dumps(config.model_dump(mode="json"))))
            assert again == config and again.kind == kind

    def test_unknown_fields_and_kinds_are_refused(self):
        with pytest.raises(ValidationError):
            parse_serving({"kind": "fe", "onnx_file": "model.onnx", "quantize": True})
        with pytest.raises(ValidationError):
            parse_serving({"kind": "vlm"})

    def test_overrides_are_limited_per_kind(self):
        with pytest.raises(ValidationError, match="not overridable"):
            parse_serving({"kind": "fe", "onnx_file": "m.onnx", "request_overrides": {"pooling": {}}})
        llm = parse_serving({"kind": "llm", "request_overrides": {"temperature": {"min": 0, "max": 1}}})
        assert llm.request_overrides["temperature"].allows(0.5)
        assert not llm.request_overrides["temperature"].allows(1.5)
        assert not OverrideRule(min=0, max=1).allows(True)
        assert OverrideRule(choices=[128, 256]).allows(256)
        with pytest.raises(ValidationError):
            OverrideRule(min=2, max=1)

    def test_embedding_rules(self):
        with pytest.raises(ValidationError, match="overlap_tokens"):
            parse_serving({"kind": "fe", "onnx_file": "m.onnx", "chunking": {"size_tokens": 32, "overlap_tokens": 32}})
        with pytest.raises(ValidationError, match="exceed"):
            parse_serving(
                {
                    "kind": "fe",
                    "onnx_file": "m.onnx",
                    "tokenizer": {"max_tokens": 128},
                    "chunking": {"size_tokens": 256},
                }
            )
        with pytest.raises(ValidationError, match="matryoshka"):
            EmbeddingServing(onnx_file="m.onnx", dimension=384, matryoshka_dims=[512])

    def test_json_schema_names_every_kind(self):
        text = json.dumps(serving_json_schema())
        for name in ("EmbeddingServing", "RankerServing", "LlmServing", "BundleServing"):
            assert name in text


class TestDefaults:
    def test_embedding_defaults_come_from_the_model_config(self):
        config = default_serving(
            "fe",
            model_config={
                "max_length": 1024,
                "pooling_strategy": "first",
                "normalize": False,
                "lowercase": True,
                "chunk_logic": "fixed",
                "chunk_overlap": 2,
                "encoder_onnx_model": "model.onnx",
            },
            hf_config={"hidden_size": 384, "max_position_embeddings": 512},
        )
        assert config.tokenizer.max_tokens == 512  # capped by the model's positions
        assert config.pooling == "cls" and config.normalize is False
        assert config.tokenizer.lowercase is True and config.dimension == 384
        assert config.chunking.strategy == "token" and config.chunking.overlap_tokens == 2
        assert config.request_overrides["chunk_size_tokens"].max == 512
        assert not config.resolved

    def test_ranker_classifier_and_generators(self):
        ranker = default_serving("ranker", hf_config={"num_labels": 1})
        assert ranker.score.logit_index == 0 and ranker.tokenizer.max_tokens == 512
        sc = default_serving("sc", hf_config={"id2label": {"1": "pos", "0": "neg"}})
        assert sc.labels == ["neg", "pos"] and sc.score.activation == "softmax"
        s2s = default_serving("s2s", model_config={"prepend_text": "summarize: ", "num_beams": 4})
        assert s2s.prompt_prefix == "summarize: " and s2s.generation.num_beams == 4
        llm = default_serving("llm", model_config={"extra": {"use_seq2seqlm": True}})
        assert isinstance(llm, LlmServing) and llm.strategy == "seq2seq"
        assert default_serving("llm").strategy == "decoder"
        bundle = default_serving("docling", bundle=["b", "a"])
        assert bundle.bundle == ["a", "b"]
        with pytest.raises(ValueError):
            default_serving("vlm")


class TestResolve:
    def test_inputs_and_output_come_from_the_signature(self):
        signature = _signature(
            ["input_ids", "attention_mask", "token_type_ids", "extra_flag"],
            [("last_hidden_state", ["b", "s", 384]), ("pooler_output", ["b", 384])],
        )
        config, problems = resolve_serving(default_serving("fe"), signature)
        assert problems == [], problems
        assert config.inputs == {
            "input_ids": "input_ids",
            "attention_mask": "attention_mask",
            "token_type_ids": "token_type_ids",
            "extra_flag": "zeros",
        }
        assert config.output == "last_hidden_state" and config.pooling == "mean"
        assert config.resolved

    def test_a_pooled_output_switches_pooling_off_when_chosen_automatically(self):
        signature = _signature(["input_ids"], [("sentence_embedding", ["b", 768])])
        config, problems = resolve_serving(default_serving("fe"), signature)
        assert problems == [] and config.pooling == "none"
        explicit = default_serving("fe").model_copy(update={"output": "sentence_embedding"})
        _, problems = resolve_serving(explicit, signature)
        assert any("already pooled" in p for p in problems)

    def test_problems_are_reported(self):
        signature = _signature(["input_ids", "attention_mask"], [("logits", ["b", 1])])
        broken = default_serving("ranker").model_copy(update={"inputs": {"input_ids": "input_ids", "wrong": "zeros"}, "output": "nope"})
        _, problems = resolve_serving(broken, signature)
        text = " ".join(problems)
        assert "attention_mask" in text and "wrong" in text and "nope" in text
        missing_file = default_serving("fe").model_copy(update={"onnx_file": "x.onnx"})
        resolved, problems = resolve_serving(missing_file, signature)
        assert resolved.onnx_file == "model.onnx"  # falls back to the main graph
        _, problems = resolve_serving(missing_file, {"files": {}})
        assert problems and "not in the version" in problems[0]

    def test_generators_need_no_resolution(self):
        config = default_serving("s2s")
        assert resolve_serving(config, {}) == (config, [])


class TestNumericSteps:
    def test_pooling(self):
        hidden = np.array([[[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]]])
        mask = np.array([[1, 1, 0]])
        assert pool(hidden, mask, "mean").tolist() == [[2.0, 3.0]]
        assert pool(hidden, mask, "cls").tolist() == [[1.0, 2.0]]
        assert pool(hidden, mask, "max").tolist() == [[3.0, 4.0]]
        assert pool(hidden, mask, "last").tolist() == [[3.0, 4.0]]
        assert pool(np.ones((2, 3)), None, "none").shape == (2, 3)
        with pytest.raises(ValueError):
            pool(np.ones((2, 3)), None, "mean")
        with pytest.raises(ValueError):
            pool(hidden, mask, "none")

    def test_l2_normalize(self):
        vectors = l2_normalize([[3.0, 4.0], [0.0, 0.0]])
        assert np.allclose(vectors[0], [0.6, 0.8]) and np.allclose(vectors[1], [0.0, 0.0])


class TestFiles:
    def test_write_read_and_hash(self, tmp_path):
        config = default_serving("fe", hf_config={"hidden_size": 8})
        path = write_serving(tmp_path, config)
        assert path.name == SERVING_FILE
        assert read_serving(tmp_path) == config
        changed = config.model_copy(update={"normalize": not config.normalize})
        assert serving_hash(config) == serving_hash(read_serving(tmp_path))
        assert serving_hash(config) != serving_hash(changed)
        assert serving_hash(config).startswith("sha256:")
