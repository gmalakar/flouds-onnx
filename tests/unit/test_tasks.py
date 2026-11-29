# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""flouds_onnx.tasks against tiny real graphs (built with onnx.helper) and a real
whitespace tokenizer; generation against a fake model that records its arguments."""
import json
import threading
from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
import onnxruntime as ort  # noqa: E402
from onnx import TensorProto, helper  # noqa: E402

from flouds_onnx.runtime.loader import LoadedModel  # noqa: E402
from flouds_onnx.runtime.strategy import SessionStrategy  # noqa: E402
from flouds_onnx.serving import (  # noqa: E402
    Chunking,
    ClassifierServing,
    Cleanup,
    EmbeddingServing,
    Generation,
    LlmServing,
    OverrideRule,
    RankerServing,
    Score,
    Seq2SeqServing,
    TokenizerSettings,
)
from flouds_onnx.tasks import (  # noqa: E402
    OverrideError,
    TaskError,
    classify,
    clean_text,
    embed,
    format_prompt,
    generate,
    generation_kwargs,
    rerank,
    split_units,
)

VOCAB = ["[PAD]", "[UNK]", "a", "b", "c", "d", "e", "hello", "world", "one.", "two.", "three.", "q"]
SCALE = [1.0, 2.0, 3.0, 4.0]


def _tokenizer(folder: Path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import AutoTokenizer

    tok = Tokenizer(WordLevel({w: i for i, w in enumerate(VOCAB)}, unk_token="[UNK]"))
    tok.pre_tokenizer = WhitespaceSplit()
    folder.mkdir(parents=True, exist_ok=True)
    tok.save(str(folder / "tokenizer.json"))
    (folder / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "[UNK]", "pad_token": "[PAD]", "model_max_length": 64}),
        encoding="utf-8",
    )
    return AutoTokenizer.from_pretrained(str(folder), local_files_only=True)


def _session(nodes, inputs, outputs, initializers=()):
    graph = helper.make_graph(nodes, "tiny", inputs, outputs, list(initializers))
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    return ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])


def _encoder_session():
    """last_hidden_state[b, s, 4] = (ids + mask) * [1, 2, 3, 4]"""
    ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["b", "s"])
    mask = helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["b", "s"])
    out = helper.make_tensor_value_info("last_hidden_state", TensorProto.FLOAT, ["b", "s", 4])
    nodes = [
        helper.make_node("Cast", ["input_ids"], ["ids_f"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["attention_mask"], ["mask_f"], to=TensorProto.FLOAT),
        helper.make_node("Add", ["ids_f", "mask_f"], ["summed"]),
        helper.make_node("Unsqueeze", ["summed", "axes"], ["expanded"]),
        helper.make_node("Mul", ["expanded", "scale"], ["last_hidden_state"]),
    ]
    inits = [
        helper.make_tensor("axes", TensorProto.INT64, [1], [2]),
        helper.make_tensor("scale", TensorProto.FLOAT, [1, 1, 4], SCALE),
    ]
    return _session(nodes, [ids, mask], [out], inits)


def _logits_session(width: int):
    """logits[b, width]: column j = sum(ids * mask) * (j + 1)"""
    ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["b", "s"])
    mask = helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["b", "s"])
    out = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["b", width])
    nodes = [
        helper.make_node("Mul", ["input_ids", "attention_mask"], ["masked"]),
        helper.make_node("Cast", ["masked"], ["masked_f"], to=TensorProto.FLOAT),
        helper.make_node("ReduceSum", ["masked_f", "sum_axes"], ["total"], keepdims=1),
        helper.make_node("Mul", ["total", "cols"], ["logits"]),
    ]
    inits = [
        helper.make_tensor("cols", TensorProto.FLOAT, [1, width], [float(j + 1) for j in range(width)]),
        helper.make_tensor("sum_axes", TensorProto.INT64, [1], [1]),
    ]
    return _session(nodes, [ids, mask], [out], inits)


def _loaded(tmp_path, session, serving, kind):
    tokenizer = _tokenizer(tmp_path / "tok")
    return LoadedModel(
        model_name="tiny",
        model_for=kind,
        model_dir=str(tmp_path),
        config=None,  # type: ignore[arg-type]
        tokenizer=tokenizer,
        session_strategy=SessionStrategy.ORT_INFERENCE_SESSION,
        session=session,
        serving=serving,
    )


def _fe(**kw):
    base = {
        "onnx_file": "model.onnx",
        "inputs": {"input_ids": "input_ids", "attention_mask": "attention_mask"},
        "output": "last_hidden_state",
        "dimension": 4,
        "normalize": False,
        "chunking": Chunking(strategy="none"),
        "cleanup": Cleanup(),
        "tokenizer": TokenizerSettings(max_tokens=16),
    }
    base.update(kw)
    return EmbeddingServing(**base)


# ---------------------------------------------------------------- text


def test_cleanup_keeps_other_scripts_and_paragraphs():
    text = "<p>Héllo &amp; Привет 🙂</p>\n\n  second   para "
    cleaned = clean_text(text, Cleanup(remove_emojis=True))
    assert "Привет" in cleaned and "🙂" not in cleaned and "&" in cleaned
    assert cleaned.split("\n\n") == ["Héllo & Привет", "second para"]
    assert clean_text("Héllo", Cleanup(ascii_only=True)) == "Hllo"


def test_split_units():
    assert split_units("one. two.\n\nthree.", "sentence") == ["one.", "two.", "three."]
    assert split_units("one. two.\n\nthree.", "paragraph") == ["one. two.", "three."]


# ---------------------------------------------------------------- embed


def test_embed_mean_pooling_matches_the_graph(tmp_path):
    loaded = _loaded(tmp_path, _encoder_session(), _fe(), "fe")
    [result] = embed(loaded, ["hello world"])
    ids = [VOCAB.index("hello"), VOCAB.index("world")]
    expected = np.mean([[(i + 1) * s for s in SCALE] for i in ids], axis=0)
    assert np.allclose(result.vector, expected)
    assert result.dimension == 4 and len(result.chunks) == 1


def test_embed_does_not_lowercase_unless_configured(tmp_path):
    loaded = _loaded(tmp_path, _encoder_session(), _fe(), "fe")
    [upper] = embed(loaded, ["HELLO"])  # [UNK] -> id 1
    assert np.allclose(upper.vector, [2 * s for s in SCALE])
    lower = _loaded(tmp_path, _encoder_session(), _fe(tokenizer=TokenizerSettings(max_tokens=16, lowercase=True)), "fe")
    [result] = embed(lower, ["HELLO"])
    assert np.allclose(result.vector, [(VOCAB.index("hello") + 1) * s for s in SCALE])


def test_embed_cls_max_and_normalize(tmp_path):
    loaded = _loaded(tmp_path, _encoder_session(), _fe(pooling="cls", normalize=True), "fe")
    [result] = embed(loaded, ["hello world"])
    first = np.array([(VOCAB.index("hello") + 1) * s for s in SCALE])
    assert np.allclose(result.vector, first / np.linalg.norm(first))
    loaded = _loaded(tmp_path, _encoder_session(), _fe(pooling="max"), "fe")
    [result] = embed(loaded, ["hello world"])
    assert np.allclose(result.vector, [(VOCAB.index("world") + 1) * s for s in SCALE])


def test_embed_token_chunks_with_overlap_and_join(tmp_path):
    serving = _fe(chunking=Chunking(strategy="token", size_tokens=8, overlap_tokens=2), tokenizer=TokenizerSettings(max_tokens=16))
    loaded = _loaded(tmp_path, _encoder_session(), serving, "fe")
    [result] = embed(loaded, ["a b c d e a b c d e"], overrides=None)
    assert [c.text for c in result.chunks] == ["a b c d e a b c", "b c d e"]  # step 8 - 2
    assert np.allclose(result.vector, np.mean([c.vector for c in result.chunks], axis=0))


def test_embed_sentence_chunks_are_packed_by_tokens(tmp_path):
    serving = _fe(
        chunking=Chunking(strategy="sentence", size_tokens=8, join="none"),
        request_overrides={"chunk_size_tokens": OverrideRule(min=1, max=16)},
    )
    loaded = _loaded(tmp_path, _encoder_session(), serving, "fe")
    [result] = embed(loaded, ["one. two. three."])
    assert [c.text for c in result.chunks] == ["one. two. three."] and result.vector is None
    [small] = embed(loaded, ["one. two. three."], overrides={"chunk_size_tokens": 1})
    assert [c.text for c in small.chunks] == ["one.", "two.", "three."]


def test_embed_output_dimension_and_overrides(tmp_path):
    serving = _fe(
        matryoshka_dims=[2],
        normalize=True,
        request_overrides={"output_dimension": OverrideRule(choices=[2, 4])},
    )
    loaded = _loaded(tmp_path, _encoder_session(), serving, "fe")
    [result] = embed(loaded, ["hello"], overrides={"output_dimension": 2})
    assert len(result.vector) == 2 and np.isclose(np.linalg.norm(result.vector), 1.0)
    with pytest.raises(OverrideError, match="chunk_size_tokens"):
        embed(loaded, ["hello"], overrides={"chunk_size_tokens": 8})
    with pytest.raises(OverrideError, match="one of"):
        embed(loaded, ["hello"], overrides={"output_dimension": 3})
    with pytest.raises(TaskError, match="empty"):
        embed(loaded, ["  <b> </b> "])


def test_embed_batches_across_texts(tmp_path):
    session = _encoder_session()
    calls = []
    real_run = session.run

    class Counting:
        def run(self, names, feed):
            calls.append(feed["input_ids"].shape[0])
            return real_run(names, feed)

    loaded = _loaded(tmp_path, Counting(), _fe(batch_size=2), "fe")
    results = embed(loaded, ["a", "b", "c"])
    assert calls == [2, 1] and len(results) == 3


def test_embed_refuses_an_unresolved_config(tmp_path):
    loaded = _loaded(tmp_path, _encoder_session(), EmbeddingServing(onnx_file="model.onnx"), "fe")
    with pytest.raises(TaskError, match="resolved"):
        embed(loaded, ["hello"])


def test_embed_uses_a_tokenizer_per_thread(tmp_path):
    loaded = _loaded(tmp_path, _encoder_session(), _fe(), "fe")
    made = []

    def loader():
        made.append(threading.get_ident())
        return loaded.tokenizer

    loaded.tokenizer_loader = loader
    worker = threading.Thread(target=lambda: embed(loaded, ["hello"]))
    worker.start()
    worker.join()
    embed(loaded, ["hello"])
    assert len(set(made)) == 2


# ---------------------------------------------------------------- rerank / classify


def _ranker(**kw):
    base = {
        "onnx_file": "model.onnx",
        "inputs": {"input_ids": "input_ids", "attention_mask": "attention_mask"},
        "output": "logits",
        "tokenizer": TokenizerSettings(max_tokens=16),
        "score": Score(logit_index=0),
    }
    base.update(kw)
    return RankerServing(**base)


def test_rerank_scores_in_passage_order(tmp_path):
    loaded = _loaded(tmp_path, _logits_session(1), _ranker(), "ranker")
    scores = rerank(loaded, "q", ["a", "e", "c"])
    q = VOCAB.index("q")
    assert scores == [float(q + VOCAB.index(p)) for p in ("a", "e", "c")]


def test_rerank_activation_and_logit_index(tmp_path):
    loaded = _loaded(tmp_path, _logits_session(2), _ranker(score=Score(logit_index=-1, activation="sigmoid")), "ranker")
    [score] = rerank(loaded, "a", ["b"])
    total = VOCAB.index("a") + VOCAB.index("b")
    assert np.isclose(score, 1 / (1 + np.exp(-2 * total)))
    bad = _loaded(tmp_path, _logits_session(1), _ranker(score=Score(logit_index=3)), "ranker")
    with pytest.raises(TaskError, match="logit_index"):
        rerank(bad, "a", ["b"])
    assert rerank(loaded, "a", []) == []


def test_rerank_refuses_overrides_not_allowed(tmp_path):
    loaded = _loaded(tmp_path, _logits_session(1), _ranker(), "ranker")
    with pytest.raises(OverrideError, match="batch_size"):
        rerank(loaded, "q", ["a"], overrides={"batch_size": 4})


def test_classify_softmax_labels(tmp_path):
    serving = ClassifierServing(
        onnx_file="model.onnx",
        inputs={"input_ids": "input_ids", "attention_mask": "attention_mask"},
        output="logits",
        labels=["low", "high"],
        tokenizer=TokenizerSettings(max_tokens=16),
    )
    loaded = _loaded(tmp_path, _logits_session(2), serving, "sc")
    [result] = classify(loaded, ["a"])
    assert result.label == "high" and np.isclose(sum(result.scores.values()), 1.0)


def test_a_task_refuses_the_wrong_kind(tmp_path):
    loaded = _loaded(tmp_path, _logits_session(1), _ranker(), "ranker")
    with pytest.raises(TaskError, match="cannot do this"):
        embed(loaded, ["a"])


# ---------------------------------------------------------------- generate


class _FakeGenerator:
    def __init__(self, new_ids, echo_prompt):
        self.new_ids = new_ids
        self.echo_prompt = echo_prompt
        self.kwargs = None

    def generate(self, input_ids, attention_mask=None, **kwargs):
        import torch

        self.kwargs = dict(kwargs, attention_mask=attention_mask)
        new = torch.tensor([self.new_ids])
        return torch.cat([input_ids, new], dim=1) if self.echo_prompt else new


def _generator(tmp_path, serving, model, strategy):
    loaded = _loaded(tmp_path, None, serving, serving.kind)
    loaded.session_strategy = strategy
    loaded.seq2seq_model = model
    return loaded


def test_seq2seq_output_is_not_sliced(tmp_path):
    words = [VOCAB.index(w) for w in ("hello", "world")]
    model = _FakeGenerator(words, echo_prompt=False)
    serving = Seq2SeqServing(prompt_prefix="", generation=Generation(max_new_tokens=8))
    loaded = _generator(tmp_path, serving, model, SessionStrategy.ORT_SEQ2SEQ_LM)
    result = generate(loaded, "a b c d")
    assert result.text == "hello world" and result.input_tokens == 4 and result.finish_reason == "stop"
    assert model.kwargs["do_sample"] is False and model.kwargs["attention_mask"] is not None


def test_decoder_output_drops_the_prompt_and_stops(tmp_path):
    words = [VOCAB.index(w) for w in ("hello", "world", "a")]
    model = _FakeGenerator(words, echo_prompt=True)
    serving = LlmServing(strategy="decoder", generation=Generation(max_new_tokens=3, stop=["world"]))
    loaded = _generator(tmp_path, serving, model, SessionStrategy.ORT_CAUSAL_LM)
    result = generate(loaded, [{"role": "user", "content": "a b"}])
    assert result.text == "hello" and result.output_tokens == 3


def test_generation_kwargs_greedy_sampling_and_overrides():
    gen = Generation(temperature=0.0, max_new_tokens=32, num_beams=2)
    assert generation_kwargs(gen, {}, None) == {"max_new_tokens": 32, "num_beams": 2, "repetition_penalty": 1.0, "do_sample": False}
    sampled = generation_kwargs(gen, {"temperature": 0.7, "max_new_tokens": 5}, None)
    assert sampled["do_sample"] is True and sampled["temperature"] == 0.7 and sampled["max_new_tokens"] == 5


def test_generate_checks_overrides_and_empty_prompt(tmp_path):
    serving = Seq2SeqServing(request_overrides={"max_new_tokens": OverrideRule(min=1, max=16)})
    loaded = _generator(tmp_path, serving, _FakeGenerator([2], False), SessionStrategy.ORT_SEQ2SEQ_LM)
    with pytest.raises(OverrideError, match="between"):
        generate(loaded, "a", overrides={"max_new_tokens": 64})
    with pytest.raises(OverrideError, match="temperature"):
        generate(loaded, "a", overrides={"temperature": 0.5})
    with pytest.raises(TaskError, match="empty"):
        generate(loaded, [{"role": "user", "content": "  "}])


def test_format_prompt_plain_prefix_and_template(tmp_path):
    tokenizer = _tokenizer(tmp_path / "tok")
    serving = Seq2SeqServing(prompt_prefix="summarize: ")
    assert format_prompt(tokenizer, serving, "a b") == "summarize: a b"
    chat = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "a"}]
    assert format_prompt(tokenizer, Seq2SeqServing(), chat) == "be brief\n\na"
    turns = [*chat, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]
    assert format_prompt(tokenizer, Seq2SeqServing(), turns) == "system: be brief\nuser: a\nassistant: b\nuser: c"
    templated = LlmServing(chat_template="{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}<assistant>")
    assert format_prompt(tokenizer, templated, chat) == "<system>be brief<user>a<assistant>"


# ---------------------------------------------------------------- loader + serving.json


def test_loader_applies_serving_json_at_the_store_root(tmp_path):
    from flouds_onnx import FloudsOnnxSettings, ModelConfig, ModelManifest
    from flouds_onnx.runtime.loader import ModelLoader
    from flouds_onnx.serving import write_serving

    root = tmp_path / "version"
    folder = root / "fe" / "tiny"
    _tokenizer(folder)
    ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["b", "s"])
    mask = helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["b", "s"])
    out = helper.make_tensor_value_info("last_hidden_state", TensorProto.FLOAT, ["b", "s", 4])
    nodes = [
        helper.make_node("Cast", ["input_ids"], ["ids_f"], to=TensorProto.FLOAT),
        helper.make_node("Unsqueeze", ["ids_f", "axes"], ["expanded"]),
        helper.make_node("Mul", ["expanded", "scale"], ["last_hidden_state"]),
    ]
    inits = [helper.make_tensor("axes", TensorProto.INT64, [1], [2]), helper.make_tensor("scale", TensorProto.FLOAT, [1, 1, 4], SCALE)]
    graph = helper.make_graph(nodes, "g", [ids, mask], [out], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    (folder / "encoder.onnx").write_bytes(model.SerializeToString())
    manifest = ModelManifest(model_name="tiny", model_for="fe", folder="tiny", config=ModelConfig(model_name="tiny", model_for="fe"))
    manifest.scan_onnx_files(str(folder))
    manifest.save(str(folder))
    write_serving(root, _fe(onnx_file="encoder.onnx"))

    loader = ModelLoader(FloudsOnnxSettings(home_dir=tmp_path / "home", onnx_path=root, allow_export=False))
    loaded = loader.load_model("tiny", "fe")
    assert loaded.serving is not None and loaded.serving.onnx_file == "encoder.onnx"
    assert loaded.session_strategy == SessionStrategy.ORT_INFERENCE_SESSION
    [result] = embed(loaded, ["hello"])
    assert np.allclose(result.vector, [VOCAB.index("hello") * s for s in SCALE])
    assert loaded.thread_tokenizer() is not None
    override = loader.load_model("tiny", "fe", serving=_fe(onnx_file="encoder.onnx", pooling="max").model_dump())
    assert override.serving.pooling == "max"
    [maxed] = embed(override, ["hello world"])
    assert np.allclose(maxed.vector, [VOCAB.index("world") * s for s in SCALE])
