# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""flouds_onnx.tasks against tiny real graphs (protobuf bytes, no onnx package) and a
real whitespace tokenizer; generation against a fake model that records its arguments
(numpy, so neither torch nor optimum is needed)."""
import json
import threading
from pathlib import Path

import numpy as np
import onnxruntime as ort  # noqa: E402
import pytest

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
    Prompts,
    RankerServing,
    Score,
    Seq2SeqServing,
    TokenizerSettings,
    parse_serving,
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
    normalize_dashes,
    rerank,
    split_units,
)

from . import tiny_graphs  # noqa: E402

VOCAB = ["[PAD]", "[UNK]", "a", "b", "c", "d", "e", "hello", "world", "one.", "two.", "three.", "q", "a-b"]
SCALE = tiny_graphs.SCALE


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


def _session(model_bytes: bytes):
    return ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"])


def _encoder_session():
    """last_hidden_state[b, s, 4] = (ids + mask) * [1, 2, 3, 4]"""
    return _session(tiny_graphs.encoder())


def _logits_session(width: int):
    """logits[b, width]: column j = sum(ids * mask) * (j + 1)"""
    return _session(tiny_graphs.logits(width))


def _loaded(tmp_path, session, serving, kind):
    tokenizer = _tokenizer(tmp_path / "tok")
    return LoadedModel(
        model_name="tiny",
        model_for=kind,
        model_dir=str(tmp_path),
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


def test_cleanup_makes_every_dash_a_hyphen():
    text = "fine\u2010tune fine\u2011tune week 5\u20136 a\u2014b x\u2212y fine\u00adtuning"
    assert clean_text(text, Cleanup()) == "fine-tune fine-tune week 5-6 a-b x-y finetuning"
    assert normalize_dashes("\ufe58\ufe63\uff0d\u2012\u2015") == "-----"
    # Off: NFKC alone still turns the non-breaking hyphen into U+2010, never into "-".
    assert clean_text("fine\u2011tune", Cleanup(dashes=False)) == "fine\u2010tune"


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


def test_embed_batches_chunks_of_similar_length_and_keeps_the_order(tmp_path):
    """3.4.0: chunks are batched by length (less padding); results come back in order
    and equal what each text gives alone."""
    session = _encoder_session()
    widths = []
    real_run = session.run

    class Counting:
        def run(self, names, feed):
            widths.append(feed["input_ids"].shape)
            return real_run(names, feed)

    loaded = _loaded(tmp_path, Counting(), _fe(batch_size=2), "fe")
    texts = ["a b c d e", "a", "b c d e a b", "c"]
    together = embed(loaded, texts)
    # the two one-word texts share a batch; the long ones another
    assert widths[0][0] == 2 and widths[0][1] < widths[1][1]
    alone = [embed(loaded, [text])[0] for text in texts]
    for mixed, single in zip(together, alone):
        assert np.allclose(mixed.vector, single.vector, atol=1e-6)


def test_length_batches_positions_restore_the_order():
    from flouds_onnx.tasks._common import length_batches

    items = ["ccc", "a", "bb", "dddd", "e"]
    got = list(length_batches(items, 2, len))
    assert got == [([1, 4], ["a", "e"]), ([2, 0], ["bb", "ccc"]), ([3], ["dddd"])]
    assert list(length_batches([], 2, len)) == []
    assert [batch for _, batch in length_batches(items, 0, len)] == [["a"], ["e"], ["bb"], ["ccc"], ["dddd"]]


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


def _vector(*words):
    return np.mean([[(VOCAB.index(w) + 1) * s for s in SCALE] for w in words], axis=0)


def test_embed_without_input_type_adds_no_prompt(tmp_path):
    plain = _loaded(tmp_path, _encoder_session(), _fe(), "fe")
    prompted = _loaded(tmp_path, _encoder_session(), _fe(prompts=Prompts(query="q ", passage="q ")), "fe")
    [before] = embed(plain, ["hello world"])
    [after] = embed(prompted, ["hello world"])
    assert np.allclose(before.vector, after.vector) and np.allclose(after.vector, _vector("hello", "world"))
    # A config without the prompt for this input type: no prompt either.
    [passage] = embed(_loaded(tmp_path, _encoder_session(), _fe(prompts=Prompts(query="q ")), "fe"), ["hello world"], input_type="passage")
    assert np.allclose(passage.vector, before.vector)


def test_embed_puts_the_prompt_before_the_text(tmp_path):
    loaded = _loaded(tmp_path, _encoder_session(), _fe(prompts=Prompts(query="q ", passage="a ")), "fe")
    [query] = embed(loaded, ["hello world"], input_type="query")
    assert np.allclose(query.vector, _vector("q", "hello", "world"))
    assert [c.text for c in query.chunks] == ["hello world"]
    [passage] = embed(loaded, ["hello world"], input_type="passage")
    assert np.allclose(passage.vector, _vector("a", "hello", "world"))
    with pytest.raises(TaskError, match="input_type"):
        embed(loaded, ["hello"], input_type="document")  # type: ignore[arg-type]


def test_embed_prompt_tokens_count_toward_the_chunk_size(tmp_path):
    serving = _fe(
        chunking=Chunking(strategy="token", size_tokens=8, join="none"),
        prompts=Prompts(passage="q "),
    )
    loaded = _loaded(tmp_path, _encoder_session(), serving, "fe")
    [plain] = embed(loaded, ["a b c d e a b c d e"])
    assert [c.text for c in plain.chunks] == ["a b c d e a b c", "d e"]
    [result] = embed(loaded, ["a b c d e a b c d e"], input_type="passage")
    assert [c.text for c in result.chunks] == ["a b c d e a b", "c d e"]
    assert np.allclose(result.chunks[1].vector, _vector("q", "c", "d", "e"))


def test_embed_prompt_survives_truncation(tmp_path):
    right = _fe(tokenizer=TokenizerSettings(max_tokens=4), prompts=Prompts(query="q "))
    [result] = embed(_loaded(tmp_path, _encoder_session(), right, "fe"), ["a b c d e"], input_type="query")
    assert np.allclose(result.vector, _vector("q", "a", "b", "c"))
    assert [c.text for c in result.chunks] == ["a b c d e"]
    left = _fe(tokenizer=TokenizerSettings(max_tokens=4, truncation="left"), prompts=Prompts(query="q "))
    [result] = embed(_loaded(tmp_path, _encoder_session(), left, "fe"), ["a b c d e"], input_type="query")
    assert np.allclose(result.vector, _vector("q", "c", "d", "e"))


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
    mixed = ["a b c", "e", "c d", "a"]
    loaded = _loaded(tmp_path, _logits_session(1), _ranker(batch_size=2), "ranker")
    assert rerank(loaded, "q", mixed) == [rerank(loaded, "q", [p])[0] for p in mixed]


def test_rerank_activation_and_logit_index(tmp_path):
    loaded = _loaded(tmp_path, _logits_session(2), _ranker(score=Score(logit_index=-1, activation="sigmoid")), "ranker")
    [score] = rerank(loaded, "a", ["b"])
    total = VOCAB.index("a") + VOCAB.index("b")
    assert np.isclose(score, 1 / (1 + np.exp(-2 * total)))
    bad = _loaded(tmp_path, _logits_session(1), _ranker(score=Score(logit_index=3)), "ranker")
    with pytest.raises(TaskError, match="logit_index"):
        rerank(bad, "a", ["b"])
    assert rerank(loaded, "a", []) == []


def test_rerank_cleans_the_query_and_passages(tmp_path):
    """A dash variant or HTML in the query or a passage scores like the plain text."""
    loaded = _loaded(tmp_path, _logits_session(1), _ranker(), "ranker")
    plain = rerank(loaded, "q", ["a-b", "a"])
    assert rerank(loaded, "<b>q</b>", ["a\u2010b", "<i>a</i>"]) == plain
    assert rerank(loaded, "q", ["a\u2011b"]) == plain[:1]
    raw = _loaded(tmp_path, _logits_session(1), _ranker(cleanup=Cleanup(dashes=False)), "ranker")
    assert rerank(raw, "q", ["a\u2011b"]) != plain[:1]  # an unknown token without the dash step


def test_ranker_and_classifier_configs_have_cleanup():
    assert RankerServing.model_validate({"onnx_file": "m.onnx"}).cleanup == Cleanup()
    assert ClassifierServing.model_validate({"onnx_file": "m.onnx"}).cleanup.dashes is True
    # A frozen ranker config written before cleanup existed still parses (defaults).
    old = parse_serving({"kind": "ranker", "onnx_file": "m.onnx", "score": {"logit_index": 0}})
    assert old.cleanup.dashes is True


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
    [plain, dashed] = classify(loaded, ["a-b", "a\u2013b"])
    assert dashed.scores == plain.scores


def _nli(**kw):
    base = {
        "onnx_file": "model.onnx",
        "inputs": {"input_ids": "input_ids", "attention_mask": "attention_mask"},
        "output": "logits",
        "labels": ["contradiction", "entailment", "neutral"],
        "tokenizer": TokenizerSettings(max_tokens=16),
    }
    base.update(kw)
    return ClassifierServing(**base)


def test_classify_text_pairs_encode_both_segments(tmp_path):
    """A pair is encoded as two segments (this tokenizer adds no special tokens, so a pair
    reads like its two texts joined), in the texts' order, through every batch."""
    loaded = _loaded(tmp_path, _logits_session(3), _nli(batch_size=2), "sc")
    pairs = classify(loaded, ["a", "c", "<b>e</b>"], text_pairs=["b", "d\u2013a", "a"])
    joined = classify(loaded, ["a b", "c d-a", "e a"])
    assert [p.scores for p in pairs] == [j.scores for j in joined]
    assert all(p.label == "neutral" for p in pairs)
    mixed = classify(loaded, ["a b c d", "e", "c d", "a"], text_pairs=["a", "b c d", "e", "d"])
    alone = [classify(loaded, [t], text_pairs=[u])[0] for t, u in (("a b c d", "a"), ("e", "b c d"), ("c d", "e"), ("a", "d"))]
    assert [m.scores for m in mixed] == [a.scores for a in alone]
    assert classify(loaded, [], text_pairs=[]) == []


def test_classify_text_pairs_cut_the_longer_side(tmp_path):
    loaded = _loaded(tmp_path, _logits_session(3), _nli(tokenizer=TokenizerSettings(max_tokens=3)), "sc")
    [cut] = classify(loaded, ["a b c d"], text_pairs=["e"])
    [kept] = classify(loaded, ["a b e"])
    assert cut.scores == kept.scores


def test_classify_text_pairs_must_match_the_texts(tmp_path):
    loaded = _loaded(tmp_path, _logits_session(3), _nli(), "sc")
    with pytest.raises(TaskError, match="2 texts but 1 text_pairs"):
        classify(loaded, ["a", "b"], text_pairs=["c"])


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
        self.kwargs = dict(kwargs, attention_mask=attention_mask)
        prompt = np.asarray(input_ids)
        new = np.asarray([self.new_ids], dtype=prompt.dtype)
        return np.concatenate([prompt, new], axis=1) if self.echo_prompt else new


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


# ---------------------------------------------------------------- load_version + serving.json


def test_load_version_applies_serving_json(tmp_path):
    from flouds_onnx import ModelManifest, load_version
    from flouds_onnx.serving import write_serving

    root = tmp_path / "version"
    folder = root / "fe" / "tiny"
    _tokenizer(folder)
    (folder / "encoder.onnx").write_bytes(tiny_graphs.encoder(use_mask=False))
    manifest = ModelManifest(model_name="tiny", model_for="fe", folder="tiny")
    manifest.scan_onnx_files(str(folder))
    manifest.save(str(folder))
    write_serving(root, _fe(onnx_file="encoder.onnx"))

    loaded = load_version(root)
    assert loaded.serving is not None and loaded.serving.onnx_file == "encoder.onnx"
    assert loaded.session_strategy == SessionStrategy.ORT_INFERENCE_SESSION
    [result] = embed(loaded, ["hello"])
    assert np.allclose(result.vector, [VOCAB.index("hello") * s for s in SCALE])
    assert loaded.thread_tokenizer() is not None
    override = load_version(root, serving=_fe(onnx_file="encoder.onnx", pooling="max").model_dump())
    assert override.serving.pooling == "max"
    [maxed] = embed(override, ["hello world"])
    assert np.allclose(maxed.vector, [VOCAB.index("world") * s for s in SCALE])
