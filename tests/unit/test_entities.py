# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""flouds_onnx.tasks.extract_entities (kind ``tc``) against a tiny real graph that
gives each token id fixed tag logits, with real fast tokenizers (word-level and
WordPiece, for sub-token aggregation)."""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest

from flouds_onnx.runtime.loader import LoadedModel
from flouds_onnx.runtime.strategy import SessionStrategy, strategy_for_serving
from flouds_onnx.serving import TokenClassifierServing, TokenizerSettings, default_serving, parse_serving, resolve_serving
from flouds_onnx.tasks import Entities, TaskError, extract_entities

from . import tiny_graphs

TAGS = ["O", "B-PER", "I-PER", "B-LOC", "I-LOC"]


def _row(tag: str, confidence: float = 4.0) -> list:
    return [confidence if t == tag else 0.0 for t in TAGS]


def _save(folder: Path, tokenizer) -> object:
    from transformers import AutoTokenizer

    folder.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(folder / "tokenizer.json"))
    (folder / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "[UNK]", "pad_token": "[PAD]", "model_max_length": 64}),
        encoding="utf-8",
    )
    return AutoTokenizer.from_pretrained(str(folder), local_files_only=True)


def _word_level(folder: Path, vocab: list):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit

    tok = Tokenizer(WordLevel({w: i for i, w in enumerate(vocab)}, unk_token="[UNK]"))
    tok.pre_tokenizer = WhitespaceSplit()
    return _save(folder, tok)


def _word_piece(folder: Path, vocab: list):
    from tokenizers import Tokenizer
    from tokenizers.models import WordPiece
    from tokenizers.pre_tokenizers import WhitespaceSplit

    tok = Tokenizer(WordPiece({w: i for i, w in enumerate(vocab)}, unk_token="[UNK]"))
    tok.pre_tokenizer = WhitespaceSplit()
    return _save(folder, tok)


def _serving(**kw) -> TokenClassifierServing:
    base = {
        "onnx_file": "model.onnx",
        "inputs": {"input_ids": "input_ids"},
        "output": "tags",
        "labels": TAGS,
        "tokenizer": TokenizerSettings(max_tokens=32),
    }
    base.update(kw)
    return TokenClassifierServing(**base)


def _loaded(tokenizer, table, serving):
    session = ort.InferenceSession(tiny_graphs.token_table(table), providers=["CPUExecutionProvider"])
    return LoadedModel(
        model_name="tiny-ner",
        model_for="tc",
        model_dir=".",
        tokenizer=tokenizer,
        session_strategy=SessionStrategy.ORT_INFERENCE_SESSION,
        session=session,
        serving=serving,
    )


# vocab and each word's tag (by token id)
WORDS = {
    "[PAD]": "O",
    "[UNK]": "O",
    "ada": "B-PER",
    "lovelace": "I-PER",
    "lived": "O",
    "in": "O",
    "london": "B-LOC",
    "paris": "B-LOC",
    "and": "O",
    "grace": "B-PER",
    "hopper": "I-PER",
}


def _names(tmp_path, **kw):
    vocab = list(WORDS)
    return _loaded(_word_level(tmp_path / "tok", vocab), [_row(WORDS[w]) for w in vocab], _serving(**kw))


def test_bio_spans_with_offsets_scores_and_batches(tmp_path):
    loaded = _names(tmp_path, batch_size=1)
    [first, second] = extract_entities(loaded, ["ada lovelace lived in london", "grace hopper and ada in paris"])
    assert isinstance(first, Entities) and first.text == "ada lovelace lived in london"
    spans = [(e.label, e.text, e.start, e.end) for e in first.entities]
    assert spans == [("PER", "ada lovelace", 0, 12), ("LOC", "london", 22, 28)]
    expected = float(np.exp(4.0) / (np.exp(4.0) + 4))  # softmax over five tags
    assert all(np.isclose(e.score, expected) for e in first.entities)
    assert [(e.label, e.text) for e in second.entities] == [("PER", "grace hopper"), ("PER", "ada"), ("LOC", "paris")]


def test_b_after_b_starts_a_new_span_and_i_alone_opens_one(tmp_path):
    vocab = ["[PAD]", "[UNK]", "x", "y", "z"]
    table = [_row("O"), _row("O"), _row("B-PER"), _row("B-PER"), _row("I-LOC")]
    loaded = _loaded(_word_level(tmp_path / "tok", vocab), table, _serving())
    [result] = extract_entities(loaded, ["x y z"])
    assert [(e.label, e.text) for e in result.entities] == [("PER", "x"), ("PER", "y"), ("LOC", "z")]


def test_io_scheme_joins_equal_adjacent_tags(tmp_path):
    vocab = ["[PAD]", "[UNK]", "new", "york", "is", "big"]
    table = [[4.0, 0.0], [4.0, 0.0], [0.0, 4.0], [0.0, 4.0], [4.0, 0.0], [4.0, 0.0]]
    loaded = _loaded(_word_level(tmp_path / "tok", vocab), table, _serving(labels=["O", "CITY"], scheme="io"))
    [result] = extract_entities(loaded, ["new york is big"])
    assert [(e.label, e.text, e.start, e.end) for e in result.entities] == [("CITY", "new york", 0, 8)]


def test_sub_tokens_are_aggregated_into_words(tmp_path):
    # "londonderry" = "london" + "##derry": the first sub-token says B-LOC, the second (surer) O
    vocab = ["[PAD]", "[UNK]", "london", "##derry", "is"]
    table = [_row("O"), _row("O"), _row("B-LOC", 3.0), _row("O", 6.0), _row("O")]
    tokenizer = _word_piece(tmp_path / "tok", vocab)
    first = _loaded(tokenizer, table, _serving(aggregation="first"))
    [result] = extract_entities(first, ["londonderry is"])
    assert [(e.label, e.text, e.start, e.end) for e in result.entities] == [("LOC", "londonderry", 0, 11)]
    for aggregation in ("average", "max"):
        other = _loaded(tokenizer, table, _serving(aggregation=aggregation))
        assert extract_entities(other, ["londonderry is"])[0].entities == []


def test_cleanup_applies_and_offsets_refer_to_the_cleaned_text(tmp_path):
    [result] = extract_entities(_names(tmp_path), ["<b>ada</b>   lovelace  lived"])
    assert result.text == "ada lovelace lived"
    [entity] = result.entities
    assert result.text[entity.start : entity.end] == entity.text == "ada lovelace"


def test_refuses_wrong_labels_kind_config_and_overrides(tmp_path):
    vocab = list(WORDS)
    tokenizer = _word_level(tmp_path / "tok", vocab)
    table = [_row(WORDS[w]) for w in vocab]
    with pytest.raises(TaskError, match="5 scores per token for 2 labels"):
        extract_entities(_loaded(tokenizer, table, _serving(labels=["O", "X"])), ["ada"])
    with pytest.raises(TaskError, match="cannot do this"):
        extract_entities(_loaded(tokenizer, table, _serving()), ["ada"], serving={"kind": "sc", "onnx_file": "m.onnx"})
    with pytest.raises(TaskError, match="never resolved"):
        extract_entities(_loaded(tokenizer, table, _serving(inputs={}, output="")), ["ada"])
    with pytest.raises(TaskError):
        extract_entities(_loaded(tokenizer, table, _serving()), ["ada"], overrides={"top_k": 1})


def test_tc_serving_defaults_resolution_and_strategy():
    hf = {"id2label": {"0": "O", "1": "B-PER", "2": "I-PER"}, "max_position_embeddings": 128}
    bio = default_serving("tc", hf_config=hf)
    assert bio.kind == "tc" and bio.labels == ["O", "B-PER", "I-PER"] and bio.scheme == "bio"
    assert bio.tokenizer.max_tokens == 128 and bio.score.activation == "softmax" and bio.request_overrides == {}
    plain = default_serving("tc", hf_config={"id2label": {"0": "O", "1": "CITY"}})
    assert plain.scheme == "io" and plain.outside_labels == ["O"]
    assert strategy_for_serving(bio) == SessionStrategy.ORT_INFERENCE_SESSION
    assert parse_serving(bio.model_dump(mode="json")) == bio

    def signature(shape):
        graph = {"inputs": [{"name": "input_ids"}, {"name": "attention_mask"}], "outputs": [{"name": "logits", "shape": shape}]}
        return {"main": "model.onnx", "files": {"model.onnx": graph}}

    resolved, problems = resolve_serving(bio, signature(["b", "s", 3]))
    assert problems == [] and resolved.output == "logits" and resolved.inputs["attention_mask"] == "attention_mask"
    _, problems = resolve_serving(bio, signature(["b", 3]))
    assert problems and "rank 3" in problems[0]
    with pytest.raises(ValueError):
        parse_serving({"kind": "tc", "onnx_file": "m.onnx", "request_overrides": {"top_k": {"max": 3}}})


def _tagged(tmp_path, words, labels, **kw):
    """A loaded tc model whose vocabulary is ``words`` (``{word: tag}``) over ``labels``."""
    vocab = ["[PAD]", "[UNK]", *words]
    tags = {"[PAD]": labels[0], "[UNK]": labels[0], **words}
    table = [[4.0 if t == tags[w] else 0.0 for t in labels] for w in vocab]
    return _loaded(_word_level(tmp_path / "tok", vocab), table, _serving(labels=labels, **kw))


def test_bioes_end_and_single_tags_close_spans(tmp_path):
    labels = ["O", "B-PER", "I-PER", "E-PER", "S-LOC"]
    words = {"x": "B-PER", "y": "E-PER", "v": "I-PER", "z": "S-LOC", "w": "S-LOC"}
    loaded = _tagged(tmp_path, words, labels)
    [result] = extract_entities(loaded, ["x y v z w"])
    # E- closes "x y"; the I- after it opens its own span; each S- is one span
    assert [(e.label, e.text) for e in result.entities] == [("PER", "x y"), ("PER", "v"), ("LOC", "z"), ("LOC", "w")]


def test_custom_outside_labels_are_never_reported(tmp_path):
    labels = ["O", "MISC", "PER"]
    words = {"ann": "PER", "lee": "PER", "jazz": "MISC", "plays": "O"}
    loaded = _tagged(tmp_path, words, labels, scheme="io", outside_labels=["O", "MISC"])
    [result] = extract_entities(loaded, ["ann lee plays jazz"])
    assert [(e.label, e.text) for e in result.entities] == [("PER", "ann lee")]


def test_a_batch_of_different_lengths_drops_padding(tmp_path):
    # "[PAD]" is tagged PER here: padding tokens must still never become entities
    labels = ["O", "PER"]
    words = {"ann": "PER", "says": "O", "hi": "O", "to": "O", "everyone": "O"}
    vocab = ["[PAD]", "[UNK]", *words]
    table = [[0.0, 4.0] if w in ("[PAD]", "ann") else [4.0, 0.0] for w in vocab]
    loaded = _loaded(_word_level(tmp_path / "tok", vocab), table, _serving(labels=labels, scheme="io", batch_size=2))
    short, long = extract_entities(loaded, ["ann", "ann says hi to everyone"])
    assert [(e.text, e.start, e.end) for e in short.entities] == [("ann", 0, 3)]
    assert [e.text for e in long.entities] == ["ann"]
    # 3.4.0: texts are batched by length; the results keep the input order
    long2, short2, hi = extract_entities(loaded, ["ann says hi to everyone", "ann", "hi"])
    assert (long2.text, short2.text, hi.text) == ("ann says hi to everyone", "ann", "hi")
    assert [e.text for e in long2.entities] == ["ann"] and hi.entities == []


def test_long_text_is_truncated_to_max_tokens(tmp_path):
    loaded = _names(tmp_path, tokenizer=TokenizerSettings(max_tokens=2))
    [result] = extract_entities(loaded, ["ada lovelace lived in london"])
    assert [e.text for e in result.entities] == ["ada lovelace"]  # london is past the window


def test_a_slow_tokenizer_is_refused(tmp_path):
    class Slow:
        is_fast = False
        truncation_side = "right"

    loaded = _names(tmp_path)
    slow = LoadedModel(
        model_name="tiny-ner",
        model_for="tc",
        model_dir=".",
        tokenizer=Slow(),
        session_strategy=SessionStrategy.ORT_INFERENCE_SESSION,
        session=loaded.session,
        serving=loaded.serving,
    )
    with pytest.raises(TaskError, match="fast tokenizer"):
        extract_entities(slow, ["ada"])


def test_a_long_text_is_read_whole_in_overlapping_windows(tmp_path):
    """Windows of max_tokens overlapping by a quarter: entities past the first window are
    found, and a name across a window edge comes back once, whole."""
    loaded = _names(tmp_path, tokenizer=TokenizerSettings(max_tokens=8), batch_size=2)
    words = ["lived"] * 6 + ["ada", "lovelace"] + ["in"] * 20 + ["grace", "hopper", "in", "paris"]
    text = " ".join(words)
    [result] = extract_entities(loaded, [text])
    assert [(e.label, e.text) for e in result.entities] == [
        ("PER", "ada lovelace"),
        ("PER", "grace hopper"),
        ("LOC", "paris"),
    ]
    for entity in result.entities:
        assert text[entity.start : entity.end] == entity.text


def test_texts_of_different_lengths_keep_their_own_entities(tmp_path):
    loaded = _names(tmp_path, tokenizer=TokenizerSettings(max_tokens=8), batch_size=1)
    long_text = " ".join(["in"] * 15 + ["london"])
    first, second = extract_entities(loaded, [long_text, "ada in paris"])
    assert [(e.label, e.text) for e in first.entities] == [("LOC", "london")]
    assert [(e.label, e.text) for e in second.entities] == [("PER", "ada"), ("LOC", "paris")]
