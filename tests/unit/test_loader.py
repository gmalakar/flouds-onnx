# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""load_version / unload_version against real version folders: a tiny ONNX graph, a
real tokenizer and serving.json. Generation models use fake optimum loaders."""
import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import onnxruntime as ort
import pytest

from flouds_onnx import ExecutionSettings, LoadedModel, ModelLoadError, ModelManifest, SessionStrategy, load_version, unload_version
from flouds_onnx.exceptions import ManifestError, OptimumNotInstalledError, TokenizerError
from flouds_onnx.runtime import loader
from flouds_onnx.runtime.ort_seq2seq import load_causal, load_seq2seq
from flouds_onnx.serving import default_serving, write_serving
from flouds_onnx.tasks import embed

from . import tiny_graphs

VOCAB = ["[PAD]", "[UNK]", "hello", "world"]
FE_SERVING = {
    "kind": "fe",
    "onnx_file": "model.onnx",
    "inputs": {"input_ids": "input_ids", "attention_mask": "attention_mask"},
    "output": "last_hidden_state",
    "normalize": False,
    "chunking": {"strategy": "none"},
    "tokenizer": {"max_tokens": 16},
}


@pytest.fixture(autouse=True)
def _fresh_pool():
    loader._POOL.clear()
    yield
    loader._POOL.clear()


def _write_tokenizer(folder: Path) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit

    tok = Tokenizer(WordLevel({w: i for i, w in enumerate(VOCAB)}, unk_token="[UNK]"))
    tok.pre_tokenizer = WhitespaceSplit()
    tok.save(str(folder / "tokenizer.json"))
    config = {"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "[UNK]", "pad_token": "[PAD]", "model_max_length": 64}
    (folder / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")


def _model_folder(root: Path, kind: str = "fe", name: str = "tiny", *, onnx: bool = True) -> Path:
    folder = root / kind / name
    folder.mkdir(parents=True)
    if onnx:
        (folder / "model.onnx").write_bytes(tiny_graphs.encoder())
    _write_tokenizer(folder)
    ModelManifest(model_name=f"org/{name}", model_for=kind, folder=name, onnx_files=["model.onnx"] if onnx else []).save(str(folder))
    return folder


def _version(tmp_path: Path, serving=FE_SERVING, kind: str = "fe") -> Path:
    root = tmp_path / "version"
    _model_folder(root, kind)
    if serving is not None:
        (root / "serving.json").write_text(json.dumps(serving), encoding="utf-8")
    return root


class TestLoadVersion:
    def test_reads_serving_json_and_loads_the_encoder(self, tmp_path):
        root = _version(tmp_path)
        model = load_version(root)
        assert isinstance(model, LoadedModel) and isinstance(model.session, ort.InferenceSession)
        assert (model.model_name, model.model_for, model.session_strategy) == ("org/tiny", "fe", SessionStrategy.ORT_INFERENCE_SESSION)
        assert Path(model.model_dir) == root / "fe" / "tiny"
        assert model.serving.kind == "fe" and model.serving.tokenizer.max_tokens == 16
        assert model.thread_tokenizer() is not None and not model.is_seq2seq and not model.is_causal
        assert "org/tiny" in repr(model) and not hasattr(model, "config")
        out = model.run(None, {"input_ids": np.array([[2, 3]], dtype=np.int64), "attention_mask": np.array([[1, 1]], dtype=np.int64)})
        assert out[0].shape == (1, 2, 4)
        assert embed(model, ["hello world"])[0].dimension == 4

    def test_a_serving_argument_replaces_serving_json(self, tmp_path):
        root = _version(tmp_path)
        changed = {**FE_SERVING, "tokenizer": {"max_tokens": 8}}
        for given in (changed, json.dumps(changed), json.dumps(changed).encode("utf-8")):
            assert load_version(root, serving=given).serving.tokenizer.max_tokens == 8
        obj = default_serving("fe", overrides={"tokenizer": {"max_tokens": 4}})
        assert load_version(root, serving=obj).serving is obj

    def test_serving_argument_works_without_serving_json(self, tmp_path):
        root = _version(tmp_path, serving=None)
        assert load_version(root, serving=FE_SERVING).serving.kind == "fe"

    def test_no_serving_config_is_an_error(self, tmp_path):
        root = _version(tmp_path, serving=None)
        with pytest.raises(ModelLoadError, match="No serving config"):
            load_version(root)

    def test_an_invalid_serving_config_is_an_error(self, tmp_path):
        root = _version(tmp_path, serving={**FE_SERVING, "unknown": 1})
        with pytest.raises(ModelLoadError, match="Invalid serving config"):
            load_version(root)

    def test_a_bundle_has_nothing_to_load(self, tmp_path):
        root = tmp_path / "version"
        root.mkdir()
        write_serving(root, default_serving("docling", bundle=["layout"]))
        with pytest.raises(ModelLoadError, match="'docling' version has no model"):
            load_version(root)

    def test_the_model_folder_must_exist_and_be_alone(self, tmp_path):
        root = tmp_path / "version"
        root.mkdir()
        with pytest.raises(ModelLoadError, match="no model folder"):
            load_version(root, serving=FE_SERVING)
        (root / "fe" / "no-manifest").mkdir(parents=True)
        with pytest.raises(ModelLoadError, match="no model folder"):
            load_version(root, serving=FE_SERVING)
        _model_folder(root, "fe", "one")
        _model_folder(root, "fe", "two")
        with pytest.raises(ModelLoadError, match="several model folders"):
            load_version(root, serving=FE_SERVING)

    def test_the_model_folder_is_looked_up_under_the_serving_kind(self, tmp_path):
        root = tmp_path / "version"
        _model_folder(root, "ranker")
        with pytest.raises(ModelLoadError, match="no model folder"):
            load_version(root, serving=FE_SERVING)

    def test_a_manifest_of_another_kind_is_refused(self, tmp_path):
        root = tmp_path / "version"
        folder = _model_folder(root, "fe")
        ModelManifest(model_name="org/tiny", model_for="ranker", folder="tiny").save(str(folder))
        with pytest.raises(ModelLoadError, match="'ranker' model"):
            load_version(root, serving=FE_SERVING)

    def test_an_old_manifest_is_refused(self, tmp_path):
        root = _version(tmp_path)
        manifest = root / "fe" / "tiny" / "manifest.json"
        data = json.loads(manifest.read_text(encoding="utf-8"))
        manifest.write_text(json.dumps({**data, "config": {"model_name": "org/tiny"}}), encoding="utf-8")
        with pytest.raises(ManifestError):
            load_version(root)

    @pytest.mark.parametrize("onnx_file", ["../model.onnx", "../../serving.json", "missing.onnx"])
    def test_onnx_file_must_be_inside_the_model_folder(self, tmp_path, onnx_file):
        root = _version(tmp_path)
        (root / "fe" / "model.onnx").write_bytes(tiny_graphs.encoder())
        with pytest.raises(ModelLoadError, match="onnx_file"):
            load_version(root, serving={**FE_SERVING, "onnx_file": onnx_file})

    def test_tokenizer_comes_from_the_model_folder_only(self, tmp_path):
        root = _version(tmp_path)
        for name in ("tokenizer.json", "tokenizer_config.json"):
            (root / "fe" / "tiny" / name).unlink()
        with pytest.raises(TokenizerError):
            load_version(root)

    def test_legacy_flag_comes_from_the_serving_config(self, tmp_path):
        root = _version(tmp_path)
        with patch.object(loader._TOKENIZERS, "get_or_load", return_value=MagicMock()) as get:
            load_version(root, serving={**FE_SERVING, "tokenizer": {"max_tokens": 16, "legacy": True}})
        assert get.call_args.kwargs["use_legacy"] is True


class TestExecutionSettings:
    def test_thread_limits_and_provider_reach_the_session(self, tmp_path):
        root = _version(tmp_path)
        model = load_version(root, execution=ExecutionSettings(intra_op_threads=2, inter_op_threads=1))
        options = model.session.get_session_options()
        assert (options.intra_op_num_threads, options.inter_op_num_threads) == (2, 1)
        assert model.session.get_providers() == ["CPUExecutionProvider"]

    def test_no_or_non_positive_limits_keep_onnx_runtime_defaults(self):
        assert ExecutionSettings().session_options() is None
        assert ExecutionSettings(intra_op_threads=0, inter_op_threads=-1).session_options() is None
        options = ExecutionSettings(intra_op_threads=3).session_options()
        assert options is not None and options.intra_op_num_threads == 3

    def test_the_cpu_memory_arena_is_set_only_when_asked(self):
        """3.4.0: cpu_mem_arena; None keeps ONNX Runtime's default."""
        assert ExecutionSettings().session_options() is None
        assert ExecutionSettings(cpu_mem_arena=False).session_options().enable_cpu_mem_arena is False
        assert ExecutionSettings(cpu_mem_arena=True).session_options().enable_cpu_mem_arena is True
        assert len({ExecutionSettings(cpu_mem_arena=v).cache_key() for v in (None, True, False)}) == 3

    def test_an_encoder_session_honours_cpu_mem_arena(self, tmp_path):
        root = _version(tmp_path)
        model = load_version(root, execution=ExecutionSettings(cpu_mem_arena=False))
        assert model.session.get_session_options().enable_cpu_mem_arena is False

    def test_unavailable_provider_falls_back_to_cpu_unless_strict(self, tmp_path):
        root = _version(tmp_path)
        model = load_version(root, execution=ExecutionSettings(provider="NoSuchExecutionProvider"))
        assert model.session.get_providers() == ["CPUExecutionProvider"]
        with pytest.raises(ModelLoadError, match="not available"):
            load_version(root, execution=ExecutionSettings(provider="NoSuchExecutionProvider", strict_provider=True))

    def test_settings_are_frozen(self):
        with pytest.raises(AttributeError):
            ExecutionSettings().provider = "x"  # type: ignore[misc]

    def test_sessions_are_cached_per_settings_and_onnx_file(self, tmp_path):
        root = _version(tmp_path)
        first = load_version(root)
        assert load_version(root).session is first.session
        assert load_version(root, execution=ExecutionSettings(intra_op_threads=1)).session is not first.session
        (root / "fe" / "tiny" / "other.onnx").write_bytes(tiny_graphs.encoder())
        assert load_version(root, serving={**FE_SERVING, "onnx_file": "other.onnx"}).session is not first.session


class TestGenerators:
    @pytest.mark.parametrize(
        "serving, loader_name, strategy",
        [
            ({"kind": "s2s"}, "load_seq2seq", SessionStrategy.ORT_SEQ2SEQ_LM),
            ({"kind": "llm", "strategy": "seq2seq"}, "load_seq2seq", SessionStrategy.ORT_SEQ2SEQ_LM),
            ({"kind": "llm"}, "load_causal", SessionStrategy.ORT_CAUSAL_LM),
        ],
    )
    def test_generation_models_load_through_optimum(self, tmp_path, serving, loader_name, strategy):
        root = tmp_path / "version"
        _model_folder(root, serving["kind"], onnx=False)
        fake = MagicMock()
        execution = ExecutionSettings(intra_op_threads=2)
        with patch(f"flouds_onnx.runtime.session_pool.{loader_name}", return_value=fake) as load:
            model = load_version(root, serving=serving, execution=execution)
        assert model.seq2seq_model is fake and model.session is None and model.session_strategy == strategy
        assert model.is_seq2seq is (strategy == SessionStrategy.ORT_SEQ2SEQ_LM)
        assert model.is_causal is (strategy == SessionStrategy.ORT_CAUSAL_LM)
        assert load.call_args.args == (str(root / serving["kind"] / "tiny"), execution)
        with pytest.raises(TypeError, match="generate"):
            model.run(None, {})

    def test_optimum_gets_no_kv_cache_for_seq2seq_and_the_execution_settings(self, monkeypatch):
        calls = {}

        class FakeORT:
            @classmethod
            def from_pretrained(cls, path, **kwargs):
                calls[cls.__name__] = (path, kwargs)
                return types.SimpleNamespace()

        module = types.ModuleType("optimum.onnxruntime")
        module.ORTModelForSeq2SeqLM = type("ORTModelForSeq2SeqLM", (FakeORT,), {})  # type: ignore[attr-defined]
        module.ORTModelForCausalLM = type("ORTModelForCausalLM", (FakeORT,), {})  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "optimum", types.ModuleType("optimum"))
        monkeypatch.setitem(sys.modules, "optimum.onnxruntime", module)

        model = load_seq2seq("/m", ExecutionSettings(intra_op_threads=2))
        path, kwargs = calls["ORTModelForSeq2SeqLM"]
        assert path == "/m" and kwargs["use_cache"] is False and kwargs["local_files_only"] is True
        assert kwargs["session_options"].intra_op_num_threads == 2 and "provider" not in kwargs
        assert model._supports_cache_class is False
        load_causal("/m", ExecutionSettings())
        assert calls["ORTModelForCausalLM"][1] == {"local_files_only": True}
        load_causal("/m", ExecutionSettings(cpu_mem_arena=False))
        assert calls["ORTModelForCausalLM"][1]["session_options"].enable_cpu_mem_arena is False

    def test_a_decoder_folder_needs_model_onnx_when_it_has_several_graphs(self, tmp_path, monkeypatch):
        class FakeORT:
            @classmethod
            def from_pretrained(cls, path, **kwargs):
                return types.SimpleNamespace(path=path)

        module = types.ModuleType("optimum.onnxruntime")
        module.ORTModelForCausalLM = FakeORT  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "optimum", types.ModuleType("optimum"))
        monkeypatch.setitem(sys.modules, "optimum.onnxruntime", module)
        (tmp_path / "decoder_model.onnx").write_bytes(b"x")
        (tmp_path / "model.int4.onnx").write_bytes(b"x")
        with pytest.raises(ModelLoadError, match="one graph") as raised:
            load_causal(str(tmp_path), ExecutionSettings())
        assert "decoder_model.onnx" in raised.value.detail
        # model.onnx beside other graphs: optimum takes model.onnx first
        (tmp_path / "model.onnx").write_bytes(b"x")
        assert load_causal(str(tmp_path), ExecutionSettings()).path == str(tmp_path)

    def test_optimum_failures_become_load_errors(self, monkeypatch):
        class Broken:
            @classmethod
            def from_pretrained(cls, path, **kwargs):
                raise RuntimeError("bad export")

        module = types.ModuleType("optimum.onnxruntime")
        module.ORTModelForSeq2SeqLM = Broken  # type: ignore[attr-defined]
        module.ORTModelForCausalLM = Broken  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "optimum", types.ModuleType("optimum"))
        monkeypatch.setitem(sys.modules, "optimum.onnxruntime", module)
        for load in (load_seq2seq, load_causal):
            with pytest.raises(ModelLoadError, match="failed"):
                load("/m", ExecutionSettings())

    def test_missing_optimum_is_reported(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "optimum.onnxruntime", None)
        for load in (load_seq2seq, load_causal):
            with pytest.raises(OptimumNotInstalledError):
                load("/m", ExecutionSettings())


class TestUnloadVersion:
    def test_unload_evicts_sessions_and_tokenizers_under_the_root(self, tmp_path):
        from transformers import AutoTokenizer

        root = _version(tmp_path)
        first = load_version(root)
        assert loader._POOL.contains(first.model_dir)
        assert unload_version(root) is True
        assert not loader._POOL.contains(first.model_dir)
        assert unload_version(root) is False
        with patch("transformers.AutoTokenizer.from_pretrained", wraps=AutoTokenizer.from_pretrained) as tok:
            second = load_version(root)
        assert tok.call_count == 1, "the tokenizer is loaded again"
        assert second.session is not first.session

    def test_unload_leaves_other_versions_alone(self, tmp_path):
        a = _version(tmp_path / "a")
        b = _version(tmp_path / "a-b")
        load_version(a)
        kept = load_version(b)
        assert unload_version(a) is True
        assert loader._POOL.contains(kept.model_dir)
        assert load_version(b).session is kept.session

    def test_unload_of_a_version_never_loaded(self, tmp_path):
        assert unload_version(tmp_path / "nothing") is False
