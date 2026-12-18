# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""Export options are defined once and reach the exporter the same way however they are given."""
from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import pytest

from flouds_onnx.config.export_options import ExportOptions, SafeExportOptions
from flouds_onnx.store.exporter_bridge import ExporterBridge

EXPORT = "flouds_onnx.store.export.ExporterBridge.export"


class TestExportOptions:
    def test_defaults_match_the_exporters(self):
        o = ExportOptions()
        assert (o.optimize, o.optimization_level, o.device, o.opset_version) == (False, 99, "cpu", None)
        assert (o.trust_remote_code, o.use_subprocess, o.merge, o.skip_validator, o.hf_token) == (False, False, False, False, None)

    def test_none_means_use_the_default(self):
        o = ExportOptions(optimize=None, device=None, optimization_level=None)
        assert (o.optimize, o.device, o.optimization_level) == (False, "cpu", 99)

    def test_build_merges_an_object_with_keyword_overrides(self):
        base = ExportOptions(optimize=True, library="transformers")
        o = ExportOptions.build(base, library="sentence_transformers", opset_version=14, optimize=None)
        assert (o.optimize, o.library, o.opset_version) == (True, "sentence_transformers", 14)

    def test_unknown_keywords_are_kept_for_the_exporter(self):
        o = ExportOptions.build(task="feature-extraction", pack_single_file=True)
        assert o.extra == {"pack_single_file": True}
        assert o.exporter_kwargs()["pack_single_file"] is True

    def test_exporter_arguments_omit_unset_options_and_rename_the_token(self):
        kwargs = ExportOptions(task="t", hf_token="secret").exporter_kwargs()
        assert kwargs["huggingface_hub_token"] == "secret" and "hf_token" not in kwargs
        assert not {"opset_version", "framework", "library"} & set(kwargs)

    def test_the_manifest_record_never_contains_the_token(self):
        record = ExportOptions(task="t", hf_token="secret", trust_remote_code=True).manifest_record()
        assert "secret" not in str(record) and "hf_token" not in record and "trust_remote_code" not in record

    def test_the_token_is_not_shown_when_the_options_are_printed(self):
        assert "secret" not in repr(ExportOptions(hf_token="secret"))

    def test_options_safe_for_untrusted_callers_exclude_remote_code_and_the_token(self):
        assert not {"trust_remote_code", "hf_token", "extra"} & set(SafeExportOptions.model_fields)
        assert set(SafeExportOptions.model_fields) < set(ExportOptions.model_fields)


class TestOptionsReachTheExporter:
    WANT = {
        "task": "feature-extraction",
        "optimize": True,
        "opset_version": 14,
        "library": "transformers",
        "normalize_embeddings": True,
        "merge": True,
    }

    def _exported_with(self, tmp_path, **kwargs):
        from flouds_onnx.store.export import export_model

        captured = {}

        def fake_export(**kw):
            captured.update(kw)
            raise RuntimeError("stop after capturing")

        with patch(EXPORT, side_effect=fake_export), pytest.raises(RuntimeError):
            export_model("org/model", kwargs.pop("model_for", "fe"), tmp_path / "models", **kwargs)
        captured.pop("model_dir")
        return captured

    def test_keywords_and_an_options_object_agree(self, tmp_path):
        by_keywords = self._exported_with(tmp_path, **self.WANT)
        by_object = self._exported_with(tmp_path, options=ExportOptions(**self.WANT))
        assert by_keywords == by_object
        assert {key: by_keywords[key] for key in self.WANT} == self.WANT

    def test_default_task_is_filled_in_from_the_model_type(self, tmp_path):
        assert self._exported_with(tmp_path, model_for="s2s")["task"] == "seq2seq-lm"
        assert self._exported_with(tmp_path, model_for="llm")["task"] == "text-generation-with-past"

    def test_export_model_and_bridge_accept_the_same_keywords(self, tmp_path, monkeypatch):
        called = {}
        pipeline = MagicMock()
        pipeline.export.side_effect = lambda **kw: called.update(kw) or "ok"
        monkeypatch.setitem(sys.modules, "model_exporter", MagicMock())
        monkeypatch.setitem(sys.modules, "model_exporter.export", MagicMock())
        monkeypatch.setitem(sys.modules, "model_exporter.export.pipeline", pipeline)

        model_dir = str(tmp_path / "models" / "fe" / "model")
        ExporterBridge.export("org/model", model_dir, "fe", "feature-extraction", optimize=True, hf_token="secret", force=True)
        assert (called["model_name"], called["model_for"], called["force"], called["task"]) == ("org/model", "fe", True, "feature-extraction")
        assert called["optimize"] is True and called["huggingface_hub_token"] == "secret"

        seen = self._exported_with(tmp_path, optimize=True, hf_token="secret")
        assert seen["optimize"] is True and seen["hf_token"] == "secret"

    def test_quantize_replaces_the_graph_and_is_recorded(self, tmp_path, monkeypatch):
        """3.4.0 (flouds-model-exporter 2.1.0): the quantized graph replaces the exported
        one, int8 is the exporter's dynamic_int8, and the manifest records the choice."""
        from flouds_onnx.store.manifest import ExportOptions as ManifestExportOptions

        called = {}
        pipeline = MagicMock()
        pipeline.export.side_effect = lambda **kw: called.update(kw) or "ok"
        monkeypatch.setitem(sys.modules, "model_exporter", MagicMock())
        monkeypatch.setitem(sys.modules, "model_exporter.export", MagicMock())
        monkeypatch.setitem(sys.modules, "model_exporter.export.pipeline", pipeline)

        model_dir = str(tmp_path / "models" / "llm" / "model")
        for chosen, exporter in (("int4", "int4"), ("int8", "dynamic_int8"), ("fp16", "fp16")):
            called.clear()
            ExporterBridge.export("org/model", model_dir, "llm", merge=True, quantize=chosen)
            assert called["quantize"] == exporter and called["quantize_replace"] is True
        called.clear()
        ExporterBridge.export("org/model", model_dir, "llm")
        assert "quantize" not in called and "quantize_replace" not in called

        record = ExportOptions(quantize="int4").manifest_record()
        assert record["quantize"] == "int4"
        assert ManifestExportOptions(**record).quantize == "int4"
        assert ExportOptions().manifest_record()["quantize"] is None
        with pytest.raises(ValueError):
            ExportOptions(quantize="int3")
