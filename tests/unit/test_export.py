# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""export_model with the exporter mocked: folder layout, manifest, refusals, clean-up."""
import json
import os
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest

import flouds_onnx
from flouds_onnx import ExporterNotInstalledError, ExportError, ExportOptions, ModelManifest
from flouds_onnx.exceptions import ExportInProgressError, InvalidModelReferenceError
from flouds_onnx.store import export as export_module
from flouds_onnx.store.export import export_model
from flouds_onnx.store.exporter_bridge import ExporterBridge

EXPORT = "flouds_onnx.store.export.ExporterBridge.export"


def _fake_export(files=("model.onnx", "tokenizer.json")):
    """Writes like the real exporter: into <onnx_path>/models/<model_for>/<folder>."""

    def export(model_name, model_dir, model_for, task=None, **kwargs):
        out = Path(ExporterBridge.onnx_root_for(model_dir)) / "models" / model_for / model_name.split("/")[-1]
        out.mkdir(parents=True, exist_ok=True)
        for name in files:
            (out / name).write_bytes(b"x")
        return str(out)

    return export


class TestExportModel:
    def test_writes_the_model_folder_and_its_manifest(self, tmp_path):
        models_root = tmp_path / "models"
        with patch(EXPORT, side_effect=_fake_export()) as bridge:
            manifest = export_model("org/tiny-model", "fe", models_root, revision="abc123", optimize=True)
        folder = models_root / "fe" / "tiny-model"
        assert sorted(p.name for p in folder.iterdir()) == ["manifest.json", "model.onnx", "tokenizer.json"]
        assert (manifest.model_name, manifest.model_for, manifest.folder) == ("org/tiny-model", "fe", "tiny-model")
        assert manifest.onnx_files == ["model.onnx"] and manifest.hf_revision == "abc123"
        assert manifest.export_options.task == "feature-extraction" and manifest.export_options.optimize is True
        assert ModelManifest.load(str(folder)) == manifest
        data = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        assert "config" not in data and "session_strategy" not in data and "exported_at" in data
        kwargs = bridge.call_args.kwargs
        assert kwargs["model_dir"] == str(folder) and kwargs["revision"] == "abc123" and kwargs["task"] == "feature-extraction"

    def test_a_models_root_not_named_models_still_gets_the_files(self, tmp_path):
        staging = tmp_path / "staging"
        with patch(EXPORT, side_effect=_fake_export()):
            manifest = export_model("org/m", "ranker", staging, task="text-classification")
        assert sorted(p.name for p in (staging / "ranker" / "m").iterdir()) == ["manifest.json", "model.onnx", "tokenizer.json"]
        assert manifest.export_options.task == "text-classification"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["staging"], "the exporter's own folders are removed"

    @pytest.mark.parametrize("kind, task", [("sc", "text-classification"), ("tc", "token-classification")])
    def test_a_classifier_without_a_task_gets_its_own(self, tmp_path, kind, task):
        with patch(EXPORT, side_effect=_fake_export()) as bridge:
            manifest = export_model("org/m", kind, tmp_path / "models")
        assert bridge.call_args.kwargs["task"] == task == manifest.export_options.task

    def test_the_token_is_never_recorded(self, tmp_path):
        with patch(EXPORT, side_effect=_fake_export()):
            export_model("org/m", "fe", tmp_path / "models", options=ExportOptions(hf_token="secret-token"))
        assert "secret-token" not in (tmp_path / "models" / "fe" / "m" / "manifest.json").read_text(encoding="utf-8")

    def test_a_folder_with_files_is_refused_before_exporting(self, tmp_path):
        folder = tmp_path / "models" / "fe" / "m"
        folder.mkdir(parents=True)
        (folder / "model.onnx").write_bytes(b"old")
        with patch(EXPORT) as bridge, pytest.raises(ExportError, match="already contains files"):
            export_model("org/m", "fe", tmp_path / "models")
        bridge.assert_not_called()
        assert (folder / "model.onnx").read_bytes() == b"old"

    def test_an_empty_folder_is_used(self, tmp_path):
        (tmp_path / "models" / "fe" / "m").mkdir(parents=True)
        with patch(EXPORT, side_effect=_fake_export()):
            assert export_model("org/m", "fe", tmp_path / "models").onnx_files == ["model.onnx"]

    def test_no_onnx_file_is_an_error_and_writes_no_manifest(self, tmp_path):
        with patch(EXPORT, side_effect=_fake_export(files=("tokenizer.json",))), pytest.raises(ExportError, match="no ONNX files"):
            export_model("org/m", "fe", tmp_path / "models")
        assert not ModelManifest.exists(str(tmp_path / "models" / "fe" / "m"))

    def test_a_failed_export_leaves_no_empty_folders(self, tmp_path):
        models_root = tmp_path / "models"
        models_root.mkdir()
        with patch(EXPORT, side_effect=ExportError("boom")), pytest.raises(ExportError):
            export_model("org/m", "fe", models_root)
        assert list(models_root.iterdir()) == []

    def test_a_failed_export_keeps_files_another_process_is_writing(self, tmp_path):
        def in_progress(model_name, model_dir, model_for, **kwargs):
            (Path(model_dir) / ".lock").write_text("other process")
            raise ExportInProgressError("busy")

        with patch(EXPORT, side_effect=in_progress), pytest.raises(ExportInProgressError):
            export_model("org/m", "fe", tmp_path / "models")
        assert (tmp_path / "models" / "fe" / "m" / ".lock").exists()

    def test_missing_export_extra(self, tmp_path):
        blocked = {"model_exporter": None, "model_exporter.export": None, "model_exporter.export.pipeline": None}
        with patch.dict(sys.modules, blocked), pytest.raises(ExporterNotInstalledError, match=r"flouds-onnx\[export\]"):
            export_model("org/m", "fe", tmp_path / "models")
        assert not (tmp_path / "models" / "fe").exists()

    @pytest.mark.parametrize("name, kind", [("..", "fe"), ("org/.", "fe"), ("", "fe"), ("org/m", "../x"), ("org/m", "a/b")])
    def test_names_that_cannot_be_folders_are_refused(self, tmp_path, name, kind):
        with patch(EXPORT) as bridge, pytest.raises(InvalidModelReferenceError):
            export_model(name, kind, tmp_path / "models")
        bridge.assert_not_called()

    def test_exports_of_one_model_take_turns(self, tmp_path):
        active, overlaps = [], []

        def slow(model_name, model_dir, model_for, **kwargs):
            if active:
                overlaps.append(model_dir)
            active.append(model_dir)
            time.sleep(0.05)
            (Path(model_dir) / "model.onnx").write_bytes(b"x")
            active.pop()

        results = []

        def run():
            try:
                results.append(export_model("org/m", "fe", tmp_path / "models"))
            except ExportError as exc:
                results.append(exc)

        with patch(EXPORT, side_effect=slow):
            threads = [threading.Thread(target=run) for _ in range(2)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        assert not overlaps
        assert sorted(type(r).__name__ for r in results) == ["ExportError", "ModelManifest"], "the second finds the folder taken"


def test_export_model_is_reexported_lazily():
    assert flouds_onnx.export_model is export_model
    assert "export_model" in flouds_onnx.__all__
    with pytest.raises(AttributeError):
        flouds_onnx.no_such_name  # noqa: B018
    assert os.path.basename(export_module.__file__) == "export.py"


def test_importing_flouds_onnx_does_not_import_export_code():
    import subprocess  # nosec B404 - runs this interpreter only

    code = (
        "import sys, flouds_onnx; assert 'flouds_onnx.store.export' not in sys.modules; assert 'flouds_onnx.store.exporter_bridge' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)  # nosec B603
