# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
import json
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from flouds_onnx.exceptions import ManifestError
from flouds_onnx.store.manifest import MANIFEST_SCHEMA_VERSION, ModelManifest


def _write(folder, data):
    (folder / "manifest.json").write_text(json.dumps(data), encoding="utf-8")


class TestModelManifest:
    def test_save_and_load_roundtrip(self, tmp_path):
        m = ModelManifest(model_name="test/model", model_for="fe", folder="model", hf_revision="abc", onnx_files=["model.onnx"])
        m.save(str(tmp_path))
        loaded = ModelManifest.load(str(tmp_path))
        assert loaded == m
        assert loaded.schema_version == MANIFEST_SCHEMA_VERSION and loaded.exported_at

    def test_records_files_only(self, tmp_path):
        ModelManifest(model_name="x", model_for="fe", folder="x").save(str(tmp_path))
        data = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
        assert set(data) == {
            "schema_version",
            "model_name",
            "model_for",
            "folder",
            "exported_at",
            "hf_revision",
            "onnx_files",
            "export_options",
            "extra",
        }

    def test_a_manifest_with_a_model_config_is_refused(self, tmp_path):
        data = ModelManifest(model_name="x", model_for="fe", folder="x").model_dump(mode="json")
        _write(tmp_path, {**data, "config": {"model_name": "x"}})
        with pytest.raises(ManifestError, match="Invalid manifest"):
            ModelManifest.load(str(tmp_path))
        with pytest.raises(ValidationError):
            ModelManifest(model_name="x", model_for="fe", folder="x", session_strategy="ort_inference_session")  # type: ignore[call-arg]

    @pytest.mark.parametrize("changes", [{"pulled_at": "2026-01-01"}, {"schema_version": 2}, {"export_options": {"unknown": 1}}])
    def test_older_or_unknown_shapes_are_refused(self, tmp_path, changes):
        data = ModelManifest(model_name="x", model_for="fe", folder="x").model_dump(mode="json")
        _write(tmp_path, {**data, **changes})
        with pytest.raises(ManifestError):
            ModelManifest.load(str(tmp_path))

    def test_exists(self, tmp_path):
        assert ModelManifest.exists(str(tmp_path)) is False
        ModelManifest(model_name="x", model_for="fe", folder="x").save(str(tmp_path))
        assert ModelManifest.exists(str(tmp_path)) is True

    def test_load_missing_raises(self, tmp_path):
        with pytest.raises(ManifestError, match="not found"):
            ModelManifest.load(str(tmp_path))

    def test_load_corrupt_raises(self, tmp_path):
        (tmp_path / "manifest.json").write_text("{bad json{{")
        with pytest.raises(ManifestError):
            ModelManifest.load(str(tmp_path))

    def test_a_failed_write_keeps_the_previous_manifest(self, tmp_path):
        ModelManifest(model_name="x", model_for="fe", folder="x", hf_revision="old").save(str(tmp_path))
        with patch("flouds_onnx.store.manifest.os.replace", side_effect=OSError("disk full")), pytest.raises(ManifestError):
            ModelManifest(model_name="x", model_for="fe", folder="x", hf_revision="new").save(str(tmp_path))
        assert ModelManifest.load(str(tmp_path)).hf_revision == "old"
        assert [p.name for p in tmp_path.iterdir()] == ["manifest.json"]

    def test_scan_onnx_files(self, tmp_path):
        (tmp_path / "model.onnx").write_text("fake")
        (tmp_path / "model_optimized.onnx").write_text("fake")
        (tmp_path / "tokenizer.json").write_text("{}")
        m = ModelManifest(model_name="x", model_for="fe", folder="x")
        m.scan_onnx_files(str(tmp_path))
        assert m.onnx_files == ["model.onnx", "model_optimized.onnx"]
