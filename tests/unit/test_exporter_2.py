# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""flouds-onnx with flouds-model-exporter 2.0: the exporter's errors become flouds-onnx
errors and the revision reaches the exporter."""
import sys
import types

import pytest

from flouds_onnx.config.export_options import ExportOptions
from flouds_onnx.exceptions import ExportError, ExportInProgressError, InvalidModelReferenceError, RemoteCodeRequiredError
from flouds_onnx.store.exporter_bridge import ExporterBridge

exporter_errors = pytest.importorskip("model_exporter.errors")


def _install_fake_exporter(monkeypatch, exc=None, seen=None):
    pipeline = types.ModuleType("model_exporter.export.pipeline")

    def fake_export(**kwargs):
        if seen is not None:
            seen.update(kwargs)
        if exc is not None:
            raise exc
        return "ok"

    pipeline.export = fake_export
    monkeypatch.setitem(sys.modules, "model_exporter.export.pipeline", pipeline)


@pytest.mark.parametrize(
    "make_error, expected",
    [
        (lambda: exporter_errors.RemoteCodeNotAllowedError("org/m"), RemoteCodeRequiredError),
        (lambda: exporter_errors.ExportInProgressError("/out", 42), ExportInProgressError),
        (lambda: exporter_errors.InvalidModelReferenceError("model_name must not start with '-'"), InvalidModelReferenceError),
        (lambda: exporter_errors.ExportFailedError("org/m", "line\nOSError: not a valid model identifier"), ExportError),
        (lambda: RuntimeError("anything else"), ExportError),
    ],
    ids=["remote-code", "in-progress", "invalid-reference", "export-failed", "other"],
)
def test_exporter_errors_become_flouds_onnx_errors(tmp_path, monkeypatch, make_error, expected):
    _install_fake_exporter(monkeypatch, make_error())
    with pytest.raises(expected) as caught:
        ExporterBridge.export("org/m", str(tmp_path / "models" / "fe" / "m"), "fe", task="feature-extraction")
    assert type(caught.value) is expected


def test_failed_export_detail_is_the_exporters_last_reason(tmp_path, monkeypatch):
    failure = exporter_errors.ExportFailedError("org/m", "noise\nOSError: org/m is not a valid model identifier\n")
    _install_fake_exporter(monkeypatch, failure)
    with pytest.raises(ExportError) as caught:
        ExporterBridge.export("org/m", str(tmp_path / "models" / "fe" / "m"), "fe", task="feature-extraction")
    assert caught.value.detail == "OSError: org/m is not a valid model identifier"


def test_revision_is_passed_to_the_exporter_only_when_set(tmp_path, monkeypatch):
    seen: dict = {}
    _install_fake_exporter(monkeypatch, seen=seen)
    model_dir = str(tmp_path / "models" / "fe" / "m")

    ExporterBridge.export("org/m", model_dir, "fe", task="feature-extraction", revision="abc123")
    assert seen["revision"] == "abc123"

    seen.clear()
    ExporterBridge.export("org/m", model_dir, "fe", task="feature-extraction")
    assert "revision" not in seen


def test_revision_is_a_safe_option():
    from flouds_onnx.config.export_options import SafeExportOptions

    assert SafeExportOptions(revision="abc123").revision == "abc123"
    assert ExportOptions().revision is None
