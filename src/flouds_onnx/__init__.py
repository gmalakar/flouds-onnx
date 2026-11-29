# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""
flouds-onnx
~~~~~~~~~~~
Inference for model versions prepared by flouds-models (flouds-platform ADR-031).

A version folder holds ``serving.json`` (the frozen serving config) and one model
folder (``<kind>/<folder>/`` with ``manifest.json``, the ONNX files and the
tokenizer). Load it, then run a task from ``flouds_onnx.tasks``::

    from flouds_onnx import ExecutionSettings, load_version
    from flouds_onnx.tasks import embed

    model = load_version("/models/fe/minilm/3", execution=ExecutionSettings(intra_op_threads=2))
    vectors = embed(model, ["Hello world"])

``export_model`` (the ``export`` extra) converts a Hugging Face model into a new model
folder; flouds-models uses it to prepare versions.
"""
from typing import TYPE_CHECKING, Any

from flouds_onnx.config.export_options import ExportOptions
from flouds_onnx.exceptions import (
    ExporterNotInstalledError,
    ExportError,
    ExportInProgressError,
    FloudsOnnxError,
    InvalidModelReferenceError,
    ManifestError,
    ModelLoadError,
    OptimumNotInstalledError,
    RemoteCodeRequiredError,
    TokenizerError,
)
from flouds_onnx.runtime.execution import ExecutionSettings
from flouds_onnx.runtime.loader import LoadedModel, load_version, unload_version
from flouds_onnx.runtime.strategy import SessionStrategy
from flouds_onnx.store.manifest import ModelManifest

if TYPE_CHECKING:
    from flouds_onnx.store.export import export_model

__version__ = "3.0.0rc3"
__all__ = [
    # Loading
    "load_version",
    "unload_version",
    "ExecutionSettings",
    "LoadedModel",
    "SessionStrategy",
    # Export (the ``export`` extra)
    "export_model",
    "ExportOptions",
    "ModelManifest",
    # Exceptions
    "FloudsOnnxError",
    "InvalidModelReferenceError",
    "ManifestError",
    "ExportError",
    "ExporterNotInstalledError",
    "ExportInProgressError",
    "RemoteCodeRequiredError",
    "ModelLoadError",
    "OptimumNotInstalledError",
    "TokenizerError",
]


def __getattr__(name: str) -> Any:
    # Imported on first use, so importing flouds_onnx never touches export code.
    if name == "export_model":
        from flouds_onnx.store.export import export_model

        return export_model
    raise AttributeError(f"module 'flouds_onnx' has no attribute {name!r}")
