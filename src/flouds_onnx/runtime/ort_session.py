# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""
flouds_onnx.runtime.ort_session
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Loads the onnxruntime.InferenceSession of an encoder version (fe, ranker, sc): exactly
the graph its serving config names (``onnx_file``), which must be inside the model
folder.
"""
from __future__ import annotations

import logging
import os

import onnxruntime as ort

from flouds_onnx.exceptions import ModelLoadError
from flouds_onnx.runtime.execution import ExecutionSettings
from flouds_onnx.utils.path_guard import safe_join

log = logging.getLogger(__name__)


def onnx_path_in(model_dir: str, onnx_file: str) -> str:
    """The path of *onnx_file* inside *model_dir*; ModelLoadError when it is empty,
    outside the folder or missing."""
    if not onnx_file:
        raise ModelLoadError(f"No onnx_file given for '{model_dir}'")
    try:
        onnx_path = safe_join(model_dir, onnx_file)
    except ValueError as exc:
        raise ModelLoadError(f"onnx_file '{onnx_file}' is outside '{model_dir}'") from exc
    if not os.path.isfile(onnx_path):
        raise ModelLoadError(f"onnx_file '{onnx_file}' is not in '{model_dir}'")
    return onnx_path


def load_inference_session(model_dir: str, onnx_file: str, execution: ExecutionSettings) -> ort.InferenceSession:
    """An InferenceSession for *onnx_file* in *model_dir* with the given execution settings."""
    onnx_path = onnx_path_in(model_dir, onnx_file)
    provider = execution.resolved_provider()
    options = execution.session_options()
    log.debug("ort_session: loading '%s' provider=%s", onnx_path, provider)
    try:
        if options is None:
            session = ort.InferenceSession(onnx_path, providers=[provider])
        else:
            session = ort.InferenceSession(onnx_path, sess_options=options, providers=[provider])
    except Exception as exc:
        raise ModelLoadError(f"ort.InferenceSession failed for '{onnx_path}'", detail=str(exc)) from exc
    log.info("ort_session: session ready - %s", os.path.basename(onnx_path))
    return session
