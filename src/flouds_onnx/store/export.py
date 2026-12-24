# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""
flouds_onnx.store.export
~~~~~~~~~~~~~~~~~~~~~~~~
export_model(): convert a Hugging Face model to ONNX into a fresh folder and write its
manifest. Needs the ``export`` extra (flouds-model-exporter); without it the call
raises ExporterNotInstalledError. Importing this module does not need the extra.

Layout: ``<models_root>/<model_for>/<safe_model_folder(model_name)>/`` holding the
exported files and ``manifest.json``. The folder must be new or empty: flouds-models
exports into a fresh staging folder and never over an existing export.
"""
from __future__ import annotations

import logging
import os
import shutil
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from flouds_onnx.config.export_options import ExportOptions
from flouds_onnx.exceptions import ExportError, InvalidModelReferenceError
from flouds_onnx.store.exporter_bridge import ExporterBridge
from flouds_onnx.store.manifest import ExportOptions as ManifestExportOptions
from flouds_onnx.store.manifest import ModelManifest
from flouds_onnx.utils.path_guard import safe_model_folder, safe_model_for

log = logging.getLogger(__name__)

# The task used when none is given; optimum needs one (it crashes on None).
MODEL_FOR_DEFAULT_TASKS: Dict[str, str] = {
    "fe": "feature-extraction",
    "sc": "text-classification",
    "tc": "token-classification",
    "ranker": "text-classification",
    "s2s": "seq2seq-lm",
    "llm": "text-generation-with-past",
}

_EXPORT_LOCKS: Dict[str, threading.Lock] = {}
_LOCK_REGISTRY = threading.Lock()


def export_model(
    model_name: str,
    model_for: str,
    models_root: Any,
    *,
    task: Optional[str] = None,
    revision: Optional[str] = None,
    options: Optional[ExportOptions] = None,
    **option_kwargs: Any,
) -> ModelManifest:
    """Export *model_name* to ``<models_root>/<model_for>/<folder>`` and return its manifest.

    Export options come from *options*, from keyword arguments named after
    ``ExportOptions`` fields (``optimize=True``, ``library="transformers"``, ...), or
    both; keywords win. Other keywords are passed to the exporter unchanged. Without a
    task, the default task of *model_for* is used. *revision* (branch, tag or commit) is
    recorded in the manifest as ``hf_revision``.

    Raises:
        ExporterNotInstalledError: the ``export`` extra is not installed.
        ExportError: the folder already holds files, the export failed or produced no
            ONNX file (subclasses: RemoteCodeRequiredError, ExportInProgressError).
        InvalidModelReferenceError: a name or type that cannot be a folder.
    """
    folder = safe_model_folder(model_name)
    kind = safe_model_for(model_for)
    model_dir = _model_dir(models_root, kind, folder)

    opts = ExportOptions.build(options, task=task, revision=revision, **option_kwargs)
    if opts.task is None:
        opts = opts.model_copy(update={"task": MODEL_FOR_DEFAULT_TASKS.get(kind.lower(), "feature-extraction")})

    with _per_model_lock(os.path.abspath(model_dir)):
        if model_dir.is_dir() and any(model_dir.iterdir()):
            raise ExportError(f"'{model_dir}' already contains files", detail="export_model writes into a new or empty folder only.")
        model_dir.mkdir(parents=True, exist_ok=True)
        log.info(
            "export: '%s' (model_for=%s, task=%s, optimize=%s, library=%s) into '%s'",
            model_name,
            kind,
            opts.task,
            opts.optimize,
            opts.library,
            model_dir,
        )
        try:
            ExporterBridge.export(model_name=model_name, model_dir=str(model_dir), model_for=kind, **opts.as_kwargs())
            _collect_export_output(kind, folder, model_dir)
        except BaseException:
            # Includes ExportInProgressError, raised when another process is already
            # exporting this model. Only empty folders are removed, so that process's
            # files are never touched.
            _remove_if_empty(model_dir)
            raise

        manifest = ModelManifest(
            model_name=model_name,
            model_for=kind,
            folder=folder,
            hf_revision=opts.revision,
            export_options=ManifestExportOptions(**opts.manifest_record()),
        )
        manifest.scan_onnx_files(str(model_dir))
        if not manifest.onnx_files:
            # A failed or misdirected export must not be recorded as a usable model.
            raise ExportError(f"Export of '{model_name}' produced no ONNX files in '{model_dir}'")
        manifest.save(str(model_dir))
        log.info("export: manifest written for '%s/%s'", kind, folder)
        return manifest


def _model_dir(models_root: Any, model_for: str, folder: str) -> Path:
    """``<models_root>/<model_for>/<folder>``, which must normalise to exactly two levels
    below the root (compared without following symbolic links)."""
    root = Path(models_root)
    candidate = root / model_for / folder
    if Path(os.path.abspath(candidate)).parent.parent != Path(os.path.abspath(root)):
        raise InvalidModelReferenceError(f"model_for={model_for!r} / {folder!r} does not resolve inside '{root}'")
    return candidate


def _per_model_lock(key: str) -> threading.Lock:
    with _LOCK_REGISTRY:
        if key not in _EXPORT_LOCKS:
            _EXPORT_LOCKS[key] = threading.Lock()
        return _EXPORT_LOCKS[key]


def _collect_export_output(model_for: str, folder: str, model_dir: Path) -> None:
    """Bring the exporter's output into *model_dir* when it wrote somewhere else.

    The exporter always writes to ``<root>/models/<model_for>/<folder>``, where
    ``<root>`` is three levels above the model folder. That is the model folder itself
    only when *models_root* is named "models"; otherwise the files land beside it and
    are moved in here.
    """
    exported = Path(ExporterBridge.onnx_root_for(str(model_dir))) / "models" / model_for / folder
    if os.path.abspath(exported) == os.path.abspath(model_dir) or not exported.is_dir():
        return
    for item in exported.iterdir():
        target = model_dir / item.name
        if target.exists():
            if target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
            else:
                target.unlink()
        shutil.move(str(item), str(target))
    # Remove the now-empty folders the exporter created, innermost first.
    for leftover in (exported, exported.parent, exported.parent.parent):
        try:
            leftover.rmdir()
        except OSError:
            break
    log.info("export: moved output from '%s' into '%s'", exported, model_dir)


def _remove_if_empty(model_dir: Path) -> None:
    """Drop the model folder, and its model-type folder, if a failed export left them
    empty. ``rmdir`` refuses a folder that has anything in it."""
    for folder in (model_dir, model_dir.parent):
        try:
            folder.rmdir()
        except OSError:
            return
