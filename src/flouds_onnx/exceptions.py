# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""
flouds_onnx.exceptions
~~~~~~~~~~~~~~~~~~~~~
Full exception hierarchy. All public exceptions importable from the package root.
"""


def _restore_error(cls: "type[FloudsOnnxError]", args: tuple, state: dict) -> "FloudsOnnxError":
    """Rebuild a pickled or copied error without calling its ``__init__``."""
    error = cls.__new__(cls)
    error.args = args
    error.__dict__.update(state)
    return error


class FloudsOnnxError(Exception):
    """Base exception for all flouds-onnx errors."""

    def __init__(self, message: str, *, detail: str | None = None):  # noqa: B042 - __reduce__ keeps pickle/copy right
        super().__init__(message)
        self.detail = detail

    def __reduce__(self) -> tuple:
        # The keyword-only ``detail`` is not in ``self.args`` and subclasses have other
        # signatures, so restore the arguments and attributes instead of calling __init__.
        return (_restore_error, (type(self), self.args, dict(self.__dict__)))

    def __str__(self) -> str:
        if self.detail:
            return f"{super().__str__()} — {self.detail}"
        return super().__str__()


# ── Export and manifest ───────────────────────────────────────────────────────


class InvalidModelReferenceError(FloudsOnnxError, ValueError):
    """A model name or model type cannot be used as a folder name.

    Also a ValueError.
    """


class ManifestError(FloudsOnnxError):
    """manifest.json is missing, corrupt, or fails schema validation (unknown fields included)."""


class ExportError(FloudsOnnxError):
    """flouds-model-exporter raised an error during ONNX export."""


class RemoteCodeRequiredError(ExportError):
    """The model needs ``trust_remote_code``, which was not allowed.

    Loading such a model runs Python from the model repository. Pass
    ``trust_remote_code=True`` to ``export_model`` after reviewing that code.
    """


class ExportInProgressError(ExportError):
    """Another process is already exporting this model into the same folder."""


class ExporterNotInstalledError(ExportError):
    """export_model was called, but flouds-model-exporter is not installed."""

    def __init__(self) -> None:
        super().__init__('Exporting needs flouds-model-exporter. Install it with: pip install "flouds-onnx[export]"')


# ── Runtime layer ─────────────────────────────────────────────────────────────


class ModelLoadError(FloudsOnnxError):
    """A version could not be loaded: no usable serving config or model folder, or the
    session (InferenceSession, ORTModelForSeq2SeqLM, ORTModelForCausalLM) failed."""


class TokenizerError(FloudsOnnxError):
    """Tokenizer could not be loaded from disk."""


class OptimumNotInstalledError(ModelLoadError):
    """optimum[onnxruntime] is not installed; required for s2s and llm models."""

    def __init__(self) -> None:
        super().__init__("optimum[onnxruntime] is required for s2s / llm models. Install it with: pip install flouds-onnx[seq2seq]")
