# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""
flouds_onnx.config.export_options
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The options that control an export, defined once. ``export_model`` builds one
``ExportOptions``; the exporter bridge and the manifest both read from it. Adding an
option means adding one field here.

``SafeExportOptions``
    Options that only change how a model is converted.

``ExportOptions``
    Adds the options a caller must choose deliberately: ``trust_remote_code`` (runs
    Python from the model repository) and ``hf_token`` (a credential, never written to
    the manifest), plus ``extra`` for exporter arguments flouds-onnx does not model.
"""
from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

# flouds-model-exporter's names for the quantize choices.
_EXPORTER_QUANTIZE = {"int4": "int4", "int8": "dynamic_int8", "fp16": "fp16"}


class SafeExportOptions(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    task: Optional[str] = None
    optimize: bool = False
    optimization_level: int = 99
    opset_version: Optional[int] = None
    device: str = "cpu"
    framework: Optional[str] = None
    library: Optional[str] = None
    normalize_embeddings: bool = False
    use_external_data_format: bool = False
    use_subprocess: bool = False
    use_fallback_if_failed: bool = False
    merge: bool = False
    skip_validator: bool = False
    # Quantize the exported graphs in place (flouds-model-exporter 2.1.0
    # quantize_replace): int4 = weight-only 4-bit MatMul weights (decoder LLMs,
    # seq2seq; CPU and CUDA), int8 = dynamic int8 (weights and activations; not
    # for decoder LLMs), fp16 (the usual GPU choice). None: full precision.
    quantize: Optional[Literal["int4", "int8", "fp16"]] = None
    # Branch, tag or commit of the model repository. A commit hash gives a
    # reproducible export; None means the repository's main branch.
    revision: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def _none_means_default(cls, data: Any) -> Any:
        """A value of None (or JSON null) means "use the default", for every option."""
        if isinstance(data, dict):
            return {key: value for key, value in data.items() if value is not None}
        return data


class ExportOptions(SafeExportOptions):
    trust_remote_code: bool = False
    hf_token: Optional[str] = Field(default=None, repr=False)
    # Arguments passed to the exporter unchanged, for options not modelled above.
    extra: Dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def build(cls, options: Optional[SafeExportOptions] = None, **overrides: Any) -> "ExportOptions":
        """Combine an options object with keyword overrides.

        Keywords that are not fields of this class are kept in ``extra`` and reach the
        exporter as they are. A keyword set to None does not override anything.
        """
        values: Dict[str, Any] = options.model_dump() if options is not None else {}
        extra: Dict[str, Any] = dict(values.pop("extra", None) or {})
        for key, value in overrides.items():
            if key == "extra":
                extra.update(value or {})
            elif key in cls.model_fields:
                if value is not None:
                    values[key] = value
            else:
                extra[key] = value
        return cls(**values, extra=extra)

    def as_kwargs(self) -> Dict[str, Any]:
        """Every option as flat keyword arguments (``extra`` merged in)."""
        values = self.model_dump(exclude={"extra"})
        return {**self.extra, **values}

    def exporter_kwargs(self) -> Dict[str, Any]:
        """Arguments for ``model_exporter.export.pipeline.export``.

        Options left unset are omitted so the exporter applies its own default, and the
        token is passed under the exporter's name for it.
        """
        kwargs: Dict[str, Any] = {
            "task": self.task,
            "optimize": self.optimize,
            "optimization_level": self.optimization_level,
            "device": self.device,
            "normalize_embeddings": self.normalize_embeddings,
            "trust_remote_code": self.trust_remote_code,
            "use_external_data_format": self.use_external_data_format,
            "use_subprocess": self.use_subprocess,
            "use_fallback_if_failed": self.use_fallback_if_failed,
            "merge": self.merge,
            "skip_validator": self.skip_validator,
        }
        if self.opset_version is not None:
            kwargs["opset_version"] = self.opset_version
        if self.framework is not None:
            kwargs["framework"] = self.framework
        if self.library is not None:
            kwargs["library"] = self.library
        if self.revision is not None:
            kwargs["revision"] = self.revision
        if self.hf_token is not None:
            kwargs["huggingface_hub_token"] = self.hf_token
        if self.quantize is not None:
            # The quantized graph replaces the exported one: the folder is what is served
            # (a decoder llm must keep its one model.onnx).
            kwargs["quantize"] = _EXPORTER_QUANTIZE[self.quantize]
            kwargs["quantize_replace"] = True
        kwargs.update(self.extra)
        return kwargs

    def manifest_record(self) -> Dict[str, Any]:
        """What the manifest stores about this export. Never includes the token."""
        return {
            "task": self.task,
            "optimize": self.optimize,
            # The level only means something when optimisation ran.
            "optimization_level": self.optimization_level if self.optimize else None,
            "opset_version": self.opset_version,
            "device": self.device,
            "framework": self.framework,
            "library": self.library,
            "normalize_embeddings": self.normalize_embeddings,
            "use_external_data_format": self.use_external_data_format,
            "merge": self.merge,
            "quantize": self.quantize,
        }
