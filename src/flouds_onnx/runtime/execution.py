# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""
flouds_onnx.runtime.execution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
How a version runs on this machine: the ONNX Runtime execution provider and thread
limits, passed to :func:`flouds_onnx.load_version`. They belong to the deployment,
not to the model, so they are not part of the serving config.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import onnxruntime as ort

from flouds_onnx.exceptions import ModelLoadError

log = logging.getLogger(__name__)

CPU_PROVIDER = "CPUExecutionProvider"


@dataclass(frozen=True)
class ExecutionSettings:
    """Execution provider and thread limits for the sessions of one load.

    ``intra_op_threads`` / ``inter_op_threads``: None or <= 0 keeps ONNX Runtime's
    default (one thread per physical core for every session). With several models in
    one process, or several worker processes on one machine, set them so the sessions
    do not oversubscribe the CPU.

    ``strict_provider``: when the provider is not available in this ONNX Runtime build,
    fail (True) or fall back to CPU with a warning (False). A silent fall back turns a
    deployment mistake into a much slower service.
    """

    provider: str = CPU_PROVIDER
    intra_op_threads: Optional[int] = None
    inter_op_threads: Optional[int] = None
    strict_provider: bool = False

    def resolved_provider(self) -> str:
        """The provider to use: the requested one if this ONNX Runtime build has it.

        Otherwise CPU, with a warning; or a ModelLoadError when ``strict_provider`` is
        set, so that a GPU deployment missing its GPU build fails at start-up.
        """
        available = ort.get_available_providers()
        if self.provider in available:
            return self.provider
        if self.strict_provider:
            raise ModelLoadError(f"Execution provider '{self.provider}' is not available", detail=f"Available: {available}")
        log.warning("Provider '%s' not available (available: %s); falling back to %s", self.provider, available, CPU_PROVIDER)
        return CPU_PROVIDER

    def session_options(self) -> Optional[ort.SessionOptions]:
        """SessionOptions with the thread limits, or None to keep ONNX Runtime's defaults."""
        intra = self.intra_op_threads if self.intra_op_threads and self.intra_op_threads > 0 else None
        inter = self.inter_op_threads if self.inter_op_threads and self.inter_op_threads > 0 else None
        if intra is None and inter is None:
            return None
        options = ort.SessionOptions()
        if intra is not None:
            options.intra_op_num_threads = intra
        if inter is not None:
            options.inter_op_num_threads = inter
        return options

    def cache_key(self) -> str:
        """The part of a session cache key these settings decide."""
        strict = int(self.strict_provider)
        return f"{self.provider}#strict={strict}#intra={self.intra_op_threads or 0}#inter={self.inter_op_threads or 0}"
