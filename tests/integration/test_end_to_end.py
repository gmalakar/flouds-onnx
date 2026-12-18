# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""
Integration: export a real model, write its serving config, load the version and run
its task. Downloads from the Hugging Face Hub.

Requires: pip install "flouds-onnx[export,seq2seq]"
Run with:  pytest -m integration
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest

pytestmark = [
    pytest.mark.integration,
    pytest.mark.filterwarnings("ignore:Converting a tensor to a Python boolean might cause the trace to be incorrect.*"),
]


def _io_signature(model_dir: Path) -> dict:
    files = {}
    for path in sorted(model_dir.glob("*.onnx")):
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        files[path.name] = {
            "inputs": [{"name": i.name, "type": i.type, "shape": i.shape} for i in session.get_inputs()],
            "outputs": [{"name": o.name, "type": o.type, "shape": o.shape} for o in session.get_outputs()],
        }
    return {"main": next(iter(files), None), "files": files}


def _prepare(version_root: Path, model_name: str, kind: str, **options):
    from flouds_onnx import export_model
    from flouds_onnx.serving import ENCODER_KINDS, default_serving, resolve_serving, write_serving

    manifest = export_model(model_name, kind, version_root, **options)
    model_dir = version_root / kind / manifest.folder
    hf_config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    serving = default_serving(kind, hf_config=hf_config)
    if kind in ENCODER_KINDS:
        serving, problems = resolve_serving(serving, _io_signature(model_dir))
        assert not problems
    write_serving(version_root, serving)
    return manifest


def test_fe_version(tmp_path):
    from flouds_onnx import load_version, unload_version
    from flouds_onnx.tasks import embed

    manifest = _prepare(tmp_path, "sentence-transformers/all-MiniLM-L6-v2", "fe", library="transformers")
    assert manifest.onnx_files and manifest.model_for == "fe"
    model = load_version(tmp_path)
    [result] = embed(model, ["Hello world"])
    assert result.dimension == 384
    assert np.isclose(np.linalg.norm(result.vector), 1.0, atol=1e-4)
    assert unload_version(tmp_path) is True


def test_s2s_version(tmp_path):
    from flouds_onnx import load_version
    from flouds_onnx.tasks import generate

    _prepare(tmp_path, "t5-small", "s2s", task="seq2seq-lm")
    model = load_version(tmp_path)
    assert model.is_seq2seq and model.seq2seq_model is not None
    generated = generate(model, "summarize: The quick brown fox jumps over the lazy dog.", overrides={"max_new_tokens": 32})
    assert isinstance(generated.text, str) and generated.text


def test_llm_int4_version(tmp_path):
    """3.4.0: a decoder exported as one weight-only 4-bit model.onnx loads and generates."""
    import onnx

    from flouds_onnx import load_version
    from flouds_onnx.tasks import generate

    manifest = _prepare(tmp_path, "hf-internal-testing/tiny-random-LlamaForCausalLM", "llm", merge=True, quantize="int4", skip_validator=True)
    model_dir = tmp_path / "llm" / manifest.folder
    assert manifest.onnx_files == ["model.onnx"] and manifest.export_options.quantize == "int4"
    assert "MatMulNBits" in {node.op_type for node in onnx.load(str(model_dir / "model.onnx")).graph.node}
    model = load_version(tmp_path)
    assert model.is_causal
    generated = generate(model, "Hello", overrides={"max_new_tokens": 8})
    assert isinstance(generated.text, str)
