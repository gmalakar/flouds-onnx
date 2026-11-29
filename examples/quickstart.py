# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""Prepare a version folder the way flouds-models does (export, serving config), then
load it and run its task.

    pip install "flouds-onnx[export,seq2seq]"
    python examples/quickstart.py --kind fe
    python examples/quickstart.py --kind ranker
    python examples/quickstart.py --kind s2s
    python examples/quickstart.py --kind llm     # about 2 GB download
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any, Dict

import onnxruntime as ort

from flouds_onnx import ExecutionSettings, export_model, load_version, unload_version
from flouds_onnx.serving import ENCODER_KINDS, default_serving, resolve_serving, write_serving
from flouds_onnx.tasks import embed, generate, rerank

MODELS = {
    "fe": ("sentence-transformers/all-MiniLM-L6-v2", {"library": "transformers"}),
    "ranker": ("cross-encoder/ms-marco-MiniLM-L-12-v2", {"library": "transformers"}),
    "s2s": ("google/flan-t5-small", {}),
    "llm": ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", {}),
}


def io_signature(model_dir: Path) -> Dict[str, Any]:
    """The inputs and outputs of every ONNX file in *model_dir*."""
    files: Dict[str, Any] = {}
    for path in sorted(model_dir.glob("*.onnx")):
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        files[path.name] = {
            "inputs": [{"name": i.name, "type": i.type, "shape": i.shape} for i in session.get_inputs()],
            "outputs": [{"name": o.name, "type": o.type, "shape": o.shape} for o in session.get_outputs()],
        }
    return {"main": next(iter(files), None), "files": files}


def prepare(version_root: Path, kind: str) -> None:
    name, options = MODELS[kind]
    manifest = export_model(name, kind, version_root, **options)
    model_dir = version_root / kind / manifest.folder
    hf_config_path = model_dir / "config.json"
    hf_config = json.loads(hf_config_path.read_text(encoding="utf-8")) if hf_config_path.is_file() else {}
    serving = default_serving(kind, hf_config=hf_config, overrides={"tokenizer": {"max_tokens": 256}})
    if kind in ENCODER_KINDS:
        serving, problems = resolve_serving(serving, io_signature(model_dir))
        if problems:
            raise SystemExit(f"Serving config problems: {problems}")
    write_serving(version_root, serving)


def run(kind: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        version_root = Path(tmp)
        prepare(version_root, kind)
        model = load_version(version_root, execution=ExecutionSettings(intra_op_threads=2))
        print(model)
        if kind == "fe":
            [result] = embed(model, ["The quick brown fox jumps over the lazy dog."])
            print(f"dimension {result.dimension}, first values {result.vector[:4]}")
        elif kind == "ranker":
            print(rerank(model, "What is ONNX?", ["ONNX is an open format for models.", "Bananas are yellow."]))
        else:
            print(generate(model, "Summarize: ONNX Runtime runs models exported from many frameworks.").text)
        unload_version(version_root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", choices=sorted(MODELS), default="fe")
    run(parser.parse_args().kind)
