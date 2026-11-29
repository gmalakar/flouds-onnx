# Examples

`quickstart.py` prepares a version folder the way flouds-models does (export with
`export_model`, a serving config from `default_serving` resolved against the graph,
`serving.json`), then loads it with `load_version` and runs its task from
`flouds_onnx.tasks`.

```bash
pip install "flouds-onnx[export,seq2seq]"
python examples/quickstart.py --kind fe      # sentence-transformers/all-MiniLM-L6-v2
python examples/quickstart.py --kind ranker  # cross-encoder/ms-marco-MiniLM-L-12-v2
python examples/quickstart.py --kind s2s     # google/flan-t5-small
python examples/quickstart.py --kind llm     # TinyLlama/TinyLlama-1.1B-Chat-v1.0, ~2 GB
```

> Export `fe`, `sc` and `ranker` models with `library="transformers"`.
> Do **not** install `sentence-transformers`.
