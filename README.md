# flouds-onnx

[![Python](https://img.shields.io/badge/python-3.11%20%E2%80%93%203.14-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-Apache--2.0-green.svg)](https://github.com/gmalakar/flouds-onnx/blob/main/LICENSE)

`flouds-onnx` is the inference library of the Flouds platform. It loads a model
version prepared by flouds-models and runs it exactly as the version's serving config
says: embeddings, reranking, classification and text generation on ONNX Runtime.

It is a library only: there is no model store, no command line and no HTTP server.
Exporting a Hugging Face model to ONNX is one function, `export_model`, in the
`export` extra.

## Installation

Python 3.11 to 3.14.

```bash
pip install flouds-onnx                 # load and run encoder versions (fe, ranker, sc)
pip install "flouds-onnx[seq2seq]"      # + s2s and llm versions (optimum)
pip install "flouds-onnx[export]"       # + export_model (flouds-model-exporter)
pip install "flouds-onnx[all]"          # export + seq2seq
```

## A version folder

```text
<version_root>/
|-- serving.json                 the frozen serving config (flouds_onnx.serving)
`-- <kind>/<folder>/             kind: fe | ranker | sc | tc | s2s | llm
    |-- manifest.json            what the export produced (files only)
    |-- model.onnx ...           ONNX files
    |-- tokenizer.json ...       tokenizer
    `-- config.json              the Hugging Face config
```

`docling` versions are file bundles and have nothing to load.

## Loading and running

```python
from flouds_onnx import ExecutionSettings, load_version, unload_version
from flouds_onnx.tasks import embed, rerank, classify, extract_entities, generate

model = load_version(
    "/models/fe/minilm/3",
    execution=ExecutionSettings(provider="CPUExecutionProvider", intra_op_threads=2),
)
[result] = embed(model, ["Hello world"])
print(result.dimension, result.vector[:4])

unload_version("/models/fe/minilm/3")   # evict its cached sessions and tokenizers
```

Embedding models trained with instruction prefixes (3.3) need to know whether a text is a search query or a passage to index: `embed(model, ["what is flouds?"], input_type="query")` or `input_type="passage"` puts the serving config's `prompts.query` / `prompts.passage` before every chunk (e5 `query: ` / `passage: `, nomic `search_query: ` / `search_document: `, bge's query instruction). The prompt's tokens count toward the chunk size and survive truncation; the returned chunk texts are without it. Without `input_type`, or with an empty prompt, nothing is added, as before.

A token classifier (`tc`, 3.1) gives named entities: `extract_entities(model, texts)` returns, per text, the cleaned text and its spans (`label`, `text`, `start`, `end`, `score`); the serving config's `labels`, `scheme` (`bio` or `io`), `aggregation` (`first`, `average`, `max`) and `outside_labels` decide how token tags become spans. It needs a fast tokenizer.

A sequence classifier (`sc`) scores texts, or text pairs (3.2): `classify(model, premises, text_pairs=hypotheses)` encodes each pair as the model's two segments, so an NLI model gives `entailment` / `neutral` / `contradiction` (labels from `id2label`). A pair longer than `tokenizer.max_tokens` is cut from its longer side.

`load_version(version_root, *, serving=None, execution=None)`:

- `serving`: a serving config (object, dict or JSON text) used instead of
  `<version_root>/serving.json`, e.g. to validate a version before its config is
  frozen. Without either, `ModelLoadError`.
- The model folder is the one folder under `<version_root>/<kind>/` with a
  `manifest.json`; none or several is a `ModelLoadError`.
- How it loads follows from the serving config alone: `fe`, `ranker`, `sc` and `tc` load
  `onnx_file` (which must be inside the model folder) as an
  `onnxruntime.InferenceSession`; `s2s` and a seq2seq `llm` load
  `ORTModelForSeq2SeqLM` (without the KV cache); a decoder `llm` loads
  `ORTModelForCausalLM`.
- The tokenizer comes from the model folder only (nothing is downloaded); its
  `legacy` flag from the serving config.
- `execution`: `ExecutionSettings(provider, intra_op_threads, inter_op_threads,
  strict_provider)`. Thread limits of `None` or `<= 0` keep ONNX Runtime's defaults
  (one thread per physical core for every session; with several models or worker
  processes on one machine, set them). An unavailable provider falls back to CPU with
  a warning, or is a `ModelLoadError` with `strict_provider=True`.
- Sessions and tokenizers are cached process-wide, keyed by model folder, execution
  settings and ONNX file; tokenizers are kept per thread (use
  `model.thread_tokenizer()` from request threads).

`LoadedModel` has `model_name`, `model_for`, `model_dir`, `tokenizer`,
`session_strategy`, `session` (encoders), `seq2seq_model` (generation models),
`serving`, `run(output_names, input_feed)`, `thread_tokenizer()`, `is_seq2seq` and
`is_causal`.

The tasks in `flouds_onnx.tasks` apply the serving config: text cleanup, chunking,
pooling, normalisation, score activation, prompt templates and generation settings.
Per-request overrides are limited to the fields and bounds the config's
`request_overrides` allows (anything else raises `OverrideError`).

## Serving configs

`flouds_onnx.serving` holds one closed schema per kind (`parse_serving`,
`serving_json_schema`), and what flouds-models uses to build one:

```python
from flouds_onnx.serving import default_serving, resolve_serving, write_serving

serving = default_serving(
    "fe",
    hf_config=hf_config,                              # the model's config.json
    st_config=st_config,                              # config_sentence_transformers.json, if any
    overrides={"tokenizer": {"max_tokens": 128}, "pooling": "cls"},
)
serving, problems = resolve_serving(serving, io_signature)   # fills inputs/output
write_serving(version_root, serving)
```

`default_serving` takes its defaults from the Hugging Face config (max tokens capped by
the model's positions, the embedding dimension, ranker logits, classifier labels,
seq2seq or decoder `llm`), from `st_config` (the model's
`config_sentence_transformers.json`: an `fe` model's `prompts.query` from its `query`
prompt and `prompts.passage` from `passage`, `document` or `doc`) and fixed values; `overrides` is a partial config of that
kind merged over them and validated (unknown fields raise `pydantic.ValidationError`).

## Exporting

```python
from flouds_onnx import export_model

manifest = export_model(
    "sentence-transformers/all-MiniLM-L6-v2", "fe", "/staging/models",
    library="transformers", revision="<commit>",
)
# -> /staging/models/fe/all-MiniLM-L6-v2/ with the ONNX files and manifest.json
```

- Needs the `export` extra, otherwise `ExporterNotInstalledError`.
- The model folder must be new or empty (`ExportError` otherwise); a failed export
  removes the folders it created while they are empty. An export that produced no
  ONNX file is an `ExportError`.
- Options are `ExportOptions` fields, given as keywords or `options=ExportOptions(...)`;
  without `task`, the default task of the kind is used. Use `library="transformers"`
  for `fe`, `sc` and `ranker`, and do not install `sentence-transformers`.
- `trust_remote_code=True` runs Python from the model repository; pass it only after
  reviewing that code (otherwise such models raise `RemoteCodeRequiredError`).
- Private or gated models: `hf_token=...` or `HUGGINGFACE_HUB_TOKEN`. The token is
  never written to the manifest.

`manifest.json` (`ModelManifest`, schema version 3) records files only: model name,
kind, folder, `exported_at`, `hf_revision`, the ONNX files and the export options
actually used. Unknown fields are refused.

## Development

```bash
pip install -e ".[dev,export,seq2seq]"
pre-commit install
pytest tests/unit -v --cov=flouds_onnx
```

Integration tests export real models (`pytest tests/integration -m integration`).
`examples/quickstart.py` prepares, loads and runs a version of each kind.

## Release

Releases are tag-driven through GitHub Actions. See
[`docs/RELEASE_PROCESS.md`](https://github.com/gmalakar/flouds-onnx/blob/main/docs/RELEASE_PROCESS.md).

## License

Apache-2.0. See [`LICENSE`](https://github.com/gmalakar/flouds-onnx/blob/main/LICENSE).
