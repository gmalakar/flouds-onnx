# Changelog

All notable changes to `flouds-onnx` will be documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [3.5.0] - 2026-12-23

Entities over a whole long text, and classifier exports with flouds-model-exporter 2.2.0.

### Fixed

- `export_model(..., "tc", ...)` without a task exports `token-classification`; it used
  `feature-extraction`, which gives a graph without the token labels.

### Changed

- The `export` extra needs flouds-model-exporter 2.2.0 or later 2.x, the first that exports
  classifiers (`sc`, `tc`).
- `extract_entities` (`tc`) reads a whole long text: it is tokenized in windows of
  `tokenizer.max_tokens` that overlap by a quarter of a window (at most 128 tokens), run
  `batch_size` windows at a time. A word in two windows keeps the tags of the window where it
  sits furthest from an edge. Before, only the first window was read and the rest was cut off.

## [3.4.0] - 2026-12-18

Export quantization, decoder LLM folders, length-sorted batches and the CPU memory arena
setting. A manifest written by 3.4.0 has
`export_options.quantize`, which earlier versions refuse (the manifest forbids unknown
fields): upgrade every reader together.

### Added

- `ExportOptions.quantize` (`export_model(..., quantize=...)`): `"int4"` (weight-only
  4-bit MatMul weights, onnxruntime `MatMulNBits`; decoder `llm` and `s2s`; CPU and CUDA),
  `"int8"` (the exporter's `dynamic_int8`; not for decoder LLMs) or `"fp16"`. The
  quantized graph replaces the exported one (flouds-model-exporter `quantize_replace`), so
  a decoder `llm` keeps one `model.onnx`. The manifest's `export_options.quantize` records it.
- `ExecutionSettings.cpu_mem_arena` (default None: ONNX Runtime's default, on): False turns
  the CPU memory arena off for every session of the load. Measured on Qwen2.5-Instruct 4-bit
  (CPU, 1,161-token prompt, 64 new tokens): kept memory 0.99 instead of 1.77 GB at 0.5B and
  1.75 instead of 1.96 GB at 1.5B, but the 1.5B peak rose from 3.19 to 3.88 GB; speed about
  the same. Part of the session cache key.

### Changed

- `embed`, `rerank`, `classify` and `extract_entities` batch their inputs by length (shortest
  first; results in input order), so a batch is not padded to an unrelated long text. Same
  results; less work on mixed lengths (`_common.length_batches` replaces `batches`).
- The `export` extra needs flouds-model-exporter 2.1.1 or later (int4, `quantize_replace`, the
  fast tokenizer of LLM exports).
- `load_causal` (decoder `llm`) raises `ModelLoadError` when the folder has several graphs
  and no `model.onnx`; optimum would load the first match and only log a warning.
- README: decoder `llm` folders hold one `model.onnx`; 4-bit graphs load on CPU and CUDA;
  dynamic int8 is not for decoders; GPU install (`onnxruntime-gpu`,
  `CUDAExecutionProvider`); export quantization.

## [3.3.0] - 2026-12-17

Final release of 3.3.0rc1, unchanged: query and passage prompts for embedding models (`EmbeddingServing.prompts`, `default_serving(..., st_config=...)`, `embed(..., input_type=...)`).

## [3.3.0rc1] - 2026-12-17

Query and passage prompts for embedding models trained with instruction prefixes (e5, nomic, bge, arctic, mxbai). Additive: every 3.2 serving config and call works unchanged.

### Added

- `EmbeddingServing.prompts` (`Prompts(query="", passage="")`, at most 500 characters each): the text put before a search query or a passage. A `serving.json` without it parses with empty prompts.
- `default_serving(..., st_config=...)`: the model's `config_sentence_transformers.json`; an `fe` model's `prompts.query` comes from its `query` prompt and `prompts.passage` from `passage`, `document` or `doc`. `overrides` still win.
- `flouds_onnx.tasks.embed(..., input_type="query" | "passage")` (`InputType`, `INPUT_TYPES`): the config's prompt for it goes before every chunk, after cleanup and lowercasing. Its tokens count toward the chunk size, and with chunking `none` the text is cut so the prompt survives truncation. Returned chunk texts are without the prompt. No `input_type`, or an empty prompt: no prompt, as before. Another value is a `TaskError`.

## [3.2.0] - 2026-12-10

Final release of 3.2.0rc1, unchanged: text pairs for sequence classifiers (`classify(..., text_pairs=...)`).

## [3.2.0rc1] - 2026-12-10

Text pairs for sequence classifiers (flouds-platform ADR-060, model-based grounding). Additive: every 3.1 call works unchanged.

### Added

- `flouds_onnx.tasks.classify(loaded, texts, *, text_pairs=None)`: with `text_pairs` (one per text), each (text, text_pairs[i]) pair is encoded as the model's two segments (`token_type_ids` where the graph takes them), so an NLI cross-encoder gives per-label scores for (premise, hypothesis), labels from `id2label` (`entailment` / `neutral` / `contradiction`). Both sides get the config's `cleanup`; a pair longer than `tokenizer.max_tokens` is cut from its longer side (`longest_first`). A `text_pairs` of another length than `texts` is a `TaskError`.

## [3.1.0] - 2026-12-02

Final release of 3.1.0rc1, unchanged apart from more tests (entity extraction edge cases: BIOES tags, outside labels, padding, truncation).

## [3.1.0rc1] - 2026-11-30

Token classification (named entities) for flouds-platform W9. Additive: every 3.0 serving config and call works unchanged.

### Added

- Serving kind `tc` (`TokenClassifierServing`): an encoder config with `labels` (per-token tags, from `id2label`), `scheme` (`bio`: `B-X` starts and `I-X` continues an `X` span, `E-`/`S-` read as end/single; `io`: adjacent words with the same tag join), `aggregation` (`first`, `average`, `max`: a word's score from its sub-tokens), `outside_labels` (default `["O"]`) and `score.activation` (default softmax). No request overrides. `default_serving("tc", hf_config=...)` takes the labels from `id2label` and picks `bio` when they carry `B-`/`I-` prefixes; `resolve_serving` reports an output that is not rank 3.
- Task `flouds_onnx.tasks.extract_entities(loaded, texts)` -> one `Entities(text, entities)` per text, each `Entity(label, text, start, end, score)` with character offsets into the cleaned text (the config's `cleanup` applies). Words come from the fast tokenizer's word ids; a slow tokenizer is refused (`TaskError`). Inputs are truncated to `tokenizer.max_tokens`.
- `tc` loads like the other encoders (`ORT_INFERENCE_SESSION`).

## [3.0.0] - 2026-11-29

First stable 3.0.0, the same code as 3.0.0rc3 (flouds-platform ADR-031). flouds-onnx is the inference
library for model versions prepared by flouds-models: `flouds_onnx.serving` (per-kind serving configs,
defaults, resolution, `serving.json`), `flouds_onnx.tasks` (embed, rerank, classify, generate driven by
the serving config) and `load_version` / `unload_version` / `export_model`. The model store, client,
`ModelConfig`, settings, server and CLI of 2.x are gone; see the 3.0.0rc1-rc3 entries below for every
change. Upgrading from 2.x: load a version folder with `load_version(version_root, execution=...)`,
export with `export_model(...)` (the `export` extra), and prepare models again (manifest schema 3).

## [3.0.0rc3] - 2026-11-29

flouds-onnx becomes a thin inference library for model versions prepared by flouds-models (flouds-platform ADR-031, P4g). Breaking: there is no compatibility with 2.x or the 3.0.0 pre-releases' store API, and no aliases for removed names.

### Removed

- The model store and registry: `ModelRegistry`, `ModelLoader`, `FloudsOnnxClient`, `get_default_client` and the top-level `create_model`, `load_model`, `pull`, `list_models`, `remove_model` (and `reload`, `unload`, `is_loaded`, `cache_stats`). Use `load_version` / `unload_version`; export with `export_model`.
- `ModelConfig` (`flouds_onnx.config.model_config`, with `InputNames`, `OutputNames`, `DecoderInputNames`) and every use of it: the manifest's `config`, `resolve_strategy`, the ONNX-file and `use_cache` choices made from it, `LoadedModel.config`.
- `FloudsOnnxSettings` and every `FLOUDS_ONNX_*` environment variable (`HOME_DIR`, `ONNX_PATH`, `SESSION_PROVIDER`, `STRICT_PROVIDER`, `INTRA_OP_THREADS`, `INTER_OP_THREADS`, `*_CACHE_MAX`, `ALLOW_HUB_TOKENIZER_FALLBACK`, `ALLOW_EXPORT`). Execution settings are passed to `load_version`; cache sizes are module constants.
- The HTTP server (`flouds_onnx.api`, the `server` extra with fastapi and uvicorn, `FLOUDS_ONNX_API_TOKEN`, `FLOUDS_ONNX_ALLOWED_ORIGINS`) and the `flouds-onnx` command (`flouds_onnx.cli`, the console script). `httpx` left the `dev` extra.
- The tokenizer download from the Hugging Face Hub (`allow_hub_tokenizer_fallback`): tokenizers load from the model folder only.
- The encoder ONNX-file search (`model_optimized.onnx`, then `model.onnx`): the serving config's `onnx_file` is required and loaded exactly.
- `ModelManifest.session_strategy` and `ModelManifest.config`.
- `default_serving(model_config=...)` and the pooling/chunking alias tables it used.
- Exceptions only the removed code raised: `ModelNotFoundError`, `ModelNameConflictError`, `RevisionMismatchError`, `ExportDisabledError`, `StrategyError`, `ServerNotInstalledError`, `ServerConfigurationError`.
- `flouds_onnx.runtime.ort_causal` (merged into `ort_seq2seq`), the `examples/example_*.py` and `scripts/` smoke scripts built on the client, and `docs/PRODUCTION_READINESS_AUDIT.md` (an audit of the removed store and server).

### Added

- `load_version(version_root, *, serving=None, execution=None) -> LoadedModel`: loads the version at `version_root` with its `serving.json`, or the serving config given (object, dict or JSON text). No serving config, an invalid one or a bundle kind (`docling`) is a `ModelLoadError`; so is a missing or repeated model folder (the one folder under `<version_root>/<kind>/` with a `manifest.json`), a manifest of another kind, and an `onnx_file` that is missing or outside the model folder. The session strategy comes from the serving config alone; the tokenizer from the model folder (`local_files_only`) with the config's `legacy` flag.
- `unload_version(version_root) -> bool`: evicts every cached session and tokenizer under the version folder; True if anything was evicted.
- `ExecutionSettings(provider, intra_op_threads, inter_op_threads, strict_provider)` (`flouds_onnx.runtime.execution`), passed at load. Thread limits of None or <= 0 keep ONNX Runtime's defaults; they now also reach ORTModelForSeq2SeqLM and ORTModelForCausalLM (`session_options`).
- `export_model(model_name, model_for, models_root, *, task=None, revision=None, options=None, **option_kwargs) -> ModelManifest` (`flouds_onnx.store.export`, re-exported lazily from `flouds_onnx`; needs the `export` extra, otherwise `ExporterNotInstalledError`). Writes `<models_root>/<model_for>/<folder>/` and its `manifest.json`; a folder that already holds files is an `ExportError`.
- `default_serving(kind, *, hf_config=None, bundle=None, overrides=None)`: `overrides`, a partial serving config of that kind, is merged over the defaults field by field and validated (unknown fields or another kind raise `pydantic.ValidationError`). When it changes `tokenizer.max_tokens` or `generation.max_new_tokens` without `request_overrides`, the default request-override bounds follow.
- Serving `cleanup.dashes` (default on): hyphen and dash look-alikes (U+2010-U+2015, U+2212, U+FE58, U+FE63, U+FF0D) become `-` and soft hyphens (U+00AD) are removed, after NFKC. Text extracted from PDFs (`fine\u2010tune`), pasted text (`fine\u2011tune`) and typed queries (`fine-tune`) now give the same tokens; before, the same query ranked a different passage first depending on its dash. `flouds_onnx.tasks.normalize_dashes(text)`.

### Changed

- `default_serving` takes its defaults only from the Hugging Face config and fixed values (fe: 256 max tokens capped by the model's positions, sentence chunking, mean pooling, normalized, not lowercased; ranker/sc: 512 capped; s2s/llm: the generation defaults); `llm` is `seq2seq` when the config says `is_encoder_decoder`, else `decoder`.
- `ModelManifest` records files only and refuses unknown fields (`extra="forbid"`): schema version 3, `pulled_at` renamed `exported_at`. Manifests of other schema versions are refused (`ManifestError`); export the model again.
- Sessions and tokenizers are cached process-wide; the cache key holds the model folder, the execution settings and the ONNX file.
- `ExporterNotInstalledError` no longer mentions `allow_export`.
- The package description: "ONNX Runtime inference for model versions prepared by flouds-models". CI and the release workflow install `.[dev]` (no `server` extra).
- `cleanup` moved from the embedding config to every encoder config: rankers (`tasks.rerank`) and classifiers (`tasks.classify`) now clean their query, passages and texts (NFKC, dashes, HTML, whitespace) before lowercasing, like the text an embedding model stored. A stored ranker or classifier config without `cleanup` gets the defaults.

## [3.0.0rc2] - 2026-11-29

Second pre-release of 3.0.0 (branch `releases/3.0.0`; flouds-platform ADR-031 P4): the shared inference layer the Flouds runtimes and flouds-models validation run on. Install it explicitly (`pip install flouds-onnx==3.0.0rc2`). It still only adds; `ModelConfig` and the legacy helpers go in 3.0.0.

### Added

- Dependency `jinja2>=3.1`: chat templates in `tasks.generate` (transformers treats it as optional).
- `flouds_onnx.tasks`: inference driven by a version's serving config (flouds-platform ADR-031), the one implementation the runtimes serve with and flouds-models validates with. Synchronous and thread-safe; run them in a thread pool.
  - `embed(loaded, texts, serving=, overrides=)`: cleanup (NFKC, HTML, whitespace with paragraph breaks kept, emoji removal that keeps every script, optional ASCII-only), lowercasing only when `tokenizer.lowercase` is set, chunking by tokens (`token` windows with overlap; `sentence`/`paragraph` units packed up to `size_tokens`; `none`), one `session.run` per `batch_size` chunks across all texts, pooling over the attention mask, `output_dimension` (matryoshka) then L2 normalisation, `join` mean/max (normalised again) or none. Returns `Embedding(chunks, vector, dimension)`.
  - `rerank(loaded, query, passages)`: pairs truncated to `tokenizer.max_tokens` (passage first), `score.logit_index` and `score.activation`; one score per passage in order. `classify(loaded, texts)`: per-label scores and the top label.
  - `generate(loaded, prompt_or_messages)`: the config's `chat_template`, else the tokenizer's, else the message texts as paragraphs (`role: content` lines once there is an assistant turn), with `prompt_prefix`; truncation to `max_tokens`; the attention mask is passed; greedy unless `do_sample` or `temperature > 0`; seq2seq output is used whole, a decoder output loses the prompt tokens; cut at the first `stop` string. Returns `Generated(text, input_tokens, output_tokens, input_truncated, finish_reason)`.
  - Request overrides (D4): only the fields in the config's `request_overrides`, within their bounds; anything else raises `OverrideError` (a `TaskError`, itself a `ValueError`).
- `load_model(name, model_for, serving=)` (client and loader): a serving config (or its dict) used instead of `serving.json`, e.g. to validate a version before its config is frozen.
- Decoder-only `llm` versions load as `ORTModelForCausalLM` (`SessionStrategy.ORT_CAUSAL_LM`, `LoadedModel.is_causal`).
- `LoadedModel.serving`: the loader reads `serving.json` at the store root (a deployed version folder) and takes the session strategy (`strategy_for_serving`), the encoder graph (`onnx_file`, loaded exactly) and the legacy tokenizer from it. `LoadedModel.thread_tokenizer()` gives each thread its own tokenizer; sharing one fast tokenizer across threads can fail ("Already borrowed").

### Changed

- `tasks.generate` tokenizes to numpy and hands optimum torch tensors when torch is installed (always, with optimum), so the tasks and their tests run without torch.

## [3.0.0rc1] - 2026-11-28

First pre-release of 3.0.0 (branch `releases/3.0.0`; flouds-platform ADR-031), for testing the Flouds platform images. 3.0.0 keeps no compatibility with 2.x; this pre-release only adds. Install it explicitly (`pip install flouds-onnx==3.0.0rc1`): pip does not pick pre-releases by itself.

### Changed

- The release workflow and `tools/bump_version.py` accept PEP 440 pre-releases (`vX.Y.ZaN`, `bN`, `rcN`); a pre-release tag is published to PyPI and as a GitHub pre-release.

### Added

- `flouds_onnx.serving`: the serving config, one closed schema per kind (`EmbeddingServing` fe, `RankerServing`, `ClassifierServing` sc, `Seq2SeqServing` s2s, `LlmServing`, `BundleServing` docling; unknown fields refused) with `parse_serving`, `serving_json_schema`; `default_serving(kind, model_config=, hf_config=, bundle=)` builds the config a new version starts with (max tokens capped by the model's positions, pooling, normalisation, chunking in tokens, generation defaults, labels); `resolve_serving(config, io_signature)` fills the encoder graph's `inputs` and `output` from the IO signature and reports problems (missing inputs, unknown output, pooled output with a pooling); `pool` (mean, cls, max, last, none) and `l2_normalize`; `serving.json` (`write_serving`, `read_serving`) and `serving_hash`. Per-request overrides are an allow-list per kind (`OVERRIDABLE`, `OverrideRule`).

## [2.2.0] - 2026-11-27

### Added

- `allow_export` setting (`FLOUDS_ONNX_ALLOW_EXPORT`, default `true`). With `false`, a model that is not in the store is never exported: `pull()`, `create_model()`, the CLI and the server raise the new `ExportDisabledError` (HTTP 403) before anything on disk is created or removed, and `force=True` does not delete the stored model. Models already in the store load as before. Services that must only run models exported elsewhere (in the Flouds platform: everything except flouds-models) set it to `false`.

### Changed

- `ExporterNotInstalledError` now says that export is enabled and how to install `flouds-onnx[export]`, or to set `FLOUDS_ONNX_ALLOW_EXPORT=false`.

### Fixed

- `tools/bump_version.py` updates `src/flouds_onnx/__init__.py`; it looked for `src/flouds-onnx/__init__.py` and stopped after changing `pyproject.toml`. It also keeps each file's line endings; on Windows it used to rewrite both files with CRLF.

## [2.1.0] - 2026-11-26

### Security

- The opt-in Hugging Face Hub tokenizer fallback (`allow_hub_tokenizer_fallback`) downloads each repository at a pinned commit, so a later push to `sentence-transformers/all-MiniLM-L6-v2` or `sentence-transformers/sentence-t5-base` cannot change what is loaded. Its bandit B615 exemption is removed.

### Changed

- transformers 5 is supported: `transformers>=4.44.0,<6` (was `<4.58.0`). A base or `[server]` install now gets transformers 5, which fixes the advisories pip-audit reports for transformers 4.57.6 (PYSEC-2025-217, PYSEC-2026-2288, -2289, -2290, -3929 and -4174). Tested with transformers 5.24.1 on Python 3.14 and 3.11. Token IDs and ONNX outputs for all-MiniLM-L6-v2, ms-marco-MiniLM-L-6-v2 and t5-small match transformers 4.57.6.
- The `export` and `seq2seq` extras still install transformers 4.57.6. They depend on optimum-onnx, whose latest release (0.1.0) requires `transformers<4.58.0`, so they still carry those advisories.

## [2.0.1] - 2026-11-26

### Changed

- Python 3.11, 3.12, 3.13 and 3.14 are supported (`requires-python = ">=3.11,<3.15"`). Development, CI checks that run once and the Flouds services use 3.14.
- NumPy 2 is supported: `numpy>=1.26.4,<3` (was `<1.27`). Tested with NumPy 2.5.5 on Python 3.14 and 2.4.6 on Python 3.11.
- Development tools: black 25.12.0, isort 6.1.0, flake8 7.5.0, mypy 1.20.2, bandit 1.9.4, pre-commit 4.7.0, pre-commit-hooks 6.0.0.

### Fixed

- `FloudsOnnxError` and its subclasses keep `detail` and their attributes through `pickle` and `copy` (the keyword-only `detail` was lost).
- The local pre-commit hooks start under any `python` on PATH (`python -E`; pyright runs through `tools/run_in_venv.py`), and the pre-push check waits for the checks on Windows.

### Requires

- The `export` extra requires `flouds-model-exporter>=2.0.2,<3`: 2.0.2 patches optimum-onnx for Python 3.14 (`functools.partial` binding), which seq2seq export needs, and supports Python 3.11 to 3.14.

## [2.0.0] - 2026-11-24

### Renamed

- **Breaking:** the project is renamed from `floudsonnx` to `flouds-onnx`. Install it as `flouds-onnx`, import it as `flouds_onnx`, run the command as `flouds-onnx`, and set `FLOUDS_ONNX_*` environment variables instead of `FLOUDSONNX_*`; the old variables are no longer read. The health check reports `"service": "flouds-onnx"`. Class names and the store location are unchanged. The `floudsonnx` package stays on PyPI at 1.0.0.

### Security

- A model name of `..` or `.`, or a `model_for` value containing path separators, could address directories outside the model store. `remove()` and `pull(force=True)` could delete them, including the whole store. Names and types are now validated and every store path is confined to the store.

- The HTTP server now controls access on every route except `/health`. With `FLOUDS_ONNX_API_TOKEN` set it requires `Authorization: Bearer <token>`; without one it serves only requests from the same machine, checks the `Host` header against DNS rebinding, and refuses to start on a non-loopback address. Requests from web pages on other origins are refused.
- `trust_remote_code` and `hf_token` are no longer accepted in HTTP requests. Remote code would run on the server for any caller, and the token would appear in request bodies and logs.
- HTTP error responses no longer include filesystem paths or third-party error output; the detail is written to the server log.
- A model from one organisation is no longer served in place of another with the same short name (`org-a/bert-base` and `org-b/bert-base` share a folder). Asking for the second raises `ModelNameConflictError`.
- **Breaking:** the `export` extra requires `flouds-model-exporter>=2.0.1,<3`. Earlier exporter versions could load a model with `trust_remote_code=True` after the caller passed `False`, and saved the Hugging Face token to disk as the machine's default credential; 2.0.0 does neither.
- Tokenizers are loaded from local files only. The automatic download of a replacement tokenizer from the Hugging Face Hub is off unless `allow_hub_tokenizer_fallback` is set.

### Fixed

- The HTTP server ran exports and model loads on the event loop, so one export blocked every other request, including `/health`, for its whole duration. Blocking work now runs in a worker thread.
- A model that is not in the store is reported as `404` instead of `500`.
- Evicting, unloading or checking one model no longer also matches models whose folder name starts with the same characters (for example `all-MiniLM-L6` and `all-MiniLM-L6-v2`).
- A store root not named `models` (for example `onnx_path="/data/store"`) works: the exported files are moved into the store. Before, they were written beside it and the model could never be loaded.
- A pull that produces no ONNX files fails with `ExportError` instead of writing a manifest for an unusable model.
- A pull that fails before anything is written (for example because the exporter is not installed) no longer leaves an empty model folder behind.
- The manifest records the export options that were used. It previously recorded fixed defaults (`optimize: true`, `opset_version: 17`) whatever was requested.
- `manifest.json` is written atomically, so an interrupted write cannot leave a truncated file.
- `remove()` returns `False` when the directory could not be deleted (for example a model file still open on Windows) instead of reporting success.
- Reloading or removing a model now makes every thread reload its tokenizer; before, only the calling thread did and the others kept the old one.
- Exports no longer change the process environment: the store root is passed to the exporter as an argument instead of through `ONNX_PATH`. Exports in one process still take turns, because the exporter changes process-wide state (stderr, thread-count variables) while it runs.
- Errors from the exporter keep their meaning: a model that needs `trust_remote_code` raises `RemoteCodeRequiredError` (HTTP `422`), another process exporting the same model raises `ExportInProgressError` (HTTP `409`), and an invalid name raises `InvalidModelReferenceError` (HTTP `400`). Before, all of them became a generic `ExportError`, and an export already in progress ended the process with `SystemExit`. A failed export's `detail` is the exporter's last error instead of only "All export attempts failed".
- The configured execution provider is now applied to seq2seq models, which previously always used the default.
- Reading the store (`list`, `exists`, `get_manifest`) no longer creates the store directory.
- `flouds-onnx remove` exits with code 1 when nothing was removed, and an invalid model name prints an error instead of a traceback.

### Changed

- **Breaking:** `model_for` must be 1-32 letters, digits, `-` or `_`, starting with a letter or digit. Custom types that fit are still accepted.
- **Breaking:** model names that are empty, consist only of dots, or end with a dot are rejected.
- **Breaking (HTTP):** unknown request fields are rejected with `422`, and `POST /api/v1/models/create` no longer returns `model_dir`.
- **Breaking (HTTP):** `flouds-onnx serve --host 0.0.0.0` (or any non-loopback address) needs `FLOUDS_ONNX_API_TOKEN`.
- The server's reported version comes from the package version instead of a hard-coded string.
- Added `FloudsOnnxClient.get_manifest()`; the CLI and server no longer reach into private attributes for it.
- Invalid names and types raise the new `InvalidModelReferenceError`, which is both a `FloudsOnnxError` and a `ValueError`. The HTTP server returns 400 for it.
- **Breaking:** the Hub tokenizer fallback is opt-in (see Security).
- **Breaking:** the manifest's `export_options` fields are optional and mean "as used"; `None` means the exporter's default applied. Manifests carry `schema_version` (2); older ones load as version 1.
- The process-wide default client, the CLI and the HTTP server read `FLOUDS_ONNX_*` environment variables through `FloudsOnnxSettings.from_env()`.
- Example scripts are named `examples/example_*.py`; the manual smoke scripts moved from the repository root to `scripts/`.
- CI runs coverage with an 85% floor, Bandit, pip-audit and a build-and-install check, and installs the server extra so the HTTP tests run. A release tag no longer publishes unless lint, type checks and unit tests pass.
- Export options are defined once, in `flouds_onnx.ExportOptions`. `pull()` and `create_model()` accept an `options=` object, the same keyword arguments as before, or both. The registry, exporter bridge, HTTP request model and CLI all read from it instead of each listing the options.
- **Breaking:** `ExporterBridge.export()` takes its options as keywords or an `options=` object; `task` is the only option that can still be passed positionally.
- **Breaking:** removed code that was never used: the decoder session cache with its `decoder_cache_max` setting and `FLOUDS_ONNX_DECODER_CACHE_MAX` variable, the `decoder` entry in cache statistics, `SessionPool.evict_all()`, `TokenizerCache.clear()`, and the `CacheError` and `ModelAlreadyExistsError` exceptions.
- **Breaking for contributors:** `pyproject.toml` is the only place dependencies and the mypy and pyright settings are defined. `requirements-*.txt`, `mypy.ini`, `pyrightconfig.json` and `tools/check_dependency_sync.py` are gone. Install with `pip install -e ".[dev,export,seq2seq,server]"`.

### Added

- Settings: `strict_provider`, `intra_op_num_threads`, `inter_op_num_threads`, `tokenizer_cache_max`, `allow_hub_tokenizer_fallback`, and `FloudsOnnxSettings.from_env()`.
- `GET /health/ready`, which returns 503 when the model store is unusable; `/health` now includes the version.
- `flouds-onnx --version`. `flouds-onnx pull` reads `HUGGINGFACE_HUB_TOKEN` when `--hf-token` is not given.
- `ModelNameConflictError`, `ServerConfigurationError`.
- Dependabot configuration for Python packages and GitHub Actions.
- `ExportOptions` and `SafeExportOptions` (the subset accepted over HTTP).
- `revision` export option (`--revision` on the CLI, `revision` in HTTP pull requests): the branch, tag or commit to export. It is recorded in the manifest as `hf_revision`, and a later pull that asks for a different revision raises `RevisionMismatchError` (HTTP `409`) instead of returning the stored one; pass `force=True` to replace it.
- `RemoteCodeRequiredError`, `ExportInProgressError` and `RevisionMismatchError`. `ModelNameConflictError` is now reported as HTTP `409` instead of `500`.

## [1.0.0] - 2026-06-14
### Added

- `FloudsOnnxClient`, the primary Python API facade.
- Top-level helpers: `create_model()`, `load_model()`, `pull()`, `list_models()`, and `remove_model()`.
- Local ONNX model store with per-model `manifest.json` files.
- `ModelLoader`, `ModelRegistry`, `SessionPool`, and `TokenizerCache`.
- `ExporterBridge`, a lazy integration with `flouds-model-exporter` that sets `ONNX_PATH` internally during export.
- Automatic default task resolution from `model_for`.
- Runtime strategies for `onnxruntime.InferenceSession` and Optimum `ORTModelForSeq2SeqLM`.
- `LoadedModel` wrapper with `.run()` for encoder-style models and `.seq2seq_model` for seq2seq models.
- CLI commands: `pull`, `list`, `info`, `remove`, `reload`, `stats`, and `serve`.
- Explicit CLI export options including `--library`, `--normalize-embeddings`, `--device`, `--framework`, `--use-subprocess`, `--merge`, and `--skip-validator`.
- Optional FastAPI HTTP server with `floudsonnx[server]`.
- Example scripts and manual smoke tests for feature extraction, seq2seq, ranker, and LLM-style models.
- Unit and integration test coverage plus CI, pre-commit, dependency sync, version bump, and release tooling.

### Changed

- Export configuration is passed explicitly through Python/API/CLI calls instead of `FLOUDSONNX_*` environment variables.
- Hugging Face token environment usage is standardized on `HUGGINGFACE_HUB_TOKEN`.
- `FloudsOnnxSettings` is an explicit Pydantic model for store paths, ORT provider, and cache sizes.
- Feature-extraction, classification, and ranker examples pass `library="transformers"` explicitly to avoid `sentence-transformers` auto-detection.

### Dependencies

- Core: `onnxruntime>=1.20.1`, `transformers>=4.44.0,<4.58.0`, `pydantic>=2.0`, `numpy>=1.26.4,<1.27`.
- `export`: `flouds-model-exporter>=1.0.1`.
- `seq2seq`: `optimum[onnxruntime]>=1.22.0`.
- `server`: `fastapi>=0.110.0`, `uvicorn[standard]>=0.29.0`.

## [0.1.0] - 2026-06-11

- Initial development release.
