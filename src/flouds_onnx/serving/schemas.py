# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""
flouds_onnx.serving.schemas
~~~~~~~~~~~~~~~~~~~~~~~~~~~
The serving config: how one model version is served, one closed schema per kind
(flouds-platform ADR-031). flouds-models compiles it, validates it by running it and
freezes it at publish (``serving.json`` next to the version's files); runtimes read
it and apply it exactly. Unknown fields are refused.

Kinds: ``fe`` (embeddings), ``ranker`` (cross-encoder scores), ``sc`` (sequence
classification), ``tc`` (token classification: entities), ``s2s`` (seq2seq generation),
``llm`` (generation, seq2seq or decoder), ``docling`` (a file bundle for Docling).
"""
from __future__ import annotations

from typing import Annotated, Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

SCHEMA_VERSION: Literal[1] = 1
SERVING_FILE = "serving.json"

# Where an encoder graph input gets its values
InputSource = Literal["input_ids", "attention_mask", "token_type_ids", "position_ids", "zeros", "ones"]
Pooling = Literal["mean", "cls", "max", "last", "none"]
ChunkStrategy = Literal["token", "sentence", "paragraph", "none"]

# Request fields a runtime may let a caller override, per kind (D4: anything else is
# refused). The serving config lists which of them a version allows, with bounds.
OVERRIDABLE: Dict[str, frozenset] = {
    "fe": frozenset({"chunk_size_tokens", "output_dimension"}),
    "ranker": frozenset({"batch_size"}),
    "sc": frozenset(),
    "tc": frozenset(),
    "s2s": frozenset({"max_new_tokens", "temperature", "top_p", "num_beams"}),
    "llm": frozenset({"max_new_tokens", "temperature", "top_p", "num_beams"}),
    "docling": frozenset(),
}


class _Closed(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class OverrideRule(_Closed):
    """Bounds of one overridable request field (numbers) or its allowed values."""

    min: Optional[float] = None
    max: Optional[float] = None
    choices: Optional[List[Union[int, float, str]]] = None

    @model_validator(mode="after")
    def _bounds(self) -> "OverrideRule":
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError("min must not be greater than max")
        return self

    def allows(self, value: Any) -> bool:
        if self.choices is not None:
            return value in self.choices
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        return (self.min is None or value >= self.min) and (self.max is None or value <= self.max)


class TokenizerSettings(_Closed):
    max_tokens: int = Field(default=256, ge=1, le=262144, description="Truncate inputs to this")
    truncation: Literal["right", "left"] = "right"
    lowercase: bool = False
    legacy: bool = Field(default=False, description="Load the slow (legacy) tokenizer")


class Cleanup(_Closed):
    """Text cleanup before tokenizing (embeddings, rankers, classifiers)."""

    nfkc: bool = True
    dashes: bool = Field(default=True, description='Hyphen and dash look-alikes become "-", soft hyphens are removed')
    strip_html: bool = True
    collapse_whitespace: bool = True
    remove_emojis: bool = False
    ascii_only: bool = False


class Chunking(_Closed):
    """How a long text is split before embedding; sizes are in tokens."""

    strategy: ChunkStrategy = "token"
    size_tokens: Optional[int] = Field(default=None, ge=8, description="Tokens per chunk; empty: tokenizer.max_tokens")
    overlap_tokens: int = Field(default=0, ge=0)
    join: Literal["mean", "max", "none"] = Field(default="mean", description="How chunk vectors become one vector; none: one per chunk")

    @model_validator(mode="after")
    def _overlap(self) -> "Chunking":
        if self.size_tokens is not None and self.overlap_tokens >= self.size_tokens:
            raise ValueError("overlap_tokens must be smaller than size_tokens")
        return self


class Prompts(_Closed):
    """Text put before each input of an embedding model trained with instruction
    prefixes (e5 ``query: `` / ``passage: ``, nomic ``search_query: ``, bge's query
    instruction). The caller says which applies (``input_type``); empty: none."""

    query: str = Field(default="", max_length=500, description="Before a search query")
    passage: str = Field(default="", max_length=500, description="Before a passage (document) to index")


class Generation(_Closed):
    max_new_tokens: int = Field(default=256, ge=1, le=32768)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    top_k: Optional[int] = Field(default=None, ge=1)
    num_beams: int = Field(default=1, ge=1, le=16)
    repetition_penalty: float = Field(default=1.0, ge=0.5, le=3.0)
    do_sample: bool = False
    stop: List[str] = Field(default_factory=list, max_length=16)


class Score(_Closed):
    """How a ranker or classifier output becomes a score or probabilities."""

    logit_index: int = Field(default=-1, description="Which logit is the score (-1: the last)")
    activation: Literal["none", "sigmoid", "softmax"] = "none"


class _Base(_Closed):
    schema_version: Literal[1] = SCHEMA_VERSION
    request_overrides: Dict[str, OverrideRule] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _overrides(self) -> "_Base":
        allowed = OVERRIDABLE.get(getattr(self, "kind", ""), frozenset())
        unknown = sorted(set(self.request_overrides) - allowed)
        if unknown:
            raise ValueError(
                f"request_overrides {unknown} are not overridable for kind " f"'{getattr(self, 'kind', '')}' (allowed: {sorted(allowed) or 'none'})"
            )
        return self


class _Encoder(_Base):
    onnx_file: str = Field(min_length=1, description="The graph to run (in the model folder)")
    inputs: Dict[str, InputSource] = Field(
        default_factory=dict,
        description="Graph input -> value source; empty until resolved from the IO signature",
    )
    output: str = Field(default="", description="Graph output to read; empty until resolved")
    tokenizer: TokenizerSettings = Field(default_factory=TokenizerSettings)
    batch_size: int = Field(default=32, ge=1, le=1024)
    cleanup: Cleanup = Field(default_factory=Cleanup)

    @property
    def resolved(self) -> bool:
        return bool(self.inputs) and bool(self.output)


class EmbeddingServing(_Encoder):
    kind: Literal["fe"] = "fe"
    pooling: Pooling = "mean"
    normalize: bool = True
    dimension: Optional[int] = Field(default=None, ge=1, description="Measured at validation")
    matryoshka_dims: List[int] = Field(default_factory=list, description="Smaller dimensions the model was trained for")
    chunking: Chunking = Field(default_factory=Chunking)
    prompts: Prompts = Field(default_factory=Prompts)

    @model_validator(mode="after")
    def _dims(self) -> "EmbeddingServing":
        if self.dimension is not None and any(d <= 0 or d > self.dimension for d in self.matryoshka_dims):
            raise ValueError("matryoshka_dims must be between 1 and dimension")
        size = self.chunking.size_tokens
        if size is not None and size > self.tokenizer.max_tokens:
            raise ValueError("chunking.size_tokens must not exceed tokenizer.max_tokens")
        return self


class RankerServing(_Encoder):
    kind: Literal["ranker"] = "ranker"
    score: Score = Field(default_factory=Score)


class ClassifierServing(_Encoder):
    kind: Literal["sc"] = "sc"
    labels: List[str] = Field(default_factory=list)
    score: Score = Field(default_factory=lambda: Score(activation="softmax"))


class TokenClassifierServing(_Encoder):
    """Token classification (named entities): one label per token, joined into spans.

    ``labels`` are the per-token tags (``id2label``). ``scheme`` says how tags become
    spans: ``bio`` (``B-X`` starts an ``X`` span, ``I-X`` continues it; ``E-``/``S-``
    are read as ``I-``/``B-``) or ``io`` (adjacent words with the same tag form one
    span). Words come from the fast tokenizer's word ids; ``aggregation`` turns the
    scores of a word's sub-tokens into the word's: ``first`` sub-token, ``average``
    or ``max``. Tags in ``outside_labels`` end a span and are never reported.
    """

    kind: Literal["tc"] = "tc"
    labels: List[str] = Field(default_factory=list)
    scheme: Literal["bio", "io"] = "bio"
    aggregation: Literal["first", "average", "max"] = "first"
    outside_labels: List[str] = Field(default_factory=lambda: ["O"])
    score: Score = Field(default_factory=lambda: Score(activation="softmax"))


class _Generator(_Base):
    tokenizer: TokenizerSettings = Field(default_factory=lambda: TokenizerSettings(max_tokens=512))
    prompt_prefix: str = Field(default="", max_length=200)
    chat_template: Optional[str] = Field(default=None, description="Jinja chat template; empty: the tokenizer's own, if any")
    generation: Generation = Field(default_factory=Generation)


class Seq2SeqServing(_Generator):
    kind: Literal["s2s"] = "s2s"
    strategy: Literal["seq2seq"] = "seq2seq"


class LlmServing(_Generator):
    kind: Literal["llm"] = "llm"
    strategy: Literal["seq2seq", "decoder"] = "decoder"


class BundleServing(_Base):
    kind: Literal["docling"] = "docling"
    bundle: List[str] = Field(default_factory=list, description="The bundle's folders")


ServingConfig = Annotated[
    Union[
        EmbeddingServing,
        RankerServing,
        ClassifierServing,
        TokenClassifierServing,
        Seq2SeqServing,
        LlmServing,
        BundleServing,
    ],
    Field(discriminator="kind"),
]

_ADAPTER: TypeAdapter[Any] = TypeAdapter(ServingConfig)  # pyright: ignore[reportArgumentType]
ENCODER_KINDS = frozenset({"fe", "ranker", "sc", "tc"})
GENERATOR_KINDS = frozenset({"s2s", "llm"})
KINDS = frozenset(OVERRIDABLE)


def parse_serving(data: Any) -> Any:
    """A serving config from a dict (or JSON text); raises ``pydantic.ValidationError``."""
    if isinstance(data, (str, bytes)):
        return _ADAPTER.validate_json(data)
    return _ADAPTER.validate_python(data)


def serving_json_schema() -> Dict[str, Any]:
    """JSON Schema of the serving config (every kind)."""
    return _ADAPTER.json_schema()
