# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
"""
flouds_onnx.tasks.text
~~~~~~~~~~~~~~~~~~~~~~
Text cleanup before tokenizing (serving ``cleanup``: embeddings, rankers, classifiers)
and splitting into units for chunking. Paragraph breaks survive whitespace collapsing, so ``paragraph`` chunking
still has something to split on.
"""
from __future__ import annotations

import html
import re
import unicodedata
from typing import Any, List

_TAG = re.compile(r"<[^>]+>")
_LINE_SPACES = re.compile(r"\s+")
_PARAGRAPHS = re.compile(r"\n\s*\n")
_SENTENCES = re.compile(r"(?<=[.!?])\s+")
# Emoji and pictographs only: letters of every script are kept.
_EMOJI = re.compile(
    "["
    "\U0001f000-\U0001faff"  # pictographs, emoticons, transport, symbols
    "\U00002600-\U000027bf"  # misc symbols, dingbats
    "\U0001f1e6-\U0001f1ff"  # flags
    "\U0000fe0f\U0000200d"  # variation selector, zero-width joiner
    "]+"
)
# Hyphen and dash look-alikes (PDF extraction, word processors, pasted text) become "-",
# so "fine\u2010tune", "fine\u2011tune" and "fine-tune" are the same tokens; the soft
# hyphen U+00AD (an invisible break hint) is dropped.
_DASHES = str.maketrans(
    {
        "\u2010": "-",  # hyphen
        "\u2011": "-",  # non-breaking hyphen
        "\u2012": "-",  # figure dash
        "\u2013": "-",  # en dash
        "\u2014": "-",  # em dash
        "\u2015": "-",  # horizontal bar
        "\u2212": "-",  # minus sign
        "\ufe58": "-",  # small em dash
        "\ufe63": "-",  # small hyphen-minus
        "\uff0d": "-",  # fullwidth hyphen-minus
        "\u00ad": None,  # soft hyphen
    }
)


def normalize_dashes(text: str) -> str:
    """*text* with every hyphen or dash look-alike as "-" and soft hyphens removed."""
    return str(text or "").translate(_DASHES)


def clean_text(text: str, cleanup: Any) -> str:
    """*text* after the serving config's cleanup steps; paragraphs stay separated by a
    blank line."""
    value = str(text or "")
    if cleanup.nfkc:
        value = unicodedata.normalize("NFKC", value)
    if cleanup.dashes:
        value = normalize_dashes(value)
    if cleanup.strip_html:
        value = html.unescape(_TAG.sub(" ", value))
    if cleanup.remove_emojis:
        value = _EMOJI.sub(" ", value)
    if cleanup.ascii_only:
        value = value.encode("ascii", "ignore").decode("ascii")
    if cleanup.collapse_whitespace:
        paragraphs = [_LINE_SPACES.sub(" ", p).strip() for p in _PARAGRAPHS.split(value)]
        value = "\n\n".join(p for p in paragraphs if p)
    return value.strip()


def split_units(text: str, strategy: str) -> List[str]:
    """Sentences or paragraphs of *text* (empty ones dropped)."""
    if strategy == "paragraph":
        parts = _PARAGRAPHS.split(text)
    elif strategy == "sentence":
        parts = [s for p in _PARAGRAPHS.split(text) for s in _SENTENCES.split(p)]
    else:
        parts = [text]
    return [p.strip() for p in parts if p and p.strip()]
