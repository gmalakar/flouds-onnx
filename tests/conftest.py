# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
from __future__ import annotations

from unittest.mock import MagicMock

import pytest


@pytest.fixture()
def mock_ort_session() -> MagicMock:
    session = MagicMock()
    session.run.return_value = [[[0.1] * 384]]
    return session


@pytest.fixture()
def mock_seq2seq_model() -> MagicMock:
    model = MagicMock()
    model.generate.return_value = [[1, 2, 3]]
    model._supports_cache_class = False
    return model


@pytest.fixture()
def mock_tokenizer() -> MagicMock:
    tok = MagicMock()
    tok.return_value = {"input_ids": [[1, 2, 3]], "attention_mask": [[1, 1, 1]]}
    return tok
