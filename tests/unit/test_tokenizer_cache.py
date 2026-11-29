# =============================================================================
# Copyright (c) 2026 Goutam Malakar. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# =============================================================================
import threading
from unittest.mock import MagicMock, patch

import pytest

from flouds_onnx.exceptions import TokenizerError
from flouds_onnx.runtime.tokenizer_cache import TokenizerCache


class TestTokenizerCache:
    def test_returns_cached_on_second_call(self, tmp_path):
        tok = MagicMock()
        cache = TokenizerCache()
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=tok) as mock_load:
            r1 = cache.get_or_load(str(tmp_path))
            r2 = cache.get_or_load(str(tmp_path))
        assert r1 is r2 and mock_load.call_count == 1

    def test_thread_local_isolation(self, tmp_path):
        """Each thread gets its own tokenizer instance from thread-local storage."""
        cache = TokenizerCache()
        results = {}
        errors = []

        # Patch at test level so both threads see it safely
        with patch("transformers.AutoTokenizer.from_pretrained", side_effect=lambda *a, **kw: MagicMock()):

            def load_in_thread(name):
                try:
                    results[name] = cache.get_or_load(str(tmp_path))
                except Exception as e:
                    errors.append(e)

            t1 = threading.Thread(target=load_in_thread, args=("a",))
            t2 = threading.Thread(target=load_in_thread, args=("b",))
            t1.start()
            t2.start()
            t1.join()
            t2.join()

        assert not errors
        assert "a" in results and "b" in results
        # Thread-local: each thread loaded its own distinct instance
        assert results["a"] is not results["b"]

    def test_legacy_fallback_on_first_failure(self, tmp_path):
        good_tok = MagicMock()
        call_kwargs = []

        def fake_load(path, **kw):
            call_kwargs.append(kw)
            if kw.get("use_fast", True):
                raise OSError("broken fast tokenizer")
            return good_tok

        cache = TokenizerCache()
        with patch("transformers.AutoTokenizer.from_pretrained", side_effect=fake_load):
            result = cache.get_or_load(str(tmp_path))
        assert result is good_tok
        assert any(not kw.get("use_fast", True) for kw in call_kwargs)

    def test_raises_tokenizer_error_when_all_fail(self, tmp_path):
        def always_fail(path, **kw):
            raise OSError("always fails")

        cache = TokenizerCache()
        with patch("transformers.AutoTokenizer.from_pretrained", side_effect=always_fail):
            with pytest.raises(TokenizerError):
                cache.get_or_load(str(tmp_path))

    def test_evict_forces_reload(self, tmp_path):
        tok = MagicMock()
        cache = TokenizerCache()
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=tok):
            cache.get_or_load(str(tmp_path))
        cache.evict(str(tmp_path))
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=tok) as mock_load:
            cache.get_or_load(str(tmp_path))
        assert mock_load.call_count == 1

    def test_only_local_files_are_used(self, tmp_path):
        cache = TokenizerCache()
        with patch("transformers.AutoTokenizer.from_pretrained", side_effect=OSError("nope")) as load:
            with pytest.raises(TokenizerError) as caught:
                cache.get_or_load(str(tmp_path / "all-MiniLM-L6-v2"))
        assert all(call.kwargs["local_files_only"] is True for call in load.call_args_list)
        assert [call.args[0] for call in load.call_args_list] == [str(tmp_path / "all-MiniLM-L6-v2")] * 2
        assert "fast:" in caught.value.detail and "legacy:" in caught.value.detail

    def test_evict_makes_every_thread_reload(self, tmp_path):
        cache = TokenizerCache()
        with patch("transformers.AutoTokenizer.from_pretrained", side_effect=lambda *a, **kw: MagicMock()) as load:
            other = threading.Thread(target=cache.get_or_load, args=(str(tmp_path),))
            other.start()
            other.join()
            assert cache.evict(str(tmp_path)) is True
            other = threading.Thread(target=cache.get_or_load, args=(str(tmp_path),))
            other.start()
            other.join()
        assert load.call_count == 2
        assert cache.evict(str(tmp_path / "never")) is False

    def test_evict_under_matches_folders_below_the_root_only(self, tmp_path):
        cache = TokenizerCache()
        a, ab = tmp_path / "a" / "fe" / "m", tmp_path / "a-b" / "fe" / "m"
        with patch("transformers.AutoTokenizer.from_pretrained", side_effect=lambda *a, **kw: MagicMock()) as load:
            cache.get_or_load(str(a))
            kept = cache.get_or_load(str(ab))
            assert cache.evict_under(tmp_path / "a") == 1
            assert cache.get_or_load(str(ab)) is kept
            cache.get_or_load(str(a))
        assert load.call_count == 3
        assert cache.evict_under(tmp_path / "nothing") == 0

    def test_each_thread_keeps_at_most_the_configured_number(self, tmp_path):
        cache = TokenizerCache(max_per_thread=2)
        with patch("transformers.AutoTokenizer.from_pretrained", side_effect=lambda *a, **kw: MagicMock()) as load:
            for name in ("a", "b", "c", "a"):
                cache.get_or_load(str(tmp_path / name))
        assert load.call_count == 4
        with pytest.raises(ValueError):
            TokenizerCache(max_per_thread=0)
