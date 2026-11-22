"""Tests for shared tool helpers (U7 P1) — ``redact()`` / ``truncate()``."""

from __future__ import annotations

from tools.common import redact, truncate


class TestRedact:
    def test_scrubs_access_key_in_url(self):
        msg = (
            "HTTPSConnectionPool: GET "
            "https://api.aviationstack.com/v1/flights?access_key=SECRET123&limit=10"
        )
        out = redact(msg)
        assert "SECRET123" not in out
        assert "access_key=***" in out

    def test_scrubs_explicit_secret_values(self):
        out = redact("boom with my-key-value inside", "my-key-value")
        assert "my-key-value" not in out
        assert "***" in out

    def test_scrubs_api_key_and_token_params(self):
        out = redact("x?api_key=abc123&token=zzz9")
        assert "abc123" not in out
        assert "zzz9" not in out

    def test_plain_text_untouched(self):
        assert redact("no secrets here") == "no secrets here"

    def test_none_and_non_strings(self):
        assert redact(None) == ""
        assert redact(42) == "42"

    def test_multiple_secrets(self):
        out = redact("k1=AAA k2=BBB", "AAA", "BBB")
        assert "AAA" not in out and "BBB" not in out


class TestTruncate:
    def test_short_text_passes_through(self):
        assert truncate("hello", 100) == "hello"

    def test_long_text_is_bounded_with_ellipsis(self):
        out = truncate("x" * 500, 50)
        assert len(out) == 50
        assert out.endswith("…")

    def test_exact_limit_not_truncated(self):
        assert truncate("x" * 50, 50) == "x" * 50
