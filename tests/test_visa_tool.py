"""Tests for the visa / entry check tool (step U4).

Grounded retrieval only — all network (Tavily + Wikivoyage) is mocked;
the suite runs keyless and offline. The honesty contract: nothing
grounded → ``found=False`` and an empty summary, never a guess.
"""

from __future__ import annotations

import json

import pytest

from tools import visa_tool


def _visa_result(found=False, **over):
    base = {
        "found": found,
        "origin_country": "Bangladesh",
        "destination_country": "Japan",
        "summary": "Visa required for Bangladeshi citizens.",
        "sources": [{"title": "Example", "url": "https://example.com"}],
    }
    base.update(over)
    return base


@pytest.fixture
def no_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(
        visa_tool, "_CACHE_PATH", tmp_path / "visa.json"
    )
    return tmp_path


@pytest.fixture
def clean(monkeypatch, no_cache):
    """No network: both retrievers empty by default."""
    monkeypatch.setattr(visa_tool, "_tavily_entry_sources", lambda q: [])
    monkeypatch.setattr(visa_tool, "_wikivoyage_entry_paragraphs", lambda d: [])
    return monkeypatch


class TestCountryFor:
    def test_iata_code_resolves_to_country_name(self, clean):
        assert visa_tool.country_for("DAC") == "Bangladesh"

    def test_city_resolves(self, clean):
        assert visa_tool.country_for("Tokyo") == "Japan"

    def test_country_name_passes_through(self, clean):
        assert visa_tool.country_for("Bangladesh") == "Bangladesh"

    def test_empty_token(self, clean):
        assert visa_tool.country_for("") == ""
        assert visa_tool.country_for(None) == ""


class TestVisaCheck:
    def test_not_found_when_no_sources(self, clean):
        out = visa_tool.visa_check("DAC", "Tokyo")
        assert out["found"] is False
        assert out["summary"] == ""
        assert out["sources"] == []
        assert out["origin_country"] == "Bangladesh"
        assert out["destination_country"] == "Japan"

    def test_found_from_tavily_with_citations(self, clean):
        clean.setattr(
            visa_tool,
            "_tavily_entry_sources",
            lambda q: [
                {
                    "title": "Japan visa info",
                    "url": "https://example.jp/visa",
                    "snippet": "Bangladeshi passport holders need a visa to "
                               "enter Japan. Apply at the embassy.",
                }
            ],
        )
        out = visa_tool.visa_check("DAC", "Tokyo")
        assert out["found"] is True
        assert "visa" in out["summary"].lower()
        assert out["sources"][0]["url"] == "https://example.jp/visa"

    def test_wikivoyage_fallback_counts_as_source(self, clean):
        clean.setattr(
            visa_tool,
            "_wikivoyage_entry_paragraphs",
            lambda d: ["Visas are required for most nationalities; "
                       "check entry rules before travel."],
        )
        out = visa_tool.visa_check("DAC", "Tokyo")
        assert out["found"] is True
        assert any("wikivoyage" in s["url"].lower() for s in out["sources"])

    def test_cached_result_skips_retrieval(self, monkeypatch, no_cache):
        # seed cache
        visa_tool._cache_save({"bangladesh|japan": _visa_result(found=True)})
        calls = {"n": 0}

        def _boom(q):
            calls["n"] += 1
            return []

        monkeypatch.setattr(visa_tool, "_tavily_entry_sources", _boom)
        out = visa_tool.visa_check("DAC", "Tokyo")
        assert out["found"] is True
        assert calls["n"] == 0, "cache hit must not search"

    def test_failure_never_raises(self, monkeypatch, no_cache):
        def _boom(q):
            raise ConnectionError("offline")

        monkeypatch.setattr(visa_tool, "_tavily_entry_sources", _boom)
        monkeypatch.setattr(
            visa_tool,
            "_wikivoyage_entry_paragraphs",
            lambda d: (_ for _ in ()).throw(RuntimeError("wiki down")),
        )
        out = visa_tool.visa_check("DAC", "Tokyo")  # must not raise
        assert out["found"] is False

    def test_missing_tokens_return_empty_without_search(self, monkeypatch, no_cache):
        monkeypatch.setattr(
            visa_tool, "_tavily_entry_sources",
            lambda q: (_ for _ in ()).throw(AssertionError("must not search")),
        )
        out = visa_tool.visa_check("", "")
        assert out["found"] is False

    def test_not_found_result_is_also_cached(self, monkeypatch, clean, no_cache):
        visa_tool.visa_check("DAC", "Tokyo")
        cached = json.loads(no_cache.joinpath("visa.json").read_text("utf-8"))
        assert "bangladesh|japan" in cached
        assert cached["bangladesh|japan"]["found"] is False

    def test_summary_truncated(self, clean):
        long_snippet = "visa rules " * 100
        clean.setattr(
            visa_tool,
            "_tavily_entry_sources",
            lambda q: [{"title": "t", "url": "https://e.com",
                        "snippet": long_snippet}],
        )
        out = visa_tool.visa_check("DAC", "Tokyo")
        assert len(out["summary"]) <= visa_tool._MAX_SUMMARY_CHARS + 1
