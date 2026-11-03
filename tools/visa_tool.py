"""Visa / entry check (step U4) — retrieval-grounded, never guesses.

Answers "do citizens of {origin} need a visa for {destination}?"
using the knowledge-tool pattern:

1. **Tavily** (existing key) — current entry rules with citable URLs.
2. **Wikivoyage** (keyless) — destination article's visa paragraphs.

Only snippets/paragraphs that actually mention visa/entry rules count
as a hit; otherwise the result is honestly ``found=False`` with an
empty summary — we never invent entry rules. Cached per
origin→destination pair in ``data/cache/visa.json``.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable

import pycountry

from tools.tavily_tool import tavily_search
from tools.transport_tool import airport_coords

EventEmit = Callable[[str, str], None]

_CACHE_PATH = Path(__file__).resolve().parent.parent / "data" / "cache" / "visa.json"
_WIKI_API = "https://en.wikivoyage.org/w/api.php"
_WIKI_UA = "ItineraryPlanner/1.0 (travel concierge student project)"
_TIMEOUT_SECONDS = 12

_ENTRY_KEYWORDS = (
    "visa", "entry", "immigration", "passport", "e-visa", "evisa",
    "on-arrival", "on arrival", "visa-free", "visa free", "exempt",
    "border", "embassy",
)

_MAX_SOURCES = 3
_MAX_SUMMARY_CHARS = 450


# ---------------------------------------------------------------------
# Country resolution (airport index → pycountry → raw token)
# ---------------------------------------------------------------------

def country_for(token: str) -> str:
    """Best-effort country name for an IATA code, city, or country."""
    t = (token or "").strip()
    if not t:
        return ""
    info = airport_coords(t)
    if info and info.get("country"):
        raw = str(info["country"]).strip()
        if len(raw) == 2:  # airport index stores alpha-2 (e.g. "BD")
            try:
                return pycountry.countries.get(alpha_2=raw.upper()).name
            except Exception:
                return raw
        return raw
    try:
        return pycountry.countries.lookup(t).name
    except Exception:
        return t


# ---------------------------------------------------------------------
# Wikivoyage (keyless)
# ---------------------------------------------------------------------

def _wikivoyage_entry_paragraphs(destination: str) -> list[str]:
    """Paragraphs from the destination article that discuss entry rules."""
    try:
        import requests

        resp = requests.get(
            _WIKI_API,
            params={
                "action": "query",
                "prop": "extracts",
                "explaintext": "1",
                "exsectionformat": "plain",
                "titles": destination,
                "redirects": "1",
                "format": "json",
            },
            headers={"User-Agent": _WIKI_UA},
            timeout=_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
        pages = resp.json().get("query", {}).get("pages", {})
        page = next(iter(pages.values()), {})
        if "missing" in page:
            return []
        text = page.get("extract") or ""
    except Exception:
        return []

    hits: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        low = para.lower()
        if len(para) >= 40 and any(k in low for k in _ENTRY_KEYWORDS):
            hits.append(para)
    return hits[:2]


# ---------------------------------------------------------------------
# Tavily (existing key) — formatted text includes titles + URLs
# ---------------------------------------------------------------------

_BLOCK_RE = re.compile(
    r"\d+\.\s+\*\*(?P<title>.+?)\*\*\s*\n\s*(?P<url>https?://\S+)\s*\n\s*(?P<snippet>.+?)(?=\n\s*\n\d+\.|\Z)",
    re.S,
)


def _tavily_entry_sources(query: str) -> list[dict[str, str]]:
    """Parse tavily_search's formatted output into citable sources."""
    try:
        raw = tavily_search(query)
    except Exception:
        return []
    if not raw:
        return []
    out: list[dict[str, str]] = []
    for m in _BLOCK_RE.finditer(raw):
        snippet = " ".join(m.group("snippet").split())
        low = snippet.lower()
        if not any(k in low for k in _ENTRY_KEYWORDS):
            continue
        out.append(
            {
                "title": m.group("title").strip(),
                "url": m.group("url").strip(),
                "snippet": snippet,
            }
        )
        if len(out) >= _MAX_SOURCES:
            break
    return out


# ---------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------

def _cache_load() -> dict:
    try:
        data = json.loads(_CACHE_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _cache_save(data: dict) -> None:
    try:
        _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        _CACHE_PATH.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception:
        pass  # cache is best-effort


# ---------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------

def visa_check(
    origin: str, destination: str, emit: EventEmit | None = None
) -> dict[str, Any]:
    """Grounded entry-rule check for origin → destination.

    Returns ``{found, origin_country, destination_country, summary,
    sources}``. ``found=False`` means nothing grounded was retrieved —
    callers must surface "not found", never a guess. Never raises.
    """
    def _noop(event_type: str, detail: str) -> None:
        return None

    emit = emit or _noop
    origin_c = country_for(origin)
    dest_c = country_for(destination)
    empty: dict[str, Any] = {
        "found": False,
        "origin_country": origin_c,
        "destination_country": dest_c,
        "summary": "",
        "sources": [],
    }
    if not origin_c or not dest_c:
        return empty

    key = f"{origin_c.lower()}|{dest_c.lower()}"
    cached = _cache_load().get(key)
    if isinstance(cached, dict) and "found" in cached:
        cached = {**empty, **cached}
        emit("agent_thought", "Visa/entry info loaded from cache.")
        return cached

    emit(
        "agent_start",
        f"Checking entry rules: {origin_c} → {dest_c}…",
    )

    # 1) Tavily — current rules with citable URLs
    try:
        sources = _tavily_entry_sources(
            f"visa requirements for {origin_c} citizens traveling to {dest_c}"
        )
    except Exception:
        sources = []

    # 2) Wikivoyage — keyless fallback / supplement
    try:
        wiki_paras = _wikivoyage_entry_paragraphs(
            destination
        ) or _wikivoyage_entry_paragraphs(dest_c)
    except Exception:
        wiki_paras = []
    if wiki_paras:
        sources.append(
            {
                "title": f"Wikivoyage: {dest_c}",
                "url": "https://en.wikivoyage.org/wiki/"
                + dest_c.replace(" ", "_"),
                "snippet": wiki_paras[0],
            }
        )

    if not sources:
        _cache_save({**_cache_load(), key: {**empty, "ts": time.time()}})
        emit(
            "agent_retry",
            f"No grounded entry rules found for {origin_c} → {dest_c} — "
            "traveler should check the official embassy site.",
        )
        return empty

    # Summary: the first grounded snippet (truncated), sources cited.
    summary = re.sub(r"^[\s#*>\-]+", "", sources[0]["snippet"]).strip()
    if len(summary) > _MAX_SUMMARY_CHARS:
        summary = summary[:_MAX_SUMMARY_CHARS].rsplit(" ", 1)[0] + "…"

    result = {
        "found": True,
        "origin_country": origin_c,
        "destination_country": dest_c,
        "summary": summary,
        "sources": [
            {"title": s["title"], "url": s["url"]} for s in sources[:_MAX_SOURCES]
        ],
    }
    _cache_save({**_cache_load(), key: {**result, "ts": time.time()}})
    emit(
        "agent_thought",
        f"Grounded entry rules for {origin_c} → {dest_c} "
        f"({len(result['sources'])} source(s)).",
    )
    return result
