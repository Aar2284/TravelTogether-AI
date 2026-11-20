"""Shared tool helpers (U7 P1).

``redact()`` is the single scrubber for anything that may leave the
process — exception strings, log lines, WS/REST error details. Both
the SerpAPI (``hotel_tool``) and AviationStack (``flight_tool``) keys
appear inside request URLs, so raw exception text must never reach a
client.
"""

from __future__ import annotations

import re

# access_key=abc123… / api_key=… / token=… inside a URL or query string.
_SECRET_PARAM_RE = re.compile(
    r"(?i)\b(access_key|api_key|apikey|key|token|secret)=[^&\s\"']+"
)


def redact(text: object, *secrets: str | None) -> str:
    """Scrub API keys and any caller-supplied secret values from *text*.

    Parameters
    ----------
    text : object
        Any value (usually an exception message) — stringified.
    *secrets : str | Optional
        Raw secret values (e.g. ``API_KEY``) to replace verbatim, in
        addition to the ``name=value`` pattern above.
    """
    out = str(text if text is not None else "")
    for secret in secrets:
        if secret:
            out = out.replace(str(secret), "***")
    return _SECRET_PARAM_RE.sub(lambda m: f"{m.group(1)}=***", out)


def truncate(text: str, limit: int = 300) -> str:
    """Bound client-facing detail so a giant tool dump never lands in
    the UI (``redact()`` first, then truncate)."""
    out = str(text)
    if len(out) <= limit:
        return out
    return out[: limit - 1] + "…"
