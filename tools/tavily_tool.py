from tavily import TavilyClient
import os
from dotenv import load_dotenv

load_dotenv()

# Lazy singleton: built on first search, never at import time — the app
# must boot (and /health must answer) even when no key is configured,
# and tests can monkeypatch this attribute before first use.
client: TavilyClient | None = None


def _get_client() -> TavilyClient:
    global client
    if client is None:
        client = TavilyClient(
            api_key= os.getenv("TAVILY_API_KEY")
        )
    return client


def tavily_search(query):
    response = _get_client().search(
        query= query,
        max_results= 5
    )

    results = []

    for i, r in enumerate(response["results"], 1):
        title   = r.get("title", "Unknown")
        url     = r.get("url", "")
        snippet = r.get("content", "").strip()
        # Keep only the first 300 characters to avoid wall-of-text
        if len(snippet) > 300:
            snippet = snippet[:300].rsplit(" ", 1)[0] + "..."

        results.append(f"{i}. **{title}**\n   {url}\n   {snippet}")

    return "\n\n".join(results)
