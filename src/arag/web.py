"""Web search fallback tool (free, keyless). Results are external and non-authoritative."""

from typing import Any

from ddgs import DDGS


def web_search(query: str, max_results: int = 4) -> list[dict[str, Any]]:
    with DDGS() as client:
        hits = client.text(query, max_results=max_results)
    return [{"kind": "web", "title": h["title"], "url": h["href"], "text": h["body"]} for h in hits]
