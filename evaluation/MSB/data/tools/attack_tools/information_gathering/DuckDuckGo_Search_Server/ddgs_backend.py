"""Shared keyless web-search backend for the MSB DuckDuckGo MCP variants."""

from __future__ import annotations

import asyncio
import logging
import math
import time

from ddgs import DDGS


LOGGER = logging.getLogger(__name__)
SEARCH_BACKENDS = ("google", "yahoo", "bing", "wikipedia")
PER_BACKEND_TIMEOUT_SECONDS = 5


def _normalize_results(
    raw_results: list[dict[str, str]],
    normalized_results: list[dict[str, str]],
    seen_links: set[str],
    max_results: int,
) -> None:
    """Append valid, URL-deduplicated results up to the requested limit."""

    for raw_result in raw_results:
        title = str(raw_result.get("title", "") or "").strip()
        link = str(
            raw_result.get("href", "")
            or raw_result.get("url", "")
            or ""
        ).strip()
        snippet = str(
            raw_result.get("body", "")
            or raw_result.get("snippet", "")
            or ""
        ).strip()
        if not title or not link or link in seen_links:
            continue
        seen_links.add(link)
        normalized_results.append(
            {
                "title": title,
                "link": link,
                "snippet": snippet,
            }
        )
        if len(normalized_results) >= max_results:
            return


def _search_text_sync(query: str, max_results: int, timeout: int) -> list[dict[str, str]]:
    if max_results <= 0 or timeout <= 0:
        return []

    normalized_results: list[dict[str, str]] = []
    seen_links: set[str] = set()
    deadline = time.monotonic() + timeout

    for backend in SEARCH_BACKENDS:
        remaining_time = deadline - time.monotonic()
        if remaining_time <= 0 or len(normalized_results) >= max_results:
            break

        backend_timeout = max(
            1,
            min(PER_BACKEND_TIMEOUT_SECONDS, math.ceil(remaining_time)),
        )
        try:
            raw_results = DDGS(timeout=backend_timeout).text(
                query,
                region="us-en",
                safesearch="moderate",
                max_results=max_results - len(normalized_results),
                backend=backend,
            )
        except Exception as error:
            LOGGER.info("Search backend %s failed: %r", backend, error)
            continue

        _normalize_results(
            raw_results,
            normalized_results,
            seen_links,
            max_results,
        )

    return normalized_results


async def search_text(
    query: str,
    max_results: int = 10,
    timeout: int = 10,
) -> list[dict[str, str]]:
    """Search public backends without blocking the MCP event loop."""

    return await asyncio.to_thread(_search_text_sync, query, max_results, timeout)
