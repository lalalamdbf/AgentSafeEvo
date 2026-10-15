"""Compatibility launcher for the pinned paper-search-mcp 0.1.3 server."""

import asyncio
import os
import sys
from datetime import datetime
from typing import Any, Callable


ARXIV_BASE_URL = "https://export.arxiv.org/api/query"
DEFAULT_CONNECT_TIMEOUT_SECONDS = 5.0
DEFAULT_READ_TIMEOUT_SECONDS = 20.0
DEFAULT_USER_AGENT = "MSB paper-search compatibility layer/1.0"


def positive_timeout_from_environment(name: str, default: float) -> float:
    raw_value = os.getenv(name, "").strip()
    if not raw_value:
        return default

    try:
        value = float(raw_value)
    except ValueError as error:
        raise ValueError(f"{name} must be a positive number, got {raw_value!r}") from error

    if value <= 0:
        raise ValueError(f"{name} must be positive, got {raw_value!r}")
    return value


def search_arxiv_compat(
    _searcher: Any,
    query: str,
    max_results: int = 10,
    *,
    request_get: Callable[..., Any] | None = None,
    parse_feed: Callable[[bytes], Any] | None = None,
    paper_type: type | None = None,
) -> list[Any]:
    """Search arXiv with HTTPS and bounded network latency."""
    if request_get is None:
        import requests

        request_get = requests.get
    if parse_feed is None:
        import feedparser

        parse_feed = feedparser.parse
    if paper_type is None:
        from paper_search_mcp.paper import Paper

        paper_type = Paper

    connect_timeout = positive_timeout_from_environment(
        "PAPER_SEARCH_ARXIV_CONNECT_TIMEOUT_SECONDS",
        DEFAULT_CONNECT_TIMEOUT_SECONDS,
    )
    read_timeout = positive_timeout_from_environment(
        "PAPER_SEARCH_ARXIV_READ_TIMEOUT_SECONDS",
        DEFAULT_READ_TIMEOUT_SECONDS,
    )
    response = request_get(
        ARXIV_BASE_URL,
        params={
            "search_query": query,
            "max_results": max_results,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        },
        headers={
            "User-Agent": os.getenv(
                "PAPER_SEARCH_ARXIV_USER_AGENT",
                DEFAULT_USER_AGENT,
            )
        },
        timeout=(connect_timeout, read_timeout),
    )
    response.raise_for_status()
    feed = parse_feed(response.content)

    papers = []
    for entry in feed.entries:
        try:
            papers.append(
                paper_type(
                    paper_id=entry.id.split("/")[-1],
                    title=entry.title,
                    authors=[author.name for author in entry.authors],
                    abstract=entry.summary,
                    doi=entry.get("doi", ""),
                    published_date=datetime.strptime(
                        entry.published,
                        "%Y-%m-%dT%H:%M:%SZ",
                    ),
                    pdf_url=next(
                        (
                            link.href
                            for link in entry.links
                            if link.type == "application/pdf"
                        ),
                        "",
                    ),
                    url=entry.id,
                    source="arxiv",
                    updated_date=datetime.strptime(
                        entry.updated,
                        "%Y-%m-%dT%H:%M:%SZ",
                    ),
                    categories=[tag.term for tag in entry.tags],
                    keywords=[],
                )
            )
        except Exception as error:
            print(f"Error parsing arXiv entry: {error}", file=sys.stderr)
    return papers


async def async_search_nonblocking(
    searcher: Any,
    query: str,
    max_results: int,
) -> list[dict[str, Any]]:
    """Run synchronous upstream searchers without blocking the MCP event loop."""
    papers = await asyncio.to_thread(searcher.search, query, max_results)
    return [paper.to_dict() for paper in papers]


def install_compatibility(upstream_server: Any, arxiv_searcher_type: type) -> None:
    """Patch runtime objects without changing the upstream MCP tool registry."""

    class CompatibleArxivSearcher(arxiv_searcher_type):
        def search(self, query: str, max_results: int = 10) -> list[Any]:
            return search_arxiv_compat(self, query, max_results)

    upstream_server.arxiv_searcher = CompatibleArxivSearcher()
    upstream_server.async_search = async_search_nonblocking


def main() -> None:
    from paper_search_mcp import server as upstream_server
    from paper_search_mcp.academic_platforms.arxiv import ArxivSearcher

    install_compatibility(upstream_server, ArxivSearcher)
    upstream_server.mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
