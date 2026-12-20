"""Web search through DuckDuckGo (free, no API key)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from urllib.parse import urlparse

from loguru import logger

from astrix.config import settings

_SNIPPET_CHARS = 400


def user_agent(wikipedia: bool = False) -> str:
    """An honest identifier for Astrix's requests (never disguised as a browser).

    The optional contact is sent to Wikipedia only, which requires one; other sites
    get the generic identifier, so the contact is not spread around the web.
    """
    contact = settings.contact if (wikipedia and settings.contact) else "personal, non-commercial assistant"
    return f"AstrixVoiceAssistant/1.0 ({contact}) python-httpx"


@dataclass(frozen=True)
class WebResult:
    title: str
    snippet: str
    source: str  # domain only: URLs are never read aloud
    url: str = ""  # for fetching the page and for clickable sources on screen


# "auto" rotates through engines and was the only reliable choice in testing;
# single engines often return nothing for some queries (rate limits, blocks).
_BACKEND_ATTEMPTS = ("auto", "bing,google,yandex")


def _search_sync(query: str, max_results: int, backend: str) -> list[WebResult]:
    from ddgs import DDGS

    rows = DDGS().text(
        query, max_results=max_results, region=settings.web_search_region, backend=backend
    ) or []
    return [
        WebResult(
            title=(row.get("title") or "").strip(),
            snippet=(row.get("body") or "").strip()[:_SNIPPET_CHARS],
            source=urlparse(row.get("href") or "").netloc.removeprefix("www."),
            url=row.get("href") or "",
        )
        for row in rows
        if row.get("body") and (row.get("href") or "").startswith("http")
    ]


async def wikipedia_search(query: str, limit: int = 3) -> list[WebResult]:
    """Wikipedia's own search API: free, keyless and rarely rate-limited."""
    import html
    import re

    import httpx

    async with httpx.AsyncClient(timeout=5, headers={"User-Agent": user_agent(wikipedia=True)}) as client:
        response = await client.get("https://en.wikipedia.org/w/api.php", params={
            "action": "query", "list": "search", "srsearch": query, "srlimit": limit,
            "format": "json", "utf8": 1,
        })
        response.raise_for_status()
    rows = response.json().get("query", {}).get("search", [])
    return [
        WebResult(
            title=f"{row['title']} - Wikipedia",
            snippet=html.unescape(re.sub(r"<[^>]+>", "", row.get("snippet", ""))),
            source="en.wikipedia.org",
            url="https://en.wikipedia.org/wiki/" + row["title"].replace(" ", "_"),
        )
        for row in rows
    ]


async def _engines(query: str, budget: float) -> list[WebResult]:
    """ddgs engines, retrying once on others, within ``budget`` seconds."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + budget
    for backend in _BACKEND_ATTEMPTS:
        remaining = deadline - loop.time()
        if remaining < 1.0:
            break
        try:
            results = await asyncio.wait_for(
                asyncio.to_thread(_search_sync, query, settings.web_search_results, backend),
                timeout=remaining,
            )
        except Exception as error:  # offline, rate-limited, no results or timed out
            logger.warning(f"Web search ({backend}) failed for {query!r}: {error}")
            continue
        if results:
            return results
    return []


async def _wikipedia(query: str) -> list[WebResult]:
    if not settings.contact:  # Wikipedia requires a contact in the User-Agent
        return []
    try:
        return await asyncio.wait_for(wikipedia_search(query), timeout=4)
    except Exception as error:
        logger.warning(f"Wikipedia search failed for {query!r}: {error}")
        return []


async def search(query: str, prefer_wikipedia: bool = False) -> list[WebResult]:
    """Search the web; Wikipedia is a fallback, or runs alongside when preferred.

    With ``prefer_wikipedia`` (the Researcher), Wikipedia is searched in parallel
    and its top pages come first: it states facts plainly, which a small model needs.
    """
    budget = settings.web_search_timeout_seconds
    if prefer_wikipedia and settings.contact:
        loop = asyncio.get_running_loop()
        started = loop.time()
        engines_task = asyncio.create_task(_engines(query, budget))
        wiki = await _wikipedia(query)
        engines: list[WebResult] = []
        # With Wikipedia's answer in hand, give the other engines only a short grace.
        grace = max(0.0, 4.0 - (loop.time() - started)) if wiki else None
        try:
            engines = await asyncio.wait_for(asyncio.shield(engines_task), timeout=grace)
        except asyncio.TimeoutError:
            logger.info(f"Using Wikipedia without waiting longer for other engines ({query!r})")
        merged, seen = [], set()
        for result in [*wiki[:2], *engines, *wiki[2:]]:
            if result.url not in seen:
                seen.add(result.url)
                merged.append(result)
        return merged
    results = await _engines(query, max(2.0, budget - 2.5))
    if results:
        return results
    results = await _wikipedia(query)
    if results:
        logger.info(f"Web search fell back to Wikipedia for {query!r}")
    return results


def results_note(query: str, results: list[WebResult], today: str) -> str:
    if not results:
        return (
            f"WEB SEARCH for '{query}' found nothing (or the internet is unavailable). "
            "If you are not sure of the answer, say so instead of guessing."
        )
    lines = "\n".join(
        f"[{index}] {r.title} ({r.source}): {r.snippet}" for index, r in enumerate(results, 1)
    )
    return (
        f"WEB SEARCH results for '{query}', fetched {today}. Snippets can be cut off ('...') "
        "and can be about different events. Say only what a result states outright; never "
        "fill gaps or combine facts from different results. If the answer is cut off, unclear "
        "or conflicting, say what is clear and that you are not certain. Mention the search "
        "once, woven into a sentence (for example 'A quick search says...'). "
        "Never read out web addresses.\n" + lines
    )
