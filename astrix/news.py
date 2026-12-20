"""News headlines from Google News RSS (free, no key), and the daily briefing request."""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import quote_plus
from xml.etree import ElementTree

import httpx
from loguru import logger

from astrix.web_search import user_agent

_EDITION = "hl=en-IN&gl=IN&ceid=IN:en"
_NEWS_Q = re.compile(
    r"\b(?:news|headlines|what'?s happening|what is happening)\b", re.I,
)
_TOPIC = re.compile(r"\b(?:news|headlines|happening)\s+(?:about|on|in|from|for|regarding)\s+(.+?)[?.!]*$", re.I)
_TOPIC_BEFORE = re.compile(r"((?:[\w&'-]+\s+){0,2})news\b", re.I)
_NOT_NEWS = re.compile(r"\bnews\s*(?:anchor|channel|reader|paper|website|app|presenter|agency)", re.I)
_FILLER = {"what", "is", "the", "any", "latest", "today", "today's", "todays", "recent", "some", "give", "tell",
           "me", "top", "breaking", "big", "main", "what's", "whats", "of", "for", "us", "a", "get", "hear", "read"}
_BRIEFING = re.compile(
    r"\b(?:brief me|briefing|daily brief|morning brief|what'?s my day (?:look|looking) like|"
    r"what does my day look like|what do i have (?:on )?today|plan for today|what'?s on (?:for )?today|start my day)\b",
    re.I,
)
_GOOD_MORNING = re.compile(r"^\W*(?:hey\s+\w+[,!]?\s+)?good morning\b", re.I)


@dataclass(frozen=True)
class Headline:
    title: str
    source: str
    url: str


def news_topic(text: str) -> str | None:
    """'' for top headlines, a topic for 'cricket news', None if not a news request."""
    if not _NEWS_Q.search(text) or _NOT_NEWS.search(text):
        return None
    if match := _TOPIC.search(text):
        topic = re.sub(r"^(?:the|a)\s+", "", match.group(1).strip(), flags=re.I)
        return topic
    if match := _TOPIC_BEFORE.search(text):
        words = [w for w in match.group(1).lower().split() if w not in _FILLER]
        return " ".join(words)
    return ""


def is_briefing_request(text: str, hour: int) -> bool:
    return bool(_BRIEFING.search(text)) or (hour < 12 and bool(_GOOD_MORNING.search(text)))


_TOP_FEEDS = (
    ("https://news.google.com/rss?" + _EDITION, ""),
    ("https://timesofindia.indiatimes.com/rssfeedstopstories.cms", "Times of India"),
    ("https://www.thehindu.com/news/national/feeder/default.rss", "The Hindu"),
    ("https://feeds.bbci.co.uk/news/world/rss.xml", "BBC News"),
)
_CACHE_SECONDS = 600
_cache: dict[str, tuple[float, list[Headline]]] = {}


async def _rss(client: httpx.AsyncClient, url: str, default_source: str, limit: int) -> list[Headline]:
    response = await client.get(url)
    response.raise_for_status()
    result = []
    for item in ElementTree.fromstring(response.content).findall("./channel/item")[:limit]:
        title = (item.findtext("title") or "").strip()
        source = (item.findtext("source") or "").strip() or default_source
        if source and title.endswith(f" - {source}"):
            title = title[: -len(source) - 3]
        if title:
            result.append(Headline(title=title, source=source, url=(item.findtext("link") or "").strip()))
    return result


def _ddgs_news(topic: str, limit: int) -> list[Headline]:
    from ddgs import DDGS

    rows = DDGS().news(topic, max_results=limit, region="in-en") or []
    return [Headline(r.get("title", "").strip(), (r.get("source") or "").strip(), r.get("url") or "")
            for r in rows if r.get("title")]


async def headlines(topic: str = "", limit: int = 5) -> list[Headline]:
    """Latest headlines (top stories, or about a topic), trying several free sources."""
    import asyncio
    import time

    key = topic.lower().strip()
    cached = _cache.get(key)
    if cached and time.monotonic() - cached[0] < _CACHE_SECONDS:
        return cached[1][:limit]
    async with httpx.AsyncClient(timeout=6, headers={"User-Agent": user_agent()}, follow_redirects=True) as client:
        if topic:
            attempts = [
                lambda: _rss(client, f"https://news.google.com/rss/search?q={quote_plus(topic)}&{_EDITION}", "", limit),
                lambda: asyncio.wait_for(asyncio.to_thread(_ddgs_news, topic, limit), timeout=6),
                lambda: _rss(client, f"https://www.bing.com/news/search?q={quote_plus(topic)}&format=rss", "Bing News", limit),
            ]
        else:
            attempts = [lambda url=url, name=name: _rss(client, url, name, limit) for url, name in _TOP_FEEDS]
        for attempt in attempts:
            try:
                items = await attempt()
            except Exception as error:
                logger.info(f"News source failed for {topic!r}: {type(error).__name__}: {str(error)[:80]}")
                continue
            if items:
                _cache[key] = (time.monotonic(), items)
                return items[:limit]
    logger.warning(f"All news sources failed for {topic!r}")
    return []


def news_note(topic: str, items: list[Headline]) -> str:
    what = f"news about {topic}" if topic else "top headlines"
    if not items:
        return f"NEWS: could not load {what} (no internet, or the feed failed). Say so briefly."
    lines = "\n".join(f"[{i}] {h.title} ({h.source})" for i, h in enumerate(items, 1))
    return (
        f"NEWS: latest {what} from Google News:\n{lines}\n"
        "Tell the user the three most interesting in one short sentence each, naming the "
        "source; do not add details that are not in the headline."
    )
