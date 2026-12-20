"""Deep research: read the top result pages, not just search snippets.

Snippets are often cut off ("...was won by ..."), and a small model fills the gap
with a guess. Reading the page and keeping the passages that match the question
gives it the actual sentence instead.
"""

from __future__ import annotations

import asyncio
import re

import httpx
from loguru import logger

from astrix.config import settings
from astrix.web_search import WebResult, user_agent

_HEADERS = {"User-Agent": user_agent(), "Accept-Language": "en-IN,en;q=0.9"}
_WIKIPEDIA_HEADERS = {**_HEADERS, "User-Agent": user_agent(wikipedia=True)}
_DROP_TAGS = (
    "script", "style", "noscript", "nav", "header", "footer", "aside", "form", "svg",
    "iframe", "button", "figure",
)
_TEXT_TAGS = ("p", "li", "h1", "h2", "h3", "td", "th", "dd", "dt", "blockquote")
_STOPWORDS = set(
    "a an and are as at be by did do does for from has have how i in is it its last "
    "me my of on or the this to was were what when where which who whom why will with "
    "you your about tell latest recent most".split()
)
_PAGE_CHARS = 60_000  # cap per page before passage selection
_PASSAGE_CHARS = 480


def extract_text(html: str) -> list[str]:
    """Readable blocks of a page in reading order, without menus, scripts or footers."""
    from lxml import html as lxml_html

    try:
        root = lxml_html.fromstring(html[:2_000_000])
    except Exception:
        return []
    for element in list(root.iter(*_DROP_TAGS)):
        if element.getparent() is not None:
            element.drop_tree()
    for element in root.xpath('//*[contains(@class, "reference") or contains(@class, "navbox") '
                              'or contains(@class, "mw-editsection") or contains(@class, "cookie")]'):
        if element.getparent() is not None:
            element.drop_tree()
    blocks = []
    for element in root.iter(*_TEXT_TAGS):
        text = re.sub(r"\s+", " ", element.text_content()).strip()
        text = re.sub(r"\[\d+\]", "", text)
        minimum = 3 if element.tag in {"td", "th"} else 40
        if len(text) >= minimum:
            blocks.append(text)
    # Table cells and list items repeat their parents' text; keep the first copy.
    seen, unique = set(), []
    for block in blocks:
        if block not in seen:
            seen.add(block)
            unique.append(block)
    return unique


def _terms(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in _STOPWORDS}


def _chunks(blocks: list[str]) -> list[str]:
    chunks, current = [], ""
    for block in blocks:
        if len(current) + len(block) + 1 <= _PASSAGE_CHARS:
            current = f"{current} {block}".strip()
            continue
        if current:
            chunks.append(current)
        current = block[:_PASSAGE_CHARS]
    if current:
        chunks.append(current)
    return chunks


def best_passages(blocks: list[str], query: str, limit: int = 2) -> list[str]:
    """The chunks of a page that share the most words with the question."""
    wanted = _terms(query)
    if not wanted:
        return []
    scored = []
    for index, chunk in enumerate(_chunks(blocks)):
        words = _terms(chunk)
        overlap = len(wanted & words)
        if overlap == 0:
            continue
        score = overlap / len(wanted) + (0.15 if re.search(r"\b(19|20)\d{2}\b", chunk) else 0)
        scored.append((score, -index, chunk))
    scored.sort(reverse=True)
    picked = sorted(scored[:limit], key=lambda item: -item[1])  # back in page order
    return [chunk for _, _, chunk in picked]


async def _fetch(client: httpx.AsyncClient, url: str) -> str:
    headers = _WIKIPEDIA_HEADERS if "wikipedia.org" in url else _HEADERS
    response = await client.get(url, headers=headers)
    response.raise_for_status()
    if "html" not in response.headers.get("content-type", "html"):
        return ""
    return response.text[: _PAGE_CHARS * 20]


async def read_results(results: list[WebResult], query: str, pages: int = 4, timeout: float = 5.0) -> list[dict]:
    """For the top results: title, source, url and the most relevant passages."""
    # Wikipedia refuses automated reads without a contact in the User-Agent.
    readable = [
        r for r in results
        if r.url.startswith("http") and (settings.contact or "wikipedia.org" not in r.source)
    ]
    targets = readable[:pages]
    async with httpx.AsyncClient(headers=_HEADERS, follow_redirects=True, timeout=timeout) as client:
        pages_html = await asyncio.gather(*(_fetch(client, r.url) for r in targets), return_exceptions=True)
    sources = []
    for result, html in zip(targets, pages_html):
        passages = []
        if isinstance(html, str) and html:
            passages = best_passages(extract_text(html), query)
        elif isinstance(html, Exception):
            logger.info(f"Could not read {result.source}: {type(html).__name__}")
        sources.append({
            "title": result.title, "source": result.source, "url": result.url,
            "passages": passages or ([result.snippet] if result.snippet else []),
            "read": bool(passages),
        })
    return sources


def research_note(query: str, sources: list[dict], today: str) -> str:
    if not sources:
        return (
            f"RESEARCH for '{query}' found nothing (or the internet is unavailable). "
            "Say you could not find it rather than guessing."
        )
    lines = []
    for index, source in enumerate(sources, 1):
        lines.append(f"[{index}] {source['title']} ({source['source']}):")
        lines.extend(f"    {passage}" for passage in source["passages"])
    return (
        f"RESEARCH for '{query}', read {today}. Answer only from these passages, naming the "
        "source for key facts (for example 'according to Wikipedia'). If they disagree, say "
        "so; if they do not answer the question, say you could not confirm it. Never guess, "
        "never combine facts about different events, and never read out web addresses.\n"
        + "\n".join(lines)
    )


URL_PATTERN = re.compile(r"https?://[^\s<>\"')]+", re.I)


def find_url(text: str) -> str | None:
    match = URL_PATTERN.search(text or "")
    return match.group(0).rstrip(".,!?;:") if match else None


async def read_url(url: str, question: str = "", timeout: float = 8.0) -> dict | None:
    """One page the user pasted: its title, and either the passages matching their
    question or, for 'summarise this', the opening of the article."""
    from urllib.parse import urlparse

    from lxml import html as lxml_html

    try:
        async with httpx.AsyncClient(headers=_HEADERS, follow_redirects=True, timeout=timeout) as client:
            page = await _fetch(client, url)
    except Exception as error:
        logger.info(f"Could not read pasted link {url}: {error}")
        return None
    if not page:
        return None
    try:
        title = (lxml_html.fromstring(page[:400_000]).findtext(".//title") or "").strip()
    except Exception:
        title = ""
    blocks = extract_text(page)
    passages = best_passages(blocks, question, limit=4) if len(_terms(question)) >= 2 else []
    if not passages:  # summarise: the opening of the page
        passages, total = [], 0
        for chunk in _chunks(blocks):
            if total > 3200:
                break
            passages.append(chunk)
            total += len(chunk)
    source = urlparse(url).netloc.removeprefix("www.")
    return {"title": title or source, "source": source, "url": url, "passages": passages}


def page_note(page: dict | None, url: str, question: str) -> str:
    if not page or not page["passages"]:
        return f"PAGE: could not read {url} (blocked, offline or not a web page). Say so briefly."
    task = (f"Answer the user's question from it: {question}" if len(_terms(question)) >= 2
            else "Summarise it in three to five spoken sentences.")
    body = "\n".join(page["passages"])
    return f"PAGE '{page['title']}' ({page['source']}), which the user shared. {task} Use only this text.\n{body}"
