"""Decide, per turn, whether answering needs a live lookup (weather or web search).

Small local models are unreliable at choosing tools themselves, so a short,
separate classification call makes the decision instead.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from loguru import logger

from astrix import llm
from astrix.turns import recent_dialogue

_SMALL_TALK = re.compile(
    r"^(hi|hello|hey|thanks|thank you|ok|okay|bye|good (morning|night|evening)|yes|no|cool|nice)\b[\s!.?]*$",
    re.IGNORECASE,
)

ROUTER_PROMPT = (
    "You decide whether a voice assistant needs a live lookup to answer the user's LAST "
    "message. Today is {today}.\n"
    "WEATHER: questions about weather, temperature, rain or forecasts.\n"
    "SEARCH: news and current events, prices, sports results, schedules, anything recent "
    "(after 2024), or specific facts about real people, places, products or companies that "
    "may have changed.\n"
    "NO: small talk, opinions, advice, maths, coding, definitions, general knowledge, or "
    "things about the user.\n"
    "Reply with exactly one line: NO, or WEATHER: <place, or 'here' if none was named>, "
    "or SEARCH: <a short standalone search query>. Always write the place or query in English "
    "with Latin letters, even if the user spoke Hindi (for example 'कल पुणे में बारिश' -> "
    "WEATHER: Pune; words like kal, aaj, today or tomorrow are not part of the place)."
)


@dataclass(frozen=True)
class Route:
    kind: str  # "none", "search" or "weather"
    value: str = ""


NO_LOOKUP = Route("none")

# The Researcher checks facts instead of trusting the small model's memory.
EAGER_SEARCH_RULE = (
    "SEARCH also for any factual question about the world (people, places, history, "
    "science, health, products, companies, sport, events), even if you think you know it.\n"
)


def parse_router_reply(reply: str) -> Route:
    line = (reply or "").strip().splitlines()[0] if (reply or "").strip() else ""
    match = re.match(r"^\W*(search|weather)\s*:\s*(.*)$", line, re.IGNORECASE)
    if not match:
        return NO_LOOKUP
    kind = match.group(1).lower()
    value = match.group(2).strip().strip('"').strip(" .")
    if kind == "weather":
        return Route("weather", value or "here")
    return Route("search", value) if value else NO_LOOKUP


async def decide_route(messages: list[dict], today: str, eager: bool = False) -> Route:
    dialogue = recent_dialogue(messages)
    if not dialogue or dialogue[-1]["role"] != "user":
        return NO_LOOKUP
    if _SMALL_TALK.match(dialogue[-1]["content"].strip()):
        return NO_LOOKUP
    transcript = "\n".join(f"{m['role']}: {m['content']}" for m in dialogue)
    try:
        reply = await llm.complete(
            [
                {
                    "role": "system",
                    "content": ROUTER_PROMPT.format(today=today) + ("\n" + EAGER_SEARCH_RULE if eager else ""),
                },
                {"role": "user", "content": transcript},
            ],
            max_tokens=24,
        )
    except Exception as error:
        logger.warning(f"Routing failed; answering without a lookup: {error}")
        return NO_LOOKUP
    route = parse_router_reply(reply)
    logger.info(f"Router: {reply.strip()[:80]!r} -> {route}")
    return route
