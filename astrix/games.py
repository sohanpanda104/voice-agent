"""Nova's quizzes and riddles: questions with hidden answers, marked and scored in code."""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, field

from loguru import logger

from astrix import llm

_START_QUIZ = re.compile(r"\b(?:quiz me|start a quiz|let'?s (?:do|play) a quiz|give me a quiz|trivia)\b(?:\s+(?:on|about)\s+(.+?))?[.!?]*$", re.I)
_QUIZ_TOPIC = re.compile(r"\b(?:a|an)?\s*([\w &'-]{2,40}?)\s+quiz\b", re.I)
_RIDDLE = re.compile(r"\b(?:tell me|give me|ask me)?\s*(?:a|another)\s+riddle\b|\briddle me\b", re.I)
_STOP = re.compile(r"\b(?:stop|end|quit|cancel)\b.*\b(?:quiz|game|riddle)\b|\bi give up\b|\bthat'?s enough\b", re.I)
_SKIP = re.compile(r"^\W*(?:skip|pass|next|don'?t know|i don'?t know|no idea)\W*$", re.I)
_STORY = re.compile(r"\b(?:tell|read) me (?:a|another)\s+(?:short\s+|bedtime\s+|funny\s+|scary\s+)?(?:story|tale)\b(.*)$", re.I)
_STOPWORDS = set("a an the of in on at to is it was it's its and or for with by from that this".split())


@dataclass
class Game:
    kind: str  # "quiz" or "riddle"
    topic: str
    items: list[dict]
    index: int = 0
    score: int = 0
    answered: list[bool] = field(default_factory=list)

    @property
    def current(self) -> dict:
        return self.items[self.index]

    @property
    def finished(self) -> bool:
        return self.index >= len(self.items)


def quiz_topic(text: str) -> str | None:
    """'' for a general quiz, a topic for 'quiz me on cricket', None if not a quiz request."""
    if match := _START_QUIZ.search(text):
        return (match.group(1) or "").strip()
    if re.search(r"\b(?:start|play|do|give me|let'?s)\b", text, re.I) and (match := _QUIZ_TOPIC.search(text)):
        topic = re.sub(r"^(?:start|play|do|give me|let'?s do|let'?s play)\s+", "", match.group(1).strip(), flags=re.I)
        topic = re.sub(r"^(?:a|an|the)\s+", "", topic, flags=re.I)
        return "" if topic.lower() in {"a", "the", "quick", "fun", "general", "trivia"} else topic
    return None


def is_riddle_request(text: str) -> bool:
    return bool(_RIDDLE.search(text))


def is_stop(text: str) -> bool:
    return bool(_STOP.search(text))


def story_request(text: str) -> str | None:
    match = _STORY.search(text)
    return (match.group(1) or "").strip(" .!?") if match else None


_NUMBER_WORDS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
                 "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
                 "eighteen": "18", "twenty": "20", "twenty-two": "22", "twenty two": "22", "twenty six": "26"}


def _words(text: str) -> list[str]:
    text = text.lower()
    for word, digits in sorted(_NUMBER_WORDS.items(), key=lambda kv: -len(kv[0])):
        text = re.sub(rf"\b{word}\b", digits, text)
    return [w for w in re.findall(r"[a-z0-9]+", text) if w not in _STOPWORDS]


def is_correct(said: str, answer: str) -> bool:
    """Lenient spoken-answer marking: key words present, or a close match."""
    said_words, answer_words = _words(said), _words(answer)
    if not answer_words:
        return False
    numbers = [w for w in answer_words if w.isdigit()]
    if numbers:
        return all(n in said_words for n in numbers)
    if all(w in said_words for w in answer_words):
        return True
    joined_said, joined_answer = " ".join(said_words), " ".join(answer_words)
    if joined_answer in joined_said:
        return True
    # "Shakespeare" for "William Shakespeare": the most distinctive word, even misheard.
    key = max(answer_words, key=len)
    if len(key) >= 5 and any(
            difflib.SequenceMatcher(None, key, w).ratio() >= 0.85 for w in said_words):
        return True
    return any(
        difflib.SequenceMatcher(None, joined_answer, " ".join(said_words[i:i + len(answer_words)])).ratio() >= 0.8
        for i in range(max(1, len(said_words) - len(answer_words) + 1))
    )


_GENERATE = (
    "Write {count} {kind} for a fun spoken game{topic}. Use only long-settled, textbook facts that "
    "have not changed in decades: no records, 'most' or 'first' statistics, rankings, 'current' or "
    "'latest' anything, and nothing from after 2015. Each answer must be short (one to four words), "
    "unambiguous and certainly correct. Reply with JSON only: "
    '{{"items": [{{"q": "question", "a": "answer"}}]}}'
)


def from_bank(kind: str, topic: str, count: int) -> list[dict]:
    """Checked questions from the built-in bank, or [] if the topic is not covered."""
    import random

    from astrix.quiz_bank import BANK, RIDDLES, category_for

    if kind == "riddle":
        pool = RIDDLES
    else:
        category = category_for(topic)
        if category is None:
            return []
        pool = BANK[category] if category != "general" else [q for qs in BANK.values() for q in qs]
    picked = random.sample(pool, min(count, len(pool)))
    return [{"q": q, "a": a, "checked": True} for q, a in picked]


async def generate(kind: str, topic: str, count: int) -> list[dict]:
    if items := from_bank(kind, topic, count):
        return items
    prompt = _GENERATE.format(
        count=count,
        kind="trivia questions of medium difficulty" if kind == "quiz" else "short classic riddles",
        topic=f" about {topic}" if topic else "",
    )
    try:
        reply = await llm.complete([{"role": "user", "content": prompt}], max_tokens=700, temperature=0.8)
        match = re.search(r"\{.*\}", reply, re.DOTALL)
        items = json.loads(match.group(0)).get("items", []) if match else []
    except Exception as error:
        logger.warning(f"Could not make a {kind}: {error}")
        return []
    return [
        {"q": str(i["q"]).strip(), "a": str(i["a"]).strip()}
        for i in items
        if isinstance(i, dict) and i.get("q") and i.get("a") and len(str(i["a"])) <= 60
    ][:count]


def turn_note(game: Game, said: str | None) -> str:
    """Mark the answer (if any), then ask the next question or finish."""
    lines = []
    if said is not None:
        item = game.current
        if _SKIP.match(said):
            correct, verdict = False, "SKIPPED"
        else:
            correct = is_correct(said, item["a"])
            verdict = "CORRECT" if correct else "WRONG"
        game.score += int(correct)
        game.answered.append(correct)
        game.index += 1
        lines.append(f"{game.kind.upper()}: the user's answer '{said}' is {verdict}; the right answer is "
                     f"'{item['a']}'. Score: {game.score} of {len(game.answered)}.")
        if not correct and not item.get("checked"):
            lines.append("This question was made up on the spot and could be wrong: if the user disputes it, "
                         "accept gracefully and count it for them.")
        lines.append("React in one short, playful sentence (celebrate or give the answer kindly).")
    if game.finished:
        total = len(game.items)
        lines.append(f"The {game.kind} is over: final score {game.score} of {total}. Announce it with flair "
                     "and offer another round or a different topic.")
    else:
        number = f"question {game.index + 1} of {len(game.items)}" if game.kind == "quiz" else "the riddle"
        lines.append(f"Now ask {number}, exactly: {game.current['q']} Never reveal the answer before they guess.")
    return "\n".join(lines)
