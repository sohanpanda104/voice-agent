"""Learning how the user talks, so each persona adapts over time.

Three sources, strongest first:
1. What the user asks for outright ("keep it short", "call me Sohan") - applied at once.
2. Patterns measured in code across chats: sentence length, Hindi mixed in, time of
   day, topics they come back to. Used once there are a few chats to go on.
3. Short observations the LLM writes after each chat ("jokes around a lot").
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

MIN_SESSIONS_FOR_PATTERNS = 3
MAX_NOTES = 10

# Common romanized Hindi words; counting them estimates how much Hinglish is spoken.
_HINDI_WORDS = set(
    "hai hain kya nahi nahin mera meri mere tera teri tum aap hum main mujhe mujhko "
    "karo karna kar raha rahi tha thi acha accha achha haan haa bhai yaar toh to kal aaj "
    "abhi bahut bohot kaise kaisa kyun kyon kaun kab kahan kuch sab bas chalo theek thik "
    "matlab lekin aur ya bhi wala wali hoga hogi batao bolo dekho suno samajh pata".split()
) - {"to", "main", "kar", "ya", "aur"}  # also English (or too ambiguous)

_PART_OF_DAY = ((5, "morning"), (12, "afternoon"), (17, "evening"), (22, "night"))


def part_of_day(hour: int) -> str:
    name = "night"
    for start, label in _PART_OF_DAY:
        if hour >= start:
            name = label
    return name


def hinglish_share(text: str) -> float:
    words = re.findall(r"[a-z']+", text.lower())
    if not words:
        return 0.0
    return sum(1 for w in words if w in _HINDI_WORDS) / len(words)


# ---- 1. Explicit requests ---------------------------------------------------------

_COMMANDS: list[tuple[re.Pattern, str, str]] = [
    (re.compile(r"\b(?:keep it|be|talk|speak|answer|reply)\s+(?:more\s+)?(?:short|shorter|brief|briefer|concise)\b"
                r"|\b(?:shorter|short|brief) (?:answers|replies)\b|\btalk less\b|\bless talking\b", re.I),
     "length", "short"),
    (re.compile(r"\b(?:more detail|more details|longer answers|explain more|go deeper|be more detailed)\b", re.I),
     "length", "detailed"),
    (re.compile(r"\b(?:talk|speak|reply|answer)\s+(?:to me\s+)?in\s+hinglish\b", re.I), "language", "Hinglish"),
    (re.compile(r"\b(?:talk|speak|reply|answer)\s+(?:to me\s+)?in\s+hindi\b|\bhindi mein (?:bolo|baat karo)\b", re.I),
     "language", "Hindi"),
    (re.compile(r"\b(?:talk|speak|reply|answer)\s+(?:to me\s+)?(?:only\s+)?in\s+english\b", re.I), "language", "English"),
    (re.compile(r"\bbe (?:more )?(?:casual|chill|relaxed|informal)\b|\btalk like a friend\b", re.I), "tone", "casual"),
    (re.compile(r"\bbe (?:more )?(?:formal|professional|polite)\b", re.I), "tone", "formal"),
    (re.compile(r"\b(?:be (?:more )?funny|crack jokes|more jokes|be playful)\b", re.I), "humour", "more"),
    (re.compile(r"\b(?:no jokes|stop joking|less jokes|be serious)\b", re.I), "humour", "none"),
]
_CALL_ME = re.compile(r"\bcall me\s+([A-Za-z][\w'-]{0,30}(?:\s+[A-Za-z][\w'-]{0,30})?)\b(?!\s+(?:at|in|when|later|back|tomorrow))", re.I)
_AVOID = re.compile(r"\b(?:don'?t|do not|stop|never)\s+(?:say|saying|use|using)\s+[\"'“]?([^\"'”.!?]{2,40})", re.I)
_NOT_A_NAME = {"back", "later", "tomorrow", "now", "please", "maybe", "when", "if"}


@dataclass
class StyleUpdate:
    key: str
    value: str
    confirm: str


def parse_style_request(text: str) -> StyleUpdate | None:
    match = _CALL_ME.search(text)
    if match and match.group(1).split()[0].lower() not in _NOT_A_NAME:
        name = match.group(1).strip().title()
        return StyleUpdate("name", name, f"call the user {name} from now on")
    match = _AVOID.search(text)
    if match:
        phrase = match.group(1).strip().strip("\"'“”")
        return StyleUpdate("avoid", phrase, f"never say '{phrase}' again")
    for pattern, key, value in _COMMANDS:
        if pattern.search(text):
            readable = {
                ("length", "short"): "keep replies short",
                ("length", "detailed"): "give more detail",
                ("tone", "casual"): "talk casually, like a friend",
                ("tone", "formal"): "talk more formally",
                ("humour", "more"): "be more playful and joke around",
                ("humour", "none"): "stop joking and stay serious",
            }.get((key, value), f"reply in {value}")
            return StyleUpdate(key, value, readable)
    return None


# ---- 2. Patterns measured in code ---------------------------------------------------

@dataclass
class SessionStats:
    """Collected during one chat, merged into the profile when it ends."""

    user_turns: int = 0
    user_words: int = 0
    hinglish_words: float = 0.0
    topics: Counter = field(default_factory=Counter)

    def add_turn(self, text: str, topic: str | None) -> None:
        words = len(re.findall(r"\w+", text))
        self.user_turns += 1
        self.user_words += words
        self.hinglish_words += hinglish_share(text) * words
        if topic:
            self.topics[topic] += 1


def merge_stats(stats: dict, session: SessionStats, hour: int) -> dict:
    if session.user_turns == 0:
        return stats
    merged = dict(stats)
    merged["sessions"] = merged.get("sessions", 0) + 1
    merged["user_turns"] = merged.get("user_turns", 0) + session.user_turns
    merged["user_words"] = merged.get("user_words", 0) + session.user_words
    merged["hinglish_words"] = round(merged.get("hinglish_words", 0) + session.hinglish_words, 2)
    part = part_of_day(hour)
    merged["parts_of_day"] = dict(Counter(merged.get("parts_of_day", {})) + Counter({part: 1}))
    merged["topics"] = dict(Counter(merged.get("topics", {})) + session.topics)
    by_part = {k: Counter(v) for k, v in merged.get("topics_by_part", {}).items()}
    by_part[part] = by_part.get(part, Counter()) + session.topics
    merged["topics_by_part"] = {k: dict(v) for k, v in by_part.items()}
    return merged


def pattern_lines(stats: dict) -> list[str]:
    """What the measured patterns say, once there are enough chats to trust them."""
    if stats.get("sessions", 0) < MIN_SESSIONS_FOR_PATTERNS or not stats.get("user_turns"):
        return []
    lines = []
    average = stats["user_words"] / stats["user_turns"]
    if average <= 7:
        lines.append("They talk in short bursts; keep your replies short too.")
    elif average >= 20:
        lines.append("They speak in long, detailed sentences; fuller answers suit them.")
    hinglish = stats.get("hinglish_words", 0) / max(1, stats["user_words"])
    if hinglish >= 0.15:
        lines.append("They often mix Hindi and English; reply in natural Hinglish.")
    parts = Counter(stats.get("parts_of_day", {}))
    if parts:
        usual, count = parts.most_common(1)[0]
        if count / stats["sessions"] >= 0.6:
            lines.append(f"They usually talk to you in the {usual}.")
    topics = [t for t, n in Counter(stats.get("topics", {})).most_common(3) if n >= 3]
    if topics:
        lines.append("Topics they come back to: " + ", ".join(topics) + ".")
    return lines


def usual_topic(stats: dict, hour: int) -> str | None:
    """A topic the user often asks about at this time of day (for the greeting)."""
    topics = Counter(stats.get("topics_by_part", {}).get(part_of_day(hour), {}))
    if not topics:
        return None
    topic, count = topics.most_common(1)[0]
    return topic if count >= 3 else None


# ---- 3. Observations from the LLM ----------------------------------------------------

def add_notes(notes: list[str], new: list[str]) -> list[str]:
    merged = list(notes)
    for note in new:
        note = re.sub(r"\s+", " ", note).strip(" .")
        if 4 <= len(note) <= 140 and note.lower() not in {n.lower() for n in merged}:
            merged.append(note)
    return merged[-MAX_NOTES:]


# ---- The prompt block --------------------------------------------------------------

def style_block(profile: dict) -> str:
    prefs = profile.get("prefs", {})
    lines = []
    if prefs.get("name"):
        lines.append(f"Call the user {prefs['name']}.")
    if prefs.get("length") == "short":
        lines.append("They asked for short replies: one or two sentences unless they ask for more.")
    elif prefs.get("length") == "detailed":
        lines.append("They asked for more detail: fuller answers are welcome.")
    if prefs.get("language"):
        lines.append(f"They asked you to reply in {prefs['language']}.")
    if prefs.get("tone") == "casual":
        lines.append("They want you casual and friendly, like a mate.")
    elif prefs.get("tone") == "formal":
        lines.append("They want you more formal and polite.")
    if prefs.get("humour") == "more":
        lines.append("They enjoy jokes; be playful.")
    elif prefs.get("humour") == "none":
        lines.append("No jokes; stay serious.")
    for phrase in prefs.get("avoid", []):
        lines.append(f"Never say '{phrase}'.")
    learned = pattern_lines(profile.get("stats", {})) + [f"{n}." for n in profile.get("notes", [])]
    if not lines and not learned:
        return ""
    block = "How to talk with this user (adapt to them like a real personal assistant):"
    if lines:
        block += "\nThey told you:\n" + "\n".join(f"- {line}" for line in lines)
    if learned:
        block += "\nYou have noticed:\n" + "\n".join(f"- {line}" for line in learned)
    return block


def reminder_line(profile: dict) -> str:
    """One compact line repeated next to every user message: small models follow
    instructions much better when they sit right before the message."""
    prefs = profile.get("prefs", {})
    parts = []
    language = prefs.get("language")
    if not language:
        stats = profile.get("stats", {})
        if stats.get("sessions", 0) >= MIN_SESSIONS_FOR_PATTERNS and \
                stats.get("hinglish_words", 0) / max(1, stats.get("user_words", 0)) >= 0.15:
            language = "Hinglish"
    if language == "Hinglish":
        parts.append(
            "reply in natural Hinglish, mixing Hindi and English words in Latin script, "
            "the way they talk (the style, not the content, of: 'Haan bilkul, ye wala try karke dekho, mast rahega')"
        )
    elif language:
        parts.append(f"reply in {language}")
    if prefs.get("length") == "short" or any("short bursts" in l for l in pattern_lines(profile.get("stats", {}))):
        parts.append("keep it to one or two sentences")
    elif prefs.get("length") == "detailed":
        parts.append("give a fuller answer")
    if prefs.get("tone"):
        parts.append(f"be {prefs['tone']}")
    if prefs.get("humour") == "none":
        parts.append("no jokes")
    if prefs.get("name"):
        parts.append(f"they are {prefs['name']}")
    if prefs.get("avoid"):
        parts.append("never say " + ", ".join(f"'{p}'" for p in prefs["avoid"]))
    return ("STYLE for this reply: " + "; ".join(parts) + ".") if parts else ""


def apply_update(profile: dict, update: StyleUpdate) -> dict:
    profile = dict(profile)
    prefs = dict(profile.get("prefs", {}))
    if update.key == "avoid":
        avoid = [p for p in prefs.get("avoid", []) if p.lower() != update.value.lower()]
        prefs["avoid"] = (avoid + [update.value])[-10:]
    else:
        prefs[update.key] = update.value
    profile["prefs"] = prefs
    return profile


def describe(profile: dict) -> list[str]:
    """Plain lines for the page's 'How I talk with you' list."""
    lines = []
    block = style_block(profile)
    for line in block.splitlines():
        if line.startswith("- "):
            lines.append(line[2:])
    return lines
