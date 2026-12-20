"""Long-term memory: facts about you and short summaries of past chats.

Stored as a local JSON file (data/memory.json by default), never sent anywhere.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

_REMEMBER = re.compile(
    r"^(?:hey\s+\w+[,.!]?\s+)?(?:please\s+)?(?:can you\s+|could you\s+)?remember\s+(?:that\s+)?(.+)$",
    re.IGNORECASE,
)
_FORGET = re.compile(
    r"^(?:hey\s+\w+[,.!]?\s+)?(?:please\s+)?(?:can you\s+|could you\s+)?forget\s+(?:that\s+|about\s+)?(.+)$",
    re.IGNORECASE,
)


def parse_remember(text: str) -> str | None:
    match = _REMEMBER.match((text or "").strip())
    if not match:
        return None
    fact = _clean_fact(match.group(1))
    return to_third_person(fact) if fact else None


_PERSON_SWAPS = [
    (r"\bI am\b|\bI'm\b", "the user is"),
    (r"\bI was\b", "the user was"),
    (r"\bI have\b|\bI've\b", "the user has"),
    (r"\bmy\b", "the user's"),
    (r"\bmine\b", "the user's"),
    (r"\bme\b", "the user"),
    (r"\bmyself\b", "the user"),
    (r"\bI\b", "the user"),
]


def to_third_person(fact: str) -> str:
    """'my sister is Riya' -> 'The user's sister is Riya', so memory reads unambiguously."""
    for pattern, replacement in _PERSON_SWAPS:
        fact = re.sub(pattern, replacement, fact, flags=re.IGNORECASE)
    return fact[:1].upper() + fact[1:]


def parse_forget(text: str) -> str | None:
    match = _FORGET.match((text or "").strip())
    return _clean_fact(match.group(1)) if match else None


def _clean_fact(text: str) -> str | None:
    fact = re.sub(r"\s+", " ", text).strip(" .!?")
    return fact if len(fact) >= 3 else None


@dataclass
class MemoryStore:
    path: Path
    max_facts: int = 60
    facts: list[dict] = field(default_factory=list)
    sessions: list[dict] = field(default_factory=list)
    # How the user likes to be talked to: {"prefs": {...}, "stats": {...}, "notes": [...]}.
    profile: dict = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @classmethod
    def load(cls, path: Path, max_facts: int = 60) -> "MemoryStore":
        store = cls(path=Path(path), max_facts=max_facts)
        if store.path.exists():
            data = json.loads(store.path.read_text(encoding="utf-8") or "{}")
            store.facts = list(data.get("facts", []))
            store.sessions = list(data.get("sessions", []))
            store.profile = dict(data.get("profile", {}))
        return store

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp = self.path.with_suffix(".tmp")
            temp.write_text(
                json.dumps(
                    {"facts": self.facts, "sessions": self.sessions, "profile": self.profile},
                    indent=2, ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            os.replace(temp, self.path)

    def add_fact(self, text: str) -> bool:
        fact = _clean_fact(text or "")
        if not fact:
            return False
        fact = self._about_the_user(fact)
        if any(_same_fact(self._about_the_user(f["text"]), fact) for f in self.facts):
            return False
        self.facts.append({"text": fact, "added": _today()})
        self.facts = self.facts[-self.max_facts:]
        return True

    @property
    def user_name(self) -> str:
        if name := self.profile.get("prefs", {}).get("name"):
            return name
        for fact in self.facts:
            if match := re.match(r"The user(?:'s name is| is named| is called)\s+([A-Z]\w+)", fact["text"]):
                return match.group(1)
        return ""

    def _about_the_user(self, fact: str) -> str:
        """'Sohan likes tea' -> 'The user likes tea', so one fact is not stored under two names."""
        name = self.user_name
        return re.sub(rf"^{re.escape(name)}\b(?!'s name)", "The user", fact) if name else fact

    def real_facts(self) -> list[str]:
        """Facts about the user, without notes about the chat itself and without doubles."""
        kept: list[str] = []
        for fact in self.facts:
            text = self._about_the_user(fact["text"])
            if not _CHAT_EVENT.match(text) and not any(_same_fact(text, other) for other in kept):
                kept.append(text)
        return kept

    def forget(self, text: str) -> list[str]:
        needle = (text or "").lower()
        words = {w for w in re.findall(r"\w+", needle) if len(w) > 2}
        removed = [
            f["text"] for f in self.facts
            if needle in f["text"].lower()
            or (words and words <= set(re.findall(r"\w+", f["text"].lower())))
        ]
        self.facts = [f for f in self.facts if f["text"] not in removed]
        return removed

    def delete_fact(self, text: str) -> bool:
        before = len(self.facts)
        self.facts = [f for f in self.facts if f["text"] != text]
        return len(self.facts) != before

    def edit_fact(self, old: str, new: str) -> bool:
        new = _clean_fact(new or "")
        for fact in self.facts:
            if fact["text"] == old and new:
                fact["text"] = new
                return True
        return False

    def replace_facts(self, texts: list[str]) -> None:
        """Swap in a tidied list, keeping the original dates where the text survived."""
        added = {f["text"].lower(): f["added"] for f in self.facts}
        self.facts = [{"text": t, "added": added.get(t.lower(), _today())} for t in texts][-self.max_facts:]

    def add_session(self, summary: str) -> None:
        summary = re.sub(r"\s+", " ", summary or "").strip()
        if summary:
            self.sessions.append({"date": _today(), "summary": summary})
            self.sessions = self.sessions[-50:]

    def clear(self) -> None:
        self.facts, self.sessions, self.profile = [], [], {}

    def prompt_block(self, recent_sessions: int = 3) -> str:
        parts = []
        if facts := self.real_facts():
            parts.append("What you know about the user:\n" + "\n".join(f"- {text}" for text in facts))
        if self.sessions and recent_sessions > 0:
            parts.append(
                "Recent conversations:\n"
                + "\n".join(f"- {s['date']}: {s['summary']}" for s in self.sessions[-recent_sessions:])
            )
        return "\n\n".join(parts)


def _same_fact(a: str, b: str) -> bool:
    a, b = a.lower().strip(" ."), b.lower().strip(" .")
    if a == b:
        return True
    if set(re.findall(r"\d+", a)) != set(re.findall(r"\d+", b)):
        return False
    return difflib.SequenceMatcher(None, a, b).ratio() > 0.9


def _today() -> str:
    return datetime.now().strftime("%Y-%m-%d")


EXTRACTION_PROMPT = (
    "You maintain a personal assistant's long-term memory. Read the conversation and reply "
    "with JSON only, in this shape: "
    '{"summary": "one sentence on what was discussed", "facts": ["..."], "style": ["..."]}. '
    "style lists at most two short observations about HOW the user talks or likes to be "
    "talked to, seen in this chat (for example 'Jokes around a lot', 'Gets straight to the "
    "point', 'Likes cricket analogies'); use [] if nothing stood out. "
    "facts lists new, lasting facts about the user (name, preferences, people, plans, routines) "
    "that the user explicitly said, each a short sentence starting 'The user'. Never guess or "
    "invent the user's name, gender or anything else; if nothing new was said, use []. "
    "Do not repeat or rephrase these known facts:\n"
)


TIDY_PROMPT = (
    "You keep a personal assistant's memory tidy. Here are facts about the user. Rewrite them "
    "as short, grammatical sentences starting 'The user' (for example 'The user hate mornings' "
    "-> 'The user hates mornings'), merge exact duplicates or near-duplicates into one, and "
    "keep every distinct fact; never add, guess or drop information. Reply with JSON only: "
    '{"facts": ["..."]}'
)


def parse_tidy(reply: str, original: list[str]) -> list[str] | None:
    """The tidied list, or None if it looks unsafe to use (lost facts, empty, too long)."""
    match = re.search(r"\{.*\}", reply or "", re.DOTALL)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        return None
    facts = [f.strip() for f in data.get("facts", []) if isinstance(f, str) and 3 <= len(f.strip()) <= 200]
    if not facts or len(facts) > len(original) or len(facts) < max(1, len(original) // 2):
        return None
    # Every original fact's key words must still appear somewhere.
    joined = " ".join(facts).lower()
    for fact in original:
        words = [w for w in re.findall(r"[a-z0-9']+", fact.lower()) if len(w) > 3 and w not in {"user", "user's", "that"}]
        if words and sum(w in joined for w in words) < max(1, len(words) // 2):
            return None
    return facts


def parse_style_notes(reply: str) -> list[str]:
    match = re.search(r"\{.*\}", reply or "", re.DOTALL)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        return []
    return [s for s in data.get("style", []) if isinstance(s, str) and s.strip()][:2]


# "The user asked about Japan" describes the chat, not the user.
_CHAT_EVENT = re.compile(
    r"^\W*(?:the user|[A-Z]\w+) (?:has )?(?:asked|joked|discussed|initiated|ended|started|said goodbye|mentioned(?= (?:\S+ ){0,2}\S+$)|asks|inquired|engaged in|participated in|greeted|thanked|requested|mentioned\b.*\bnot a known|opened (?:the|this|a) (?:voice )?chat|expressed interest in (?:debating|dating|using)|wants to use ai|set an? (?:\w+ )?(?:timer|reminder|alarm))\b", re.I)


def parse_extraction(reply: str) -> tuple[str, list[str]]:
    """Parse the LLM's JSON reply defensively; small models add extra text."""
    match = re.search(r"\{.*\}", reply or "", re.DOTALL)
    if not match:
        return "", []
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return "", []
    summary = data.get("summary") if isinstance(data.get("summary"), str) else ""
    facts = [f for f in data.get("facts", []) if isinstance(f, str) and f.strip() and not _CHAT_EVENT.match(f)]
    return summary.strip(), facts
