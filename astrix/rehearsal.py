"""Rehearsal mode: practise an interview or a hard conversation, then hear how you did.

The other side is played by a role with its own voice. Pace, filler words, pauses and
answer length are measured in code; the LLM only plays the role and comments on content.
"""

from __future__ import annotations

import difflib
import json
import re
from collections import Counter
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger

from astrix import llm
from astrix.bilingual import has_devanagari
from astrix.debate import Line, _key, _key_all, clean_line


@dataclass(frozen=True)
class Role:
    id: str  # also the voice marker: ⟦interviewer⟧
    name: str
    voice: str
    speed: float
    nouns: str
    manner: str
    steps: tuple[str, ...]


_HARD_TALK = (
    "Open the conversation in character and state your problem or position.",
    "React to what they said. Push back on the weakest part of it.",
    "Raise a new difficulty or a pointed question they must deal with.",
    "Press them for something concrete: what exactly, and by when.",
    "React honestly to how they handled this: soften only if they listened and offered something concrete, else stay unmoved.",
)
ROLES = {role.id: role for role in (
    Role("interviewer", "Interviewer", "af_heart", 1.0, r"interview(?:er)?|hr round|viva",
         "You are a professional, polite but demanding interviewer. You never coach, praise at length or answer for them.", (
             "Greet them in a few words and ask them to introduce themselves for this role.",
             "Ask about a specific thing they did, following up on what they just said: a time when they solved a real problem.",
             "Ask one practical question that someone in exactly this role must be able to answer.",
             "Ask something uncomfortable: a failure, a weakness, or a gap in what they have told you so far.",
             "Ask why they want this job and why you should choose them.",
         )),
    Role("client", "Angry client", "am_fenrir", 1.05, r"client|customer",
         "You are an angry client who feels let down. You are sharp and impatient but never abusive, and you calm down only when "
         "they own the problem and offer a concrete fix.", _HARD_TALK),
    Role("boss", "Your boss", "am_onyx", 1.0, r"boss|manager|supervisor|appraisal|raise|promotion|resignation",
         "You are the user's boss: busy, sceptical and focused on results. You are fair, but you do not give in easily.", _HARD_TALK),
    Role("investor", "Investor", "bm_daniel", 1.0, r"investors?|pitch|vc",
         "You are an investor hearing a pitch: quick, curious and hard to impress. You ask about customers, money and competitors.", (
             "Say hello in a few words and ask them to pitch in one minute.",
             "Ask who exactly pays for this and why they would switch.",
             "Question the weakest claim they have made so far.",
             "Ask about money: cost, price or how they reach customers.",
             "Ask what they would do with your investment in the first three months.",
         )),
    Role("other", "The other person", "af_sarah", 1.0,
         r"landlord|teacher|professor|neighbou?r|roommate|parents?|father|mother|dad|mom|friend|girlfriend|boyfriend|partner|wife|husband|"
         r"colleague|bank|shopkeeper|police|doctor|stranger|date",
         "You are the person the user needs to talk to. You are realistic: not cruel, but not easily convinced.", _HARD_TALK),
)}

_NOUNS = "|".join(f"(?P<{role.id}>{role.nouns})" for role in ROLES.values())
_VERB = (r"(?:practi[cs]e|practi[cs]ing|rehears\w+|role[- ]?play\w*|mock|simulate|run through|pretend (?:to be|you(?:'re| are))|"
         r"act (?:as|like)|play (?=(?:my|an?|the)\b)|prepare me for|prep me for|grill me|be (?=(?:my|an?|the)\b))")
_START = re.compile(rf"\b{_VERB}\b.{{0,70}}?\b(?:{_NOUNS})\b|\binterview me\b", re.I | re.S)
_ASKING = re.compile(r"^\W*(?:(?:hey|hi|ok|okay|so|now|please|astrix|sage|kai|nova)\b[\s,.]*)*(?:can|could|will|would|let'?s|let us|help|"
                     r"i want|i need|i'd like|i would like|start|do|practi|rehears|role|mock|simulate|run|pretend|act|play|prep|grill|"
                     r"be|interview|give me|conduct|take)", re.I)
_NOT_START = re.compile(r"\bi (?:have|had|did|was|got)\b(?!.{0,80}\b(?:can|could|help|let'?s|please|want)\b)|\bdevil", re.I | re.S)

_END = re.compile(
    r"\b(?:(?:end|stop|finish|quit|exit|leave|cancel)\s+(?:the\s+|this\s+|my\s+)?(?:rehears\w+|interview|practi\w+|role[- ]?play\w*|"
    r"mock|session|call|scene|pitch|conversation)|how did i do|how was (?:i|that|my)|(?:give me|your|any|the) (?:\w+ )?feedback|"
    r"score me|that'?s (?:all|it|enough) for (?:now|today))\b|^\W*(?:ok(?:ay)?|alright|please|thanks|and)?[\s,.]*(?:cut|stop|enough|"
    r"that'?s enough|stop it|pause|i give up)\W*$", re.I)
_AGAIN = re.compile(r"^\W*(?:(?:ok|okay|yes|yeah|sure|please|let'?s|can we|one more)\b[\s,.]*)*(?:(?:do|try|practi[cs]e|run) (?:it|that|this)"
                    r"(?: one more time| again)|again|one more time|another round|start over)\b.{0,20}$", re.I)

_FILLERS = {
    "um": r"\b(?:u+m+|um+m|em+)\b", "uh": r"\b(?:u+h+|e+r+m*|a+h+)\b", "hmm": r"\bh+m+\b", "you know": r"\byou know\b(?! (?:what|how|that|the|why|who|if))",
    "like": r"(?:,\s*like\b|\blike,|\bwas like\b|\bis like\b|\bso like\b|\band like\b)", "basically": r"\bbasically\b", "actually": r"\bactually\b",
    "literally": r"\bliterally\b", "I mean": r"\bi mean\b", "sort of": r"\b(?:sort|kind) of\b(?! (?:the|work|job|thing))",
    "matlab": r"\bmatlab\b", "so yeah": r"\bso,? yeah\b",
}
_HEDGES = re.compile(r"\b(?:i think|i guess|maybe|probably|not sure|i don'?t know|hopefully|i feel like)\b", re.I)
_CONCRETE = re.compile(r"\d|\b(?:for example|for instance|percent|lakh|crore|hundred|thousand|one time|last year|last month|when i was|"
                       r"i (?:built|led|made|fixed|wrote|designed|managed|reduced|increased|launched|created|solved|shipped))\b", re.I)


def parse_start(text: str) -> str | None:
    """Which role the user wants to practise with, or None."""
    if not _ASKING.search(text) and not re.search(r"\b(?:can you|could you|help me|let'?s|please|mock)\b", text, re.I):
        return None
    if _NOT_START.search(text):
        return None
    match = _START.search(text)
    if not match:
        return None
    return next((name for name, value in match.groupdict().items() if value), "interviewer")


def wants_again(text: str) -> bool:
    return bool(_AGAIN.search(text))


def is_end(text: str) -> bool:
    """A short 'okay, how did I do?', not an answer that happens to contain 'stop'."""
    return len(text.split()) <= 14 and bool(_END.search(text))


_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def _alike(a: str, b: str) -> bool:
    return bool(a) and difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio() > 0.7


def split_end(text: str) -> tuple[str, bool]:
    """(the answer part, whether the user ended it): 'It took two hours. Okay, how did I do?'."""
    if is_end(text):
        head = re.split(r"(?<=[.!?])\s+", text.strip())
        # "Thanks for your time. Stop." is only an ending; a real sentence before it is an answer.
        front = " ".join(part for part in head if not is_end(part))
        return (front if len(front.split()) >= 6 else ""), True
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    if len(sentences) > 1 and is_end(sentences[-1]):
        return " ".join(sentences[:-1]), True
    return text, False


def count_fillers(text: str) -> Counter:
    counts = Counter({name: len(re.findall(pattern, text, re.I)) for name, pattern in _FILLERS.items()})
    return +counts  # drops the zeros


@dataclass
class Answer:
    question: str
    text: str
    seconds: float = 0.0  # time spent speaking; 0 when typed
    longest_pause: float = 0.0

    @property
    def words(self) -> int:
        return len(self.text.split())


def scorecard(answers: list[Answer]) -> dict:
    """Everything about the delivery that can be counted."""
    said = " ".join(a.text for a in answers)
    spoken = [a for a in answers if a.seconds >= 2]
    seconds = sum(a.seconds for a in spoken)
    fillers = count_fillers(said)
    longest = max(answers, key=lambda a: a.words, default=None)
    words = sum(a.words for a in answers)
    return {
        "answers": len(answers), "words": words,
        "pace": round(sum(a.words for a in spoken) / seconds * 60) if seconds >= 8 else None,
        "fillers": sum(fillers.values()), "filler_words": dict(fillers.most_common(3)),
        "per_100": round(100 * sum(fillers.values()) / words, 1) if words else 0.0,
        "hedges": len(_HEDGES.findall(said)),
        "longest_words": longest.words if longest else 0, "longest_seconds": round(longest.seconds) if longest else 0,
        "longest_question": longest.question if longest else "",
        "longest_pause": round(max((a.longest_pause for a in answers), default=0), 1),
        "short": sum(1 for a in answers if a.words < 12),
        "concrete": sum(1 for a in answers if _CONCRETE.search(a.text)),
    }


def verdicts(card: dict, last: dict | None = None) -> list[str]:
    """Spoken findings about the delivery, the important ones first. Said as they are, never by the LLM."""
    found, pace = [], card["pace"]
    if card["longest_words"] > 170 or card["longest_seconds"] > 90:
        length = f"{card['longest_seconds']} seconds" if card["longest_seconds"] else f"{card['longest_words']} words"
        found.append(f"You rambled: your longest answer ran {length}. Aim for under a minute.")
    if card["fillers"] and card["per_100"] >= 4:
        top = " and ".join(f"{word} {_times(count)}" for word, count in list(card["filler_words"].items())[:2])
        found.append(f"I counted {card['fillers']} filler words, mostly {top}. Try a silent pause instead.")
    if pace:
        judged = ("that's too fast, so slow down" if pace > 175 else "that's a bit slow, so add some energy" if pace < 100
                  else "a good, clear pace")
        found.append(f"You spoke at {pace} words a minute, {judged}.")
    if card["hedges"] >= 3:
        found.append(f"You sounded unsure {_times(card['hedges'])}, with words like I think and maybe.")
    if card["answers"] >= 3 and card["short"] * 2 >= card["answers"]:
        found.append(f"{card['short']} of your {card['answers']} answers were too short to say much.")
    elif card["answers"] >= 2 and not card["concrete"]:
        found.append("None of your answers had a real example or a number.")
    if card["longest_pause"] >= 3:
        found.append(f"You went quiet for {card['longest_pause']:.0f} seconds in one answer.")
    if card["per_100"] < 4 and card["words"] >= 30:
        found.append("Hardly any filler words, nice." if card["fillers"] else "Not one filler word, nice.")
    found = found[:4]
    if last and last.get("words", 0) >= 30 and abs(card["per_100"] - last.get("per_100", 0)) >= 1.5:
        found.append("That's fewer filler words than last time." if card["per_100"] < last["per_100"]
                     else "That's more filler words than last time.")
    return found


def _times(count: int) -> str:
    return {1: "once", 2: "twice"}.get(count, f"{count} times")


def page_line(card: dict) -> str:
    parts = [f"{card['pace']} words a minute"] if card["pace"] else []
    parts.append(f"{card['fillers']} filler word{'s' if card['fillers'] != 1 else ''}")
    parts.append(f"{card['concrete']} of {card['answers']} answers with an example")
    return "Scorecard: " + " · ".join(parts)


def load_last(path: Path, role: str) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8")).get(role, [None])[-1]
    except (OSError, json.JSONDecodeError, IndexError):
        return None


def save(path: Path, role: str, card: dict, when: str) -> None:
    """Keep the last twenty scorecards per role, to compare with next time. No words are stored."""
    try:
        scores = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        scores = {}
    kept = {k: v for k, v in card.items() if k != "longest_question"} | {"when": when}
    scores[role] = [*scores.get(role, []), kept][-20:]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scores, indent=2, ensure_ascii=False), encoding="utf-8")


@dataclass
class Rehearsal:
    role: Role
    situation: str  # the user's own request, and what they said just before
    host: str  # the persona who gives the feedback
    last: dict | None = None  # the previous scorecard for this role
    asked: list[str] = field(default_factory=list)
    answers: list[Answer] = field(default_factory=list)
    finished: bool = False
    _seconds: float = 0.0
    _pause: float = 0.0
    _last_word_at: float | None = None  # None: the next clip starts a new answer

    def hear(self, seconds: float, longest_pause: float, last_word_at: float | None = None) -> None:
        """Speech timing of one clip. An answer arrives as a clip per sentence or so, and the
        silences between them count too: they are part of the pace."""
        if not seconds:
            return
        if last_word_at is not None:
            if self._last_word_at is not None:
                gap = min(max(last_word_at - seconds - self._last_word_at, 0.0), 10.0)
                self._seconds += gap
                longest_pause = max(longest_pause, gap)
            self._last_word_at = last_word_at
        self._seconds += seconds
        self._pause = max(self._pause, longest_pause)

    def role_spoke(self) -> None:
        self._last_word_at = None

    def user_turn(self, text: str, heard_text: str) -> None:
        """Take the user's answer. If the role cut in and was talked over, it is still the same answer."""
        if len(self.asked) > 1 and len(self.asked) > len(self.answers) and _key(self.asked[-1]) not in _key_all(heard_text):
            self.asked.pop()
        if self.answers and len(self.answers) >= len(self.asked):
            previous = self.answers[-1]
            previous.text += " " + text
            previous.seconds += self._seconds
            previous.longest_pause = max(previous.longest_pause, self._pause)
        else:
            self.answers.append(Answer(self.asked[-1] if self.asked else "", text, self._seconds, self._pause))
        self._seconds = self._pause = 0.0

    def finish(self) -> dict:
        self.finished = True
        return scorecard(self.answers)

    @property
    def complete(self) -> bool:
        return len(self.answers) >= len(self.role.steps)

    async def run(self) -> AsyncIterator[Line]:
        if self.finished:
            if self.complete:
                yield Line(self.role.id, "Alright, that's all from me. Thank you.")
            if not self.answers:
                yield Line(self.host, "We stopped before you said anything, so there's nothing to score yet. Want to try again?")
                return
            delivery = verdicts(scorecard(self.answers), self.last)
            yield Line(self.host, " ".join(["Okay, here's how you did.", *(delivery or ["That was too short to score your delivery."])]))
            yield Line(self.host, await self._feedback())
            return
        if not self.asked:
            yield Line(self.host, f"Okay, I'll be {self._who()}. Say how did I do when you want feedback. Here we go.")
        line = await self._write()
        self.asked.append(line)
        yield Line(self.role.id, line)

    def _who(self) -> str:
        return {"interviewer": "the interviewer", "client": "the angry client", "boss": "your boss", "investor": "the investor"}.get(
            self.role.id, "the other person")

    def _transcript(self) -> str:
        lines = []
        for index, question in enumerate(self.asked):
            lines.append(f"{self.role.name}: {question}")
            if index < len(self.answers):
                lines.append(f"User: {self.answers[index].text}")
        return "\n".join(lines)

    async def _write(self) -> str:
        step = self.role.steps[min(len(self.asked), len(self.role.steps) - 1)]
        system = (
            f"You are playing a part so the user can practise. {self.role.manner} The user is the person you are talking to: address them "
            f"as 'you', and never take their side of the story as yours.\nThe situation in the user's words, where 'I' means the user and not you: \"{self.situation}\"\n"
            f"Your next line: {step}\n"
            "Stay in character. One or two short spoken sentences, under 40 words, with at most one question. React to their last answer in a "
            "few words only if it is natural. Never give feedback, never speak for the user, never use placeholders like [name], no lists, no "
            "stage directions, no name labels."
        )
        if has_devanagari(self.situation + " ".join(a.text for a in self.answers[-1:])):
            system += " Speak Hindi, in Devanagari script."
        reply = await self._ask(system, (f"So far:\n{self._transcript()}\n\nSay your next line." if self.asked else "Begin."), 110, 0.6)
        line = self._clean(reply)
        if any(_alike(line, old) for old in self.asked):  # the 4B model likes to repeat its last question
            system += f" You already said: \"{self.asked[-1]}\" Say something different that deals with their last answer."
            line = self._clean(await self._ask(system, f"They just said: {self.answers[-1].text if self.answers else ''}", 110, 0.9))
            if any(_alike(line, old) for old in self.asked):
                line = "Okay. And what makes you sure that will work?"
        return line or "Go on."

    def _clean(self, reply: str) -> str:
        line = re.sub(rf"^\W*{re.escape(self.role.name)}\s*:\s*", "", reply.strip(), flags=re.I)
        line = re.sub(r"\[[^\]]*\]", "", clean_line(line, 3))
        return re.sub(r"\s+([,.!?])", r"\1", line).strip()

    async def _feedback(self) -> str:
        system = (
            f"You are a speaking coach. The user just rehearsed with {self._who()}. Situation: {self.situation}\n"
            "Give spoken feedback on WHAT they said, straight to them as 'you', in four short sentences: their best moment, "
            "quoting a few of their own words; their weakest answer and why; one better sentence they could have said, starting "
            "'You could say'; and one thing to prepare before next time. Their pace and filler words were already covered, so do "
            "not mention them. Honest and kind, no flattery, no lists. Use only facts and numbers they gave; where a fact is "
            "missing, tell them which one to find, and never make one up."
        )
        known = set(_NUMBER.findall(self.situation + " " + self._transcript()))
        reply = clean_line(await self._ask(system, self._transcript(), 260, 0.3), 6)
        if made_up := [n for n in _NUMBER.findall(reply) if n not in known]:
            system += f" You just made up these figures: {', '.join(made_up)}. Write it again without any figure they did not give."
            reply = clean_line(await self._ask(system, self._transcript(), 260, 0.2), 6)
            reply = " ".join(s for s in re.split(r"(?<=[.!?”\"])\s+(?=[A-Z“\"])", reply) if set(_NUMBER.findall(s)) <= known)
        return reply or "Want to go again?"

    async def _ask(self, system: str, user: str, max_tokens: int, temperature: float) -> str:
        try:
            return await llm.complete([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                      max_tokens=max_tokens, temperature=temperature)
        except Exception as error:
            logger.warning(f"Rehearsal line failed: {error}")
            return ""


def speech_timing(samples, rate: int = 16000) -> tuple[float, float, float]:
    """(seconds from first to last word, longest silence in between, silence after) of one int16 clip."""
    import numpy as np

    size = int(rate * 0.03)
    count = len(samples) // size
    if count < 5:
        return 0.0, 0.0, 0.0
    loudness = np.sqrt(np.mean(samples[: count * size].reshape(count, size).astype(np.float32) ** 2, axis=1))
    threshold = max(150.0, float(np.percentile(loudness, 95)) * 0.12)
    voiced = np.flatnonzero(loudness > threshold)
    if len(voiced) < 3:
        return 0.0, 0.0, 0.0
    gap = int(np.max(np.diff(voiced))) - 1 if len(voiced) > 1 else 0
    return float(voiced[-1] - voiced[0] + 1) * 0.03, gap * 0.03, float(count - 1 - voiced[-1]) * 0.03


# Whisper tidies speech up; showing it disfluent text first makes it keep the "um"s.
FILLER_PROMPT = "Um, so, uh, I was, like, you know, hmm, er, basically, um, I mean... uh, yeah."
