"""Call your past self: questions about old chats, and a call with who you were back then.

Code finds the period and picks the user's own dated words from the saved chats
(data/history). The LLM only phrases them; it is never asked to remember anything.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from loguru import logger

from astrix import llm
from astrix.bilingual import has_devanagari
from astrix.debate import Line, clean_line

SPEAKER_ID = "past"  # marks the past self's lines: telephone voice, own bubble

_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september",
           "october", "november", "december")
_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_COUNT = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
          "nine": 9, "ten": 10, "a couple of": 2, "a few": 3, "couple of": 2, "few": 3}
_AGO = re.compile(rf"\b(?:from )?({'|'.join(sorted(_COUNT, key=len, reverse=True))}|\d{{1,3}}) (day|week|month|year)s? (?:ago|back)\b", re.I)
_IN_MONTH = re.compile(rf"\b(?:in|from|of|during|back in|last) ({'|'.join(_MONTHS)})(?: (\d{{4}}))?\b", re.I)
_ON_DATE = re.compile(
    rf"\b(?:on |from )?(?:the )?(?:(\d{{1,2}})(?:st|nd|rd|th)?(?: of)? ({'|'.join(_MONTHS)})|({'|'.join(_MONTHS)}) (\d{{1,2}})(?:st|nd|rd|th)?)\b", re.I)
_ON_DAY = re.compile(rf"\b(?:on|last|from) (?:last )?({'|'.join(_WEEKDAYS)})\b", re.I)
_NAMED = re.compile(
    r"\b(?:from )?(yesterday|last night|today|earlier today|this week|last week|this month|last month|this year|last year)\b", re.I)

_CALL = re.compile(
    r"\b(?:call|ring|phone|dial|talk to|talk with|speak to|speak with|chat with|put me through to|connect me (?:to|with))\s+"
    r"(?:(?:my|the)\s+(?:past|old|older|younger|former|previous|earlier)\s+(?:self|me|version of (?:me|myself))|past me|old me|"
    r"(?:me|myself)\s+(?=from|back|in|last))\b", re.I)
_HANG_UP = re.compile(
    r"\b(?:hang up|end (?:the|this) call|stop (?:the|this) call|back to (?:the )?(?:present|now|today))\b"
    r"|^\W*(?:(?:ok|okay|alright|thanks|thank you|well)\b[\s,.]*)*(?:bye|goodbye|bye bye|that'?s all|stop)\b[^?]{0,30}$", re.I)

_CHANGED = re.compile(
    r"\bhow (?:has|have|did) my (?P<a>.+?)\s+(?:changed?|evolved?|shifted?)\b(?P<b>.*)$"
    r"|\b(?:have|did) i (?:ever )?(?:changed?|change) my mind(?: about| on)?\s*(?P<c>.*)$"
    r"|\bdo i still (?:feel|think) the same(?: way)?(?: about| on)?\s*(?P<d>.*)$"
    r"|\bhow (?:have|did) i changed?\b(?P<e>.*)$", re.I | re.S)
_WHEN = re.compile(
    r"\bwhen (?:did i|was it (?:that )?i|have i)\s+(?P<which>first |last )?(?:mention(?:ed)?|say|said|tell you|told you|"
    r"talk(?:ed)?|bring up|brought up|start(?:ed)?)\s*(?:you )?(?P<topic>.+)$", re.I | re.S)
_FEELING = {
    "worried": "worr|stress|anxi|nervous|scared|afraid|tense|tension|fear|pressure|overwhelm|panic|can'?t sleep|deadline|chinta|pareshan|dar ",
    "happy": "happy|excit|glad|great|proud|love|amazing|awesome|fun|won|khush|maza",
    "sad": "sad|upset|lonely|miss|cry|hurt|down|tired|exhaust|angry|annoy|frustrat|hate|udaas|gussa",
}
_FEELING_WORD = {
    "worried": "worried|stressed(?: out)?|anxious|nervous|scared|afraid|tense|worries|worrying|stressing|bothering|fears",
    "happy": "happy|excited|proud|glad|enjoying|happiest",
    "sad": "sad|upset|angry|frustrated|annoyed|unhappy|lonely|tired|down",
}
_WAS_I = re.compile(
    r"\bwhat (?:was i|were we|was|were)\s+(?:so |most |really |mostly )*(?P<verb>\w+(?:ing|ed|y|d|ous|id|us)|on my mind|my (?:\w+ )?worries|my fears)\b(?P<rest>.*)$",
    re.I | re.S)
_WHAT_DID = re.compile(
    r"\bwhat (?:did|have) (?:i|we|you and i)\s+(?:(?P<just>just)\s+)?(?:talk(?:ed)?|discuss(?:ed)?|chat(?:ted)?|say|said|tell|told|"
    r"ask(?:ed)?|think|thought|want(?:ed)?|plan(?:ned)?|feel|felt|mention(?:ed)?|do|done|promise[d]?)\b(?P<rest>.*)$", re.I | re.S)

_STOP = set("a an the my your our me you i we it is was were be been am are do did does have has had of at in on for to with and or "
            "about how that this what when which so then back time thing things stuff anything something ever before past ago old "
            "think thinking thought thoughts feel feeling feelings view views opinion opinions mind attitude idea ideas said say "
            "tell told mention mentioned mentioning us chat chats talk talked talking again really getting being made from over "
            "want wanted life general recently lately earlier first last changed since no not".split())


@dataclass
class Period:
    start: datetime | None
    end: datetime | None
    label: str  # "last month", "in October"; "" when none was named


@dataclass
class Question:
    kind: str  # call, changed, when, feeling, said
    topic: str
    period: Period
    feeling: str = ""
    which: str = ""  # first / last


def _midnight(moment: datetime) -> datetime:
    return moment.replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=None)


def _month_start(moment: datetime, months_back: int) -> datetime:
    index = moment.year * 12 + moment.month - 1 - months_back
    return _midnight(moment).replace(year=index // 12, month=index % 12 + 1, day=1)


def parse_period(text: str, now: datetime) -> tuple[Period, str]:
    """The stretch of time a question is about, and the text without it."""
    today, day = _midnight(now), timedelta(days=1)

    def found(match: re.Match, start: datetime, end: datetime) -> tuple[Period, str]:
        label = re.sub(r"^from ", "", match.group(0).strip().lower())
        for name in _MONTHS + _WEEKDAYS:
            label = re.sub(rf"\b{name}\b", name.title(), label)
        return Period(start, end, label), (text[:match.start()] + " " + text[match.end():])

    if match := _AGO.search(text):
        word, unit = match.group(1).lower(), match.group(2).lower()
        count = int(word) if word.isdigit() else _COUNT[word]
        if unit == "day":
            start = today - count * day
            return found(match, start, start + day)
        if unit == "week":
            middle = today - count * 7 * day
            return found(match, middle - 4 * day, middle + 4 * day)
        if unit == "month":
            return found(match, _month_start(now, count), _month_start(now, count - 1))
        return found(match, _month_start(now, 12 * count + 3), _month_start(now, 12 * count - 3))
    if match := _ON_DATE.search(text):
        month = _MONTHS.index((match.group(2) or match.group(3)).lower()) + 1
        try:
            start = today.replace(month=month, day=int(match.group(1) or match.group(4)))
        except ValueError:
            return Period(None, None, ""), text
        if start > today:
            start = start.replace(year=start.year - 1)
        return found(match, start, start + day)
    if match := _IN_MONTH.search(text):
        month = _MONTHS.index(match.group(1).lower()) + 1
        year = int(match.group(2)) if match.group(2) else now.year - (month > now.month)
        start = today.replace(year=year, month=month, day=1)
        return found(match, start, _month_start(start + 31 * day, 0))
    if match := _ON_DAY.search(text):
        back = (now.weekday() - _WEEKDAYS.index(match.group(1).lower())) % 7 or 7
        return found(match, today - back * day, today - (back - 1) * day)
    if match := _NAMED.search(text):
        name, week = match.group(1).lower(), today - now.weekday() * day
        spans = {
            "yesterday": (today - day, today), "last night": (today - day, today + timedelta(hours=5)),
            "today": (today, today + day), "earlier today": (today, today + day),
            "this week": (week, today + day), "last week": (week - 7 * day, week),
            "this month": (_month_start(now, 0), today + day), "last month": (_month_start(now, 1), _month_start(now, 0)),
            "this year": (today.replace(month=1, day=1), today + day),
            "last year": (today.replace(year=now.year - 1, month=1, day=1), today.replace(month=1, day=1)),
        }
        return found(match, *spans[name])
    return Period(None, None, ""), text


def _words(text: str) -> set[str]:
    """Rough word stems, so 'interviews' finds 'interview' and 'moving' finds 'move'."""
    stems = set()
    for word in re.findall(r"\w+", text.lower()):
        if word in _STOP or len(word) < 2:
            continue
        for ending in ("ing", "ed", "es", "s", "e"):
            if word.endswith(ending) and len(word) - len(ending) >= 3:
                word = word[: -len(ending)]
                break
        stems.add(word)
    return stems


def _topic(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip(" .,!?")
    text = re.sub(r"^(?:(?:about|on|of|that|to|you|towards?|regarding|with|at)\s+)+", "", text, flags=re.I)
    text = re.sub(r"(?:\s+(?:about|on|to|with|back then|before|in the past|at|in|a while ago))+$", "", text, flags=re.I)
    return text if _words(text) else ""


def parse(text: str, now: datetime) -> Question | None:
    """A question about old chats, or None. Anything without a topic or a period is left alone."""
    if match := _CALL.search(text):
        period, rest = parse_period(text[match.end():], now)
        return Question("call", "", period)
    period, rest = parse_period(text, now)
    if match := _CHANGED.search(rest):
        parts = [p for p in match.groups() if p]
        topic = _topic(" ".join(_topic(re.sub(r"^\w+\s+(?=about|on|of|towards)", "", p, flags=re.I)) for p in parts))
        return Question("changed", topic, period)
    if match := _WHEN.search(rest):
        topic = _topic(match.group("topic"))
        return Question("when", topic, period, which=(match.group("which") or "").strip().lower()) if topic else None
    if match := _WAS_I.search(rest):
        verb, topic = match.group("verb").lower(), _topic(match.group("rest"))
        feeling = next((name for name, words in _FEELING_WORD.items() if re.search(rf"\b(?:{words})\b", verb)), "")
        mine = bool(re.search(r"\bwas i\b|\bwere we\b|\bmy\b|\bme\b", match.group(0), re.I))
        past_hint = period.label or re.search(r"\b(?:back then|before|in the past|a while ago)\b", text, re.I)
        if mine and (past_hint or feeling or topic) and not re.search(r"\b(?:just|saying)\b", match.group(0), re.I):
            return Question("feeling" if feeling else "said", topic, period, feeling)
        return None
    if (match := _WHAT_DID.search(rest)) and not match.group("just"):
        topic = _topic(match.group("rest"))
        if topic or period.label:
            return Question("said", topic, period)
    return None


def is_hang_up(text: str) -> bool:
    return bool(_HANG_UP.search(text))


# ---- Finding the user's own words ----------------------------------------------------


@dataclass
class Quote:
    when: datetime
    text: str
    summary: str = ""


def quotes_from(rows: list[dict], now: datetime) -> list[Quote]:
    """Every sentence-like thing the user said, oldest first, without questions like these."""
    found = []
    for row in rows:
        try:
            when = datetime.strptime(row.get("when", ""), "%Y-%m-%d %H:%M")
        except ValueError:
            continue
        for turn in row.get("turns", []):
            text = re.sub(r"\s+", " ", str(turn.get("text", ""))).strip()
            if turn.get("act"):  # said while practising a part, not meant
                continue
            if turn.get("role") == "user" and len(text.split()) >= 3 and parse(text, now) is None:
                found.append(Quote(when, text[:220], str(row.get("summary", ""))))
    return sorted(found, key=lambda q: q.when)


def _within(quotes: list[Quote], period: Period) -> list[Quote]:
    return [q for q in quotes if (period.start is None or q.when >= period.start)
            and (period.end is None or q.when < period.end)]


def about(quotes: list[Quote], topic: str) -> list[Quote]:
    wanted = _words(topic)
    if not wanted:
        return quotes
    scored = [(len(wanted & _words(q.text)), q) for q in quotes]
    best = max((score for score, _ in scored), default=0)
    need = max(1, min(best, (len(wanted) + 1) // 2))
    return [q for score, q in scored if score >= need]


def _spread(quotes: list[Quote], limit: int) -> list[Quote]:
    """At most ``limit`` quotes, evenly over time, preferring the longer ones."""
    if len(quotes) <= limit:
        return quotes
    size = len(quotes) / limit
    return [max(quotes[int(i * size):max(int((i + 1) * size), int(i * size) + 1)], key=lambda q: len(q.text))
            for i in range(limit)]


def spoken_date(when: datetime, now: datetime) -> str:
    days = (_midnight(now) - _midnight(when)).days
    if days <= 1:
        return ("earlier today", "yesterday")[max(days, 0)]
    if days < 7:
        return f"on {when.strftime('%A')}"
    return f"on {when.day} {when.strftime('%B')}" + (f" {when.year}" if when.year != now.year else "")


def _listed(quotes: list[Quote], now: datetime) -> str:
    return "\n".join(f'- {spoken_date(q.when, now)}, the user said: "{q.text}"' for q in quotes)


_RULES = (
    " Speak to the user as 'you'. Use only these quotes: give the dates, repeat a few of their own words, and never add "
    "events, feelings or reasons that are not in them."
)


def answer_note(question: Question, quotes: list[Quote], now: datetime) -> str | None:
    """What the LLM gets to answer from; None means old chats say nothing and it may use its memory."""
    period = question.period
    label = period.label or "in your old chats"
    inside = about(_within(quotes, period), question.topic)
    topic = f" about '{question.topic}'" if question.topic else ""

    if question.kind == "when":
        if not inside:
            return f"PAST: the user never mentioned '{question.topic}' in the saved chats. Say so in one sentence."
        first, last = inside[0], inside[-1]
        chosen = [last] if question.which == "last" else [first] if first is last else [first, last]
        return (f"PAST: the user mentioned '{question.topic}' {len(inside)} time(s)."
                f" {'Most recently' if question.which == 'last' else 'First, and most recently'}:\n"
                + _listed(chosen, now) + "\nAnswer in one or two sentences." + _RULES)

    if question.kind == "changed":
        if len({q.when.date() for q in inside}) < 2:
            if not inside:
                return f"PAST: nothing is saved{topic}, so you cannot tell what changed. Say so and ask what they think now."
            return (f"PAST: the user only talked{topic} on one day, so there is nothing to compare yet:\n"
                    + _listed(_spread(inside, 3), now) + "\nSay that, quote it, and ask whether they still feel that way." + _RULES)
        half = max(1, len(inside) // 2)
        while half < len(inside) and inside[half].when.date() == inside[0].when.date():
            half += 1
        return (f"PAST: what the user said{topic} over time.\nTHEN:\n" + _listed(_spread(inside[:half], 4), now)
                + "\nLATER:\n" + _listed(_spread(inside[half:], 4), now)
                + "\nIn three or four sentences, say what they said first, what they said later, and whether that is a real "
                  "change or the same view; if it is the same, say so." + _RULES)

    if not inside:
        if not period.label:
            return None
        near = about(quotes, question.topic)
        if not near:
            return f"PAST: there are no saved chats{topic} {label}. Say so in one sentence; do not guess."
        closest = min(near, key=lambda q: abs((q.when - period.start).total_seconds()))
        return (f"PAST: there are no saved chats{topic} {label}. The closest is:\n" + _listed([closest], now)
                + "\nSay there is nothing from then, then offer this one." + _RULES)

    if question.kind == "feeling":
        pattern = re.compile(rf"\b(?:{_FEELING[question.feeling]})", re.I)
        felt = [q for q in inside if pattern.search(q.text)]
        if felt:
            note = (f"PAST: the user asks what they were {question.feeling} about {label}. Their own words:\n"
                    + _listed(_spread(felt, 5), now))
        else:
            note = (f"PAST: the user asks what they were {question.feeling} about {label}. Nothing they said clearly sounds "
                    f"{question.feeling}. Say that first, then what was on their mind instead:\n" + _listed(_spread(inside, 5), now))
        shown = felt or inside
    else:
        shown = _spread(inside, 7)
        note = f"PAST: what the user said{topic} {label}:\n" + _listed(shown, now)
    subject = question.topic or " ".join(q.text for q in shown[:3])
    newer = [q for q in about([q for q in quotes if q.when.date() > shown[-1].when.date()], subject) if q not in shown]
    if newer and period.label:
        note += "\nSINCE THEN:\n" + _listed(_spread(newer, 2), now) + "\nEnd with one sentence on how that compares."
    return note + "\nAnswer in two to four sentences." + _RULES


# ---- The call ------------------------------------------------------------------------


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?।])\s+", text) if s.strip()]


def _bare(sentence: str) -> str:
    return " ".join(re.findall(r"\w+", sentence.lower()))


@dataclass
class PastCall:
    """A call with the user's past self, who knows only what the user had said by then."""

    quotes: list[Quote]
    then: str  # "November"
    host: str  # persona id that puts the call through
    heard: list[tuple[str, str]] = field(default_factory=list)  # ("you" or "past", text)

    def user_turn(self, text: str) -> None:
        self.heard.append(("you", text.strip()))

    async def run(self) -> AsyncIterator[Line]:
        hindi = has_devanagari(self.heard[-1][1]) if self.heard else False
        if not self.heard:
            yield Line(self.host, f"Connecting you to yourself from {self.then}. Say hang up when you're done.")
        text = await self._write(hindi)
        self.heard.append(("past", text))
        yield Line(SPEAKER_ID, text)

    def _facts(self) -> list[Quote]:
        """What bears on the last question, plus a spread of everything else."""
        asked = next((text for who, text in reversed(self.heard) if who == "you"), "")
        relevant = about(self.quotes, asked)[-5:] if _words(asked) else []
        if len(relevant) == len(self.quotes) or not any(_words(asked) & _words(q.text) for q in relevant):
            relevant = []
        others = _spread([q for q in self.quotes if q not in relevant], 8)
        return sorted(relevant + others, key=lambda q: q.when)

    async def _write(self, hindi: bool) -> str:
        said = "\n".join(f'- "{q.text}"' for q in self._facts())
        system = (
            f"You are the user's past self from {self.then}, on the phone with the user of today. You are the same person, so say "
            "'I' for yourself then and 'you' for them now. Everything you know is what you said back then:\n"
            f"{said}\n"
            "Talk only about these things, in your own casual voice, staying close to those words. Adding any new detail (what "
            "you did, have, saw or made) is a lie, so never do it. You know nothing that happened later. "
            "One to three short spoken sentences, no lists."
            + ("" if self.heard else " End by asking how one of these things turned out.")
            + (" React to what they just said, and do not repeat a sentence you already said." if len(self.heard) > 2 else "")
        )
        if hindi:
            system += " Reply in Hindi, in Devanagari script."
        asked = self.heard[-1][1] if self.heard else ""
        known = [q for q in self.quotes if _words(asked) & _words(q.text)]
        for name, words in _FEELING_WORD.items():  # "what were you worried about?"
            if re.search(rf"\b(?:{words})\b", asked, re.I):
                known = [q for q in self.quotes if re.search(rf"\b(?:{_FEELING[name]})", q.text, re.I)] or known
        if known and "?" in asked:
            system += (f' Your exact words on what they just asked: "{known[-1].text}". Answer with those and add no other '
                       "reason or detail; if they ask how it went, say it hasn't happened yet for you.")
        elif asked.endswith("?"):
            system += " If what they just asked is not covered above, say you hadn't talked about that yet."
        messages = [{"role": "system", "content": system}]
        if not self.heard:
            messages.append({"role": "user", "content": "(The call connects. Say hi to your present self, and what is on your mind.)"})
        for who, text in self.heard[-8:]:
            messages.append({"role": "user" if who == "you" else "assistant", "content": text})
        try:
            reply = await llm.complete(messages, max_tokens=250 if hindi else 120, temperature=0.2)
        except Exception as error:
            logger.warning(f"The past self could not answer: {error}")
            reply = ""
        # The 4B model clings to its favourite lines: never say the same sentence twice in a call.
        before = {_bare(s) for who, text in self.heard if who == "past" for s in _sentences(text)}
        fresh = [s for s in _sentences(clean_line(reply, 3)) if _bare(s) not in before]
        return " ".join(fresh) or clean_line(reply, 1) or "Sorry, the line is bad. Say that again?"


def start_call(question: Question, quotes: list[Quote], host: str, now: datetime) -> PastCall | str:
    """A call, or a note explaining why there is nobody to call yet."""
    if not quotes:
        return ("PAST: there are no saved chats yet, so there is no past self to call. Say so warmly: after a few chats "
                "they can call who they were.")
    period = question.period
    if period.label:
        inside = _within(quotes, period)
        if not inside:
            return (f"PAST: nobody picks up: there are no saved chats {period.label}. The oldest chat is from "
                    f"{spoken_date(quotes[0].when, now).removeprefix('on ')}. Say so, and offer to call that day instead.")
        then = period.label
    else:  # the oldest chats: about the first fortnight of them
        inside = [q for q in quotes if q.when < quotes[0].when + timedelta(days=14)]
        if (_midnight(now) - _midnight(quotes[0].when)).days < 60:
            inside = [q for q in quotes if q.when.date() == quotes[0].when.date()]
        then = spoken_date(quotes[0].when, now)
    return PastCall(inside, re.sub(r"^(?:in|on|during|back in|of) ", "", then), host)


def without_replays(dialogue: list[dict], now: datetime) -> list[dict]:
    """Drop questions about old chats and their answers, so old news is not saved as new facts."""
    kept, skipping = [], False
    for message in dialogue:
        if message["role"] == "user":
            skipping = parse(message["content"], now) is not None
        if not skipping:
            kept.append(message)
    return kept


def telephone(samples, rate: int):
    """Make int16 speech sound like an old phone line (about 300 to 3000 Hz)."""
    import numpy as np

    if not len(samples):
        return samples
    spectrum = np.fft.rfft(samples.astype(np.float32))
    hertz = np.fft.rfftfreq(len(samples), 1 / rate)
    keep = np.clip((hertz - 250) / 150, 0, 1) * np.clip((3300 - hertz) / 500, 0, 1)
    out = np.fft.irfft(spectrum * keep, len(samples)) * 1.6
    out = np.tanh(out / 26000) * 26000  # a little grit, and no clipping
    return out.astype(np.int16)
