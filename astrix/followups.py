"""Astrix speaks first: she remembers what is coming up in your life and asks how it went.

After a chat the LLM only points at events the user mentioned ("job interview", "Friday").
Code checks that the user really said it, works out the date and picks when to ask.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from loguru import logger

from astrix import llm
from astrix.bilingual import has_devanagari
from astrix.reminders import ReminderStore, clean_speech, parse_clock, parse_duration, parse_new

DAY_START, DAY_END = 9, 21  # they never speak up first outside these hours
KEEP_DAYS = 4  # an older question ("how was the exam?") is no longer worth asking

_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_HOURS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")
_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september",
           "october", "november", "december")
_MONTH = "|".join(f"{m}|{m[:3]}" for m in _MONTHS)
_WEEKDAY_RE = re.compile(rf"\b(next |this |coming )?({'|'.join(_WEEKDAYS)})\b", re.I)
_DAY_MONTH = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH})\b|\b({_MONTH})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b", re.I)
_THE_NTH = re.compile(r"\b(?:on (?:the )?|the )(\d{1,2})(?:st|nd|rd|th)\b", re.I)
_IN_DAYS = re.compile(
    r"\bin (a couple of|a few|an|a|one|two|three|four|five|six|seven|ten|\d{1,2}) (day|week)s?\b", re.I)
_COUNT = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "ten": 10,
          "a couple of": 2, "a few": 3}
_TIME_HINT = re.compile(
    r"\b(?:the )?day after tomorrow\b|\b(?:today|tonight|tomorrow|this (?:morning|afternoon|evening|weekend|week)|"
    r"next week|(?:on |over )?the weekend|in an? hour|in \w+ (?:minutes|hours|days?|weeks?)|in the (?:morning|afternoon|evening)|at night|morning|afternoon|evening|night)\b",
    re.I)
_IN_A_WHILE = re.compile(r"\b(?:in|after) (?:\w+ (?:and a half )?)?(?:seconds?|secs?|minutes?|mins?|hours?|hrs?)\b", re.I)
_PARTS = {"morning": 9, "afternoon": 14, "evening": 18, "tonight": 20, "night": 20}
_HABITUAL = re.compile(r"\b(?:every|each|usually|always|daily|weekly|mondays|tuesdays|wednesdays|thursdays|"
                       r"fridays|saturdays|sundays)\b", re.I)
_PAST = re.compile(r"\b(?:yesterday|last (?:night|week|month|year|\w+day)|ago)\b", re.I)
# "kal" is both yesterday and tomorrow; the verb tells which.
_HINDI_PAST = re.compile(r"\b(?:tha|thi|the|gaya|gayi|hua|hui)\b|(?:था|थी|थे|गया|गयी|गई|हुआ|हुई)(?!\w)", re.I)
_HINDI_DAYS = [(re.compile(r"\b(?:parso|parson|parsun)\b|परसों", re.I), 2), (re.compile(r"\bkal\b|कल(?!\w)", re.I), 1),
               (re.compile(r"\baaj\b|आज(?!\w)", re.I), 0)]
# Whose event it is: "India plays tomorrow" is not the user's, "my mom's surgery" is.
_MINE = re.compile(r"\b(?:i|i'm|i've|i'll|my|we|we're|we've|we'll|our|me|us|mera|meri|mere|main|mai|mujhe|hum|hamara|hamari)\b"
                   r"|मेरा|मेरी|मेरे|मैं|मुझे|हम", re.I)
_HINDI_TIME = re.compile(r"\b(?:kal|aaj|parso|parson|parsun)\b(?:\s+(?:subah|dopahar|shaam|sham|raat)\b)?", re.I)
_CLOCK_TIME = re.compile(
    rf"\bat (?:\d{{1,2}}(?:[:.]\d{{2}})?|{'|'.join(_HOURS)})\b\s*(?:am\b|pm\b|a\.m\.|p\.m\.|o'?clock\b)?", re.I)
_GRIEF = re.compile(r"\b(?:funeral|cremation|memorial|last rites|burial)\b", re.I)

_ASK_ME = re.compile(
    r"^\W*(?:(?:hey|hi|ok|okay|please|astrix|sage|kai|nova|can you|could you|will you|and)\b[\s,.]*)*"
    r"(?:ask me|check (?:in )?(?:with|on) me|follow up(?: with me)?)\b(?P<rest>.*)$", re.I | re.S)
_NOT_A_FOLLOW_UP = re.compile(
    r"\b(?:a|another|some|any) (?:riddle|question|quiz|trivia)|\bquestions\b|\banything\b|\bevery", re.I)
_STOP_ASKING = re.compile(
    r"\b(?:don'?t|do not|stop|no need to|never)\s+(?:ask(?:ing)?|check(?:ing)?|follow(?:ing)? up)"
    r"(?:\s+(?:in|on|with))*(?:\s+me)?(?:\s+(?:about|on|how))?\b\s*(?P<rest>.*)$", re.I)

PROMPT = (
    "Find upcoming one-off events that matter in the user's life or their close family's, which a caring friend would "
    "ask about afterwards: an interview, exam, deadline, trip, date, doctor's visit, a parent's surgery, a funeral, a "
    "presentation, a match they play in, moving home. "
    "Today is {today}. "
    "Skip everyday things (lunch, shopping, normal work, sleep), TV or news events, things already over, and anything "
    "without a time. Reply with JSON only: "
    '{{"events": [{{"event": "job interview at Infosys", "when": "on Friday at 3", '
    '"question": "How did your interview at Infosys go?"}}]}}. '
    "'event' is a short noun phrase in the user's own words, without the date or time. 'when' must be copied exactly from the user's words. 'question' is what you will ask the user AFTER it has "
    'happened, in under 14 words. If there are none: {{"events": []}}.'
)

# Only when needed: with it, the model mixes Hindi into English events ("big exam kal 10 baje").
HINDI_HINT = " The user speaks Hindi or Hinglish: 'kal' is tomorrow, 'parso' the day after. Write 'event' and 'question' in English."


@dataclass
class FollowUp:
    id: str
    text: str  # the event: "job interview at Infosys"
    question: str
    persona: str  # who heard about it, and so who asks
    due: str  # when to ask (ISO 8601 with timezone)
    event_at: str
    created: str
    status: str = "pending"  # pending, fired (asked aloud, no answer yet), done
    kind: str = "followup"
    repeat: str = ""
    requested: bool = False  # "ask me at 10 pm": also outside waking hours

    @property
    def due_at(self) -> datetime:
        return datetime.fromisoformat(self.due)

    @property
    def speech(self) -> str:
        return f"Hey! {self.question}"


class FollowUpStore(ReminderStore):
    """The same small JSON file handling as reminders, in a file of its own."""

    def __init__(self, path: Path):
        path = Path(path)
        super().__init__(path.with_name(path.name + ".none"))  # no rows of the parent's type
        self.path = path
        self.last_asked: FollowUp | None = None
        if path.exists():
            self.items = [FollowUp(**row) for row in json.loads(path.read_text(encoding="utf-8") or "[]")]

    def add(self, new: FollowUp) -> FollowUp:
        """Add it, or move the date if the same event was already noted."""
        for old in self.items:
            if old.status == "pending" and old.persona == new.persona and same_event(old.text, new.text):
                old.due, old.event_at, old.question = new.due, new.event_at, new.question
                self.save()
                return old
        self.items.append(new)
        self.save()
        return new

    def drop_stale(self, now: datetime) -> None:
        stale = [f for f in self.items if f.status != "done" and f.due_at < now - timedelta(days=KEEP_DAYS)]
        for item in stale:
            item.status = "done"
        if stale:
            self.save()

    def take_due(self, now: datetime) -> list[FollowUp]:
        """At most one question at a time, in waking hours, and not while one is unanswered."""
        if any(f.status == "fired" for f in self.items):
            return []
        awake = DAY_START <= now.hour < DAY_END
        due = [f for f in self.pending() if f.due_at <= now and (awake or f.requested)]
        if not due:
            return []
        due[0].status = "fired"
        self.last_asked = due[0]
        self.save()
        return due[:1]

    def open_question(self, persona: str, now: datetime, asked_only: bool = False) -> FollowUp | None:
        """The question this persona should put (or has just put) to the user; marks it done."""
        wanted = {"fired"} if asked_only else {"fired", "pending"}
        waiting = [f for f in self.items if f.persona == persona and f.due_at <= now and f.status in wanted]
        if not waiting:
            return None
        chosen = min(waiting, key=lambda f: (f.status != "fired", f.due_at))
        chosen.status = "done"
        self.last_asked = chosen
        self.save()
        return chosen

    def cancel_about(self, target: str) -> list[FollowUp]:
        words = _words(target)
        everything = not words or target.strip().lower() in {"anything", "things", "stuff", "any of that"}
        matched = [f for f in self.items if f.status != "done" and (everything or words & _words(f.text))]
        for item in matched:
            item.status = "done"
        if matched:
            self.save()
        return matched

    def forget_about(self, target: str) -> list[FollowUp]:
        return self.cancel_about(target) if _words(target) else []  # "forget it" drops nothing

    def clear(self, persona: str) -> None:
        self.items = [f for f in self.items if f.persona != persona]
        self.save()


_FILLER = set("a an the my your our of at in on for to with and about how it its is was went go goes going did do "
              "that this me i you up out user users".split())


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", text.lower()) if w not in _FILLER and len(w) > 1}


def same_event(a: str, b: str) -> bool:
    """'job interview' and 'interview at Infosys' are one event; meetings with Raj and Priya are two."""
    a_words, b_words = _words(a), _words(b)
    shared = a_words & b_words
    if not shared:
        return False
    generic = {"job", "work", "big", "final", "new"}
    return a_words <= b_words or b_words <= a_words or len(shared) >= 2 or bool(generic & (a_words ^ b_words))


def parse_when(text: str, now: datetime) -> tuple[datetime, bool] | None:
    """(when it happens, whether a time of day was given) for 'on Friday at 3', 'tomorrow', 'in two weeks'."""
    if _HABITUAL.search(text) or _PAST.search(text):
        return None
    lower = re.sub(rf"\bat ({'|'.join(_HOURS)})\b", lambda m: f"at {_HOURS.index(m.group(1)) + 1}", text.lower())
    duration = parse_duration(lower)
    if duration and re.search(r"\b(?:in|after)\b", lower[:duration[1][0][0] + 1]):
        return now + duration[0], True
    day = None
    if "day after tomorrow" in lower:
        day = now + timedelta(days=2)
    elif re.search(r"\btomorrow\b", lower):
        day = now + timedelta(days=1)
    elif re.search(r"\b(?:today|tonight|this (?:morning|afternoon|evening))\b", lower):
        day = now
    elif (hindi := next((days for pattern, days in _HINDI_DAYS if pattern.search(lower)), None)) is not None:
        if _HINDI_PAST.search(lower):
            return None
        day = now + timedelta(days=hindi)
    elif match := _IN_DAYS.search(lower):
        count = int(match.group(1)) if match.group(1).isdigit() else _COUNT[match.group(1)]
        day = now + timedelta(days=count * (7 if match.group(2) == "week" else 1))
    elif match := _DAY_MONTH.search(lower):
        number, month = int(match.group(1) or match.group(4)), (match.group(2) or match.group(3))[:3]
        day = _next_date(now, number, [m[:3] for m in _MONTHS].index(month) + 1)
    elif match := _WEEKDAY_RE.search(lower):
        ahead = (_WEEKDAYS.index(match.group(2)) - now.weekday()) % 7 or 7
        if (match.group(1) or "").strip() == "next" and now.weekday() + ahead < 7:
            ahead += 7  # "next Friday", said on a Monday, is usually the week after
        day = now + timedelta(days=ahead)
    elif re.search(r"\bweekend\b", lower):
        day = now + timedelta(days=6 - now.weekday())  # its Sunday
    elif re.search(r"\bnext week\b", lower):
        day = now + timedelta(days=11 - now.weekday())  # the Friday of it
    elif match := _THE_NTH.search(lower):
        day = _next_date(now, int(match.group(1)), None)
    clock = parse_clock(re.sub(r"\b(?:around|about|by)\s+(?=\d)", "at ", lower).replace("at at ", "at "),
                        now.replace(hour=0, minute=0, second=0), prefer_daytime=True)
    if day is None and clock is None:
        return None
    day = day or now
    if clock:
        return day.replace(hour=clock[0].hour, minute=clock[0].minute, second=0, microsecond=0), True
    part = next((hour for word, hour in _PARTS.items() if re.search(rf"\b{word}\b", lower)), None)
    return day.replace(hour=17 if part is None else part, minute=0, second=0, microsecond=0), part is not None


def _next_date(now: datetime, day: int, month: int | None) -> datetime | None:
    for offset in range(366):
        candidate = now + timedelta(days=offset)
        if candidate.day == day and (month is None or candidate.month == month):
            return candidate
    return None


def ask_time(event: datetime) -> datetime:
    """A couple of hours after it, inside waking hours."""
    due = event + timedelta(hours=2)
    if due.hour >= DAY_END or due.date() != event.date():
        due = (event + timedelta(days=1)).replace(hour=10, minute=0)
    elif due.hour < DAY_START:
        due = due.replace(hour=10, minute=0)
    return due.replace(second=0, microsecond=0)


def _without_time(text: str) -> str:
    """'exam tomorrow' -> 'exam': by the time the question is asked, "tomorrow" is wrong."""
    for pattern in (_IN_DAYS, _DAY_MONTH, _THE_NTH, _WEEKDAY_RE, _IN_A_WHILE, _TIME_HINT, _HINDI_TIME, _CLOCK_TIME):
        text = pattern.sub(" ", text)
    text = re.sub(r"\s+", " ", text).replace(" ?", "?").strip(" .,!")
    return re.sub(r"(?:\s+(?:on|in|at|by|the|this|for))+(?=\??$)", "", text)


def _question(event: str, offered: str = "") -> str:
    if _GRIEF.search(event):
        return "I've been thinking about you. How are you holding up?"
    offered = _without_time(offered.strip(' "'))
    if (offered.endswith("?") and 3 <= len(offered.split()) <= 16 and _words(offered) & _words(event)
            and re.match(r"(?:how|did|was|were)\b", offered, re.I) and re.search(r"\byour?\b", offered, re.I)
            and not re.search(r"\b(?:my|will|going to|ready)\b", offered, re.I)):
        return offered[0].upper() + offered[1:]
    event = re.sub(r"^(?:my|your|the user'?s|a|an|the)\s+", "", event.strip(), flags=re.I)
    event = re.sub(r"\bmy\b", "your", event, flags=re.I)
    return f"How did {event} go?" if re.match(r"\w+ing\b", event) and len(event.split()) > 2 else f"How did your {event} go?"


def offer(text: str, question: str, persona: str, now: datetime) -> FollowUp:
    """Something to offer right now, spoken first like any other question."""
    stamp = now.isoformat(timespec="seconds")
    return FollowUp(uuid.uuid4().hex[:8], text, question, persona, stamp, stamp, stamp)


def make(event: str, when: datetime, persona: str, now: datetime, question: str = "") -> FollowUp:
    return FollowUp(
        id=uuid.uuid4().hex[:8], text=event, question=_question(event, question), persona=persona,
        due=ask_time(when).isoformat(timespec="seconds"),
        event_at=when.isoformat(timespec="seconds"), created=now.isoformat(timespec="seconds"),
    )


def parse_request(text: str, now: datetime, persona: str) -> FollowUp | str | None:
    """'Ask me tomorrow how my presentation went' -> a follow-up; 'when' if no time was given."""
    # Pauses become full stops and "how my" gets lost: "Ask me. Play. Day went today."
    text = clean_speech(re.sub(r"(?<=[^.\d])[.!?]\s+(?=\S)", " ", text))
    match = _ASK_ME.match(text)
    if not match or _NOT_A_FOLLOW_UP.search(text):
        return None
    # "how my day went today" says what to ask about, not when to ask.
    rest = re.sub(r"\b(went|goes|was|is)\s+(?:today|tonight|this \w+)\b", r"\1", match.group("rest"), flags=re.I)
    topic = (re.search(r"\b(?:how|about)\b\s*(.+)$", rest, re.I | re.S)
             or re.search(r"\b(\w+)\s+(?:went|was|goes)\b", rest.lower()))
    if not topic:
        return None
    when = parse_when(rest, now)
    event = _without_time(re.sub(r"\b(?:went|goes|is going|did|was|were|is)\b", " ", topic.group(1), flags=re.I).strip(" ?"))
    event = re.sub(r"^\s*(?:my|the|our)\s+", "", event, flags=re.I).strip()
    if not _words(event):
        return None
    if when is None:
        return "when"
    follow_up = make(event, when[0], persona, now)
    # The time given here is when to ask, not when it happens.
    due = when[0] if when[1] else when[0].replace(hour=18)
    follow_up.due, follow_up.requested = max(due, now).isoformat(timespec="seconds"), True
    return follow_up


def is_answer(text: str) -> bool:
    """Right after "How did it go?", most replies are the answer, not something to look up."""
    return not re.search(r"\?|^\W*(?:what|who|when|where|why|which|how|can|could|is|are|do|does|tell|search|look|find|"
                         r"set|play|give|show)\b", text, re.I)


def parse_stop(text: str) -> str | None:
    """'' for 'stop asking me', 'the interview' for 'don't ask me about the interview'."""
    match = _STOP_ASKING.search(text)
    return match.group("rest").strip(" .,!?") if match else None


def worth_checking(user_lines: list[str], now: datetime) -> list[str]:
    """The user's lines that name a coming time; most chats have none and cost no LLM call."""
    return [line for line in user_lines
            if parse_when(line, now) and _MINE.search(line) and not parse_new(line, now) and not line.rstrip().endswith("?")]


def accept(reply: str, said: str, persona: str, now: datetime) -> list[FollowUp]:
    """Turn the LLM's JSON into follow-ups, dropping anything the user did not actually say."""
    match = re.search(r"\{.*\}", reply or "", re.DOTALL)
    try:
        events = json.loads(match.group(0)).get("events", []) if match else []
    except (json.JSONDecodeError, AttributeError):
        return []
    said_words, found = _words(said), []
    for row in events if isinstance(events, list) else []:
        if not isinstance(row, dict):
            continue
        event, when_text = _without_time(str(row.get("event", ""))), str(row.get("when", "")).strip()
        words = _words(event)
        # Hindi events come back in English, so only their "when" can be checked.
        unsaid = len(words & said_words) < len(words) / 2 and not has_devanagari(said)
        if not words or unsaid or len(event) > 80:
            continue
        when = _when_said(event, when_text, said, now)
        if not when:
            continue
        follow_up = make(event, when[0], persona, now, str(row.get("question", "")))
        if now < follow_up.due_at < now + timedelta(days=120):
            found.append(follow_up)
    return found[:4]


def _when_said(event: str, when_text: str, said: str, now: datetime) -> tuple[datetime, bool] | None:
    """The date from the user's own sentence about the event: the LLM rewords or translates it."""
    dated = [x for x in re.split(r"(?<!\b[ap]\.m)[.!?\n]+(?=\s|$)", said)
             if _MINE.search(x) and not _PAST.search(x) and parse_when(x, now)]
    quoted = next((x for x in dated if when_text and _flat(when_text) in _flat(x)), None)
    if quoted and (when := parse_when(when_text, now)):
        return when  # exact words, so two events in one sentence keep their own dates
    about = [x for x in dated if _words(event) & _words(x)] or (dated if has_devanagari(said) else [])
    return parse_when(about[0], now) if about else None


def same_words(question: str, said: str) -> bool:
    return _flat(question) in _flat(said)


def _flat(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


async def find_events(user_lines: list[str], persona: str, now: datetime) -> list[FollowUp]:
    if not worth_checking(user_lines, now):
        return []
    try:
        system = PROMPT.format(today=now.strftime("%A, %d %B %Y, %I:%M %p"))
        if any(pattern.search(line) for pattern, _ in _HINDI_DAYS for line in user_lines):
            system += HINDI_HINT
        reply = await llm.complete([
            {"role": "system", "content": system},
            {"role": "user", "content": "The user said:\n" + "\n".join(f"- {line}" for line in user_lines)},
        ], max_tokens=300)
    except Exception as error:
        logger.warning(f"Could not look for events to ask about: {error}")
        return []
    return accept(reply, "\n".join(user_lines), persona, now)
