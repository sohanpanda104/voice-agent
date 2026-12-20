"""Timers and reminders: understand the request in code, store them locally.

Times are worked out here, not by the LLM: small models get date arithmetic wrong.
"""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path

_NUMBER_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "twenty five": 25, "thirty": 30,
    "forty": 40, "forty five": 45, "fifty": 50, "sixty": 60, "ninety": 90,
}
_NUM = r"(\d+(?:\.\d+)?|" + "|".join(sorted(map(re.escape, _NUMBER_WORDS), key=len, reverse=True)) + r")"
_UNIT_SECONDS = {"second": 1, "sec": 1, "minute": 60, "min": 60, "hour": 3600, "hr": 3600}
_UNIT = r"(seconds?|secs?|minutes?|mins?|hours?|hrs?)"
_DURATION = re.compile(rf"\b{_NUM}[\s-]+{_UNIT}\b", re.IGNORECASE)
_HALF_HOUR = re.compile(r"\bhalf (?:an |a )?hour\b", re.IGNORECASE)
_AND_A_HALF = re.compile(rf"\b{_NUM}\s+and\s+a\s+half\s+{_UNIT}", re.IGNORECASE)
_UNIT_AND_A_HALF = re.compile(rf"\b{_NUM}\s+{_UNIT}\s+and\s+a\s+half\b", re.IGNORECASE)
_CLOCK = re.compile(
    r"\bat\s+(\d{1,2})(?:[:.](\d{2}))?\s*(a\.?m\.?|p\.?m\.?|in the morning|in the evening|at night|o'?clock)?",
    re.IGNORECASE,
)
_CLOCK_FOR = re.compile(
    r"\b(?:for|by)\s+(\d{1,2})(?:(?:[:.](\d{2}))\s*(a\.?m\.?|p\.?m\.?)?|\s*(a\.?m\.?|p\.?m\.?))",
    re.IGNORECASE,
)
_NOON_MIDNIGHT = re.compile(r"\bat\s+(noon|midday|midnight)\b", re.IGNORECASE)

_SET_TIMER = re.compile(r"\b(?:set|start|put)\b.*\btimer\b|\btimer for\b|\b\w+[\s-]+(?:second|minute|hour)\s+timer\b", re.IGNORECASE)
_SET_REMINDER = re.compile(
    r"^(?:hey\s+\w+[,.!]?\s+)?(?:please\s+)?(?:can you\s+|could you\s+)?"
    r"(?:remind me\b|(?:set|add|create|make|put)(?: up)? (?:me )?(?:a |an |the )?(?:reminder|alarm)\b|wake me(?: up)?\b)",
    re.IGNORECASE,
)
_LIST = re.compile(
    r"\b(?:what|which|any|list|show|tell me)\b.*\b(?:reminders?|timers?|alarms?)\b"
    r"|\bhow (?:much|long)\b.*\b(?:left|remaining)\b.*\btimer\b",
    re.IGNORECASE,
)
_CANCEL = re.compile(r"\b(?:cancel|delete|remove|stop|clear)\b.*\b(?:reminders?|timers?|alarms?)\b", re.IGNORECASE)


def _number(text: str) -> float:
    text = text.lower().strip()
    return float(text) if re.fullmatch(r"\d+(?:\.\d+)?", text) else float(_NUMBER_WORDS[text])


def parse_duration(text: str) -> tuple[timedelta, list[tuple[int, int]]] | None:
    """Total duration named in the text, and the character spans it came from."""
    seconds, spans = 0.0, []
    for pattern in (_AND_A_HALF, _UNIT_AND_A_HALF):
        for match in pattern.finditer(text):
            unit = match.group(2).lower().rstrip("s")
            seconds += (_number(match.group(1)) + 0.5) * _UNIT_SECONDS[unit]
            spans.append(match.span())
    for match in _HALF_HOUR.finditer(text):
        if not any(a <= match.start() < b for a, b in spans):
            seconds += 1800
            spans.append(match.span())
    for match in _DURATION.finditer(text):
        if any(a <= match.start() < b for a, b in spans):
            continue
        unit = match.group(2).lower().rstrip("s")
        seconds += _number(match.group(1)) * _UNIT_SECONDS[unit]
        spans.append(match.span())
    return (timedelta(seconds=seconds), spans) if seconds > 0 else None


def parse_clock(text: str, now: datetime, prefer_daytime: bool = False) -> tuple[datetime, tuple[int, int]] | None:
    """The next time matching 'at 6 pm', 'at 18:30', 'tomorrow at 9', 'at noon'."""
    tomorrow = re.search(r"\btomorrow\b", text, re.IGNORECASE) is not None
    special = _NOON_MIDNIGHT.search(text)
    if special:
        hour, minute, span = (0 if special.group(1).lower() == "midnight" else 12), 0, special.span()
        candidates = [(hour, minute)]
    else:
        match = _CLOCK.search(text)
        if match:
            hour, minute, suffix = int(match.group(1)), int(match.group(2) or 0), match.group(3)
        else:
            match = _CLOCK_FOR.search(text)
            if not match:
                return None
            hour, minute = int(match.group(1)), int(match.group(2) or 0)
            suffix = match.group(3) or match.group(4)
        if hour > 23 or minute > 59:
            return None
        span = match.span()
        suffix = (suffix or "").lower().replace(".", "")
        if suffix in {"pm", "in the evening", "at night"} and hour < 12:
            candidates = [(hour + 12, minute)]
        elif suffix in {"am", "in the morning"}:
            candidates = [(0 if hour == 12 else hour, minute)]
        elif hour >= 13 or hour == 0:
            candidates = [(hour, minute)]
        else:  # "at 6": whichever of 6 am / 6 pm comes next
            candidates = [(hour % 12, minute), (hour % 12 + 12, minute)]
    base = now + timedelta(days=1) if tomorrow else now
    options = []
    for h, m in candidates:
        due = base.replace(hour=h, minute=m, second=0, microsecond=0)
        if not tomorrow and due <= now:
            due += timedelta(days=1)
        options.append(due)
    if prefer_daytime and len(options) > 1:
        daytime = [d for d in options if 7 <= d.hour <= 21]
        if len(daytime) == 1:  # "every weekend at 11" means 11 am, not 11 pm
            return daytime[0], span
    return min(options), span


@dataclass
class Reminder:
    id: str
    text: str
    kind: str  # "timer" or "reminder"
    due: str  # ISO 8601 with timezone
    created: str
    status: str = "pending"  # pending, fired, done, missed
    # "", "daily", "weekdays", "weekends", "weekly:<0-6 Mon-Sun>" or "every:<seconds>"
    repeat: str = ""

    @property
    def due_at(self) -> datetime:
        return datetime.fromisoformat(self.due)


def _label(text: str, spans: list[tuple[int, int]]) -> str:
    for start, end in sorted(spans, reverse=True):
        before = re.sub(r"\b(?:in|for|after|within)\s*$", "", text[:start], flags=re.IGNORECASE)
        text = before + " " + text[end:]
    text = re.sub(
        r"^(?:hey\s+\w+[,.!]?\s+)?(?:please\s+)?(?:can you\s+|could you\s+)?"
        r"(?:remind me|(?:set|add|create|make|put)(?: up)? (?:me )?(?:a |an |the )?(?:reminder|alarm)|wake me(?: up)?)\s*",
        "", text.strip(), flags=re.IGNORECASE,
    )
    text = re.sub(r"\b(?:tomorrow|today|tonight|from now|please)\b", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"^\s*(?:to|that|about)\b\s*", "", re.sub(r"\s+", " ", text).strip(), flags=re.IGNORECASE)
    text = re.sub(r"\s+(?:to|and|for)\s*$", "", text, flags=re.IGNORECASE)
    return text.strip(" .,!?")


_WEEKDAY_NAMES = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_DEFAULT_TIMES = {"morning": (8, 0), "afternoon": (14, 0), "evening": (19, 0), "night": (22, 0)}
_EVERY_INTERVAL = re.compile(rf"\bevery\s+(?:{_NUM}\s+)?(minutes?|mins?|hours?|hrs?)\b", re.IGNORECASE)
_EVERY = re.compile(
    r"\b(?:every\s*day|everyday|daily|each day|every\s+(morning|afternoon|evening|night)|"
    r"(?:every|on)\s+weekdays?|every\s+weekends?|on\s+weekends|"
    r"(?:every|each)\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)s?|"
    r"on\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)s)\b",
    re.IGNORECASE,
)


def parse_repeat(text: str) -> tuple[str, tuple[int, int] | None, list[tuple[int, int]]] | None:
    """(repeat rule, default (hour, minute) if the rule implies one, spans to drop from the label)."""
    if match := _EVERY_INTERVAL.search(text):
        count = _number(match.group(1)) if match.group(1) else 1
        unit = match.group(2).lower().rstrip("s")
        return f"every:{int(count * _UNIT_SECONDS[unit])}", None, [match.span()]
    match = _EVERY.search(text)
    if not match:
        return None
    phrase = match.group(0).lower()
    part, weekday = match.group(1), match.group(2) or match.group(3)
    if weekday:
        return f"weekly:{_WEEKDAY_NAMES.index(weekday.lower())}", None, [match.span()]
    if "weekday" in phrase:
        return "weekdays", None, [match.span()]
    if "weekend" in phrase:
        return "weekends", None, [match.span()]
    return "daily", (_DEFAULT_TIMES[part.lower()] if part else None), [match.span()]


def _matches(rule: str, day) -> bool:
    if rule == "weekdays":
        return day.weekday() < 5
    if rule == "weekends":
        return day.weekday() >= 5
    if rule.startswith("weekly:"):
        return day.weekday() == int(rule.split(":")[1])
    return True  # daily


def next_due(rule: str, due: datetime, after: datetime) -> datetime:
    """The first occurrence of a repeating reminder strictly after ``after``."""
    if rule.startswith("every:"):
        step = timedelta(seconds=int(rule.split(":")[1]))
        nxt = due
        while nxt <= after:
            nxt += step
        return nxt
    nxt = due
    while nxt <= after or not _matches(rule, nxt):
        nxt += timedelta(days=1)
    return nxt


def describe_repeat(rule: str) -> str:
    if not rule:
        return ""
    if rule.startswith("every:"):
        spoken = speak_delta(timedelta(seconds=int(rule.split(":")[1])))
        return "every " + re.sub(r"^1 (hour|minute|second)$", r"\1", spoken)
    if rule.startswith("weekly:"):
        return "every " + _WEEKDAY_NAMES[int(rule.split(":")[1])].title()
    return {"daily": "every day", "weekdays": "every weekday", "weekends": "every weekend"}[rule]


# People say "in like the next 15 minutes", and correct themselves: "... sorry, 15 seconds".
_FILLERS_IN_TIME = re.compile(
    rf"\b(in|for|after|within|at|by)\s+(?:(?:like|about|around|maybe|approximately|just|say|uh|um|the|next|another)\b[\s,]*)+(?={_NUM}\b|half\b)",
    re.IGNORECASE)
_SORRY = r"\b(?:sorry|oops|no wait|no|wait|i mean|i meant|actually|rather|make (?:it|that)|change (?:it|that) to)\b"
_CORRECTED = re.compile(rf"{_NUM}[\s-]+{_UNIT}\b[\s,.!?]*(?:{_SORRY}[\s,.!?]*)+(?:in |for |after )?(?={_NUM}[\s-]+{_UNIT}\b)", re.IGNORECASE)
_IS_CORRECTION = re.compile(rf"^\W*(?:(?:oh|uh|um|and|ok|okay)\b[\s,.]*)*{_SORRY}", re.IGNORECASE)


def clean_speech(text: str) -> str:
    """Spoken time phrases without the fillers and the corrected-away part."""
    text = _CORRECTED.sub("", text)
    return _FILLERS_IN_TIME.sub(r"\1 ", text)


def new_time(text: str, now: datetime) -> datetime | None:
    """The time in a short reply or correction: 'in 15 minutes', 'sorry, 15 seconds', 'at 6'."""
    text = clean_speech(text)
    if len(text.split()) > 10:
        return None
    if duration := parse_duration(text):
        return now + duration[0]
    clock = parse_clock(text, now)
    return clock[0] if clock else None


def is_correction(text: str) -> bool:
    return bool(_IS_CORRECTION.search(text))


def parse_new(text: str, now: datetime) -> Reminder | None:
    """A timer or reminder request, or None if the text is not one."""
    # Pauses become full stops: "Add a reminder. Wake me up in a minute." Start at the last command.
    sentences = [s for s in re.split(r"(?<=[^.\d][.!?])\s+", text.strip()) if s]
    starts = [i for i, s in enumerate(sentences) if _SET_TIMER.search(s) or _SET_REMINDER.search(s)]
    if len(sentences) > 1 and starts:
        text = " ".join(s.rstrip(" .!?") for s in sentences[starts[-1]:])
    text = clean_speech(text)
    is_timer = bool(_SET_TIMER.search(text))
    if not is_timer and not _SET_REMINDER.search(text):
        return None
    created = now.isoformat(timespec="seconds")
    repeat = None if is_timer else parse_repeat(text)
    if repeat:
        rule, default_time, repeat_spans = repeat
        if rule.startswith("every:"):
            due, spans = now + timedelta(seconds=int(rule.split(":")[1])), []
        else:
            clock = parse_clock(text, now, prefer_daytime=True)
            if clock:
                due, spans = clock[0], [clock[1]]
            elif default_time:
                due, spans = now.replace(hour=default_time[0], minute=default_time[1], second=0, microsecond=0), []
            else:
                return Reminder("", "", "reminder", "", created, "unclear", rule)
            due = next_due(rule, due - timedelta(days=1), now)
        label = _label(text, spans + repeat_spans)
        return Reminder(
            id=uuid.uuid4().hex[:8], text=label or "Reminder", kind="reminder",
            due=due.isoformat(timespec="seconds"), created=created, repeat=rule,
        )
    duration = parse_duration(text)
    if duration:
        due, spans = now + duration[0], duration[1]
    else:
        clock = parse_clock(text, now)
        if not clock:
            return Reminder("", "", "timer" if is_timer else "reminder", "", created, "unclear")
        due, spans = clock[0], [clock[1]]
    label = _label(text, spans)
    if is_timer:
        label = re.sub(r"\b(?:set|start|put)\b|\b(?:a|an|the)\b|\btimer\b", " ", label, flags=re.IGNORECASE)
        label = re.sub(r"\s+", " ", label).strip(" .,!?")
    if re.search(r"\bwake me(?: up)?\b", text, re.IGNORECASE) and not label:
        label = "wake up"
    return Reminder(
        id=uuid.uuid4().hex[:8],
        text=label or ("Timer" if is_timer else "Reminder"),
        kind="timer" if is_timer else "reminder",
        due=due.isoformat(timespec="seconds"),
        created=created,
    )


def is_list_request(text: str) -> bool:
    if not _LIST.search(text):
        return False
    has_time = parse_duration(text) or _CLOCK.search(text) or _NOON_MIDNIGHT.search(text)
    return not has_time


def cancel_target(text: str) -> str | None:
    """What to cancel ('*' for all, '' for the only/most recent one), or None."""
    if not _CANCEL.search(text):
        return None
    if re.search(r"\b(?:all|everything)\b|\bevery (?:reminders?|timers?|alarms?|one)\b", text, re.IGNORECASE):
        return "*"
    target = re.sub(
        r"\b(?:cancel|delete|remove|stop|clear|my|the|a|an|all|reminders?|timers?|alarms?|for|about|to|please|that|"
        r"every|daily|day|morning|evening|night|weekdays?|weekends?|recurring|repeating)\b",
        " ", text, flags=re.IGNORECASE,
    )
    target = re.sub(r"^(?:hey\s+\w+[,.!]?\s+)", "", target.strip(), flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", target).strip(" .,!?")


def speak_delta(delta: timedelta) -> str:
    seconds = max(0, int(delta.total_seconds()))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    parts = []
    if hours:
        parts.append(f"{hours} hour{'s' if hours != 1 else ''}")
    if minutes:
        parts.append(f"{minutes} minute{'s' if minutes != 1 else ''}")
    if secs and not hours:
        parts.append(f"{secs} second{'s' if secs != 1 else ''}")
    return " and ".join(parts) if parts else "less than a second"


def speak_time(due: datetime, now: datetime) -> str:
    clock = due.strftime("%I:%M %p").lstrip("0").replace(":00 ", " ")
    if due.date() == now.date():
        return f"{clock} today"
    if due.date() == (now + timedelta(days=1)).date():
        return f"{clock} tomorrow"
    return f"{clock} on {due.strftime('%A, %d %B')}"


class ReminderStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self.items: list[Reminder] = []
        if self.path.exists():
            raw = json.loads(self.path.read_text(encoding="utf-8") or "[]")
            self.items = [Reminder(**row) for row in raw]

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp = self.path.with_suffix(".tmp")
            temp.write_text(json.dumps([asdict(r) for r in self.items], indent=2), encoding="utf-8")
            os.replace(temp, self.path)

    def add(self, reminder: Reminder) -> None:
        self.items.append(reminder)
        self.save()

    def pending(self) -> list[Reminder]:
        return sorted((r for r in self.items if r.status == "pending"), key=lambda r: r.due_at)

    def cancel(self, target: str) -> list[Reminder]:
        pending = self.pending()
        if not pending:
            return []
        if target == "*":
            matched = pending
        elif target:
            words = {w for w in re.findall(r"\w+", target.lower()) if len(w) > 2}
            matched = [r for r in pending if words & set(re.findall(r"\w+", r.text.lower()))]
            if not matched and re.search(r"\btimer", target, re.IGNORECASE):
                matched = [r for r in pending if r.kind == "timer"]
        else:
            matched = pending if len(pending) == 1 else [max(pending, key=lambda r: r.created)]
        for reminder in matched:
            reminder.status = "done"
        self.save()
        return matched

    def take_due(self, now: datetime) -> list[Reminder]:
        """Mark everything that is due as fired and return it."""
        due = [r for r in self.items if r.status == "pending" and r.due_at <= now]
        for reminder in due:
            reminder.status = "fired"
        if due:
            self.save()
        return due

    def mark_missed_on_start(self, now: datetime, grace: timedelta = timedelta(minutes=1)) -> None:
        """Reminders that came due while Astrix was off are shown as missed.

        A repeating one is shown missed once, and its series carries on from now.
        """
        changed = False
        for reminder in list(self.items):
            if reminder.status == "pending" and reminder.due_at < now - grace:
                reminder.status = "missed"
                changed = True
                if reminder.repeat:
                    self.items.append(self.follow_on(reminder, now))
        if changed:
            self.save()

    def follow_on(self, reminder: Reminder, after: datetime) -> Reminder:
        """The next occurrence of a repeating reminder (not yet added to the store)."""
        return Reminder(
            id=uuid.uuid4().hex[:8], text=reminder.text, kind=reminder.kind,
            due=next_due(reminder.repeat, reminder.due_at, after).isoformat(timespec="seconds"),
            created=reminder.created, repeat=reminder.repeat,
        )

    def acknowledge(self, reminder_id: str) -> bool:
        for reminder in self.items:
            if reminder.id == reminder_id and reminder.status in {"fired", "missed"}:
                reminder.status = "done"
                self.save()
                return True
        return False

    def prune(self, keep_done: int = 50) -> None:
        done = [r for r in self.items if r.status == "done"]
        if len(done) > keep_done:
            drop = {r.id for r in sorted(done, key=lambda r: r.due_at)[:-keep_done]}
            self.items = [r for r in self.items if r.id not in drop]
            self.save()
