"""The Coach's abilities: focus sessions and habit streaks, worked out in code."""

from __future__ import annotations

import json
import os
import re
import threading
from datetime import date, datetime, timedelta
from pathlib import Path

from astrix.reminders import parse_duration

FOCUS_MINUTES = int(os.getenv("ASTRIX_FOCUS_MINUTES", "25"))
BREAK_MINUTES = int(os.getenv("ASTRIX_BREAK_MINUTES", "5"))
FOCUS_HABIT = "focus session"

_SYNONYMS = {
    "workout": ("workout", "work out", "worked out", "exercise", "exercised", "gym", "training"),
    "run": ("run", "ran", "running", "jog", "jogged", "jogging"),
    "meditation": ("meditation", "meditate", "meditated"),
    "reading": ("reading", "read"),
    "study": ("study", "studied", "studying"),
    "walk": ("walk", "walked", "walking"),
    "yoga": ("yoga",),
    "stretching": ("stretch", "stretched", "stretching"),
    "journaling": ("journal", "journaled", "journaling"),
    FOCUS_HABIT: ("focus", "focus session", "pomodoro", "deep work"),
}

_LOG = [
    re.compile(
        r"\b(?:log|mark|record|track|tick off|check off)\s+(?:my\s+|a\s+|an\s+|the\s+|today'?s\s+)?(.+?)"
        r"(?:\s+(?:as\s+)?(?:done|complete|completed|finished))?(?:\s+(?:for\s+)?today)?[.!]?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bi\s+(?:just\s+|already\s+)?(?:did|finished|completed|went for|went on|got in|got my)\s+"
        r"(?:my\s+|a\s+|an\s+|the\s+|today'?s\s+)?(.+?)(?:\s+today)?[.!]?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bi\s+(?:just\s+|already\s+)?(meditated|ran|jogged|worked out|exercised|studied|journaled|"
        r"stretched|walked|did yoga)\b",
        re.IGNORECASE,
    ),
]
_STREAK = re.compile(r"\bstreaks?\b", re.IGNORECASE)
_SUMMARY = re.compile(
    r"\bhow (?:am i|have i been) doing\b|\bmy habits\b|\bhabit (?:summary|report)\b|\bweekly (?:summary|review)\b",
    re.IGNORECASE,
)
_FOCUS_START = re.compile(
    r"\b(?:start|begin|let'?s do|kick off|run|set up)\b.*\b(?:focus|pomodoro|deep work|study)(?:\s+session)?\b"
    r"|^\s*(?:pomodoro|focus mode)\b",
    re.IGNORECASE,
)
_FOCUS_STOP = re.compile(r"\b(?:stop|cancel|end|quit|finish)\b.*\b(?:focus|pomodoro|break)\b", re.IGNORECASE)


def normalize_habit(text: str) -> str:
    cleaned = re.sub(r"[^\w\s']", " ", text.lower())
    cleaned = re.sub(r"\b(?:my|a|an|the|today|todays|today's|session|for|please|now)\b", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    for habit, words in _SYNONYMS.items():
        if cleaned in words or any(re.search(rf"\b{re.escape(w)}\b", cleaned) for w in words):
            return habit
    return " ".join(cleaned.split()[:3])


def parse_log(text: str, known: set[str] | frozenset[str] = frozenset()) -> str | None:
    """A habit to log. 'Log/track X' logs anything; 'I did X' only known habits."""
    if _STREAK.search(text) or _SUMMARY.search(text) or _FOCUS_START.search(text):
        return None
    for index, pattern in enumerate(_LOG):
        match = pattern.search(text.strip())
        if not match:
            continue
        habit = normalize_habit(match.group(1))
        if not habit or len(habit) < 3:
            continue
        explicit = index == 0
        if explicit or habit in _SYNONYMS or habit in known:
            return habit
    return None


def parse_streak(text: str) -> str | None:
    """'' for all habits, a habit name for one, None if not a streak question."""
    if not _STREAK.search(text):
        return None
    rest = re.sub(
        r"\b(?:what'?s|what|is|how'?s|how|long|my|the|current|streak|streaks|for|on|of|in|at|are|show|me|tell|kai|hey|doing|going)\b",
        " ", text.lower(),
    )
    rest = re.sub(r"[^\w\s]", " ", rest)
    rest = " ".join(word for word in rest.split() if len(word) > 1)
    return normalize_habit(rest) if rest else ""


def is_summary_request(text: str) -> bool:
    return bool(_SUMMARY.search(text))


def parse_focus_start(text: str) -> int | None:
    """Minutes for a new focus session, or None if this is not one."""
    if not _FOCUS_START.search(text) or _FOCUS_STOP.search(text):
        return None
    duration = parse_duration(text)
    minutes = round(duration[0].total_seconds() / 60) if duration else FOCUS_MINUTES
    return max(1, min(minutes, 180))


def is_focus_stop(text: str) -> bool:
    return bool(_FOCUS_STOP.search(text))


class HabitLog:
    """Days each habit was done: {"habits": {"workout": ["2026-12-10", ...]}}."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self.habits: dict[str, list[str]] = {}
        self.goals: list[dict] = []
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8") or "{}")
            self.habits = data.get("habits", {})
            self.goals = data.get("goals", [])

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp = self.path.with_suffix(".tmp")
            temp.write_text(json.dumps({"habits": self.habits, "goals": self.goals}, indent=2), encoding="utf-8")
            os.replace(temp, self.path)

    def log(self, habit: str, day: date) -> bool:
        """Record the habit for the day; False if it was already logged."""
        days = self.habits.setdefault(habit, [])
        stamp = day.isoformat()
        if stamp in days:
            return False
        days.append(stamp)
        days.sort()
        self.save()
        return True

    def add_goal(self, text: str, today: date) -> bool:
        if any(g["text"].lower() == text.lower() and not g.get("done") for g in self.goals):
            return False
        self.goals.append({"text": text, "set": today.isoformat(), "done": None})
        self.save()
        return True

    def complete_goal(self, said: str, today: date) -> str | None:
        """Mark the open goal sharing the most words with what was said as reached."""
        words = {w for w in re.findall(r"[a-z]+", said.lower()) if len(w) > 2} - {"goal", "reached", "achieved", "completed", "hit", "mark"}
        open_goals = [g for g in self.goals if not g.get("done")]
        if not open_goals:
            return None
        best = max(open_goals, key=lambda g: len(words & set(re.findall(r"[a-z]+", g["text"].lower()))))
        if words and not words & set(re.findall(r"[a-z]+", best["text"].lower())) and len(open_goals) > 1:
            return None
        best["done"] = today.isoformat()
        self.save()
        return best["text"]

    def streak(self, habit: str, today: date) -> int:
        """Consecutive days ending today (or yesterday, if today isn't done yet)."""
        done = {date.fromisoformat(d) for d in self.habits.get(habit, [])}
        day = today if today in done else today - timedelta(days=1)
        count = 0
        while day in done:
            count += 1
            day -= timedelta(days=1)
        return count

    def week(self, habit: str, today: date) -> list[bool]:
        done = set(self.habits.get(habit, []))
        return [(today - timedelta(days=offset)).isoformat() in done for offset in range(6, -1, -1)]

    def summary(self, today: date) -> list[dict]:
        return [
            {
                "habit": habit,
                "streak": self.streak(habit, today),
                "done_today": today.isoformat() in days,
                "this_week": sum(self.week(habit, today)),
                "week": self.week(habit, today),
            }
            for habit, days in sorted(self.habits.items())
        ]


def focus_reminder_text(minutes: int) -> str:
    return f"{minutes} minute focus session"


# ---- Workout intervals -----------------------------------------------------------

_INTERVALS = re.compile(
    r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|twelve)\s+rounds?\s+(?:of\s+)?"
    r"(\d+)\s*(?:seconds?|secs?|s)\s*(?:on|work|working)?[,\s]+(?:and\s+|with\s+)?"
    r"(\d+)\s*(?:seconds?|secs?|s)\s*(?:off|rest|break|recovery)\b",
    re.I,
)
_TABATA = re.compile(r"\btabata\b", re.I)
_INTERVAL_DEFAULT = re.compile(r"\b(?:start|begin|let'?s do)\b.*\b(?:interval|hiit|circuit)s?\b(?:\s+workout)?", re.I)
_WORKOUT_STOP = re.compile(r"\b(?:stop|cancel|end|quit|finish)\b.*\b(?:workout|intervals?|tabata|hiit|circuit)\b", re.I)
_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
          "ten": 10, "twelve": 12}


def parse_intervals(text: str) -> tuple[int, int, int] | None:
    """(rounds, seconds on, seconds off) for an interval workout request."""
    if match := _INTERVALS.search(text):
        rounds = int(match.group(1)) if match.group(1).isdigit() else _WORDS[match.group(1).lower()]
        on, off = int(match.group(2)), int(match.group(3))
        if 1 <= rounds <= 30 and 5 <= on <= 600 and 0 <= off <= 600:
            return rounds, on, off
        return None
    if _TABATA.search(text) and not _WORKOUT_STOP.search(text):
        return 8, 20, 10
    if _INTERVAL_DEFAULT.search(text) and not _WORKOUT_STOP.search(text):
        return 5, 40, 20
    return None


def interval_cues(rounds: int, on: int, off: int, lead_in: int = 5) -> list[tuple[int, str]]:
    """Seconds from now, and what to say: 'Round 1 of 4. Go!', 'Rest.', 'Workout done!'."""
    cues, t = [], lead_in
    for index in range(1, rounds + 1):
        cues.append((t, f"Round {index} of {rounds}. Go!"))
        t += on
        if index < rounds:
            cues.append((t, f"Rest. {off} seconds." if off else "Next round!"))
            t += off
    cues.append((t, f"Workout done! {rounds} rounds. Great work."))
    return cues


def is_workout_stop(text: str) -> bool:
    return bool(_WORKOUT_STOP.search(text))


# ---- Check-ins -----------------------------------------------------------------

_CHECK_IN = re.compile(r"\bcheck[\s-]?in (?:with|on) me\b(.*)$|\b(?:daily|weekly) check[\s-]?ins?\b(.*)$", re.I)


def check_in_request(text: str) -> str | None:
    """Rewrite 'check in with me every evening' as a reminder request the parser knows."""
    match = _CHECK_IN.search(text)
    if not match:
        return None
    rest = (match.group(1) or match.group(2) or "").strip(" .!?")
    if not re.search(r"\bevery|\bdaily|\bon (?:weekdays|weekends|\w+days)\b", rest, re.I):
        rest = ("every day " + rest).strip()
    if not re.search(r"\bat\s+\d|\bnoon\b|\bmorning\b|\bevening\b|\bnight\b", rest, re.I):
        rest += " at 8 pm"
    return f"remind me {rest} to check in"


# ---- Goals -----------------------------------------------------------------------

_GOAL_SET = re.compile(r"\b(?:my (?:new )?goal is(?: to)?|set (?:a |my )?goal(?: to| of)?|add (?:a )?goal(?: to)?)\s+(.+?)[.!]*$", re.I)
_GOAL_LIST = re.compile(r"\b(?:what are|what's|list|show|tell me)\b.*\bgoals?\b|\bmy goals\b|\bhow am i doing on my goals?\b", re.I)
_GOAL_DONE = re.compile(r"\bi (?:reached|achieved|completed|hit|smashed|finished)\b.*\bgoal\b|\bmark\b.*\bgoal\b.*\b(?:done|complete)\b", re.I)
_REVIEW = re.compile(r"\bweekly review\b|\bhow (?:was|did) my week\b|\breview (?:my|the) week\b|\bmy week in review\b", re.I)


def parse_goal(text: str) -> str | None:
    match = _GOAL_SET.search(text)
    if not match:
        return None
    goal = match.group(1).strip()
    return goal[:1].upper() + goal[1:] if len(goal) >= 4 else None


def is_goal_list(text: str) -> bool:
    return bool(_GOAL_LIST.search(text)) and not _GOAL_SET.search(text)


def is_goal_done(text: str) -> bool:
    return bool(_GOAL_DONE.search(text))


def is_weekly_review(text: str) -> bool:
    return bool(_REVIEW.search(text))


def related_habits(goal: str, habits: list[str]) -> list[str]:
    words = {w for w in re.findall(r"[a-z]+", goal.lower()) if len(w) > 2}
    related = []
    for habit in habits:
        synonyms = set(_SYNONYMS.get(habit, ())) | {habit}
        if any(word in words or word.rstrip("s") in words for s in synonyms for word in s.split()):
            related.append(habit)
    return related
