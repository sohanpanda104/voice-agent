"""Exact answers small models get wrong: time and dates, arithmetic, unit conversion."""

from __future__ import annotations

import ast
import math
import operator
import re
from datetime import date, datetime, timedelta

from astrix.reminders import _NUMBER_WORDS

# ---- Time and dates ---------------------------------------------------------------

_TIME_Q = re.compile(r"\bwhat(?:'s| is)?\s+(?:the\s+)?time\b|\bwhat time is it\b|\btime (?:is it )?(?:right )?now\b", re.I)
_DATE_Q = re.compile(
    r"\bwhat(?:'s| is)?\s+(?:the\s+|today'?s\s+)?(?:date|day)\b(?!\s+(?:after|before))|\bwhich day is (?:it|today)\b|\bwhat day is it\b",
    re.I,
)
_MONTHS = {m: i for i, m in enumerate(
    "january february march april may june july august september october november december".split(), 1)}
_MONTHS.update({m[:3]: i for m, i in list(_MONTHS.items())})
_MONTHS["sept"] = 9
_WEEKDAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
_HOLIDAYS = {"christmas": (12, 25), "new year": (1, 1), "new year's": (1, 1), "valentine's day": (2, 14),
             "independence day": (8, 15), "republic day": (1, 26), "gandhi jayanti": (10, 2)}
_DAYS_UNTIL = re.compile(r"\bhow many (?:days|weeks)\s+(?:until|till|to|before|left (?:until|till|for))\s+(.+?)[?.!]*$", re.I)
_DAY_OF = re.compile(r"\bwhat day (?:is|was|will be|does)\s+(.+?)(?:\s+fall on| be)?[?.!]*$", re.I)
_DATE_IN = re.compile(r"\bwhat(?:'s| is| will be)?\s+the date\s+(?:in|after)\s+(\w+)\s+(days?|weeks?)\b", re.I)


def parse_date(text: str, today: date) -> date | None:
    """'4 March', 'March 4th', '25/12', 'Christmas', 'next Friday', 'tomorrow' (next occurrence)."""
    t = text.lower().strip(" ?.!")
    if t in {"today"}:
        return today
    if t == "tomorrow":
        return today + timedelta(days=1)
    for name, (month, day) in _HOLIDAYS.items():
        if name in t:
            return _next(today, month, day)
    for index, weekday in enumerate(_WEEKDAYS):
        if re.search(rf"\b(?:next\s+|this\s+)?{weekday}\b", t):
            ahead = (index - today.weekday()) % 7 or 7
            return today + timedelta(days=ahead)
    month_names = "|".join(sorted(_MONTHS, key=len, reverse=True))
    match = re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({month_names})\b(?:\s+(\d{{4}}))?", t) or \
        re.search(rf"\b({month_names})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s+(\d{{4}}))?", t)
    if match:
        a, b, year = match.groups()
        day, month = (int(a), _MONTHS[b]) if a.isdigit() else (int(b), _MONTHS[a])
        try:
            return date(int(year), month, day) if year else _next(today, month, day)
        except ValueError:
            return None
    match = re.search(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b", t)  # Indian order: day/month
    if match:
        day, month, year = int(match.group(1)), int(match.group(2)), match.group(3)
        try:
            if year:
                return date(int(year) + (2000 if len(year) == 2 else 0), month, day)
            return _next(today, month, day)
        except ValueError:
            return None
    return None


def _next(today: date, month: int, day: int) -> date:
    candidate = date(today.year, month, day)
    return candidate if candidate >= today else date(today.year + 1, month, day)


_CITY_ZONES = {
    "london": "Europe/London", "uk": "Europe/London", "england": "Europe/London", "paris": "Europe/Paris",
    "berlin": "Europe/Berlin", "germany": "Europe/Berlin", "dubai": "Asia/Dubai", "singapore": "Asia/Singapore",
    "tokyo": "Asia/Tokyo", "japan": "Asia/Tokyo", "hong kong": "Asia/Hong_Kong", "china": "Asia/Shanghai",
    "beijing": "Asia/Shanghai", "sydney": "Australia/Sydney", "australia": "Australia/Sydney",
    "new york": "America/New_York", "toronto": "America/Toronto", "chicago": "America/Chicago",
    "los angeles": "America/Los_Angeles", "san francisco": "America/Los_Angeles", "california": "America/Los_Angeles",
    "india": "Asia/Kolkata", "delhi": "Asia/Kolkata", "mumbai": "Asia/Kolkata", "bangalore": "Asia/Kolkata",
    "bengaluru": "Asia/Kolkata", "kathmandu": "Asia/Kathmandu", "nepal": "Asia/Kathmandu",
}


def _clock(moment: datetime) -> str:
    return moment.strftime("%I:%M %p").lstrip("0")


def answer_time_and_date(text: str, now: datetime) -> str | None:
    today = now.date()
    if _TIME_Q.search(text):
        place = re.search(r"\b(?:in|at)\s+([a-z][a-z ]+?)\s*(?:right now|now)?[?.!]*$", text, re.I)
        if place:
            zone = _CITY_ZONES.get(place.group(1).strip().lower())
            if not zone:
                return None  # unknown place: leave it to the LLM or web search
            from zoneinfo import ZoneInfo

            there = now.astimezone(ZoneInfo(zone))
            return f"In {place.group(1).strip().title()} it is {_clock(there)} on {there.strftime('%A, %d %B')}."
        return f"It is {_clock(now)} on {now.strftime('%A, %d %B %Y')}."
    if match := _DATE_IN.search(text):
        try:
            count = int(match.group(1))
        except ValueError:
            count = _NUMBER_WORDS.get(match.group(1).lower())
        if count:
            days = count * (7 if match.group(2).lower().startswith("week") else 1)
            target = today + timedelta(days=days)
            return f"In {days} days it will be {target.strftime('%A, %d %B %Y')}."
    if match := _DAYS_UNTIL.search(text):
        target = parse_date(match.group(1), today)
        if target:
            days = (target - today).days
            weeks, rest = divmod(days, 7)
            return (f"{target.strftime('%A, %d %B %Y')} is {days} days away"
                    + (f" ({weeks} weeks" + (f" and {rest} days" if rest else "") + ")." if weeks else "."))
    if match := _DAY_OF.search(text):
        target = parse_date(match.group(1), today)
        if target and target != today:
            return f"{target.strftime('%d %B %Y')} is a {target.strftime('%A')}."
    if _DATE_Q.search(text):
        return f"Today is {now.strftime('%A, %d %B %Y')}."
    return None


# ---- Arithmetic ---------------------------------------------------------------------

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv,
        ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"sqrt": math.sqrt}
_WORD_OPS = [
    (r"\bmultiplied by\b|\btimes\b|\binto\b|×|\bx\b", "*"), (r"\bdivided by\b|\bover\b|÷", "/"),
    (r"\bplus\b|\badded to\b", "+"), (r"\bminus\b|\bless\b", "-"),
    (r"\bto the power of\b|\braised to\b", "**"), (r"\bsquared\b", "**2"), (r"\bcubed\b", "**3"),
    (r"\bsquare root of\b|\bsqrt of\b|\broot of\b", "sqrt "), (r"\bmod\b", "%"),
]
_MATH_Q = re.compile(
    r"\b(?:what(?:'s| is)|calculate|compute|how much is|work out|solve)\b|[\d)]\s*[-+*/x×÷^%]\s*[\d(]|\bpercent\b|%\s+of\b",
    re.I,
)


def _safe_eval(expression: str) -> float:
    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent too large")
            return _OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and len(node.args) == 1:
            return _FUNCS[node.func.id](walk(node.args[0]))
        raise ValueError("unsupported")
    return walk(ast.parse(expression, mode="eval"))


def _words_to_numbers(text: str) -> str:
    words = sorted(_NUMBER_WORDS, key=len, reverse=True)
    for word in words:
        if word in {"a", "an"}:
            continue
        text = re.sub(rf"\b{re.escape(word)}\b", str(_NUMBER_WORDS[word]), text, flags=re.I)
    text = re.sub(r"(\d+)\s+hundred\b", lambda m: str(int(m.group(1)) * 100), text)
    text = re.sub(r"(\d+)\s+thousand\b", lambda m: str(int(m.group(1)) * 1000), text)
    text = re.sub(r"(\d+(?:\.\d+)?)\s+lakhs?\b", lambda m: _fmt(float(m.group(1)) * 100000).replace(",", ""), text)
    text = re.sub(r"(\d+(?:\.\d+)?)\s+crores?\b", lambda m: _fmt(float(m.group(1)) * 10000000).replace(",", ""), text)
    return text


def answer_math(text: str) -> str | None:
    if not _MATH_Q.search(text) or not re.search(r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten)\b", text, re.I):
        return None
    t = _words_to_numbers(text.lower())
    t = re.sub(r"(?<=\d),(?=\d{2,3}\b)", "", t)  # 2,450 -> 2450 (also Indian 1,00,000)
    t = re.sub(r"(?<=\d),(?=\d)", "", t)
    # "18 percent of 2450" / "18% of 2450"
    percent = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent|per cent)\s+of\s+(\d+(?:\.\d+)?)", t)
    if percent:
        a, b = float(percent.group(1)), float(percent.group(2))
        return f"{_fmt(a)}% of {_fmt(b)} is {_fmt(a * b / 100)}."
    for pattern, symbol in _WORD_OPS:
        t = re.sub(pattern, f" {symbol} ", t)
    t = t.replace("^", "**")
    t = re.sub(r"sqrt\s+(\d+(?:\.\d+)?)", r"sqrt(\1)", t)
    candidates = re.findall(r"[\d.\s+\-*/%()]*\d[\d.\s+\-*/%()]*|sqrt\(\d+(?:\.\d+)?\)[\d.\s+\-*/%()]*", t)
    expression = max((c.strip() for c in candidates), key=len, default="")
    if not re.search(r"[-+*/%]|sqrt", expression):
        return None
    try:
        value = _safe_eval(expression)
    except Exception:
        return None
    shown = " ".join(expression.split()).replace("**", "^").replace("*", "×").replace("/", "÷")
    return f"{shown} = {_fmt(value)}."


def _fmt(value: float) -> str:
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, int):
        return f"{value:,}"
    return f"{value:,.4f}".rstrip("0").rstrip(".")


# ---- Units --------------------------------------------------------------------------

_UNITS = {  # unit -> (dimension, factor to the base unit)
    "mm": ("length", 0.001), "millimetre": ("length", 0.001), "millimeter": ("length", 0.001),
    "cm": ("length", 0.01), "centimetre": ("length", 0.01), "centimeter": ("length", 0.01),
    "m": ("length", 1), "metre": ("length", 1), "meter": ("length", 1),
    "km": ("length", 1000), "kilometre": ("length", 1000), "kilometer": ("length", 1000),
    "inch": ("length", 0.0254), "in": ("length", 0.0254), "foot": ("length", 0.3048), "feet": ("length", 0.3048),
    "ft": ("length", 0.3048), "yard": ("length", 0.9144), "mile": ("length", 1609.344),
    "mg": ("mass", 0.001), "g": ("mass", 1), "gram": ("mass", 1), "kg": ("mass", 1000), "kilo": ("mass", 1000),
    "kilogram": ("mass", 1000), "pound": ("mass", 453.592), "lb": ("mass", 453.592), "lbs": ("mass", 453.592),
    "ounce": ("mass", 28.3495), "oz": ("mass", 28.3495), "tonne": ("mass", 1_000_000), "ton": ("mass", 1_000_000),
    "ml": ("volume", 0.001), "millilitre": ("volume", 0.001), "milliliter": ("volume", 0.001),
    "l": ("volume", 1), "litre": ("volume", 1), "liter": ("volume", 1), "cup": ("volume", 0.24),
    "gallon": ("volume", 3.78541), "teaspoon": ("volume", 0.004929), "tablespoon": ("volume", 0.014787),
    "kmh": ("speed", 1 / 3.6), "kph": ("speed", 1 / 3.6), "mph": ("speed", 0.44704), "m/s": ("speed", 1),
    "celsius": ("temp", None), "c": ("temp", None), "fahrenheit": ("temp", None), "f": ("temp", None),
    "kelvin": ("temp", None), "k": ("temp", None),
}
_UNIT_RE = "|".join(sorted((re.escape(u) for u in _UNITS), key=len, reverse=True))
_CONVERT = re.compile(
    rf"(-?\d+(?:\.\d+)?)\s*(?:degrees?\s+)?({_UNIT_RE})s?\b(?:\s+\w+)?\s+(?:to|in|into|as)\s+(?:degrees?\s+)?({_UNIT_RE})s?\b",
    re.I,
)
_HOW_MANY = re.compile(rf"\bhow many\s+({_UNIT_RE})s?\s+(?:are\s+)?in\s+(?:a|an|one|(\d+(?:\.\d+)?))\s+({_UNIT_RE})s?\b", re.I)


def _unit(name: str) -> str:
    name = name.lower().replace("km/h", "kmh")
    if name not in _UNITS and name.endswith("s") and name[:-1] in _UNITS:
        name = name[:-1]
    return name


def _temperature(value: float, src: str, dst: str) -> float:
    src, dst = src[0], dst[0]
    celsius = value if src == "c" else (value - 32) * 5 / 9 if src == "f" else value - 273.15
    return celsius if dst == "c" else celsius * 9 / 5 + 32 if dst == "f" else celsius + 273.15


def answer_units(text: str) -> str | None:
    t = _words_to_numbers(text).replace("km/h", "kmh")
    if match := _CONVERT.search(t):
        value, src, dst = float(match.group(1)), _unit(match.group(2)), _unit(match.group(3))
    elif match := _HOW_MANY.search(t):
        dst, value, src = _unit(match.group(1)), float(match.group(2) or 1), _unit(match.group(3))
    else:
        return None
    if src not in _UNITS or dst not in _UNITS or _UNITS[src][0] != _UNITS[dst][0] or src == dst:
        return None
    if _UNITS[src][0] == "temp":
        result = _temperature(value, src, dst)
        names = {"c": "°C", "f": "°F", "k": "K"}
        return f"{_fmt(value)}{names[src[0]]} is {_fmt(round(result, 1))}{names[dst[0]]}."
    result = round(value * _UNITS[src][1] / _UNITS[dst][1], 4)
    return f"{_fmt(value)} {_plural(src, value)} is {_fmt(result)} {_plural(dst, result)}."


def _plural(unit: str, amount: float) -> str:
    if amount == 1 or len(unit) <= 3 or unit.endswith("s") or unit in {"feet", "kmh", "m/s"}:
        return "foot" if unit == "feet" and amount == 1 else unit
    return {"inch": "inches", "foot": "feet"}.get(unit, unit + "s")


def answer(text: str, now: datetime) -> str | None:
    """An exact answer to a time, date, maths or units question, or None."""
    for solver in (lambda: answer_time_and_date(text, now), lambda: answer_units(text), lambda: answer_math(text)):
        try:
            result = solver()
        except Exception:
            result = None
        if result:
            return result
    return None
