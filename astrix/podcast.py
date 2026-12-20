"""Your weekly show: Kai and Nova host a short podcast about the user's own week.

Code gathers the facts (habits, goals, to-dos, plans, the user's own words) and plans the
segments; the LLM only writes the banter for one segment at a time. Saved notes are never
used: they can hold passwords. Finished shows are kept in data/podcast.json for replay.
"""

from __future__ import annotations

import json
import re
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

from loguru import logger

from astrix import llm
from astrix.debate import Line, _key, _key_all, clean_line, is_sensitive
from astrix.past import Quote
from astrix.personas import PERSONAS
from astrix.prompts import to_speakable
from astrix.saga import _alike

HOSTS = ("kai", "nova")
OFFER = "weekly show"  # the follow-up that offers it on Sunday evening
SCOREBOARD = "the scoreboard"
OFFER_QUESTION = "Your weekly show is ready. Want to hear it?"

_NAME = r"(?:podcast|radio show|weekly show|talk show|(?:my|our|the|your|last week'?s|this week'?s) show)"
_PLAY = re.compile(
    rf"\b(?:play|start|make|create|do|record|give me|i want|let'?s (?:hear|have)|hear|run|put on|listen to|time for)\b.{{0,30}}\b{_NAME}\b"
    rf"|\b{_NAME}\b.{{0,15}}\b(?:about|on) (?:me|my week|us)\b|\b(?:turn|make)\b.{{0,15}}\bmy week\b.{{0,15}}\b(?:podcast|show)\b", re.I)
_OTHER = re.compile(r"\b(?:recommend|suggest|best|favou?rite|listened|how (?:do|to|can) )\b", re.I)
_AGAIN = re.compile(r"\b(?:again|replay|repeat|once more|last week'?s|previous)\b", re.I)
_FRESH = re.compile(r"\b(?:new|fresh|redo|remake|another)\b", re.I)
_YES = re.compile(r"^\W*(?:yes|yeah|yep|sure|ok(?:ay)?|please|play it|go ahead|let'?s (?:hear|go|do)|of course|why not|haan|ha|bring it)\b", re.I)
_STOP = re.compile(r"\b(?:stop|enough|turn (?:it )?off|end (?:the|this|it)|that'?s (?:all|enough)|quit|shut up|good ?night)\b", re.I)
_SKIP = re.compile(r"^\W*(?:skip|next|move on|next (?:part|segment|topic|one)|skip (?:this|it|that)(?: part| bit)?)\b.{0,15}$", re.I)
_GO_ON = re.compile(r"^\W*(?:(?:yes|yeah|ok|okay|sorry|ha+|haha\w*|wow|nice|lol|hmm+|mm+|please|no|and)\b[\s,.!]*)*"
                    r"(?:(?:go on|continue|keep going|carry on|resume|play|go ahead|never ?mind)\b.{0,15})?\W*$", re.I)
_NOT_NEWS = re.compile(r"\?\s*$|^\W*(?:what|who|when|where|why|how|is|are|can|could|will|would|do|does|set|remind|add|play|tell|show|call|start|stop|translate|"
                       r"okay|ok|yes|no|hey|hi|hello|thanks|thank|good|nothing|just|continue|let'?s|pretend|debate|poke|talk me|quiz)\b", re.I)
_MINE = re.compile(r"\b(?:i|i'm|i've|i'll|my|we|our|me|mera|meri|mujhe|main)\b|मैं|मेरा|मेरी|मुझे", re.I)
_TENDER = re.compile(r"\b(?:died|passed away|funeral|hospital|surgery|cancer|broke up|divorce|fired|lost my|crying|cried|depress\w*|lonely|feel (?:bad|awful|like a failure)|"
                     r"fight with|panic)\b", re.I)
_GENDERED = re.compile(r"\b(?:a|the|this|our|my) (?:\w+ )?(?:man|guy|dude|woman|lady|girl|boy|king|queen)\b", re.I)  # about a listener whose gender is unknown
_NUMBER = re.compile(r"\d+")
_DIGITS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}

NOTHING_NOTE = (
    "SHOW: there is not enough from this week to make a show yet: hardly any chats, habits or goals. Say so in one or two light "
    "sentences, and suggest telling you things, logging habits with Kai or setting a goal, so next Sunday has material."
)
STOP_NOTE = "SHOW: the user stopped their weekly show. Say okay in a few words; do not continue it."


def is_request(text: str) -> bool:
    return bool(_PLAY.search(text)) and not _OTHER.search(text)


def wants_replay(text: str) -> bool:
    return bool(_AGAIN.search(text))


def wants_fresh(text: str) -> bool:
    return bool(_FRESH.search(text))


def is_yes(text: str) -> bool:
    return bool(_YES.search(text))


@dataclass
class Segment:
    name: str
    brief: str
    facts: list[str]
    tender: bool = False


def week_quotes(quotes: list[Quote], now: datetime, limit: int = 8) -> list[Quote]:
    """What the user told them this week that is news: not commands, not questions, nothing private and painful."""
    since = now.replace(tzinfo=None, hour=0, minute=0, second=0, microsecond=0) - timedelta(days=6)
    news, seen = [], set()
    for quote in quotes:
        if quote.when < since or len(quote.text.split()) < 5 or _NOT_NEWS.search(quote.text) or not _MINE.search(quote.text):
            continue
        if is_sensitive(quote.text) or _key(quote.text) in seen:
            continue
        seen.add(_key(quote.text))
        news.append(quote)
    if len(news) <= limit:
        return news
    newest = sorted(news, key=lambda q: -len(q.text))[:limit]
    return sorted(newest, key=lambda q: q.when)


def habit_facts(habits, today: date) -> tuple[list[str], list[str]]:
    """(what got done, what slipped), compared with the week before."""
    done, slipped = [], []
    if habits is None:
        return done, slipped
    for row in habits.summary(today):
        count, before = row["this_week"], sum(habits.week(row["habit"], today - timedelta(days=7)))
        if count:
            change = f", up from {before} the week before" if 0 < before < count else f", down from {before} the week before" if before > count else ""
            streak = f", current streak {row['streak']} days" if row["streak"] >= 3 else ""
            done.append(f"{row['habit']}: done on {count} of 7 days{change}{streak}")
        elif before:
            slipped.append(f"{row['habit']}: not once this week, after {before} day{'s' if before != 1 else ''} the week before")
    since = (today - timedelta(days=6)).isoformat()
    done += [f"goal reached: {g['text']}" for g in habits.goals if g.get("done") and g["done"] >= since]
    return done, slipped


def todo_facts(notes, today: date) -> list[str]:
    """To-dos that have been waiting for days."""
    waiting = []
    for name, entries in (notes.lists if notes else {}).items():
        if name == "shopping":
            continue
        for entry in entries:
            try:
                days = (today - date.fromisoformat(str(entry.get("added", ""))[:10])).days
            except ValueError:
                continue
            if not entry["done"] and days >= 3:
                waiting.append((days, f"still on the {name} list after {days} days: {entry['text']}"))
    return [text for _, text in sorted(waiting, reverse=True)[:3]]


def plan_segments(quotes: list[Quote], done: list[str], slipped: list[str], ahead: list[str]) -> list[Segment]:
    """The running order. Parts with nothing to say are left out."""
    segments = []
    half = (len(quotes) + 1) // 2 if len(quotes) >= 4 else len(quotes)
    for name, chosen in (("the big story of the week", quotes[:half]), ("also in the news", quotes[half:])):
        if chosen:
            segments.append(Segment(
                name, "Talk about these moments like sports commentators covering a legend: pick the funniest or most telling one and make a small "
                "drama of it.", [f'on {q.when.strftime("%A")} you said: "{q.text}"' for q in chosen], any(_TENDER.search(q.text) for q in chosen)))
    if done:
        segments.append(Segment(SCOREBOARD, "", done))
    if slipped:
        segments.append(Segment("the things we do not talk about", "Talk about what got avoided, like a mystery case. Cheeky but kind, and end with one tiny "
                                "step that takes two minutes.", slipped))
    if ahead:
        segments.append(Segment("next week on the show", "A trailer for next week, with mock suspense.", ahead))
    return segments


def load_shows(path: Path) -> list[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []


def save_show(path: Path, week: str, lines: list[Line]) -> None:
    shows = [s for s in load_shows(path) if s["week"] != week]
    shows.append({"week": week, "lines": [[line.speaker, line.text] for line in lines]})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(shows[-8:], indent=2, ensure_ascii=False), encoding="utf-8")


def week_id(now: datetime) -> str:
    year, week, _ = now.isocalendar()
    return f"{year}-W{week:02d}"


@dataclass
class Show:
    path: Path
    week: str
    segments: list[Segment] = field(default_factory=list)
    queue: deque = field(default_factory=deque)  # written, not yet voiced
    sent: list[Line] = field(default_factory=list)  # handed to the voice since the last check
    script: list[Line] = field(default_factory=list)  # everything written, for replays
    opened: bool = False
    closed: bool = False
    comment: str = ""  # what the user just called in to say

    @classmethod
    def replay(cls, path: Path, show: dict) -> "Show":
        lines = [Line(speaker, text) for speaker, text in show["lines"]]
        return cls(path, show["week"], queue=deque(lines), script=lines, opened=True, closed=True)

    @property
    def finished(self) -> bool:
        return self.closed and not self.queue and not self.sent

    def sync(self, heard_text: str) -> None:
        """Lines are written ahead of the voice: put back the ones nobody heard."""
        heard, unheard = _key_all(heard_text), []
        for index, line in enumerate(self.sent):
            if _key(line.text) not in heard:
                unheard = self.sent[index:]
                break
        self.queue.extendleft(reversed(unheard))
        self.sent = []

    def user_turn(self, text: str) -> str:
        """'stop', or 'go' after taking in what the user said."""
        if _STOP.search(text) and len(text.split()) <= 8:
            return "stop"
        if _SKIP.match(text):
            self.queue.clear()
        elif not _GO_ON.match(text):
            self.comment = text.strip()[:200]
        return "go"

    async def run(self) -> AsyncIterator[Line]:
        if self.comment:
            async for line in self._voice(await self._react()):
                yield line
        async for line in self._voice([]):  # what was cut off
            yield line
        if not self.opened:
            self.opened = True
            kai, nova = (PERSONAS[h].name for h in HOSTS)
            opening = [Line("nova", f"Good evening and welcome to the only show in the world about you. I'm {nova}."),
                       Line("kai", f"And I'm {kai}. {_count(len(self.segments))} on the programme tonight, starting with {self.segments[0].name}.")]
            self.script += opening
            self.queue.extend(opening)
            async for line in self._voice([]):
                yield line
        while self.segments:
            lines = await self._write(self.segments[0])
            self.segments.pop(0)
            self.script += lines
            self.queue.extend(lines)
            async for line in self._voice([]):
                yield line
        if not self.closed:
            self.closed = True
            ending = [Line("kai", "And that was your week. Whatever it looked like, you showed up, and you gave us a show."),
                      Line("nova", "Same time next Sunday. Try to do something we can make fun of. Good night!")]
            self.script += ending
            self.queue.extend(ending)
            save_show(self.path, self.week, self.script)
            async for line in self._voice([]):
                yield line

    async def _voice(self, first: list[Line]) -> AsyncIterator[Line]:
        self.queue.extendleft(reversed(first))
        while self.queue:
            line = self.queue.popleft()
            self.sent.append(line)
            yield line

    async def _scoreboard(self, segment: Segment) -> list[Line]:
        """Kai reads the results exactly as counted; only Nova's comebacks are written by the LLM."""
        facts = segment.facts[:4]
        system = (
            f"You are {PERSONAS['nova'].name}, a witty co-host with a dry sense of humour, on a podcast about one listener's week. Your co-host reads their results; "
            "you give one short, teasing but kind comeback to each, speaking to the listener as 'you', under 18 words, without repeating the numbers. Each "
            f"comeback is a different joke. Reply with exactly {len(facts)} numbered lines and nothing else."
        )
        try:
            reply = await llm.complete([{"role": "system", "content": system}, {"role": "user", "content": "\n".join(
                f"{i}. {fact}" for i, fact in enumerate(facts, 1))}], max_tokens=200, temperature=0.8)
        except Exception as error:
            logger.warning(f"No comebacks: {error}")
            reply = ""
        comebacks = {int(m.group(1)): _tidy(m.group(2)) for m in re.finditer(r"^\W*(\d)[.):]\s*(.+)$", reply, re.M)}
        lines = []
        for index, fact in enumerate(facts, 1):
            spoken = fact[:1].upper() + fact[1:] + "."
            lines.append(Line("kai", f"To the scoreboard! {spoken}" if index == 1 else spoken))
            joke = comebacks.get(index, "")
            if joke and not _NUMBER.search(joke) and not _quoted(joke) and not any(_alike(joke, line.text) for line in [*self.script, *lines]):
                lines.append(Line("nova", joke))
        return lines

    async def _write(self, segment: Segment) -> list[Line]:
        if segment.name == SCOREBOARD:
            return await self._scoreboard(segment)
        kai, nova = (PERSONAS[h].name for h in HOSTS)
        facts = "\n".join(f"- {fact}" for fact in segment.facts)
        system = (
            f"You write a funny, warm two-host podcast about one listener's week. The listener is 'you'; the hosts speak to them directly. {kai}: an energetic "
            f"coach who treats everything like sport. {nova}: a witty storyteller with a dry sense of humour.\n"
            f"Segment: {segment.name}. {segment.brief}\nFacts, the only things you know:\n{facts}\n"
            f"Write 8 lines, taking turns, each starting with '{kai}:' or '{nova}:'. One or two short spoken sentences per line, under 35 words. They react to each "
            "other, not just read facts. Quote the listener's own words once, exactly as given; put "
            "nothing else in quotation marks. Cover different facts, one joke each, never the same joke twice. Never guess the listener's gender. Never invent events, people, numbers, results or feelings. No greetings, "
            "no goodbyes, no sound effects, no stage directions, no emojis."
        )
        if segment.tender:
            system += " Some of this was painful for them: no jokes about that part, be gentle and brief about it."
        best: list[Line] = []
        for temperature in (0.8, 0.6):
            try:
                reply = await llm.complete([{"role": "system", "content": system}, {"role": "user", "content": "Write the segment."}],
                                           max_tokens=520, temperature=temperature)
            except Exception as error:
                logger.warning(f"Could not write the show: {error}")
                break
            lines = parse_script(reply, segment.facts, self.script)
            best = max(best, lines, key=len)
            if len(best) >= 4:
                break
        return best

    async def _react(self) -> list[Line]:
        """The user talked back: one host answers on air, then the show goes on."""
        said, self.comment = self.comment, ""
        speaker = "kai" if self.sent and self.sent[-1].speaker == "nova" else "nova"
        name = PERSONAS[speaker].name
        before = " ".join(line.text for line in self.script[-4:])
        tone = "Be gentle, no jokes." if _TENDER.search(said) else "Be quick and playful."
        try:
            reply = await llm.complete([
                {"role": "system", "content": (
                    f"You are {name}, hosting a live podcast about the listener's week. You were just talking about: \"{before[-500:]}\" The listener calls in. Answer them "
                    f"directly as 'you' in one or two short sentences. {tone} Invent nothing.")},
                {"role": "user", "content": said}], max_tokens=90, temperature=0.7)
        except Exception as error:
            logger.warning(f"The hosts could not answer: {error}")
            return []
        text = clean_line(reply, 3)
        return [Line(speaker, text)] if text else []


def _tidy(text: str) -> str:
    """Speakable, at most four sentences, with its quotation marks in pairs."""
    text = to_speakable(re.sub(r"\([^)]*\)|\[[^\]]*\]", "", text)).replace("“", '"').replace("”", '"')
    sentences = re.findall(r".+?(?:[.!?]+\"?(?=\s|$)|$)", text)
    text = "".join(sentences[:4]).strip()
    if text.count('"') % 2:
        text = text.replace('"', "", 1) if text.endswith('"') and text.count('"') == 1 else text + '"'
    return text


def _quoted(text: str) -> list[str]:
    return [_key_all(q) for q in re.findall(r'"([^"]+)"', text) if len(q.split()) >= 3]


def parse_script(reply: str, facts: list[str], before: list[Line] = ()) -> list[Line]:
    """'Kai: ...' lines as spoken lines. A line is dropped if it has a number or a quote that is
    not in the facts, or if it repeats a quote or a joke."""
    real = _key_all(" ".join(facts))
    used = {q for line in before for q in _quoted(line.text)}
    ids = {PERSONAS[h].name.lower(): h for h in HOSTS}
    known = set(_NUMBER.findall(" ".join(facts))) | {"7"}
    lines, orphaned = [], False
    for raw in reply.splitlines():
        match = re.match(rf"^\W*({'|'.join(map(re.escape, ids))})\W*:[\s*]*(.+)$", raw.strip(), re.I)
        if not match:
            continue
        text = _tidy(match.group(2))
        quotes = _quoted(text)
        counted = {str(_DIGITS[w]) for w in re.findall(r"\b(\w+) (?:days?|times|weeks?)\b", text.lower()) if w in _DIGITS}
        wrong = (not text or _GENDERED.search(text) or not (set(_NUMBER.findall(text)) | counted) <= known
                 or any(q not in real or any(q in u or u in q for u in used) for q in quotes)
                 or any(_alike(text, line.text) for line in [*before, *lines]))
        if wrong or orphaned:
            orphaned = wrong and not orphaned  # a reply to a dropped line makes no sense either
            continue
        used.update(quotes)
        lines.append(Line(ids[match.group(1).lower()], text))
    return lines[:8]


def _count(segments: int) -> str:
    return {1: "One story", 2: "Two stories", 3: "Three stories", 4: "Four stories"}.get(segments, "Five stories")
