"""Nova's night story: one ongoing tale with the user as its hero.

Code keeps the story straight (setting, companion, what happened so far, the choice the
user made, one real thing from their day) and plans each chapter in three parts; the LLM
writes one part at a time. Everything is saved in data/saga.json as it is told.
"""

from __future__ import annotations

import difflib
import json
import os
import random
import re
from collections import Counter
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger

from astrix import llm
from astrix.debate import Line, _key, _key_all, clean_line

SPEAKER_ID = "tale"  # Nova's voice, a little slower
PACE = 0.92
PARTS = ("open", "day", "cliff")

_STORY = r"(?:story|tale|saga|adventure)"
_CONTINUE = re.compile(
    rf"\b(?:continue|carry on with|resume|go on with|keep going with|pick up|back to)\b.{{0,20}}\b{_STORY}\b"
    rf"|\b(?:next|another|new|tonight'?s)\s+(?:part|chapter|episode)\b"
    rf"|\b(?:tell|read|give|start|play|time for|want|hear)\b.{{0,20}}\b(?:our|my|the (?:night|bedtime|ongoing)|tonight'?s)\s+(?:\w+\s+)?{_STORY}\b"
    rf"|\b(?:night|bed ?time|goodnight|good night)\s+{_STORY}\b", re.I)
_NEW = re.compile(
    rf"\b(?:start|begin|make|create|tell me|want)\b.{{0,25}}\b(?:a |an )?(?:new|fresh|ongoing|different)\s+(?:\w+\s+)?{_STORY}\b(?P<a>.*)$"
    rf"|\b{_STORY}\b.{{0,15}}\b(?:where|in which|with)\s+(?:i(?:'m| am)|me(?: is| as)?)\b.{{0,12}}\b(?:hero|main character|star|lead|protagonist)\b(?P<b>.*)$"
    rf"|\b(?:start (?:our|the|my) {_STORY} (?:over|again|from the beginning)|restart (?:our|the|my) {_STORY})\b(?P<c>.*)$", re.I | re.S)
_RECAP = re.compile(
    rf"\b(?:what(?:'s| has| is)? happened|where (?:were we|did we (?:stop|leave off))|remind me|recap|summar\w+|catch me up)\b.{{0,40}}\b{_STORY}\b", re.I)
_THEME = re.compile(r"\b(?:about|set (?:in|on|at)|in|on|with)\s+(?!me\b|us\b|our\b|which\b|it\b)(.{3,80}?)[.!?]*$", re.I | re.S)

_STOP = re.compile(r"\b(?:stop|enough|pause|that'?s (?:all|it|enough)|good ?night|i'?m (?:sleepy|tired|going to (?:sleep|bed))|sleep now|bye)\b", re.I)
_GO_ON = re.compile(r"^\W*(?:(?:yes|yeah|ok|okay|sorry|please|no|hmm+|mm+|wow|nice|and|then|so)\b[\s,.]*)*"
                    r"(?:(?:go on|go ahead|continue|keep going|carry on|what happen(?:s|ed)(?: next| then)?|and then|never ?mind|next|more|tell me more)\b"
                    r".{0,15})?\W*$", re.I)
_MORE = re.compile(r"\b(?:keep going|go on|continue|one more|tell me more|don'?t stop|next (?:part|chapter|one)|more)\b", re.I)
_NOTHING = re.compile(r"^\W*(?:(?:no|nah|nope|nothing|skip|not really|just start|start|go ahead|begin|never ?mind|same as usual|boring|idk|i don'?t know|"
                      r"pass|much|today|happened|really|special|it|was|the|story|please|tell)\b[\s,.']*)+$", re.I)
_COMMAND = re.compile(r"\?\s*$|^\W*(?:what|who|when|where|why|how|is|are|can|could|will|set|remind|add|play|search|tell me|show|call|start|translate)\b", re.I)
_HARD_DAY = re.compile(r"\b(?:sad|bad|awful|terrible|worst|cried|crying|died|passed away|lost|fired|failed|fight|fought|broke up|lonely|sick|hospital|"
                       r"stress\w*|exhausted|angry|upset|rough|hard day|miss)\b", re.I)

# (setting, what the hero wants, the companion). Fixed by code so the small model keeps them straight.
_WORLDS = [
    ("a night train that crosses the whole country and stops at stations that are on no map",
     "to find the last station, where every lost thing is kept", "Biscuit, a cheerful street dog (he) who knows all the timetables"),
    ("a lighthouse on a tiny island where the light shows other people's dreams",
     "to find out who has been stealing the dreams", "Pepper, a grumpy seagull (she) with excellent manners"),
    ("a floating market that only opens under a full moon, where people trade memories",
     "to win back a memory you sold by mistake", "Mango, a small monkey (he) who bargains better than anyone"),
    ("an old library in the hills whose books rearrange themselves each night",
     "to find the one book that has your name on it", "Inkwell, a sleepy owl (he) who has read nearly everything"),
    ("a city built on the backs of slow, gentle giants walking across the desert",
     "to learn where the giants are going", "Cumin, a clever goat (she) with a tiny brass compass"),
]
_COMPANIONS = [world[2] for world in _WORLDS]
# What happens in a chapter. Left to itself the 4B model writes mood and no plot.
_EVENTS = [
    "you find a door that was not there before, locked with three odd keyholes, and work out how to open it",
    "a nervous stranger in a long coat asks you to carry a small ticking parcel and to trust nobody",
    "someone has drawn a map of exactly where you will be tomorrow, with one spot crossed out",
    "a very old woman offers to trade a useful secret for something in your pocket",
    "all the lights go out, and by the time they return something important is missing",
    "you are mistaken for somebody famous, and being polite about it gets you into trouble",
    "a lost child who is braver than both of you needs help getting home",
    "you win a strange game against a proud champion, and the prize is not what you expected",
    "a letter arrives, addressed to you in your own handwriting",
    "a bridge, or a way across, will only let you pass if you tell it something true",
    "your companion admits to having kept something from you since the day you met",
    "a storm forces everyone under one roof, including somebody you have been looking for",
    "a machine nobody has used for a hundred years starts working the moment you touch it",
    "you find out who has been following you, and they need your help",
]


@dataclass
class Request:
    kind: str  # "continue", "new" or "recap"
    theme: str = ""


def parse(text: str) -> Request | None:
    if _RECAP.search(text):
        return Request("recap")
    if match := _NEW.search(text):
        rest = next((part for part in match.groups() if part), "")
        theme = _THEME.search(rest)
        return Request("new", theme.group(1).strip() if theme else "")
    if match := _CONTINUE.search(text):
        theme = _THEME.search(text[match.end():])
        return Request("continue", theme.group(1).strip() if theme else "")
    return None


class SagaStore:
    """data/saga.json: {"world": {...}, "chapters": [{"when", "day", "parts": [...], "recap"}], "choice": ""}."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.data: dict = {}
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8") or "{}")
            except json.JSONDecodeError:
                logger.warning(f"Could not read {self.path}; the story starts afresh")

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(temp, self.path)

    @property
    def chapters(self) -> list[dict]:
        return self.data.get("chapters", [])

    @property
    def world(self) -> dict:
        return self.data.get("world", {})

    def begin(self, theme: str = "", pick: random.Random | None = None) -> None:
        """A new story. The old one is kept in the file, so nothing the user enjoyed is lost."""
        chance = pick or random.Random()
        shelf = self.data.get("shelf", [])
        if self.chapters:
            shelf = [*shelf, {"world": self.world, "chapters": self.chapters}][-5:]
        setting, quest, companion = chance.choice(_WORLDS)
        if theme:
            setting, quest, companion = theme, "to find out what is really going on there", chance.choice(_COMPANIONS)
        self.data = {"world": {"setting": setting, "quest": quest, "companion": companion}, "chapters": [], "choice": "", "shelf": shelf}
        self.save()

    def open_chapter(self, when: str, day: str) -> dict:
        if self.chapters and not self.chapters[-1]["parts"]:  # begun but never heard: start that one again
            unheard = self.data["chapters"].pop()
            day = day or unheard["day"]
            self.data["choice"] = self.data.get("choice") or unheard["choice"]
        used = {c.get("event") for c in self.chapters[-len(_EVENTS) + 1:]}
        event = random.choice([e for e in _EVENTS if e not in used])
        chapter = {"when": when, "day": day, "event": event, "choice": self.data.get("choice", ""), "parts": [], "recap": ""}
        self.data["chapters"] = [*self.chapters, chapter]
        self.data["choice"] = ""
        self.save()
        return chapter

    def story_so_far(self) -> str:
        """Recaps: the first chapter and the latest few."""
        done = [c for c in self.chapters if c.get("recap")]
        chosen = done if len(done) <= 5 else [done[0], *done[-4:]]
        return " ".join(c["recap"] for c in chosen)


@dataclass
class StoryNight:
    """Tonight's telling. ``phase`` is asking (about the day), telling, or choosing (what the hero does next)."""

    store: SagaStore
    when: str
    phase: str = "asking"
    plan: list[str] = field(default_factory=list)
    wish: str = ""  # something the user said while listening
    unchecked: bool = False

    @property
    def chapter(self) -> dict:
        return self.store.chapters[-1]

    def start(self, day: str) -> None:
        self.store.open_chapter(self.when, day)
        self.phase, self.plan = "telling", list(PARTS)

    def sync(self, heard_text: str) -> None:
        """Parts are written ahead of the voice: take back the ones that were talked over."""
        if not self.unchecked:
            return
        self.unchecked = False
        heard, parts = _key_all(heard_text), self.chapter["parts"]
        for index, part in enumerate(parts):
            if _key(part) not in heard:
                self.chapter["parts"] = parts[:index]
                self.plan = list(PARTS[index:])
                self.phase = "telling"
                self.store.save()
                return

    async def run(self) -> AsyncIterator[Line]:
        if self.phase == "asking":
            yield Line(SPEAKER_ID, "Before we slip back in, tell me one thing from your day. Big or tiny. Or say just start."
                       if self.store.chapters else
                       "Ooh, a story of our own, with you as the hero. First, tell me one thing from your day, big or tiny. Or say just start.")
            return
        await self.store_recaps()
        if self.plan == list(PARTS):
            number = len(self.store.chapters)
            before = self.store.chapters[-2]["recap"] if number > 1 else ""
            yield Line(SPEAKER_ID, f"Chapter {number}. Last time, {_lower_first(before)}" if before else f"Chapter {number}.")
        while self.plan:
            text = await self._write(self.plan[0])
            if not text:
                yield Line(SPEAKER_ID, "The page is blurry tonight. Let's try again in a little while.")
                return
            self.chapter["parts"].append(text)
            self.store.save()
            self.plan.pop(0)
            self.unchecked = True
            if not self.plan:
                self.phase = "choosing"
            yield Line(SPEAKER_ID, text)

    async def _write(self, part: str) -> str:
        world, chapter = self.store.world, self.chapter
        first = len(self.store.chapters) == 1
        system = (
            "You are Nova, telling an ongoing bedtime story out loud. The hero is the listener: always 'you', never a name, looks or a "
            "gender.\n"
            f"Setting: {world['setting']}.\nWhat you, the hero, want: {world['quest']}.\nYour companion: {world['companion']}.\n"
            "Keep to these; do not rename or replace them.\n"
            f"What tonight's chapter is about: {chapter['event']}.\n"
        )
        if so_far := self.store.story_so_far():
            system += f"The story so far: {so_far}\n"
        if not first and self.store.chapters[-2]["parts"]:
            system += f"The last words told before tonight: \"{self.store.chapters[-2]['parts'][-1][-350:]}\"\n"
        if chapter["parts"]:
            system += "Told tonight already: \"" + " ".join(chapter["parts"]) + "\"\n"
        task = {
            "open": ("Open the very first chapter: where you are, how it looks, sounds and smells, how you meet your companion, and what you are after."
                     if first else "Carry on from where it stopped, settle that quickly, then go somewhere new and start tonight's event."),
            "day": "Continue: tonight's event gets complicated. Someone new speaks, and you, the hero, do something about it.",
            "cliff": "Finish tonight's chapter: the discovery leads somewhere surprising, and it stops at a gentle cliffhanger. The very last sentence must ask "
                     "the hero to choose between two things, as 'Do you ..., or do you ...?'",
        }[part]
        if part == "open" and chapter["choice"]:
            task += f" The listener decided what the hero does: \"{chapter['choice']}\". Make that happen first."
        if part == "day" and chapter["day"]:
            task += (f" Today, in real life, the listener told you: \"{chapter['day']}\". Someone you meet has had the very same thing happen to them, "
                     "with the same details; they tell you about it, and it matters to the plot. It happened to THEM, not to you, the hero; do not mention real life.")
            if _HARD_DAY.search(chapter["day"]):
                task += " It was a hard day for the listener: be tender, let that someone find a little comfort, and make no joke of it."
        if self.wish:
            task += f" The listener just said: \"{self.wish}\". Follow that."
            self.wish = ""
        system += (
            f"Now: {task}\n"
            "Write 80 to 100 words of simple, lively spoken prose in the second person, present tense. Things must HAPPEN: people, objects, actions and "
            "short dialogue, like a good adventure for a ten-year-old. Not a poem: no mood descriptions, no morals. The companion says one new, funny or "
            "useful thing about what is going on. "
            "Calm enough for bedtime: no gore, no cruelty. No headings, no lists, no summary of earlier events, and do not repeat sentences already told."
        )
        told = [s for c in self.store.chapters for part in c["parts"] for s in _sentences(part)]
        if worn := _worn_words(" ".join(told[-40:]), world):
            system += f" Avoid these worn-out words: {', '.join(worn)}."
        best = ""
        for temperature in (0.8, 1.0):
            try:
                reply = await llm.complete([{"role": "system", "content": system}, {"role": "user", "content": "Go on, Nova."}],
                                           max_tokens=230, temperature=temperature)
            except Exception as error:
                logger.warning(f"Could not write the story: {error}")
                return best
            written = _sentences(clean_line(reply, 14))
            fresh = [s for s in written if not any(_alike(s, old) for old in told)]
            if len(fresh) > len(_sentences(best)):
                best = " ".join(fresh)
            if len(written) - len(fresh) <= 1 and len(fresh) >= 4:
                break
        best = best.replace("“", '"').replace("”", '"')
        if best.count('"') % 2:
            best += '"'
        if part == "cliff" and "?" not in best[-12:]:
            best += " So, what do you do?"
        return best

    async def store_recaps(self) -> None:
        """Sum up told chapters that have no recap yet (the last one, usually)."""
        telling = self.chapter if self.phase == "telling" else None
        for chapter in self.store.chapters:
            if chapter["recap"] or not chapter["parts"] or chapter is telling:
                continue
            try:
                reply = await llm.complete([
                    {"role": "system", "content": (
                        "Sum up this story chapter in one or two short sentences for a 'last time' reminder. Speak to the hero as 'you', past tense. "
                        "First sentence: what happened, with who and what. Second: where it stopped. Start with 'You'. At most 40 words, plain facts, no moral.")},
                    {"role": "user", "content": " ".join(chapter["parts"])},
                ], max_tokens=110)
                recap = clean_line(re.sub(r"^\W*last time,?\s*", "", reply, flags=re.I), 2)
            except Exception as error:
                logger.warning(f"Could not sum up the chapter: {error}")
                recap = ""
            chapter["recap"] = recap or clean_line(chapter["parts"][-1], 2)
            self.store.save()


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|(?<=[.!?][”\"])\s+", text) if s.strip()]


def _alike(a: str, b: str) -> bool:
    short = min(len(a), len(b)) >= 12  # "You nod." may come back; a whole sentence may not
    return short and difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio() > 0.75


def _worn_words(text: str, world: dict) -> list[str]:
    """Words the model leans on too much; naming them is the only thing that stops it."""
    keep = set(re.findall(r"\w+", " ".join(world.values()).lower()))
    words = Counter(w for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in keep and w not in _COMMON)
    return [w for w, count in words.most_common(12) if count >= 3]


_COMMON = set("your with that this from into they them their there then what when where like just have will back over says said "
              "each every only not you're don't still been more than take comes goes look looks very about".split())


def _lower_first(text: str) -> str:
    return text[:1].lower() + text[1:] if re.match(r"(?:You|The|A|An|In|At|As|While|After|When)\b", text) else text


def is_stop(text: str) -> bool:
    return bool(_STOP.search(text)) and len(text.split()) <= 10


def is_go_on(text: str) -> bool:
    return bool(_GO_ON.match(text))


def wants_more(text: str) -> bool:
    return bool(_MORE.search(text)) and len(text.split()) <= 8


def day_detail(text: str) -> str:
    """What they told about their day, or '' for 'nothing, just start'."""
    return "" if _NOTHING.match(text) else re.sub(r"\s+", " ", text).strip()[:300]


def is_choice(text: str) -> bool:
    """'I open the door', rather than a question or a command for her."""
    return not _COMMAND.search(text) and 1 <= len(text.split()) <= 40


def recap_note(store: SagaStore) -> str:
    if not store.chapters:
        return "STORY: you two have no ongoing story yet. Say so and offer to start one with them as the hero."
    told = len(store.chapters)
    return (f"STORY: your ongoing story with the user as hero has {told} chapter{'s' if told != 1 else ''}. Setting: {store.world['setting']}. "
            f"Companion: {store.world['companion']}. So far: {store.story_so_far() or ' '.join(store.chapters[-1]['parts'])[:600]}\n"
            "Remind them of it in two or three warm sentences, calling the hero 'you', then offer to continue. Invent nothing new.")


def choice_note(choice: str) -> str:
    return (f"STORY: tonight's chapter is over and the user chose what the hero does next: \"{choice}\". It is saved for the next chapter. React with one "
            "short, teasing sentence without telling what happens, then wish them good night in a few words.")


GOOD_NIGHT_NOTE = "STORY: the story stops here for tonight and is saved. Wish them good night in one short, soft sentence. Do not tell any more of it."
ELSEWHERE_NOTE = ("STORY: the ongoing night story belongs to {nova}, not to you. Say in one short sentence that {nova} tells it, and that they can pick {nova} "
                  "on the page. Do not tell a story.")
