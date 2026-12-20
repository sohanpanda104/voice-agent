"""Persona debates: Kai argues for, Sage against, Nova finds the odd angle, Astrix sums up.

Who speaks, on which side and in what order is decided here in code; the LLM only writes
one short line at a time, in character. The user can interrupt, take a side, and the
debate carries on from what was actually heard.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from loguru import logger

from astrix import llm
from astrix.bilingual import has_devanagari
from astrix.personas import PERSONAS
from astrix.prompts import to_speakable
from astrix.turns import PAST_SELF, TALE, mark_speaker, speaker_names_text

MODERATOR, FOR, AGAINST, WILDCARD = "astrix", "kai", "sage", "nova"

# Their everyday personalities pull a debate off course (Kai turns everything into "one
# small step"), so they get a debating manner instead.
_MANNER = {
    FOR: "You are bold, punchy and energetic.",
    AGAINST: "You are dry, precise and sceptical.",
    WILDCARD: "You are playful and imaginative, with a vivid comparison up your sleeve.",
    MODERATOR: "You are warm, fair and a little cheeky.",
}

_LEAD = r"^\W*(?:(?:hey|hi|ok|okay|and|um|uh|so|well|right|alright|please|astrix|sage|kai|nova|everyone|guys)\b[\s,.!]*)*"
_ASK = (r"(?:(?:can|could|will|would) (?:you|we|they)(?: all| guys| three)?\s+|(?:i want|i'd like)(?: you| them)?"
        r"(?: all| three)?(?: to)?\s+|let'?s\s+|let us\s+|please\s+)*")
_START = re.compile(
    _LEAD + _ASK + r"(?:(?:have|start|do|hold|run|get into)\s+)?(?:a\s+|another\s+)?(?:quick\s+|persona\s+|little\s+)*"
    r"debate\b(?!\s+(?:club|team|competition|is|was|tomorrow|today))(?P<rest>.*)$", re.I | re.S)
_PANEL = re.compile(
    _LEAD + r"(?:what (?:do|would|does) (?:you all|you guys|all of you|everyone|everybody|the others|the team|"
    r"(?:(?:astrix|sage|kai|nova)\b[\s,]*(?:and\s+)?){2,})\s*(?:think|say)|"
    r"(?:ask|get) (?:everyone|everybody|the others|all of them|the team)(?:'s (?:opinion|view|take)s?)?)\b(?P<rest>.*)$",
    re.I | re.S)
_TRAILING = re.compile(
    r"^(?P<rest>.{8,}?)[\s,.?!;:-]+(?:(?:please|now|so|and|can you|could you|let'?s|you (?:all|guys|three))\s+)*"
    r"(?:debate (?:it|this|that)(?: out| for me)?|argue (?:it|this|that) out)\W*$", re.I | re.S)
_ARGUE = re.compile(_LEAD + _ASK + r"argue (?:(?:it|this|that) out|about|over)\b(?P<rest>.*)$", re.I | re.S)
_TOPIC_LEAD = re.compile(
    r"^[\s,.:;!?-]*(?:(?:about|upon|on|over|of|whether or not|whether|if|the question|the topic|for me|it out|out|"
    r"it|this|that|please|with me)\b[\s,.:;!?-]*)*", re.I)

_STOP = re.compile(r"\b(?:stop|end|enough|quit|cancel|drop)\b.{0,20}\b(?:debat\w*|arguing|argument|it|this|now)\b"
                   r"|^\W*(?:stop|enough|that'?s enough|quiet|shut up)\W*$", re.I)
_VERDICT = re.compile(r"\b(?:sum (?:it |this |that )?up|wrap (?:it |this )?up|who(?:'s| is)? (?:won|winning|right)|"
                      r"who do you (?:agree|side) with|(?:the |your )?(?:final )?verdict|conclusion)\b", re.I)
_GO_ON = re.compile(r"^\W*(?:(?:yes|yeah|yep|ok|okay|hmm+|mm+|uh huh|right|sure|sorry|please|and|no)\b[\s,.]*)*"
                    r"(?:(?:go on|go ahead|continue|keep going|carry on|resume|keep debating|never ?mind)\b"
                    r"(?: (?:with )?(?:the )?debate| please)?)?\W*$", re.I)
_RESUME = re.compile(r"\b(?:continue|resume|back to|keep|carry on with|another round)\b.{0,15}\b(?:debat\w*|round)\b", re.I)
_DISAGREE = re.compile(r"\b(?:disagree|wrong|not right|isn'?t right|don'?t (?:agree|buy)|nonsense|rubbish|bad point)\b", re.I)
_AGREE = re.compile(r"\b(?:agree|right|correct|with|good point|fair point|makes? sense|convinced|like|love|team)\b", re.I)
# Not something to argue "for" and "against" for fun.
_SENSITIVE = re.compile(r"\b(?:suicid\w*|kill(?:ing)? (?:myself|himself|herself|themselves|someone)|"
                        r"self[- ]?harm\w*|(?:hurt|harm|cut)(?:ting|ing)? myself|end(?:ing)? (?:my|it) (?:life|all)|"
                        r"(?:don'?t|not) want to live)\b", re.I)

SENSITIVE_NOTE = (
    "CARE: do not debate this or argue sides. The user may be in distress: answer gently and seriously in two or "
    "three sentences, say you are glad they told you, and encourage them to contact someone they trust or a local "
    "crisis line or emergency number now. Ask whether they are safe right now."
)
ASK_TOPIC_NOTE = (
    "DEBATE: the user wants Kai, Sage and Nova to debate something but did not say what. Ask for the topic in one "
    "short sentence, for example 'should I learn guitar or piano?'"
)


def is_sensitive(text: str) -> bool:
    return bool(_SENSITIVE.search(text))


# What speech recognition makes of "debate": "I want to date you upon Indian politics".
_MISHEARD = r"(?:date(?: you)?|debit|rebate|the bait|de[- ]?bate?|d[- ]bate|dibate|debat|deviate|pivot|the date|debut)"
_MISHEARD_UPON = re.compile(rf"\b{_MISHEARD}(?=\W+upon\b)", re.I)
_TEAM = re.compile(
    r"(?:\b(?:astrix|sage|kai|nova)\b[\s,]*(?:and\s+)?){2,}.{0,40}?\b(?:speak|talk|discuss|argue|fight|debate|share|give|tell|" + _MISHEARD[3:-1] + r")\b"
    r".{0,30}?\b(?:upon|on|about|over|whether|regarding)\b(?P<rest>[^.!?]*)", re.I | re.S)


def parse_start(text: str) -> str | None:
    """The topic of a debate request, '' if none was given, None if it is not a request."""
    text = _MISHEARD_UPON.sub("debate", text)
    match = _START.search(text) or _PANEL.search(text) or _ARGUE.search(text) or _TRAILING.search(text) or _TEAM.search(text)
    if not match:
        return None
    topic = _TOPIC_LEAD.sub("", match.group("rest"), count=1).strip(" ,.:;!-")
    return topic if len(topic.split()) >= 2 or has_devanagari(topic) else ("" if len(topic) < 4 else topic)


def options(topic: str) -> tuple[str, str] | None:
    """('tea', 'coffee') for 'tea or coffee?'; None for a plain yes/no question."""
    if between := re.search(r"\bbetween\s+(.+?)\s+(?:and|or|vs\.?|versus)\s+([^.!?,]+)", topic, re.I):
        return between.group(1).strip(), between.group(2).strip()
    parts = re.split(r"\s+(?:or|vs\.?|versus)\s+", topic.strip(" ?.!"), flags=re.I)
    if len(parts) != 2 or parts[1].lower() in {"not", "no"}:
        return None
    first = re.sub(r"^(?:should (?:i|we)|is it better to|which is better)[\s,:]+", "", parts[0], flags=re.I)
    return (first, parts[1]) if first and parts[1] else None


def is_open(topic: str) -> bool:
    """'Indian politics' is a subject, not a question with a yes and a no."""
    return not options(topic) and not has_devanagari(topic) and "?" not in topic and len(topic.split()) <= 5 and not re.search(
        r"\b(?:i|we|you|my|should|is|are|be|do|does|can|could|will|would|better|worth|good|bad|ban(?:ning|ned)?|\w+ing|to)\b", topic, re.I)


def _called(text: str) -> str | None:
    """The debater the user turns to: 'Nova, what do you say?', 'What does Kai think?'."""
    if len(text.split()) > 12:
        return None
    for pid in (FOR, AGAINST, WILDCARD):
        name = re.escape(PERSONAS[pid].name)
        if re.search(rf"^\W*(?:(?:and|so|ok|okay|hey|what about|how about|now)\b[\s,]*)*{name}\b\W+(?:what|your (?:view|turn|take|opinion|thoughts)|do you|tell|say|any)\b"
                     rf"|^\W*(?:(?:and|so|ok|okay)\b[\s,]*)*(?:what|how) about {name}\W*$"
                     rf"|\bwhat (?:does|do|would|will) {name} (?:think|say|feel)\b|\b(?:ask|let|hear from|i want) {name}\b", text, re.I):
            return pid
    return None


def _key(text: str) -> str:
    return "".join(re.findall(r"\w", text.lower()))[:40]


@dataclass
class Line:
    speaker: str  # a persona id, or "user"
    text: str
    step: tuple[str, str] | None = None


_ROUND_ONE = [(FOR, "open"), (AGAINST, "open"), (WILDCARD, "open")]
_ROUND_TWO = [(FOR, "rebut"), (AGAINST, "rebut"), (WILDCARD, "rebut")]
_VERDICT_STEP = [(MODERATOR, "verdict")]


@dataclass
class Debate:
    topic: str
    background: str = ""  # what the user said earlier in this chat
    plan: list[tuple[str, str]] = field(default_factory=lambda: [
        (MODERATOR, "intro"), *_ROUND_ONE, *_ROUND_TWO, *_VERDICT_STEP])
    lines: list[Line] = field(default_factory=list)

    def __post_init__(self):
        if has_devanagari(self.topic):  # the 4B model's Hindi falls apart in long exchanges
            self.plan = [step for step in self.plan if step[1] != "rebut"]

    paused: bool = False  # the user wandered off to something else
    unchecked: bool = False  # lines were written since the last sync

    @property
    def finished(self) -> bool:
        return not self.plan

    def sync(self, heard_text: str) -> None:
        """Lines are written ahead of the voice: put back the ones nobody heard."""
        if not self.unchecked:
            return
        self.unchecked = False
        heard = _key_all(heard_text)
        for index, line in enumerate(self.lines):
            if line.speaker != "user" and _key(line.text) not in heard:
                unheard = [item.step for item in self.lines[index:] if item.step]
                self.lines = self.lines[:index]
                self.plan = unheard + self.plan
                return

    def user_turn(self, text: str) -> str:
        """Take in what the user said mid-debate. Returns 'stop' or 'go'."""
        self.paused = False
        if _STOP.search(text):
            self.plan = []
            return "stop"
        if called := _called(text):  # "Nova, what do you say?"
            self.lines.append(Line("user", text.strip()))
            rest = [] if self.finished else list(_VERDICT_STEP)
            self.plan = [(called, "reply"), *rest]
            return "go"
        if not any(line.speaker in (FOR, AGAINST, WILDCARD) for line in self.lines) and not _GO_ON.match(text):
            # Nobody has argued yet, so this is the rest of the request, said after a short pause.
            self.topic = f"{self.topic.rstrip(' .')}. {text.strip()}"
            opening = [] if self.lines else [(MODERATOR, "intro")]
            self.plan = [*opening, *_ROUND_ONE, *([] if has_devanagari(self.topic) else _ROUND_TWO), *_VERDICT_STEP]
            return "go"
        if _RESUME.search(text) and self.finished:
            self.plan = [*_ROUND_TWO, *_VERDICT_STEP]
            return "go"
        if _GO_ON.match(text) or _RESUME.search(text):
            return "go"
        self.lines.append(Line("user", text.strip()))
        if _VERDICT.search(text):
            self.plan = list(_VERDICT_STEP)
            return "go"
        named = [pid for pid in (FOR, AGAINST, WILDCARD) if re.search(rf"\b{re.escape(PERSONAS[pid].name)}\b", text, re.I)]
        order = named + [pid for pid in (AGAINST, FOR, WILDCARD) if pid not in named]
        first, second = "reply", "reply"
        if len(named) == 1 and _DISAGREE.search(text):
            first = "opposed"
        elif len(named) == 1 and _AGREE.search(text):
            first, second = "backed", "opposed"
        self.plan = [(order[0], first), (order[1], second), *_VERDICT_STEP]
        return "go"

    def wants(self, text: str) -> bool:
        """After the debate paused or ended, only an explicit request brings it back."""
        return bool(_RESUME.search(text)) or bool(_called(text)) or (self.paused and not self.finished and bool(
            re.search(r"\b(?:go on|continue|carry on|resume)\b", text, re.I)))

    async def run(self) -> AsyncIterator[Line]:
        while self.plan:
            speaker, kind = step = self.plan[0]
            text = self._intro() if kind == "intro" else await self._write(speaker, kind)
            self.plan.pop(0)
            if text:
                line = Line(speaker, text, step)
                self.lines.append(line)
                self.unchecked = True
                yield line

    def _side(self, speaker: str) -> str:
        choice = options(self.topic)
        if speaker == WILDCARD:
            return ("a surprising third view that neither side has thought of: a reframing, a trade-off or an "
                    "unexpected option. Do not repeat Kai or Sage")
        if is_open(self.topic):
            return ("the hopeful view of it: what is going right and why to be optimistic" if speaker == FOR
                    else "the critical view of it: what is going wrong and what people ignore")
        if choice:
            return f"choosing '{choice[0 if speaker == FOR else 1]}' over '{choice[1 if speaker == FOR else 0]}'"
        return ("YES, in favour of it: action and upside" if speaker == FOR
                else "NO, against it: the risks and costs others ignore")

    def _intro(self) -> str:
        names = {pid: PERSONAS[pid].name for pid in (FOR, AGAINST, WILDCARD)}
        if has_devanagari(self.topic):
            return f"चलिए, बहस शुरू करते हैं। आप कभी भी बीच में बोल सकते हैं। {names[FOR]}, पहले आप।"
        choice = options(self.topic)
        sides = (f"{names[FOR]} takes the first option, {names[AGAINST]} the second" if choice
                 else f"{names[FOR]} sees the bright side, {names[AGAINST]} the dark side" if is_open(self.topic)
                 else f"{names[FOR]} is for it, {names[AGAINST]} is against")
        return f"Debate time! {sides}, and {names[WILDCARD]} goes her own way. Jump in whenever you like. {names[FOR]}, you're up."

    def _prompt(self, speaker: str, kind: str) -> list[dict]:
        persona = PERSONAS[speaker]
        rules = (
            "It is spoken aloud: plain sentences only, no lists, no emojis, no name labels, no stage directions. "
            "Be concrete about this topic. Never cite studies, science or numbers, and never invent facts about the "
            "user's life, family or money; argue from common sense. "
            "you are an AI, so claim no personal experiences."
        )
        if has_devanagari(self.topic):
            rules += " Reply in Hindi, in Devanagari script."
        if kind == "verdict":
            task = (
                "You are the moderator closing the debate. In three short sentences: name the strongest point made by "
                "one side and by the other, say which way you lean and why, then ask the user which side they are on."
            )
        else:
            task = f"You are in a lively, friendly debate. You argue for {self._side(speaker)}."
            if speaker != WILDCARD:
                task += " Stay on that side: never praise or argue for the other one."
            if kind == "open":
                task += " Make your single strongest argument in one or two short sentences, under 35 words."
            elif kind == "rebut":
                task += (" Name one opponent and knock down the exact point they made, with a bit of wit and a new "
                         "reason that has not been used. One or two short sentences, under 30 words. Do not repeat yourself.")
            else:
                task += " The user just spoke; answer the user directly as 'you' (what they own or did is theirs, not yours). "
                task += {
                    "backed": "They AGREE with you: thank them, and build on the exact reason they gave.",
                    "opposed": "They sided AGAINST you: take their reason seriously, then make a friendly case for "
                               "why they should still reconsider.",
                }.get(kind, "If what they said supports your side, welcome it and build on it; if not, push back kindly.")
                task += " One or two short sentences, under 35 words."
        names = ", ".join(PERSONAS[p].name for p in (FOR, AGAINST, WILDCARD, MODERATOR))
        said = "\n".join(
            f"{'The user' if item.speaker == 'user' else PERSONAS[item.speaker].name}: {item.text}"
            for item in self.lines if not (item.step and item.step[1] == "intro")
        ) or "(nobody has spoken yet)"
        background = f"What the user said earlier:\n{self.background}\n\n" if self.background else ""
        return [
            {"role": "system", "content": f"You are {persona.name}. {_MANNER[speaker]}\nThe people here: {names} "
                                          f"and the user.\n{task}\n{rules}"},
            {"role": "user", "content": f"{background}Topic: {self.topic}\n\nSo far:\n{said}\n\n"
                                        f"Now speak as {persona.name}."},
        ]

    async def _write(self, speaker: str, kind: str) -> str:
        try:
            reply = await llm.complete(self._prompt(speaker, kind), max_tokens=350 if has_devanagari(self.topic) else 130, temperature=0.8)
        except Exception as error:
            logger.warning(f"Debate line failed ({speaker}): {error}")
            return "Sorry, I lost my train of thought there." if kind == "verdict" else ""
        return clean_line(reply, 4 if kind == "verdict" else 3)


def _key_all(text: str) -> str:
    return "".join(re.findall(r"\w", text.lower()))


def clean_line(reply: str, sentences: int) -> str:
    """One speaker's words only: no name label, quotes or half-finished last sentence."""
    names = "|".join(re.escape(p.name) for p in PERSONAS.values())
    text = re.sub(rf"^\W*(?:{names})\s*:\s*", "", reply.strip(), flags=re.I)
    text = re.split(rf"\n\W*(?:{names}|The user|User)\s*:", text)[0]
    text = to_speakable(text).strip().strip('"“”').strip()
    parts = re.findall(r".+?[.!?।]+[\"'”’]?(?=\s|$)", text) or ([text] if text else [])
    return " ".join(part.strip() for part in parts[:sentences])


def marked(line: Line) -> str:
    return mark_speaker(line.speaker, line.text)


def without_debaters(dialogue: list[dict]) -> list[dict]:
    """The chat minus the debaters' lines, so their arguments never become facts about the user.

    The past self's lines go too: old news must not be saved again as new."""
    names = "|".join(re.escape(p.name) for p in PERSONAS.values())
    kept: list[dict] = []
    for message in dialogue:
        if message["role"] == "assistant" and message["content"].lstrip().startswith(f"{PAST_SELF}: "):
            message = {"role": "assistant", "content": "(The user was replaying their own old chats.)"}
            if message in kept[-2:]:
                continue
        elif message["role"] == "assistant" and message["content"].lstrip().startswith(f"{TALE}: "):
            message = {"role": "assistant", "content": "(Nova told part of their ongoing made-up story.)"}
            if message in kept[-2:]:
                continue
        elif message["role"] == "assistant" and re.match(rf"\s*(?:{names}): ", message["content"]):
            message = {"role": "assistant", "content": "(Kai, Sage and Nova debated this out loud for fun.)"}
            if kept and kept[-1] == message:
                continue
        kept.append(message)
    return kept


def heard_text(messages: list[dict]) -> str:
    return " ".join(speaker_names_text(m["content"]) for m in messages
                    if m.get("role") == "assistant" and isinstance(m.get("content"), str))
