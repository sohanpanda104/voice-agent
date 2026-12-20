"""Devil's advocate: stop agreeing, find the hole in the plan, and use the user's own past words.

Code decides when it starts and ends and which dated quotes bear on the plan; the LLM
makes the case. It argues with the plan, never with the person.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

from astrix.past import Quote, _words, spoken_date

_LEAD = r"(?:\b(?:my|this|the|that|our)\b\s*)?(?:\b(?:plan|idea|decision|thinking|logic|argument)s?\b\s*)?"
_START = re.compile(
    r"\b(?:(?:play|be|act as|do|become)\s+(?:the\s+|my\s+|a\s+)?devil'?s?'? advocate|devil'?s? advocate(?: mode)?(?: on)?|"
    r"(?:poke|find|pick) (?:some |the |all the )?(?:holes?|problems|flaws|faults) (?:in|with) (?=my\b|this\b|the plan|the idea)|poke (?:some )?holes? in|"
    r"critici[sz]e (?=my\b|this\b)|(?:tell me )?why (?:should i not|i should not|i shouldn'?t|shouldn'?t i)|pick (?:it|this|that) apart|pick apart|tear (?:it|this|that) apart|challenge me|challenge|"
    r"talk me out of|convince me not to|argue against|argue with me|stop agreeing with me|don'?t (?:just )?agree with me|"
    r"what(?:'s| is| could be) wrong with (?=(?:my|this) (?:plan|idea))|be brutally honest|give me the other side|"
    r"disagree with me)\b(?P<rest>.*)$", re.I | re.S)
_NOT_START = re.compile(r"\b(?:what (?:is|does|are)|who is|meaning of|define)\b.{0,12}\bdevil|\bchallenge me (?:to|with) a\b"
                        r"|\b(?:stop|no more|enough|off|quit)\b.{0,25}\bdevil'?s? advocate\b|\badvocate(?: mode)? off\b", re.I)
_TOPIC_LEAD = re.compile(
    rf"^[\s,.:;!?-]*(?:(?:on|upon|about|for|against|with|in|to|regarding|me|it|this|that|here|please|now|and|of|mode)\b[\s,.:;!?-]*)*{_LEAD}"
    r"(?:(?:to|of|about|for|that|is)\b\s*)?[\s,.:;-]*", re.I)
_STOP = re.compile(
    r"\b(?:stop|end|enough|quit|drop|no more|turn off)\b.{0,25}\b(?:devil\w*|advocate|challeng\w+|arguing|it|this|that|now)\b"
    r"|\badvocate(?: mode)? off\b|\bbe nice\b|\bagree with me (?:again|now)\b|\byou win\b|\bback to normal\b"
    r"|^\W*(?:ok(?:ay)?\s+)?(?:stop|enough|that'?s enough)\W*$", re.I)
_VERDICT = re.compile(
    r"\b(?:verdict|what do you (?:really|actually|honestly) think|so should i|should i (?:still )?(?:do it|go for it)|"
    r"your honest (?:view|opinion)|did i convince you|are you convinced|sum (?:it )?up)\b", re.I)
_HURT = re.compile(
    r"\b(?:that (?:hurts?|hurt me)|you'?re (?:being )?mean|i feel (?:bad|terrible|awful|stupid|worthless|like a failure)|"
    r"i(?:'m| am) (?:a failure|worthless|useless|crying)|i can'?t (?:take|handle) (?:this|it))\b", re.I)
# Worth doing: question how, never whether.
_GOOD_FOR_THEM = re.compile(
    r"\b(?:(?:quit|quitting|stop|stopping|give up|giving up|cut(?:ting)? down)\b.{0,15}\b(?:smok\w+|drink\w*|alcohol|vaping|gambling|drugs)|"
    r"(?:see|seeing|talk(?:ing)? to|visit\w*)\b.{0,12}\b(?:doctor|therapist|counsell?or)|therapy|rehab|"
    r"leav(?:e|ing)\b.{0,25}\b(?:abus\w+|violent)|report(?:ing)?\b.{0,20}\b(?:abuse|harass\w+|assault))\b", re.I)

# Words that fit any plan: sharing only these does not make an old quote relevant
# ("quit my job" says nothing about "quit smoking").
_GENERIC = _words("quit stop start begin buy buying get getting go going open opening learn learning join make take do new old big "
                  "plan again year month week day morning every really honestly want love hate like good bad time try move two")
# (what a plan touches, which old words then matter): an expensive plan makes a loan relevant.
_THEMES = [
    (r"quit\w* (?:my |the |this )?job|resign|buy|bought|invest|business|startup|cafe|shop|travel|trip|lakh|rupees|expensive|bike|car|"
     r"house|flat|wedding", r"loan|emi|debt|salary|savings?|afford|broke|expensive|rent"),
    (r"gym|workout|running|diet|marathon|yoga|wake up|5 ?am", r"tired|exhausted|sleep|skipped|no time|too hard"),
    (r"learn|course|study|language|guitar|piano|instrument", r"gave up|only (?:played|practi[cs]ed|did|read|used)|haven't touched|stopped"),
]
# One per round, so a long argument does not go round in circles.
_ANGLES = (
    "the hidden cost: what it really takes in money, time or energy after the first month, or what they give up for it",
    "staying power: what happens when the excitement is gone and it is a wet, boring Tuesday",
    "why not test it small and cheap first, before going all in",
    "what goes wrong: the most likely way this fails, and whether they have a way back",
    "the real reason: what problem this is meant to fix, and whether something simpler would fix it",
)
RECENT_DAYS = 120

ASK_PLAN_NOTE = (
    "DEVIL: the user wants you to play devil's advocate but has not said about what. Ask which plan or idea to pick "
    "apart, in one short, cheeky sentence."
)
CARE_NOTE = (
    "DEVIL: stop playing devil's advocate at once; it hurt. Say sorry in a few words, say it was the plan you were "
    "questioning and not them, and ask kindly what is on their mind."
)


def parse_start(text: str) -> str | None:
    """The plan to attack, '' if none was named, None if this is not such a request."""
    if _NOT_START.search(text):
        return None
    match = _START.search(text)
    if not match:
        return None
    if re.match(r"challenge$", match.group(0)[: match.start("rest") - match.start()].strip(), re.I) and not re.match(
            r"\s+(?:my|this|that)\b", match.group("rest"), re.I):
        return None  # "the challenge is...", "a big challenge for India"
    # Pauses become full stops: "Play devil's advocate. On my plan. To buy a bike."
    rest = re.sub(r"^(\W*on my (?:plan|idea))\.\s*", r"\1 ", match.group("rest").strip(" ."), flags=re.I)
    plan = _TOPIC_LEAD.sub("", rest, count=1).strip(" ,.:;!?-")
    if _words(plan):
        return plan
    before = text[: match.start()].strip()  # "I want to quit my job. Play devil's advocate."
    before = re.sub(r"[\s,.]*\b(?:can you|could you|please|now|so|and|but|i want you to)\W*$", "", before, flags=re.I).strip(" ,.:;!-")
    return before if len(before.split()) >= 3 and _words(before) else ""


def evidence(plan: str, quotes: list[Quote], now: datetime, limit: int = 3) -> list[Quote]:
    """The user's earlier words that truly bear on this plan: the same subject, or a related
    worry that is still their latest word on it."""
    quotes = [q for q in quotes if parse_start(q.text) is None]
    subject = _words(plan) - _GENERIC
    found = [q for q in quotes if subject & _words(q.text)][-limit:]
    for touches, matters in _THEMES:
        if len(found) >= limit or not re.search(rf"\b(?:{touches})", plan, re.I):
            continue
        related = [q for q in quotes if re.search(rf"\b(?:{matters})\b", q.text, re.I)]
        if not related or related[-1] in found:
            continue
        latest = related[-1]  # an older worry may be settled by now
        settled = re.search(r"\b(?:relief|relieved|lowered|approved|paid off|sorted|solved|better now|fine now)\b", latest.text, re.I)
        if not settled and (now.replace(tzinfo=None) - latest.when).days <= RECENT_DAYS:
            found.append(latest)
    return sorted(found, key=lambda q: q.when)


@dataclass
class Devil:
    plan: str
    quotes: list[Quote] = field(default_factory=list)
    habits: str = ""  # "gym: done 1 of the last 7 days"
    rounds: int = 0

    def turn(self, text: str) -> str:
        """What this turn is: 'stop', 'hurt', 'verdict' or 'push'."""
        if _HURT.search(text):
            return "hurt"
        if _STOP.search(text):
            return "stop"
        if _VERDICT.search(text):
            return "verdict"
        return "push"

    def is_about_it(self, text: str) -> bool:
        """The user's defence, rather than an unrelated question like 'what's the capital of Japan?'."""
        question = re.search(r"\?\s*$|^\W*(?:what|who|when|where|which|how|tell me|play|search|look)\b", text, re.I)
        personal = re.search(r"\b(?:i|i'm|i'll|i've|my|me|you|your|it|that|this)\b", text, re.I)
        return not question or bool(personal) or bool(_words(text) & _words(self.plan))

    def note(self, now: datetime, defence: str = "") -> str:
        self.rounds += 1
        lines = [f"DEVIL'S ADVOCATE: the user asked you to argue against this plan: '{self.plan}'."]
        if (self.quotes or self.habits) and self.rounds == 1:
            lines.append("Things they told you earlier:")
            lines += [f'- {spoken_date(q.when, now)}, they said: "{q.text}"' for q in self.quotes]
            if self.habits:
                lines.append(f"- habit log: {self.habits}")
        if _GOOD_FOR_THEM.search(self.plan):
            lines.append("This plan is good for them, so never argue against doing it. Attack only HOW: what will make it fail, "
                         "and what they have not prepared. Never mention anything pleasant about the old habit or any reason to keep it.")
        if defence:
            lines.append(f"They just defended it: \"{defence}\". Answer that exact point first (admit it if it is fair), then "
                         "raise something new.")
        lines.append(f"This time press on {_ANGLES[(self.rounds - 1) % len(_ANGLES)]}. Make it concrete for this exact plan.")
        if self.quotes:
            lines.append("Use one of those quotes against the plan: say the date and their words. Do not claim how something turned "
                         "out unless they said so." if self.rounds == 1 else "You already used the old quotes; leave them out now.")
        lines.append(
            "Three or four short spoken sentences. Be sharp, specific and a little cheeky, like a friend who cares too much to "
            "nod along. Talk only about this plan; do not bring in their job, feelings or other plans unless quoted above. Do not praise the plan, do not offer balance, do not cheer them on. Never insult them, and never invent "
            "facts, numbers or things they said. End with one hard question they must answer."
        )
        return "\n".join(lines)

    def verdict_note(self) -> str:
        return (
            f"DEVIL'S ADVOCATE, the verdict on '{self.plan}': drop the act and be honest and fair. In three or four short sentences: "
            "the best reason to do it, the one worry of yours they have not answered, and a clear lean: do it, wait, or try it "
            "small first. Say 'you' for the user and 'I' for yourself. It stays their decision."
        )


STOP_NOTE = (
    "DEVIL'S ADVOCATE is over. In one or two short sentences, drop the act with a bit of humour and say you are on their side."
)


def without_arguments(dialogue: list[dict], argued: set[str]) -> list[dict]:
    """Her side of these arguments is an act: none of it may be saved as something the user thinks."""
    kept, acting = [], False
    for message in dialogue:
        if message["role"] == "user":
            acting = message["content"] in argued
        elif acting:
            message = {"role": "assistant", "content": "(Playing a part, as the user asked.)"}
        kept.append(message)
    return kept
