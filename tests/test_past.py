import asyncio
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np

from astrix import brain as B
from astrix import debate, past
from astrix.memory import MemoryStore
from astrix.personas import PERSONAS
from astrix.router import NO_LOOKUP

NOW = datetime(2026, 12, 17, 11, 0)  # a Thursday

ROWS = [
    ("2026-09-10 20:00", ["I hate my job, I want to quit and travel", "My manager shouts at everyone"]),
    ("2026-11-05 21:30", ["I'm really worried about my home loan", "I want to learn the guitar"]),
    ("2026-11-20 22:00", ["I'm stressed about the Infosys interview", "what was I worried about last month?"]),
    ("2026-12-10 09:00", ["I love my new job, the team is lovely", "The home loan got approved yesterday"]),
]


def row(when, lines):
    return {"when": when, "summary": "a chat", "turns": [{"role": "user", "text": t} for t in lines]
            + [{"role": "assistant", "text": "I am worried too, says the assistant."}]}


def quotes():
    return past.quotes_from([row(*r) for r in ROWS], NOW)


class ParseTests(unittest.TestCase):
    def test_periods(self):
        for said, (start, end) in {
            "last month": ("11-01", "12-01"), "yesterday": ("12-16", "12-17"), "in October": ("10-01", "11-01"),
            "last week": ("12-07", "12-14"), "two months ago": ("10-01", "11-01"), "on Monday": ("12-14", "12-15"),
            "on 5 November": ("11-05", "11-06"), "three days ago": ("12-14", "12-15"),
        }.items():
            period, _ = past.parse_period(f"what did I say {said}", NOW)
            self.assertEqual((period.start.strftime("%m-%d"), period.end.strftime("%m-%d")), (start, end), said)
        self.assertEqual(past.parse_period("in January", NOW)[0].start.year, 2026)

    def test_questions(self):
        for said, (kind, topic) in {
            "What was I worried about last month?": ("feeling", ""),
            "What was on my mind last week?": ("said", ""),
            "What did we talk about yesterday?": ("said", ""),
            "What did I say about my home loan?": ("said", "my home loan"),
            "When did I first mention the guitar?": ("when", "the guitar"),
            "How has my thinking about my job changed?": ("changed", "my job"),
            "How has my opinion changed on remote work?": ("changed", "remote work"),
            "Have I changed my mind about Goa?": ("changed", "Goa"),
            "Call my past self": ("call", ""),
            "Can I talk to my old self from September?": ("call", ""),
            "Call me from last month": ("call", ""),
        }.items():
            question = past.parse(said, NOW)
            self.assertIsNotNone(question, said)
            self.assertEqual((question.kind, question.topic), (kind, topic), said)

    def test_left_alone(self):
        for said in ("What did Modi say last week?", "What did I just say?", "Call my mom", "What was the score yesterday?",
                     "What is the weather today?", "When did India win the world cup?", "What was I saying?",
                     "Remind me to call my sister", "Tell me a story about the past", "How has the rupee changed this year?"):
            self.assertIsNone(past.parse(said, NOW), said)


class AnswerTests(unittest.TestCase):
    def note(self, text):
        return past.answer_note(past.parse(text, NOW), quotes(), NOW)

    def test_only_the_users_words(self):
        texts = [q.text for q in quotes()]
        self.assertFalse(any("assistant" in t or "last month" in t for t in texts))

    def test_worries_with_what_came_after(self):
        note = self.note("What was I worried about last month?")
        then, since = note.split("SINCE THEN")
        self.assertIn("home loan", then)
        self.assertIn("on 20 November", then)
        self.assertNotIn("guitar", then)
        self.assertIn("got approved", since)

    def test_changed(self):
        note = self.note("How has my thinking about my job changed?")
        self.assertLess(note.index("I hate my job"), note.index("LATER"))
        self.assertGreater(note.index("I love my new job"), note.index("LATER"))
        self.assertIn("nothing is saved", self.note("How has my view on cricket changed?"))

    def test_when_and_missing(self):
        self.assertIn("on 5 November", self.note("When did I first mention the guitar?"))
        self.assertIn("never mentioned", self.note("When did I first mention cricket?"))
        missing = self.note("What did we talk about in October?")
        self.assertIn("no saved chats in October", missing)
        self.assertIsNone(self.note("What did I say my favourite food was?"))  # left to her memory


class CallTests(unittest.TestCase):
    def setUp(self):
        folder = Path(tempfile.mkdtemp())
        (folder / "history").mkdir()
        (folder / "history" / "astrix.jsonl").write_text(
            "\n".join(json.dumps(row(*r)) for r in ROWS), encoding="utf-8")
        self.brain = B.Brain(MemoryStore.load(folder / "memory.json"), None, PERSONAS["astrix"])
        self.prompts = []

        async def complete(messages, **_kwargs):
            self.prompts.append(messages)
            return "Hey, it's me."

        for patcher in (patch.object(past.llm, "complete", new=complete), patch.object(B, "_now", return_value=NOW),
                        patch.object(B, "decide_route", new=AsyncMock(return_value=NO_LOOKUP))):
            patcher.start()
            self.addCleanup(patcher.stop)

    def say(self, text):
        messages, report = asyncio.run(self.brain.prepare_turn([{"role": "user", "content": text}]))

        async def lines():
            return [line async for line in report.voices.run()]
        return messages, report, asyncio.run(lines()) if report.voices else None

    def test_a_whole_call(self):
        _, report, lines = self.say("Call my past self from September")
        self.assertEqual([l.speaker for l in lines], ["astrix", "past"])
        self.assertIn("September", lines[0].text)
        system = self.prompts[-1][0]["content"]
        self.assertIn("I hate my job", system)
        self.assertNotIn("new job", system)  # the past self cannot know the future
        _, _, lines = self.say("Did you quit yet?")
        self.assertEqual([l.speaker for l in lines], ["past"])
        messages, report, lines = self.say("Okay, hang up")
        self.assertIsNone(lines)
        self.assertIsNone(self.brain.past_call)
        self.assertIn("hung up", messages[-2]["content"])

    def test_nobody_there(self):
        messages, _, lines = self.say("Call my past self from October")
        self.assertIsNone(lines)
        self.assertIn("nobody picks up", messages[-2]["content"])

    def test_old_lines_are_not_saved_again(self):
        kept = debate.without_debaters([
            {"role": "user", "content": "Did you quit yet?"},
            {"role": "assistant", "content": "Past you: I hate my job"}])
        self.assertNotIn("hate", str(kept))

    def test_answers_about_the_past_are_not_new_facts(self):
        kept = past.without_replays([
            {"role": "user", "content": "I got a dog"}, {"role": "assistant", "content": "Cute!"},
            {"role": "user", "content": "What was I worried about last month?"},
            {"role": "assistant", "content": "Your home loan."},
            {"role": "user", "content": "Thanks, his name is Bruno"}], NOW)
        self.assertEqual([m["content"] for m in kept], ["I got a dog", "Cute!", "Thanks, his name is Bruno"])

    def test_junk_facts(self):
        from astrix.memory import parse_extraction
        facts = ["Sohan joked about 'Odd Matt'", "The user asked about torque", "Sohan initiated a debate", "The user mentioned Q-Lens",
                 "The user mentioned that their sister lives in Pune", "Sohan supports democracy"]
        self.assertEqual(parse_extraction(json.dumps({"summary": "", "facts": facts}))[1], facts[-2:])

    def test_phone_effect_removes_the_lows(self):
        time = np.arange(24000) / 24000
        low, voice = (np.sin(2 * np.pi * hz * time) * 10000 for hz in (80, 1000))
        self.assertLess(np.abs(past.telephone(low.astype(np.int16), 24000)).max(), 500)
        self.assertGreater(np.abs(past.telephone(voice.astype(np.int16), 24000)).max(), 8000)


if __name__ == "__main__":
    unittest.main()
