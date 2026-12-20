import asyncio
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np

from astrix import brain as B
from astrix import debate, past, rehearsal
from astrix.memory import MemoryStore
from astrix.personas import PERSONAS
from astrix.router import NO_LOOKUP

NOW = datetime(2026, 12, 17, 11, 0)
QUESTIONS = ["Tell me about yourself.", "Which project are you proud of?", "How would you clean messy data?",
             "When did something fail badly?", "Why should we pick you over others?", "Good start, work on detail.",
             "What does your week look like?"]


class ParseTests(unittest.TestCase):
    def test_starts(self):
        for said, role in {
            "Help me practice for my interview at Infosys": "interviewer",
            "Let's do a mock interview": "interviewer", "Interview me for a data analyst job": "interviewer",
            "Pretend to be an angry client": "client", "Can you role play an upset customer?": "client",
            "Act as my boss, I want to ask for a raise": "boss", "Let's rehearse asking my manager for leave": "boss",
            "I want to practice my startup pitch": "investor", "Pretend you're my landlord": "other",
            "I have an interview tomorrow, can you help me practice for the interview?": "interviewer",
        }.items():
            self.assertEqual(rehearsal.parse_start(said), role, said)

    def test_not_starts(self):
        for said in ("I have a mock interview tomorrow", "I will practice guitar every day", "Who is my boss?",
                     "Play devil's advocate on my raise", "How should I prepare for an interview?", "Act as a pirate",
                     "My client was angry today", "Play some music"):
            self.assertIsNone(rehearsal.parse_start(said), said)

    def test_end(self):
        for said in ("How did I do?", "Okay, stop the interview", "Stop.", "Give me feedback please"):
            self.assertTrue(rehearsal.is_end(said), said)
        for said in ("We had to stop the old process and rebuild everything from scratch because customers were leaving us",
                     "I would stop and listen first", "I asked for feedback"):
            self.assertFalse(rehearsal.is_end(said), said)


class ScoreTests(unittest.TestCase):
    def test_fillers(self):
        found = rehearsal.count_fillers("Um, so I was, like, you know, basically leading the team. Uh, I like the team. Do you know what I did?")
        self.assertEqual(dict(found), {"um": 1, "uh": 1, "you know": 1, "like": 1, "basically": 1})

    def test_numbers(self):
        answers = [rehearsal.Answer("Q1", "um " + "word " * 59, seconds=30), rehearsal.Answer("Q2", "I increased sales by 20 percent", 3)]
        card = rehearsal.scorecard(answers)
        self.assertEqual((card["pace"], card["fillers"], card["concrete"], card["short"]), (120, 1, 1, 1))
        said = " ".join(rehearsal.verdicts(card, {"words": 50, "per_100": 9.0}))
        self.assertIn("120 words a minute, a good, clear pace", said)
        self.assertIn("fewer filler words than last time", said)
        messy = rehearsal.scorecard([rehearsal.Answer("Q", "um, um, uh, I think maybe I think so")])
        self.assertIn("mostly um twice and uh once", " ".join(rehearsal.verdicts(messy)))
        self.assertIsNone(rehearsal.scorecard([rehearsal.Answer("Q", "typed answer here")])["pace"])

    def test_timing_ignores_silence_around_speech(self):
        tone = (np.sin(np.arange(16000) / 16000 * 2 * np.pi * 220) * 9000).astype(np.int16)
        quiet = np.zeros(16000, np.int16)
        seconds, pause, after = rehearsal.speech_timing(np.concatenate([quiet, tone, quiet, quiet, tone, quiet]))
        self.assertAlmostEqual(seconds, 4.0, delta=0.15)
        self.assertAlmostEqual(pause, 2.0, delta=0.15)
        self.assertAlmostEqual(after, 1.0, delta=0.1)
        self.assertEqual(rehearsal.speech_timing(quiet), (0.0, 0.0, 0.0))

    def test_silence_between_sentences_counts(self):
        practice = rehearsal.Rehearsal(rehearsal.ROLES["boss"], "", "kai")
        practice.hear(3.0, 0.2, 103.0)
        practice.hear(2.0, 0.1, 109.0)  # spoke from 107 to 109: four silent seconds
        practice.user_turn("two sentences here", "")
        self.assertEqual((practice.answers[0].seconds, practice.answers[0].longest_pause), (9.0, 4.0))
        practice.role_spoke()
        practice.hear(1.0, 0.0, 130.0)
        self.assertEqual(practice._seconds, 1.0)


class FlowTests(unittest.TestCase):
    def setUp(self):
        self.count, self.prompts = 0, []

        async def complete(messages, **_kwargs):
            self.count += 1
            self.prompts.append(messages)
            return QUESTIONS[self.count % len(QUESTIONS)]

        self.folder = Path(tempfile.mkdtemp())
        self.brain = B.Brain(MemoryStore.load(self.folder / "memory.json"), None, PERSONAS["kai"])
        self.messages = [{"role": "system", "content": "You are Kai."}]
        for patcher in (patch.object(rehearsal.llm, "complete", new=complete), patch.object(B, "_now", return_value=NOW),
                        patch.object(B, "decide_route", new=AsyncMock(return_value=NO_LOOKUP))):
            patcher.start()
            self.addCleanup(patcher.stop)

    def say(self, text, seconds=0.0, hear=None):
        if self.brain.rehearsal and seconds:
            self.brain.rehearsal.hear(seconds, 0.4)
        self.messages.append({"role": "user", "content": text})
        self.messages, report = asyncio.run(self.brain.prepare_turn(self.messages))

        async def lines():
            return [line async for line in report.voices.run()]
        said = asyncio.run(lines()) if report.voices else None
        self.messages += [{"role": "assistant", "content": debate.marked(l)} for l in (said or [])[:hear]]
        return report, said

    def test_whole_interview(self):
        report, said = self.say("Let's do a mock interview for a data analyst job")
        self.assertEqual([l.speaker for l in said], ["kai", "interviewer"])
        for index in range(4):
            # Words that would normally set timers, add notes or do maths are just answers here.
            _, said = self.say(f"Add 5 plus {index} to my shopping list, set a timer for 10 minutes", seconds=5)
            self.assertEqual([l.speaker for l in said], ["interviewer"])
        report, said = self.say("Because I increased sales by 20 percent", seconds=3)
        self.assertEqual([l.speaker for l in said], ["interviewer", "kai", "kai"])
        self.assertIn("words a minute", said[1].text)
        self.assertTrue(report.page_notes[0].startswith("Scorecard: "))
        self.assertIsNone(self.brain.rehearsal)
        saved = json.loads((self.folder / "rehearsals.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["interviewer"][0]["answers"], 5)
        _, said = self.say("Let's do that again")
        self.assertEqual(said[-1].speaker, "interviewer")

    def test_thinking_pause_is_one_answer(self):
        self.say("Interview me for a data analyst job")
        self.say("My name is Sam and", seconds=2, hear=0)  # the interviewer cut in and was talked over
        self.say("I have worked with data for four years", seconds=3)
        self.assertEqual([a.text for a in self.brain.rehearsal.answers], ["My name is Sam and I have worked with data for four years"])
        self.assertEqual(self.brain.rehearsal.answers[0].seconds, 5)
        self.brain.rehearsal.asked.pop()  # cut off before the next question was even written
        self.brain.rehearsal.user_turn("at a bank", "")
        self.assertEqual(len(self.brain.rehearsal.answers), 1)

    def test_no_repeats_and_no_made_up_figures(self):
        replies = iter(["What changed in the schedule?", "What changed in the schedule?", "Who will call me back?",
                        "You could say it was 99% accurate.", "Say how you tested it. It was 98% accurate."])
        with patch.object(rehearsal.llm, "complete", new=AsyncMock(side_effect=lambda *a, **k: next(replies))):
            self.say("Pretend to be an angry client")
            _, said = self.say("We are fixing it")
            self.assertEqual(said[0].text, "Who will call me back?")
            _, said = self.say("How did I do?")
            self.assertEqual(said[-1].text, "Say how you tested it.")

    def test_answer_and_ending_in_one_breath(self):
        self.assertEqual(rehearsal.split_end("It cut the work to two hours. Okay, how did I do?"), ("It cut the work to two hours.", True))
        self.assertEqual(rehearsal.split_end("Okay, stop."), ("", True))
        self.assertEqual(rehearsal.split_end("I led a team of four."), ("I led a team of four.", False))

    def test_early_end_and_nothing_remembered(self):
        self.say("Pretend to be an angry client")
        self.say("I am so sorry, I will fix it by tomorrow")
        _, said = self.say("How did I do?")
        self.assertEqual([l.speaker for l in said], ["kai", "kai"])
        kept = str(self.brain._worth_learning(B.recent_dialogue(self.messages, turns=40)))
        self.assertNotIn("sorry", kept)
        self.assertFalse(any(q in kept for q in QUESTIONS))
        with patch.object(B.llm, "complete", new=AsyncMock(return_value='{"summary": "Practised", "facts": []}')):
            asyncio.run(self.brain.end_session(self.messages))
        rows = B.history.load("kai", folder=self.folder)
        self.assertFalse(any("sorry" in q.text for q in past.quotes_from(rows, NOW)))


if __name__ == "__main__":
    unittest.main()
