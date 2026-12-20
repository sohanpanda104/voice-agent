import asyncio
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch

from astrix import brain as B
from astrix import devil, past
from astrix.memory import MemoryStore
from astrix.personas import PERSONAS
from astrix.router import NO_LOOKUP

NOW = datetime(2026, 12, 17, 11, 0)
ROWS = [
    ("2026-10-03 20:00", ["This time I'll go to the gym every single morning", "I love biryani so much"]),
    ("2026-10-25 20:00", ["I skipped the gym again, mornings are too hard"]),
    ("2026-11-05 21:30", ["I'm really worried about my home loan", "I want to learn the guitar"]),
]


def rows():
    return [{"when": w, "summary": "", "turns": [{"role": "user", "text": t} for t in lines]} for w, lines in ROWS]


class ParseTests(unittest.TestCase):
    def test_starts(self):
        for said, plan in {
            "Play devil's advocate on my plan to quit my job": "quit my job",
            "Poke holes in my plan to join the gym": "join the gym",
            "Talk me out of buying a PS5": "buying a PS5",
            "Convince me not to move to Goa": "move to Goa",
            "I want to open a cafe. Play devil's advocate.": "I want to open a cafe",
            "Play devils advocate. On my plan. To buy a bike.": "buy a bike",
            "Can you find holes in my plan to buy a bike": "buy a bike", "Criticize my plan to buy a bike": "buy a bike",
            "Tell me why I should not buy a bike": "buy a bike", "Play devils advocate upon buying a bike": "buying a bike",
            "Be my devil's advocate": "", "Stop agreeing with me": "", "Challenge me": "",
            "What's wrong with my plan to start a YouTube channel?": "start a YouTube channel",
        }.items():
            self.assertEqual(devil.parse_start(said), plan, said)

    def test_not_starts(self):
        for said in ("What is a devil's advocate?", "The biggest challenge is the weather", "Stop playing devil's advocate",
                     "What's wrong with my laptop?", "Climate change is a challenge for India", "Tell me a joke"):
            self.assertIsNone(devil.parse_start(said), said)


class EvidenceTests(unittest.TestCase):
    def found(self, plan):
        return [q.text for q in devil.evidence(plan, past.quotes_from(rows(), NOW), NOW)]

    def test_same_topic(self):
        found = self.found("join the gym again in January")
        self.assertEqual(found, ["This time I'll go to the gym every single morning", "I skipped the gym again, mornings are too hard"])

    def test_related_worry(self):
        self.assertEqual(self.found("quit my job"), ["I'm really worried about my home loan"])

    def test_settled_worries_and_lookalikes_are_left_out(self):
        old = past.quotes_from(rows(), NOW)
        settled = past.Quote(datetime(2026, 12, 1), "The home loan got lowered, such a relief")
        self.assertEqual(devil.evidence("quit my job", old + [settled], NOW), [])
        job = past.Quote(datetime(2026, 9, 1), "I hate my job, I want to quit")
        self.assertEqual(devil.evidence("quit smoking", [job], NOW), [])

    def test_nothing_relevant(self):
        self.assertEqual(self.found("paint the bedroom green"), [])


class FlowTests(unittest.TestCase):
    def setUp(self):
        folder = Path(tempfile.mkdtemp())
        (folder / "history").mkdir()
        (folder / "history" / "astrix.jsonl").write_text("\n".join(map(json.dumps, rows())), encoding="utf-8")
        self.brain = B.Brain(MemoryStore.load(folder / "memory.json"), None, PERSONAS["astrix"])
        self.messages = [{"role": "system", "content": "You are Astrix."}]
        for patcher in (patch.object(B, "_now", return_value=NOW),
                        patch.object(B, "decide_route", new=AsyncMock(return_value=NO_LOOKUP))):
            self.route = patcher.start()
            self.addCleanup(patcher.stop)

    def say(self, text):
        self.messages.append({"role": "user", "content": text})
        self.messages, report = asyncio.run(self.brain.prepare_turn(self.messages))
        notes = self.messages[-2]["content"] if self.messages[-2]["role"] == "system" else ""
        self.messages.append({"role": "assistant", "content": "Hmm."})
        return notes, report

    def test_argument_until_the_verdict(self):
        note, report = self.say("Poke holes in my plan to join the gym")
        self.assertIn("on 3 October", note)
        self.assertEqual(report.page_notes, ["Devil's advocate: join the gym"])
        note, _ = self.say("But this time I have a friend going with me")
        self.assertIn("They just defended it", note)
        self.route.assert_not_called()
        note, _ = self.say("What is the capital of Japan?")
        self.assertNotIn("DEVIL'S", note)  # answered normally, and the argument stays open
        note, report = self.say("So should I do it?")
        self.assertIn("verdict", note)
        self.assertIsNone(self.brain.devil)

    def test_uses_the_last_thing_said(self):
        self.say("I'm thinking of opening a cafe in Goa")
        note, _ = self.say("Play devil's advocate")
        self.assertIn("opening a cafe in Goa", note)

    def test_asks_when_there_is_no_plan(self):
        self.assertIn("Ask which plan", self.say("Play devil's advocate")[0])

    def test_kindness(self):
        self.assertIn("never argue against doing it", self.say("Play devil's advocate on my plan to quit smoking")[0])
        self.assertIn("Say sorry", self.say("That hurts, I feel like a failure")[0])
        self.assertIsNone(self.brain.devil)
        self.assertIn("CARE", self.say("Talk me out of killing myself")[0])

    def test_her_arguments_are_not_remembered_as_the_users(self):
        self.say("Talk me out of buying a PS5")
        self.messages[-1]["content"] = "You only want it because you are bored."
        kept = str(self.brain._worth_learning(B.recent_dialogue(self.messages, turns=40)))
        self.assertIn("buying a PS5", kept)
        self.assertNotIn("bored", kept)

    def test_stop(self):
        self.say("Talk me out of buying a PS5")
        note, _ = self.say("Okay stop it now")
        self.assertIn("is over", note)
        self.assertIsNone(self.brain.devil)


if __name__ == "__main__":
    unittest.main()
