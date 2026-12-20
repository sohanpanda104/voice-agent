import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from astrix import brain as B
from astrix.memory import MemoryStore
from astrix.personas import PERSONAS


class AboutMeTests(unittest.TestCase):
    def setUp(self):
        self.memory = MemoryStore.load(Path(tempfile.mkdtemp()) / "memory.json")
        self.memory.facts = [{"text": t, "added": "2026-12-18"} for t in (
            "The user is named Sohan", "The user hates mornings", "The user asked for the formula for torque",
            "The user mentioned Dr. Asterix, but this is not a known person or entity in the context", "Sohan supports democracy",
            "The user supports democracy", "Sohan ended the conversation by saying goodbye", "The user expressed interest in dating Dr. Asterix")]

    def test_only_real_facts_are_used(self):
        self.assertEqual(self.memory.real_facts(), ["The user is named Sohan", "The user hates mornings", "The user supports democracy"])
        self.assertNotIn("torque", self.memory.prompt_block())
        self.assertEqual(len(self.memory.facts), 8)  # nothing is deleted without asking

    def test_one_fact_is_not_saved_under_two_names(self):
        self.assertFalse(self.memory.add_fact("Sohan hates mornings"))
        self.assertTrue(self.memory.add_fact("Sohan likes cricket"))
        self.assertEqual(self.memory.facts[-1]["text"], "The user likes cricket")
        self.assertTrue(self.memory.add_fact("The user's exam is on 4 March"))
        self.assertTrue(self.memory.add_fact("The user's exam is on 5 March"))

    def test_question(self):
        brain = B.Brain(self.memory, None, PERSONAS["astrix"])
        with patch.object(B, "decide_route", new=AsyncMock()) as route:
            messages, _ = asyncio.run(brain.prepare_turn([{"role": "user", "content": "Let's get straight to the point. What all do you know about me?"}]))
        route.assert_not_called()
        self.assertIn("hates mornings", messages[0]["content"])
        self.assertNotIn("torque", messages[0]["content"])


if __name__ == "__main__":
    unittest.main()
