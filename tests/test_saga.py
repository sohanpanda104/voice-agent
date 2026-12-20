import asyncio
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch

from astrix import brain as B
from astrix import debate, saga
from astrix.memory import MemoryStore
from astrix.personas import PERSONAS
from astrix.router import NO_LOOKUP

NOW = datetime(2026, 12, 17, 22, 0)
TALE = ["A blue door creaks open behind the stairs", "Biscuit sniffs at somebody's enormous hat", "The postman drops eleven keys",
        "Someone laughs in the dining car", "Your ticket has turned into a feather"]


class ParseTests(unittest.TestCase):
    def test_requests(self):
        for said, (kind, theme) in {
            "Continue our story": ("continue", ""), "Tell me the next chapter": ("continue", ""),
            "Nova, it's time for our night story": ("continue", ""), "Tell me a bedtime story": ("continue", ""),
            "Start a new story about pirates on the moon": ("new", "pirates on the moon"),
            "Tell me a story where I'm the hero": ("new", ""),
            "What happened in our story?": ("recap", ""), "Where did we leave off in the story?": ("recap", ""),
        }.items():
            request = saga.parse(said)
            self.assertIsNotNone(request, said)
            self.assertEqual((request.kind, request.theme), (kind, theme), said)

    def test_left_alone(self):
        for said in ("Tell me a story about a dragon", "What's the news story today?", "I read a nice story", "Quiz me", "Tell me a joke"):
            self.assertIsNone(saga.parse(said), said)

    def test_small_answers(self):
        self.assertEqual(saga.day_detail("Nothing much, just start"), "")
        self.assertEqual(saga.day_detail("My boss bought everyone samosas"), "My boss bought everyone samosas")
        self.assertTrue(saga.is_choice("I open the blue door"))
        self.assertFalse(saga.is_choice("What's the weather tomorrow?"))
        self.assertTrue(saga.is_stop("Okay good night Nova"))


class FlowTests(unittest.TestCase):
    def setUp(self):
        self.prompts, self.count = [], 0

        async def complete(messages, **_kwargs):
            self.prompts.append(messages[0]["content"])
            self.count += 1
            return "You met Biscuit." if "Sum up" in messages[0]["content"] else f"{TALE[self.count % len(TALE)]} {self.count}. {TALE[(self.count + 2) % len(TALE)]} {self.count}. Rain falls. You run. Number {self.count}, says the tale."

        for patcher in (patch.object(saga.llm, "complete", new=complete), patch.object(B, "_now", return_value=NOW),
                        patch.object(B, "decide_route", new=AsyncMock(return_value=NO_LOOKUP))):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.folder = Path(tempfile.mkdtemp())
        self.fresh()

    def fresh(self, persona="nova"):
        """A new evening: the saved files are all that remains."""
        self.brain = B.Brain(MemoryStore.load(self.folder / f"memory-{persona}.json"), None, PERSONAS[persona])
        self.messages = [{"role": "system", "content": "You are Nova."}]

    def say(self, text, hear=None):
        self.messages.append({"role": "user", "content": text})
        self.messages, report = asyncio.run(self.brain.prepare_turn(self.messages))

        async def lines():
            return [line.text async for line in report.voices.run()]
        told = asyncio.run(lines()) if report.voices else None
        self.messages += [{"role": "assistant", "content": debate.mark_speaker("tale", t)} for t in (told or [])[:hear]]
        return report, told

    def test_two_nights(self):
        _, told = self.say("Tell me a bedtime story")
        self.assertIn("one thing from your day", told[0])
        _, told = self.say("My boss bought everyone samosas")
        self.assertEqual(told[0], "Chapter 1.")
        self.assertEqual(len(told), 4)
        self.assertTrue(any("samosas" in p for p in self.prompts))
        report, told = self.say("I open the blue door")
        self.assertIsNone(told)
        self.assertEqual(report.page_notes, ["Choice saved for the next chapter"])

        self.fresh()
        self.say("Continue our story")
        _, told = self.say("just start")
        self.assertEqual(told[0], "Chapter 2. Last time, you met Biscuit.")
        opening = next(p for p in self.prompts if "open the blue door" in p)
        self.assertIn("Carry on from where it stopped", opening)
        store = self.brain.saga_store()
        self.assertEqual([len(c["parts"]) for c in store.chapters], [3, 3])

    def test_interrupted_parts_are_told_again(self):
        self.say("Tell me a bedtime story")
        self.say("just start", hear=2)  # heard the chapter title and the first part
        _, told = self.say("Make it a bit funnier")
        self.assertEqual(len(told), 2)
        self.assertTrue(any("a bit funnier" in p for p in self.prompts))
        self.assertEqual(len(self.brain.saga_store().chapters[0]["parts"]), 3)

    def test_a_chapter_nobody_heard_starts_again(self):
        self.say("Tell me a bedtime story")
        self.say("My boss bought everyone samosas", hear=1)  # only the chapter title
        self.say("Good night")
        self.fresh()
        self.say("Continue our story")
        _, told = self.say("just start")
        self.assertEqual(told[0], "Chapter 1.")
        self.assertEqual(self.brain.saga_store().chapters[0]["day"], "My boss bought everyone samosas")

    def test_repeats_are_cut(self):
        self.assertEqual(saga._sentences('"Stop!" she says. "Why?" You run.'), ['"Stop!"', 'she says.', '"Why?"', 'You run.'])
        self.assertTrue(saga._alike("Even dreams need a little spill to stay alive.", "Even dreams need a little spill to stay alive!"))
        self.assertFalse(saga._alike("You open the door.", "The goat eats your map."))
        self.assertIn("hums", saga._worn_words("It hums. The sea hums and the dream hums.", {"companion": "Pepper"}))

    def test_good_night_and_new_story_keeps_the_old(self):
        self.say("Tell me a bedtime story")
        self.say("just start", hear=2)
        _, told = self.say("Good night Nova")
        self.assertIsNone(told)
        self.assertEqual(len(self.brain.saga_store().chapters[0]["parts"]), 1)
        self.say("Start a new story about pirates on the moon")
        store = self.brain.saga_store()
        self.assertEqual(store.world["setting"], "pirates on the moon")
        self.assertEqual(len(store.data["shelf"]), 1)

    def test_other_personas_point_to_nova(self):
        self.say("Tell me a bedtime story")
        self.say("just start")
        self.fresh("kai")
        _, told = self.say("Continue our story")
        self.assertIsNone(told)
        self.assertIn("Nova tells it", self.messages[-2]["content"])

    def test_the_tale_is_not_a_memory(self):
        self.say("Tell me a bedtime story")
        self.say("My boss bought everyone samosas")
        self.say("I open the blue door")
        kept = str(self.brain._worth_learning(B.recent_dialogue(self.messages, turns=40)))
        self.assertIn("samosas", kept)  # their real day may be remembered
        self.assertNotIn("says the tale", kept)
        self.assertNotIn("blue door", kept)


if __name__ == "__main__":
    unittest.main()
