import asyncio
import json
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, patch

from astrix import brain as B
from astrix import debate, followups, podcast
from astrix.coach import HabitLog
from astrix.memory import MemoryStore
from astrix.notes import NotesStore
from astrix.personas import PERSONAS
from astrix.router import NO_LOOKUP

NOW = datetime(2026, 12, 20, 19, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))  # a Sunday
SCRIPT = "Nova: You said the printer won.\nKai: What a match!\nNova: Round two on Monday.\nKai: They trained for 99 days!"


class ParseTests(unittest.TestCase):
    def test_requests(self):
        for said in ("Play my weekly podcast", "Make a podcast about my week", "Let's hear the weekly show", "Turn my week into a podcast",
                     "Play last week's show again", "Start my show"):
            self.assertTrue(podcast.is_request(said), said)
        for said in ("Recommend a good podcast", "How do I start a podcast?", "Play some music", "What's on TV tonight?", "How was my week?"):
            self.assertFalse(podcast.is_request(said), said)

    def test_made_up_numbers_are_cut(self):
        lines = podcast.parse_script(SCRIPT + "\nNova: Five days in a row!", ["workout: done on 3 of 7 days"])
        self.assertEqual([l.text for l in lines], ["You said the printer won.", "What a match!", "Round two on Monday."])  # nor the reply to one
        self.assertEqual([l.speaker for l in lines], ["nova", "kai", "nova"])


    def test_only_real_quotes_and_each_joke_once(self):
        facts = ['on Monday you said: "I missed my bus and walked home in the rain"']
        reply = ('Kai: You said “I missed my bus and walked home.” Brave.\nNova: "I never liked buses anyway," you said.\n'
                 'Kai: Poor you.\nNova: The bus remains at large.\nKai: Again, "I missed my bus and walked home in the rain"!')
        self.assertEqual([l.text for l in podcast.parse_script(reply, facts)],
                         ['You said "I missed my bus and walked home." Brave.', "The bus remains at large."])


class FactsTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())

    def test_habits_and_todos(self):
        habits, today = HabitLog(self.folder / "h.json"), date(2026, 12, 20)
        habits.habits = {"workout": ["2026-12-09", "2026-12-15", "2026-12-17", "2026-12-18"], "reading": ["2026-12-10", "2026-12-11"]}
        done, slipped = podcast.habit_facts(habits, today)
        self.assertEqual(done, ["workout: done on 3 of 7 days, up from 1 the week before"])
        self.assertEqual(slipped, ["reading: not once this week, after 2 days the week before"])
        notes = NotesStore(self.folder / "n.json")
        notes.lists = {"to-do": [{"id": "1", "text": "call the dentist", "done": False, "added": "2026-12-11"},
                                 {"id": "2", "text": "new thing", "done": False, "added": "2026-12-20"}]}
        self.assertEqual(podcast.todo_facts(notes, today), ["still on the to-do list after 9 days: call the dentist"])


class FlowTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        (self.folder / "history").mkdir()
        rows = [("kai", "2026-12-16 20:00", "I fought with the office printer for an hour", False),
                ("sage", "2026-12-18 20:00", "My boss finally liked my report today", False),
                ("sage", "2026-12-18 21:00", "I will fix your website by tomorrow, sir", True),
                ("nova", "2026-12-19 20:00", "Set a timer for ten minutes my dear", False),
                ("nova", "2026-12-01 20:00", "I bought a very old motorbike", False)]
        for persona, when, text, act in rows:
            with (self.folder / "history" / f"{persona}.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"when": when, "summary": "", "turns": [{"role": "user", "text": text} | ({"act": True} if act else {})]}) + "\n")
        self.habits = HabitLog(self.folder / "h.json")
        self.habits.habits = {"workout": ["2026-12-15", "2026-12-17"]}
        self.prompts = []

        async def complete(messages, **_kwargs):
            self.prompts.append(messages[0]["content"])
            n = len(self.prompts)
            return "Ha, fair point." if "calls in" in messages[0]["content"] else f"Nova: Story {'x' * n} begins here.\nKai: And {'y' * n} answers back."

        for patcher in (patch.object(podcast.llm, "complete", new=complete), patch.object(B, "_now", return_value=NOW),
                        patch.object(B, "decide_route", new=AsyncMock(return_value=NO_LOOKUP))):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.store = followups.FollowUpStore(self.folder / "f.json")
        self.brain = B.Brain(MemoryStore.load(self.folder / "memory-nova.json"), None, PERSONAS["nova"], self.habits, None, self.store)
        self.messages = [{"role": "system", "content": "You are Nova."}]

    def say(self, text, hear=None):
        self.messages.append({"role": "user", "content": text})
        self.messages, report = asyncio.run(self.brain.prepare_turn(self.messages))

        async def lines():
            return [line async for line in report.voices.run()]
        said = asyncio.run(lines()) if report.voices else None
        self.messages += [{"role": "assistant", "content": debate.marked(l)} for l in (said or [])[:hear]]
        return said

    def test_whole_show_then_replay(self):
        said = self.say("Play my weekly podcast")
        self.assertIn("welcome", said[0].text)
        self.assertIn("next Sunday", said[-1].text)
        everything = " ".join(self.prompts)
        self.assertIn("office printer", everything)  # from a chat with Kai
        self.assertIn("workout: done on 2 of 7 days", "".join(l.text for l in said).lower())  # read out exactly
        for private in ("your website", "timer", "motorbike"):  # an act, a command, an old chat
            self.assertNotIn(private, everything)
        calls = len(self.prompts)
        again = self.say("Play the show again")
        self.assertEqual([l.text for l in again], [l.text for l in said])
        self.assertEqual(len(self.prompts), calls)
        self.assertIsNone(self.say("Thanks, that was fun"))

    def test_calling_in_and_carrying_on(self):
        first = self.say("Play my weekly podcast", hear=3)
        rest = self.say("Hey, the printer started it!")
        self.assertEqual(rest[0].text, "Ha, fair point.")
        self.assertEqual(rest[1].text, first[3].text)  # nothing is lost or said twice
        self.assertIsNone(self.say("Stop the show", hear=0))
        self.assertIsNone(self.brain.show)

    def test_sunday_offer(self):
        self.store.add(followups.offer(podcast.OFFER, podcast.OFFER_QUESTION, "nova", NOW))
        self.assertIn("Want to hear it?", self.brain.greeting_cue())
        self.messages.append({"role": "assistant", "content": f"Good evening! {podcast.OFFER_QUESTION}"})
        self.assertIn("welcome", self.say("Yes please")[0].text)

    def test_the_server_offers_it_once_on_sunday_evening(self):
        from astrix import server

        with patch.dict(server.STATE, {"brains": {"nova": self.brain}}, clear=True), patch.object(server, "local_now") as clock:
            for moment, expected in ((NOW - timedelta(days=1), 0), (NOW.replace(hour=10), 0), (NOW, 1), (NOW + timedelta(minutes=5), 1)):
                clock.return_value = moment
                server._offer_weekly_show(self.store)
                self.assertEqual(len(self.store.items), expected, moment)

    def test_empty_week(self):
        with patch.object(B, "_now", return_value=NOW + timedelta(days=60)):
            self.assertIsNone(self.say("Play my weekly podcast"))
        self.assertIn("not enough from this week", self.messages[-2]["content"])

    def test_the_show_is_not_a_memory(self):
        self.say("Play my weekly podcast")
        self.assertNotIn("begins here", str(self.brain._worth_learning(B.recent_dialogue(self.messages, turns=40))))


if __name__ == "__main__":
    unittest.main()
