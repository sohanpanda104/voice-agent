import asyncio
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, patch

from astrix import brain as B
from astrix import followups as F
from astrix.personas import PERSONAS
from astrix.reminders import ReminderStore

IST = timezone(timedelta(hours=5, minutes=30))
NOW = datetime(2026, 12, 16, 11, 0, tzinfo=IST)  # a Wednesday


class WhenTests(unittest.TestCase):
    def test_dates(self):
        for said, expected in {
            "tomorrow": "2026-12-17 17:00", "on Friday at 3": "2026-12-18 15:00",
            "my exam is on Wednesday": "2026-12-23 17:00", "next Friday": "2026-12-25 17:00",
            "next Monday at 10 am": "2026-12-21 10:00", "the day after tomorrow": "2026-12-18 17:00",
            "tonight": "2026-12-16 20:00", "tomorrow morning": "2026-12-17 09:00",
            "in two weeks": "2026-12-30 17:00", "on 3 January": "2027-01-03 17:00",
            "December 20th": "2026-12-20 17:00", "on the 5th": "2027-01-05 17:00",
            "this weekend": "2026-12-20 17:00", "in two hours": "2026-12-16 13:00", "at 4 pm": "2026-12-16 16:00",
            "kal mera exam hai": "2026-12-17 17:00", "परसों": "2026-12-18 17:00",
        }.items():
            when = F.parse_when(said, NOW)
            self.assertIsNotNone(when, said)
            self.assertEqual(when[0].strftime("%Y-%m-%d %H:%M"), expected, said)
        for said in ("I like cricket", "every Friday", "I had an interview yesterday", "I work on Mondays", "kal mera exam tha"):
            self.assertIsNone(F.parse_when(said, NOW), said)

    def test_never_asks_at_night(self):
        self.assertEqual(F.ask_time(NOW.replace(hour=15)).hour, 17)
        self.assertEqual(F.ask_time(NOW.replace(hour=20)), NOW.replace(hour=10) + timedelta(days=1))
        self.assertEqual(F.ask_time(NOW.replace(hour=23)), NOW.replace(hour=10) + timedelta(days=1))
        self.assertEqual(F.ask_time(NOW.replace(hour=5)).hour, 10)


class ExtractionTests(unittest.TestCase):
    SAID = "I'm nervous, I have a job interview at Infosys on Friday at 3"

    def reply(self, **changes):
        row = {"event": "job interview at Infosys", "when": "on Friday at 3",
               "question": "How did your interview at Infosys go?"} | changes
        return json.dumps({"events": [row]})

    def test_accepts_what_was_said(self):
        [found] = F.accept(self.reply(), self.SAID, "astrix", NOW)
        self.assertEqual(found.question, "How did your interview at Infosys go?")
        self.assertEqual(found.due, "2026-12-18T17:00:00+05:30")

    def test_rejects_inventions(self):
        [found] = F.accept(self.reply(when="on Monday"), self.SAID, "astrix", NOW)
        self.assertEqual(found.due, "2026-12-18T17:00:00+05:30")  # the user said Friday, so Friday it is
        self.assertEqual(F.accept(self.reply(event="trip to Goa"), self.SAID, "astrix", NOW), [])
        self.assertEqual(F.accept("not json", self.SAID, "astrix", NOW), [])

    def test_only_the_users_own_events(self):
        said = "I love cricket. India plays Australia tomorrow"
        reply = self.reply(event="India plays Australia", when="tomorrow")
        self.assertEqual(F.accept(reply, said, "astrix", NOW), [])

    def test_time_words_are_dropped_from_the_question(self):
        reply = self.reply(event="exam tomorrow", when="tomorrow", question="How was your exam tomorrow?")
        [found] = F.accept(reply, "I have an exam tomorrow", "astrix", NOW)
        self.assertEqual((found.text, found.question), ("exam", "How was your exam?"))
        self.assertEqual(F._without_time("big exam at ten in the morning"), "big exam")
        self.assertEqual(F._without_time("trip to Goa on 3 January"), "trip to Goa")

    def test_reworded_and_hindi_dates(self):
        reply = self.reply(event="big exam", when="tomorrow at 10 AM")
        [found] = F.accept(reply, "I have a big exam tomorrow at ten in the morning.", "astrix", NOW)
        self.assertEqual(found.due, "2026-12-17T12:00:00+05:30")
        [found] = F.accept(self.reply(event="job interview", when="kal"), "कल मेरा इंटरव्यू है", "astrix", NOW)
        self.assertEqual(found.due[:10], "2026-12-17")

    def test_two_events_keep_their_own_dates(self):
        said = "I have a test on Friday and a date on Sunday"
        rows = [{"event": "test", "when": "on Friday"}, {"event": "date", "when": "on Sunday"}]
        found = F.accept(json.dumps({"events": rows}), said, "astrix", NOW)
        self.assertEqual([f.due[:10] for f in found], ["2026-12-18", "2026-12-20"])

    def test_bad_questions_are_replaced(self):
        [found] = F.accept(self.reply(question="Are you ready for my interview?"), self.SAID, "astrix", NOW)
        self.assertEqual(found.question, "How did your job interview at Infosys go?")
        self.assertIn("holding up", F.make("grandmother's funeral", NOW, "astrix", NOW).question)

    def test_most_chats_cost_no_llm_call(self):
        with patch.object(F.llm, "complete", new=AsyncMock()) as complete:
            for line in ("Tell me a joke", "Remind me tomorrow at 9 to pay rent", "Will it rain tomorrow?"):
                self.assertEqual(asyncio.run(F.find_events([line], "astrix", NOW)), [])
        complete.assert_not_called()


class RequestTests(unittest.TestCase):
    def test_ask_me(self):
        wanted = F.parse_request("Ask me tomorrow at 6 pm how my presentation went", NOW, "kai")
        self.assertEqual((wanted.text, wanted.question), ("presentation", "How did your presentation go?"))
        self.assertEqual(wanted.due, "2026-12-17T18:00:00+05:30")
        self.assertEqual(F.parse_request("Check in with me about my exam on Friday", NOW, "kai").text, "exam")
        self.assertEqual(F.parse_request("Ask me in two minutes how was my lunch", NOW, "kai").question, "How did your lunch go?")
        self.assertEqual(F.parse_request("Ask me about my exam", NOW, "kai"), "when")
        for said in ("Ask me a riddle", "Ask me another question about history", "What is the capital?"):
            self.assertIsNone(F.parse_request(said, NOW, "kai"), said)

    def test_stop(self):
        self.assertEqual(F.parse_stop("Don't ask me about the interview"), "the interview")
        self.assertIsNone(F.parse_stop("Tell me a story"))


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(tempfile.mkdtemp()) / "followups.json"
        self.store = F.FollowUpStore(self.path)

    def add(self, event, when, persona="astrix"):
        return self.store.add(F.make(event, when, persona, NOW))

    def test_rescheduling_moves_it(self):
        self.add("job interview", NOW + timedelta(days=1))
        self.add("interview at Infosys", NOW + timedelta(days=3))
        self.assertEqual(len(self.store.items), 1)
        self.assertEqual(self.store.items[0].due_at.date(), (NOW + timedelta(days=3)).date())
        self.add("meeting with Raj", NOW + timedelta(days=1))
        self.add("meeting with Priya", NOW + timedelta(days=1))
        self.assertEqual(len(self.store.items), 3)

    def test_one_question_at_a_time_in_waking_hours(self):
        self.add("exam", NOW.replace(hour=12))
        self.add("flight", NOW.replace(hour=13))
        self.assertEqual(self.store.take_due(NOW.replace(hour=23)), [])
        self.assertEqual([f.text for f in self.store.take_due(NOW.replace(hour=18))], ["exam"])
        self.assertEqual(self.store.take_due(NOW.replace(hour=18)), [])
        self.assertTrue(self.store.open_question("astrix", NOW.replace(hour=18), asked_only=True))
        self.assertEqual([f.text for f in self.store.take_due(NOW.replace(hour=18))], ["flight"])

    def test_survives_a_restart_and_goes_stale(self):
        self.add("exam", NOW)
        again = F.FollowUpStore(self.path)
        self.assertEqual(again.items[0].question, "How did your exam go?")
        again.drop_stale(NOW + timedelta(days=10))
        self.assertEqual(again.pending(), [])

    def test_the_greeting_asks(self):
        self.add("exam", NOW - timedelta(days=1))
        with patch.object(B, "_now", return_value=NOW):
            nova = B.Brain(None, None, PERSONAS["nova"], follow_ups=self.store)
            self.assertNotIn("exam", nova.greeting_cue())  # Astrix heard it, so Astrix asks
            astrix = B.Brain(None, None, PERSONAS["astrix"], follow_ups=self.store)
            cue = astrix.greeting_cue()
            self.assertIn("How did your exam go?", cue)
            self.assertTrue(cue.startswith("(") and cue.endswith(")"))
            self.assertNotIn("exam", astrix.greeting_cue())  # only once

    def test_the_answer_is_not_looked_up(self):
        self.add("exam", NOW - timedelta(days=1))
        brain = B.Brain(None, None, PERSONAS["astrix"], follow_ups=self.store)
        with patch.object(B, "_now", return_value=NOW), patch.object(B, "decide_route", new=AsyncMock()) as route:
            brain.greeting_cue()
            messages, _ = asyncio.run(brain.prepare_turn([
                {"role": "assistant", "content": "Morning! How did your exam go?"},
                {"role": "user", "content": "Really well, I think I passed."}]))
        route.assert_not_called()
        self.assertIn("this is their answer", messages[-2]["content"])

    def test_spoken_commands(self):
        reminders = ReminderStore(self.path.with_name("r.json"))
        brain = B.Brain(None, reminders, PERSONAS["astrix"], follow_ups=self.store)

        def say(text):
            return asyncio.run(brain.prepare_turn([{"role": "user", "content": text}]))

        with patch.object(B, "_now", return_value=NOW):
            _, report = say("Ask me on Friday how my exam went")
            self.assertEqual(report.page_notes, ["Will ask about: exam (6 PM on Friday, 18 December)"])
            say("Cancel all my reminders")
            self.assertEqual(len(self.store.pending()), 1)  # a reminder command leaves it alone
            _, report = say("Don't ask me about the exam")
            self.assertEqual(report.page_notes, ["Won't ask about: exam"])
        self.assertEqual(self.store.pending(), [])


if __name__ == "__main__":
    unittest.main()
