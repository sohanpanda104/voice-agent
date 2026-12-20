"""Timers, reminders and follow-ups said the way people really talk (pauses, fillers, corrections)."""

import asyncio
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, patch

from astrix import brain as B
from astrix import followups as F
from astrix import reminders as R
from astrix.personas import PERSONAS
from astrix.router import NO_LOOKUP

NOW = datetime(2026, 12, 18, 17, 17, tzinfo=timezone(timedelta(hours=5, minutes=30)))


class ParseTests(unittest.TestCase):
    def test_reminders(self):
        for said, (text, seconds) in {
            "Wake me up in like a minute.": ("wake up", 60),
            "Add a reminder. Wake me up in like a minute.": ("wake up", 60),
            "Remind me to drink water in like the next 15 minutes. Sorry, 15 seconds.": ("drink water", 15),
            "Set a reminder for next 10 minutes": ("Reminder", 600),
            "Remind me. To call Mom. In about 20 minutes.": ("call Mom", 1200),
            "Set a timer for like 10 minutes": ("Timer", 600),
        }.items():
            found = R.parse_new(said, NOW)
            self.assertEqual((found.text, found.due_at - NOW), (text, timedelta(seconds=seconds)), said)
        self.assertEqual(R.parse_new("Remind me at 6.30 to call Mom", NOW).due_at.minute, 30)

    def test_follow_ups(self):
        for said, seconds in {"Ask me. Play. Day went today. In like next 15 minutes. Sorry, 15 seconds.": 15,
                              "Ask me how my day went in like a minute": 60, "Ask me in two minutes how was my day": 120}.items():
            found = F.parse_request(said, NOW, "astrix")
            self.assertEqual(found.question, "How did your day go?", said)
            self.assertEqual(found.due_at - NOW, timedelta(seconds=seconds), said)
        self.assertEqual(F.parse_request("Ask me. Play. Day went today.", NOW, "astrix"), "when")


class FlowTests(unittest.TestCase):
    def setUp(self):
        folder = Path(tempfile.mkdtemp())
        self.reminders, self.follow_ups = R.ReminderStore(folder / "r.json"), F.FollowUpStore(folder / "f.json")
        self.brain = B.Brain(None, self.reminders, PERSONAS["astrix"], follow_ups=self.follow_ups)
        for patcher in (patch.object(B, "_now", return_value=NOW), patch.object(B, "decide_route", new=AsyncMock(return_value=NO_LOOKUP))):
            patcher.start()
            self.addCleanup(patcher.stop)

    def say(self, text):
        messages, report = asyncio.run(self.brain.prepare_turn([{"role": "user", "content": text}]))
        return messages[0]["content"], report.page_notes

    def test_the_call_that_went_wrong(self):
        self.assertIn("Ask when", self.say("Ask me. Play. Day went today.")[0])
        self.say("In like next 15 minutes.")
        [item] = self.follow_ups.pending()
        self.assertEqual(item.due_at - NOW, timedelta(minutes=15))
        note, page = self.say("Sorry, 15 seconds.")
        self.assertIn("in 15 seconds", note)
        self.assertEqual(page, ["Changed: day (in 15 seconds)"])
        self.assertEqual(self.follow_ups.take_due(NOW + timedelta(seconds=15))[0].question, "How did your day go?")

    def test_reminder_in_pieces(self):
        self.assertIn("Ask when", self.say("Remind me to call Mom")[0])
        self.say("In 10 minutes")
        self.say("No, make it 20 minutes")
        [item] = self.reminders.pending()
        self.assertEqual((item.text, item.due_at - NOW), ("call Mom", timedelta(minutes=20)))

    def test_ordinary_talk_changes_nothing(self):
        self.say("Remind me in 10 minutes to call Mom")
        self.say("No, I was at the gym for 2 hours and then I slept for another hour today")
        self.assertEqual(self.reminders.pending()[0].due_at - NOW, timedelta(minutes=10))
        self.say("Sorry, 5 minutes")  # too late: something else was said in between
        self.assertEqual(self.reminders.pending()[0].due_at - NOW, timedelta(minutes=10))

    def test_asked_for_at_night(self):
        night = NOW.replace(hour=23)
        with patch.object(B, "_now", return_value=night):
            self.say("Ask me in two minutes how my day went")
        self.assertEqual(len(self.follow_ups.take_due(night + timedelta(minutes=2))), 1)


if __name__ == "__main__":
    unittest.main()
