import asyncio
import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

from astrix import brain as B
from astrix import coach
from astrix.personas import PERSONAS
from astrix.reminders import ReminderStore

NOON = datetime(2026, 12, 11, 12, 0, tzinfo=ZoneInfo("Asia/Kolkata"))


class KaiExtrasTests(unittest.TestCase):
    def setUp(self):
        folder = Path(tempfile.mkdtemp())
        self.reminders = ReminderStore(folder / "r.json")
        self.habits = coach.HabitLog(folder / "h.json")
        self.brain = B.Brain(None, self.reminders, PERSONAS["kai"], self.habits)

    def _turn(self, text):
        with patch.object(B, "_now", return_value=NOON), patch.object(B, "decide_route", new=AsyncMock()):
            return asyncio.run(self.brain.prepare_turn([{"role": "user", "content": text}]))

    def test_intervals_schedule_spoken_cues_and_stop(self):
        messages, report = self._turn("start 4 rounds of 40 seconds on 20 seconds off")
        cues = [r for r in self.reminders.pending() if r.kind == "cue"]
        self.assertEqual(len(cues), 8)  # 4 go + 3 rest + done
        self.assertEqual(cues[0].text, "Round 1 of 4. Go!")
        self.assertEqual(B.reminder_speech(cues[-1]), "Workout done! 4 rounds. Great work.")
        self.assertEqual(cues[1].due_at - cues[0].due_at, timedelta(seconds=40))
        self.assertIn("Interval workout: 4 × 40s on / 20s off", report.page_notes)
        self._turn("stop the workout")
        self.assertFalse([r for r in self.reminders.pending() if r.kind == "cue"])

    def test_check_in_is_a_repeating_reminder(self):
        messages, report = self._turn("check in with me every evening")
        check_in = self.reminders.pending()[0]
        self.assertEqual((check_in.kind, check_in.repeat), ("checkin", "daily"))
        self.assertEqual(check_in.due_at.hour, 19)
        self.assertEqual(B.reminder_speech(check_in), "Check-in time! How did today go?")

    def test_goals_and_review(self):
        self.habits.log("run", date(2026, 12, 10))
        self.habits.log("run", date(2026, 12, 11))
        messages, report = self._turn("My goal is to run 5 km by March")
        self.assertIn("It connects to the habit run", messages[-2]["content"])
        messages, _ = self._turn("what are my goals?")
        self.assertIn("Run 5 km by March", messages[-2]["content"])
        self.assertIn("run streak 2 days", messages[-2]["content"])
        messages, report = self._turn("weekly review")
        self.assertIn("run: 2 of 7 days", messages[-2]["content"])
        messages, report = self._turn("I reached my running goal")
        self.assertEqual(report.page_notes, ["Goal reached: Run 5 km by March"])
        self.assertTrue(self.habits.goals[0]["done"])


if __name__ == "__main__":
    unittest.main()
