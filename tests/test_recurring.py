import asyncio
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

from astrix import brain as B
from astrix.personas import PERSONAS
from astrix.reminders import ReminderStore, cancel_target, describe_repeat, next_due, parse_new

NOW = datetime(2026, 12, 11, 21, 15, tzinfo=ZoneInfo("Asia/Kolkata"))  # a Friday night


class RecurringTests(unittest.TestCase):
    def test_parsing(self):
        cases = {
            "Remind me every day at 9 to take my vitamins": ("2026-12-12T09:00", "every day", "take my vitamins"),
            "remind me every morning to drink water": ("2026-12-12T08:00", "every day", "drink water"),
            "Remind me every Monday at 10 am to send the report": ("2026-12-14T10:00", "every Monday", "send the report"),
            "remind me on weekdays at 7 to wake up": ("2026-12-14T07:00", "every weekday", "wake up"),
            "remind me every weekend at 11 to call mom": ("2026-12-12T11:00", "every weekend", "call mom"),
            "remind me every 2 hours to stretch": ("2026-12-11T23:15", "every 2 hours", "stretch"),
            "remind me every hour to drink water": ("2026-12-11T22:15", "every hour", "drink water"),
        }
        for text, (due, rule, label) in cases.items():
            r = parse_new(text, NOW)
            self.assertEqual((r.due[:16], describe_repeat(r.repeat), r.text), (due, rule, label), text)
        self.assertEqual(parse_new("remind me every day to read", NOW).status, "unclear")
        self.assertEqual(parse_new("Remind me at 6 pm to call mom", NOW).repeat, "")

    def test_next_due(self):
        monday_10 = datetime(2026, 12, 14, 10, 0, tzinfo=NOW.tzinfo)
        self.assertEqual(next_due("weekly:0", monday_10, monday_10), monday_10 + timedelta(days=7))
        friday = datetime(2026, 12, 18, 7, 0, tzinfo=NOW.tzinfo)
        self.assertEqual(next_due("weekdays", friday, friday).weekday(), 0)  # skips the weekend
        self.assertEqual(next_due("every:7200", NOW, NOW + timedelta(hours=5)), NOW + timedelta(hours=6))

    def test_cancel_one_series_not_all(self):
        self.assertEqual(cancel_target("cancel my every day vitamins reminder"), "vitamins")
        self.assertEqual(cancel_target("delete all reminders"), "*")

    def test_firing_schedules_next_and_missed_carries_on(self):
        store = ReminderStore(Path(tempfile.mkdtemp()) / "r.json")
        daily = parse_new("Remind me every day at 9 to take my vitamins", NOW)
        store.add(daily)
        fired = store.take_due(daily.due_at + timedelta(seconds=1))
        with patch.object(B, "_now", return_value=daily.due_at + timedelta(seconds=1)):
            B.after_reminder_fired(fired[0], store, None)
        nxt = store.pending()
        self.assertEqual(len(nxt), 1)
        self.assertEqual(nxt[0].due_at, daily.due_at + timedelta(days=1))
        store.mark_missed_on_start(nxt[0].due_at + timedelta(days=2, hours=1))
        self.assertEqual(len(store.pending()), 1)  # series continues
        self.assertGreater(store.pending()[0].due_at, nxt[0].due_at + timedelta(days=2))

    def test_brain_confirms_repeat(self):
        brain = B.Brain(None, ReminderStore(Path(tempfile.mkdtemp()) / "r.json"), PERSONAS["astrix"])
        with patch.object(B, "decide_route", new=AsyncMock()):
            messages, report = asyncio.run(brain.prepare_turn(
                [{"role": "user", "content": "Remind me every day at 9 to take my vitamins"}]))
        self.assertIn("repeating reminder 'take my vitamins', every day", messages[-2]["content"])
        self.assertTrue(report.page_notes[0].startswith("Reminder set every day: take my vitamins"))


if __name__ == "__main__":
    unittest.main()
