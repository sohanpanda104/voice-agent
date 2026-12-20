import asyncio
import tempfile
import unittest
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from unittest.mock import AsyncMock, patch

from astrix import brain as B
from astrix.news import Headline, is_briefing_request, news_note, news_topic
from astrix.notes import NotesStore
from astrix.personas import PERSONAS
from astrix.reminders import ReminderStore


class NewsTests(unittest.TestCase):
    def test_topics(self):
        self.assertEqual(news_topic("What is the news today?"), "")
        self.assertEqual(news_topic("any cricket news?"), "cricket")
        self.assertEqual(news_topic("give me the tech news"), "tech")
        self.assertEqual(news_topic("news about the stock market"), "stock market")
        self.assertIsNone(news_topic("Who is the news anchor on NDTV?"))
        self.assertIsNone(news_topic("What is the weather?"))

    def test_briefing_detection(self):
        self.assertTrue(is_briefing_request("good morning", 8))
        self.assertFalse(is_briefing_request("good morning", 20))
        self.assertTrue(is_briefing_request("what does my day look like", 20))
        self.assertTrue(is_briefing_request("brief me", 15))

    def test_note_and_brain(self):
        items = [Headline("India win the series", "ESPN", "https://example.org/1")]
        self.assertIn("India win the series (ESPN)", news_note("cricket", items))
        brain = B.Brain(None, None, PERSONAS["astrix"])
        with (
            patch.object(B.news, "headlines", new=AsyncMock(return_value=items)),
            patch.object(B, "decide_route", new=AsyncMock()) as decide,
        ):
            messages, report = asyncio.run(brain.prepare_turn([{"role": "user", "content": "any cricket news?"}]))
        decide.assert_not_called()
        self.assertIn("India win the series", messages[-2]["content"])
        self.assertEqual(report.sources[0]["url"], "https://example.org/1")

    def test_briefing_collects_the_day(self):
        folder = Path(tempfile.mkdtemp())
        notes = NotesStore(folder / "n.json")
        notes.add_items("to-do", ["call the bank"])
        reminders = ReminderStore(folder / "r.json")
        brain = B.Brain(None, reminders, PERSONAS["astrix"], None, notes)
        noon = datetime(2026, 12, 11, 12, 0, tzinfo=ZoneInfo("Asia/Kolkata"))  # not near midnight
        with patch.object(B, "_now", return_value=noon), patch.object(B, "decide_route", new=AsyncMock()):
            asyncio.run(brain.prepare_turn([{"role": "user", "content": "Remind me in 1 hour to stretch"}]))
        with (
            patch.object(B, "_now", return_value=noon),
            patch.object(B.news, "headlines", new=AsyncMock(return_value=[Headline("Big news", "BBC", "u")])),
            patch.object(B, "decide_route", new=AsyncMock()),
        ):
            messages, report = asyncio.run(brain.prepare_turn([{"role": "user", "content": "brief me"}]))
        note = messages[-2]["content"]
        for expected in ("BRIEFING", "stretch", "call the bank", "Big news (BBC)"):
            self.assertIn(expected, note)
        self.assertIn("Daily briefing", report.page_notes)


if __name__ == "__main__":
    unittest.main()
