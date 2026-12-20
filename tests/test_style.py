import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from astrix import brain as B
from astrix import style
from astrix.memory import MemoryStore, parse_style_notes
from astrix.personas import PERSONAS


class StyleRequestTests(unittest.TestCase):
    def test_explicit_requests(self):
        cases = {
            "Keep it short please": ("length", "short"),
            "can you be more brief": ("length", "short"),
            "Give me more detail next time": ("length", "detailed"),
            "Talk to me in Hinglish": ("language", "Hinglish"),
            "reply in english only": ("language", "English"),
            "Be more casual": ("tone", "casual"),
            "Call me Sohan": ("name", "Sohan"),
            "Stop saying great question": ("avoid", "great question"),
            "no jokes": ("humour", "none"),
        }
        for text, (key, value) in cases.items():
            update = style.parse_style_request(text)
            self.assertIsNotNone(update, text)
            self.assertEqual((update.key, update.value), (key, value), text)

    def test_not_style_requests(self):
        for text in ["Call me back later", "What's the weather?", "Remind me at 6 pm", "Is it short?"]:
            self.assertIsNone(style.parse_style_request(text), text)

    def test_block_and_avoid_list(self):
        profile = style.apply_update({}, style.parse_style_request("call me Sohan"))
        profile = style.apply_update(profile, style.parse_style_request("keep it short"))
        profile = style.apply_update(profile, style.parse_style_request("stop saying awesome"))
        block = style.style_block(profile)
        self.assertIn("Call the user Sohan.", block)
        self.assertIn("short replies", block)
        self.assertIn("Never say 'awesome'.", block)


class PatternTests(unittest.TestCase):
    def _sessions(self, n, text, hour=8, topic="weather"):
        stats = {}
        for _ in range(n):
            s = style.SessionStats()
            for _ in range(3):
                s.add_turn(text, topic)
            stats = style.merge_stats(stats, s, hour)
        return stats

    def test_patterns_need_a_few_chats(self):
        self.assertEqual(style.pattern_lines(self._sessions(2, "yaar kal kya plan hai")), [])

    def test_short_hinglish_morning_weather_user(self):
        stats = self._sessions(4, "yaar kal baarish hogi kya")
        lines = " ".join(style.pattern_lines(stats))
        self.assertIn("short bursts", lines)
        self.assertIn("Hinglish", lines)
        self.assertIn("morning", lines)
        self.assertIn("weather", lines)
        self.assertEqual(style.usual_topic(stats, 9), "weather")
        self.assertIsNone(style.usual_topic(stats, 20))

    def test_long_english_speaker(self):
        text = ("I was wondering whether you could explain in some detail how compound interest "
                "works over a long period when the rate changes every year")
        lines = " ".join(style.pattern_lines(self._sessions(3, text, topic=None)))
        self.assertIn("long, detailed sentences", lines)
        self.assertNotIn("Hinglish", lines)

    def test_notes_dedupe_and_cap(self):
        notes = style.add_notes([], ["Jokes around a lot", "jokes around a lot.", "x"])
        self.assertEqual(notes, ["Jokes around a lot"])
        self.assertEqual(len(style.add_notes([], [f"note number {i}" for i in range(20)])), style.MAX_NOTES)
        self.assertEqual(parse_style_notes('{"summary": "s", "facts": [], "style": ["Gets to the point"]}'),
                         ["Gets to the point"])


class BrainStyleTests(unittest.TestCase):
    def setUp(self):
        self.memory = MemoryStore.load(Path(tempfile.mkdtemp()) / "memory.json")
        self.brain = B.Brain(self.memory, None, PERSONAS["astrix"])

    def test_style_request_applies_immediately_and_persists(self):
        with patch.object(B, "decide_route", new=AsyncMock()) as decide:
            messages, report = asyncio.run(self.brain.prepare_turn(
                [{"role": "system", "content": "s"}, {"role": "user", "content": "Call me Sohan"}]))
        decide.assert_not_called()
        self.assertEqual(report.style_update, "call the user Sohan from now on")
        self.assertIn("STYLE:", messages[-2]["content"])
        self.assertIn("Call the user Sohan.", self.brain.system_prompt())
        self.assertIn("calling them Sohan", self.brain.greeting_cue())
        reloaded = MemoryStore.load(self.memory.path)
        self.assertEqual(reloaded.profile["prefs"]["name"], "Sohan")

    def test_end_session_learns_patterns_and_notes(self):
        reply = '{"summary": "Chatted.", "facts": [], "style": ["Gets straight to the point"]}'
        for _ in range(3):
            self.brain.start_session()
            for text in ("weather kal kaisa hai yaar", "acha theek hai"):
                self.brain.session.add_turn(text, "weather")
            msgs = [{"role": "user", "content": "weather kal kaisa hai yaar"}, {"role": "assistant", "content": "ok"}]
            with patch.object(B.llm, "complete", new=AsyncMock(return_value=reply)):
                asyncio.run(self.brain.end_session(msgs))
        profile = self.memory.profile
        self.assertEqual(profile["stats"]["sessions"], 3)
        self.assertEqual(profile["notes"], ["Gets straight to the point"])
        prompt = self.brain.system_prompt()
        self.assertIn("Hinglish", prompt)
        self.assertIn("Gets straight to the point", prompt)
        self.memory.clear()
        self.assertEqual(self.memory.profile, {})


if __name__ == "__main__":
    unittest.main()
