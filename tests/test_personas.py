import asyncio
import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

from astrix import brain as B
from astrix import coach
from astrix.config import settings
from astrix.personas import PERSONAS, get_persona
from astrix.reader import best_passages, extract_text, research_note
from astrix.reminders import ReminderStore
from astrix.router import Route
from astrix.web_search import WebResult


class PersonaTests(unittest.TestCase):
    def test_three_personas_with_separate_memory(self):
        self.assertEqual(set(PERSONAS), {"astrix", "sage", "kai", "nova"})
        paths = {p.memory_path for p in PERSONAS.values()}
        self.assertEqual(len(paths), 4)
        self.assertEqual(PERSONAS["astrix"].memory_path, settings.memory_path)  # existing memories kept
        self.assertTrue(PERSONAS["sage"].deep_research and PERSONAS["kai"].coaching)
        self.assertEqual(get_persona("nobody").id, "astrix")

    def test_system_prompts_reflect_persona(self):
        sage = B.Brain(None, None, PERSONAS["sage"]).system_prompt()
        kai = B.Brain(None, None, PERSONAS["kai"]).system_prompt()
        self.assertIn("You are Sage", sage)
        self.assertIn("RESEARCH", sage)
        self.assertIn("You are Kai", kai)
        self.assertIn("COACH", kai)
        self.assertIn("focus sessions", kai)

    def test_voice_accents(self):
        from astrix.pipeline import kokoro_lang

        self.assertEqual(kokoro_lang("bm_george"), "en-gb")
        self.assertEqual(kokoro_lang("am_michael"), "en-us")
        self.assertEqual(kokoro_lang("hf_alpha"), "en-us")


class HabitTests(unittest.TestCase):
    def setUp(self):
        self.log = coach.HabitLog(Path(tempfile.mkdtemp()) / "habits.json")
        self.today = date(2026, 12, 10)

    def test_parsing(self):
        self.assertEqual(coach.parse_log("I did my workout today"), "workout")
        self.assertEqual(coach.parse_log("I meditated"), "meditation")
        self.assertEqual(coach.parse_log("Track 20 pushups"), "20 pushups")
        self.assertIsNone(coach.parse_log("I had a great day"))
        self.assertIsNone(coach.parse_log("I finished the report"))
        self.assertEqual(coach.parse_streak("What's my workout streak?"), "workout")
        self.assertEqual(coach.parse_streak("how's my streak"), "")
        self.assertEqual(coach.parse_focus_start("start a 45 minute focus session"), 45)
        self.assertEqual(coach.parse_focus_start("Let's do a pomodoro"), coach.FOCUS_MINUTES)
        self.assertTrue(coach.is_focus_stop("stop the focus session"))
        self.assertIsNone(coach.parse_focus_start("Set a timer for 5 minutes"))

    def test_streaks(self):
        for offset in (0, 1, 2, 4):
            self.log.log("run", self.today - timedelta(days=offset))
        self.assertFalse(self.log.log("run", self.today))  # already logged today
        self.assertEqual(self.log.streak("run", self.today), 3)
        # Not done yet today: the streak still counts through yesterday.
        self.assertEqual(self.log.streak("run", self.today + timedelta(days=1)), 3)
        self.assertEqual(self.log.streak("run", self.today + timedelta(days=2)), 0)
        self.assertEqual(sum(self.log.week("run", self.today)), 4)
        reloaded = coach.HabitLog(self.log.path)
        self.assertEqual(reloaded.streak("run", self.today), 3)


class CoachBrainTests(unittest.TestCase):
    def setUp(self):
        folder = Path(tempfile.mkdtemp())
        self.reminders = ReminderStore(folder / "reminders.json")
        self.habits = coach.HabitLog(folder / "habits.json")
        self.brain = B.Brain(None, self.reminders, PERSONAS["kai"], self.habits)

    def _turn(self, text):
        with patch.object(B, "decide_route", new=AsyncMock()) as decide:
            result = asyncio.run(self.brain.prepare_turn([{"role": "user", "content": text}]))
        decide.assert_not_called()
        return result

    def test_focus_session_then_break(self):
        messages, report = self._turn("Start a focus session")
        focus = self.reminders.pending()
        self.assertEqual([r.kind for r in focus], ["focus"])
        self.assertIn("COACH: you started a 25 minute focus session", messages[-2]["content"])
        self.assertTrue(report.page_notes[0].startswith("Focus session: 25 minutes"))

        focus[0].status = "fired"
        B.after_reminder_fired(focus[0], self.reminders, self.habits)
        self.assertEqual([r.kind for r in self.reminders.pending()], ["break"])
        self.assertIn(coach.FOCUS_HABIT, self.habits.habits)
        self.assertIn("Take a 5 minute break", B.reminder_speech(focus[0]))

    def test_stop_focus(self):
        self._turn("start a 45 minute focus session")
        messages, _ = self._turn("stop the focus session")
        self.assertEqual(self.reminders.pending(), [])
        self.assertIn("stopped the focus session", messages[-2]["content"])

    def test_log_habit_and_streak(self):
        messages, report = self._turn("I did my workout today")
        self.assertIn("logged 'workout'", messages[-2]["content"])
        self.assertEqual(report.page_notes, ["Logged: workout (streak 1 day)"])
        messages, _ = self._turn("What's my workout streak?")
        self.assertIn("'workout' streak is 1 day", messages[-2]["content"])

    def test_other_personas_do_not_coach(self):
        astrix = B.Brain(None, self.reminders, PERSONAS["astrix"], self.habits)
        self.assertIsNone(astrix.habits)
        with patch.object(B, "decide_route", new=AsyncMock(return_value=Route("none"))):
            asyncio.run(astrix.prepare_turn([{"role": "user", "content": "Start a focus session"}]))
        self.assertEqual(self.reminders.pending(), [])


class ReaderTests(unittest.TestCase):
    PAGE = """<html><head><script>var x=1;</script></head><body>
      <nav>Home | Sports | Login</nav>
      <h1>2023 Cricket World Cup final</h1>
      <p>The 2023 Cricket World Cup final was played at the Narendra Modi Stadium in Ahmedabad on 19 November 2023.</p>
      <p>Australia won the final by six wickets against India to win their sixth Cricket World Cup title.<sup class="reference">[4]</sup></p>
      <p>Travis Head scored 137 runs and was named player of the match in the final.</p>
      <footer>Copyright and cookie settings for this website and its many pages</footer>
    </body></html>"""

    def test_extract_and_pick_relevant_passages(self):
        blocks = extract_text(self.PAGE)
        text = " ".join(blocks)
        self.assertIn("Australia won the final", text)
        self.assertNotIn("var x", text)
        self.assertNotIn("Login", text)
        self.assertNotIn("[4]", text)
        passages = best_passages(blocks, "who won the 2023 cricket world cup final")
        self.assertTrue(any("Australia won" in p for p in passages))

    def test_research_note_names_sources_without_urls(self):
        note = research_note(
            "q", [{"title": "Final", "source": "example.org", "url": "https://example.org/x", "passages": ["Australia won."], "read": True}],
            "10 December 2026",
        )
        self.assertIn("[1] Final (example.org)", note)
        self.assertNotIn("https://", note)

    def test_sage_reads_pages_and_reports_sources(self):
        brain = B.Brain(None, None, PERSONAS["sage"])
        filler = AsyncMock()
        results = [WebResult("Final", "won by ...", "example.org", "https://example.org/final")]
        sources = [{"title": "Final", "source": "example.org", "url": "https://example.org/final",
                    "passages": ["Australia won the final by six wickets."], "read": True}]
        with (
            patch.object(B, "decide_route", new=AsyncMock(return_value=Route("search", "2023 world cup final"))) as decide,
            patch.object(B.web_search, "search", new=AsyncMock(return_value=results)),
            patch.object(B.reader, "read_results", new=AsyncMock(return_value=sources)),
        ):
            messages, report = asyncio.run(brain.prepare_turn(
                [{"role": "user", "content": "Who won the 2023 World Cup final?"}], on_lookup_start=filler
            ))
        self.assertTrue(decide.call_args.kwargs["eager"])
        filler.assert_awaited_once_with("Let me dig into that.", "Researching “2023 world cup final”")
        self.assertIn("Australia won the final", messages[-2]["content"])
        self.assertEqual(report.sources[0]["url"], "https://example.org/final")


if __name__ == "__main__":
    unittest.main()
