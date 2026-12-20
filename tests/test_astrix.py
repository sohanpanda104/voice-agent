import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from astrix import brain as B
from astrix.memory import MemoryStore, parse_extraction, parse_forget, parse_remember
from astrix.prompts import build_system_prompt, to_speakable
from astrix.router import NO_LOOKUP, Route, parse_router_reply
from astrix.turns import NOTE_MARKER, latest_user_text, trim_history, with_turn_notes
from astrix.web_search import WebResult, results_note


class SpeakableTextTests(unittest.TestCase):
    def test_strips_links_lists_and_markdown(self):
        spoken = to_speakable("**Plan:**\n- Walk\n- Read [the guide](https://x.org) or www.y.com.")
        self.assertNotIn("http", spoken)
        self.assertNotIn("www", spoken)
        self.assertNotIn("**", spoken)
        self.assertNotIn("\n", spoken)
        self.assertIn("the guide", spoken)

    def test_emojis_are_removed(self):
        self.assertEqual(to_speakable("Sounds fun! 😄🎉 Let's go 👍🏽."), "Sounds fun! Let's go.")

    def test_currency_symbols_become_rupees(self):
        self.assertEqual(to_speakable("It costs ₹1,299."), "It costs 1299 rupees.")


class PromptTests(unittest.TestCase):
    def test_prompt_has_name_time_and_memory(self):
        prompt = build_system_prompt("Astrix", "Thursday, 10 December 2026", "What you know:\n- Likes dosa")
        self.assertIn("You are Astrix", prompt)
        self.assertIn("10 December 2026", prompt)
        self.assertIn("Likes dosa", prompt)
        self.assertIn("WEB SEARCH", prompt)
        self.assertNotIn("WEB SEARCH", build_system_prompt("Astrix", "now", web_search=False))


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(tempfile.mkdtemp()) / "memory.json"

    def test_remember_and_forget_commands(self):
        self.assertEqual(parse_remember("Hey Astrix, remember that my sister is Riya."), "The user's sister is Riya")
        self.assertEqual(parse_remember("Please remember I hate mornings"), "The user hate mornings")
        self.assertEqual(parse_remember("remember I'm vegetarian"), "The user is vegetarian")
        self.assertIsNone(parse_remember("Do you remember the song?"))
        self.assertEqual(parse_forget("forget about my sister"), "my sister")

    def test_facts_persist_dedupe_and_forget(self):
        store = MemoryStore.load(self.path)
        self.assertTrue(store.add_fact("Likes masala dosa"))
        self.assertFalse(store.add_fact("likes masala dosa."))
        store.add_session("Talked about weekend plans.")
        store.save()
        reloaded = MemoryStore.load(self.path)
        self.assertEqual([f["text"] for f in reloaded.facts], ["Likes masala dosa"])
        self.assertIn("weekend plans", reloaded.prompt_block())
        self.assertEqual(reloaded.forget("dosa"), ["Likes masala dosa"])
        self.assertEqual(reloaded.facts, [])

    def test_fact_cap(self):
        store = MemoryStore(path=self.path, max_facts=2)
        for fact in ("one fact", "two fact", "three fact"):
            store.add_fact(fact)
        self.assertEqual([f["text"] for f in store.facts], ["two fact", "three fact"])

    def test_parse_extraction_tolerates_extra_text(self):
        summary, facts = parse_extraction('Sure! {"summary": "Chatted.", "facts": ["Has a cat"]} done')
        self.assertEqual((summary, facts), ("Chatted.", ["Has a cat"]))
        self.assertEqual(parse_extraction("no json here"), ("", []))


class RouterTests(unittest.TestCase):
    def test_parse_router_reply(self):
        self.assertEqual(parse_router_reply("SEARCH: ipl 2026 final"), Route("search", "ipl 2026 final"))
        self.assertEqual(parse_router_reply('search: "ipl 2026 winner"\nextra'), Route("search", "ipl 2026 winner"))
        self.assertEqual(parse_router_reply("WEATHER: Pune."), Route("weather", "Pune"))
        self.assertEqual(parse_router_reply("WEATHER:"), Route("weather", "here"))
        self.assertEqual(parse_router_reply("NO"), NO_LOOKUP)
        self.assertEqual(parse_router_reply("SEARCH:"), NO_LOOKUP)
        self.assertEqual(parse_router_reply(""), NO_LOOKUP)


class TurnTests(unittest.TestCase):
    def test_notes_replace_old_ones_and_precede_latest_user_turn(self):
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "system", "content": f"{NOTE_MARKER}\nold"},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "second"},
        ]
        result = with_turn_notes(messages, ["new note"])
        notes = [m for m in result if m["content"].startswith(NOTE_MARKER)]
        self.assertEqual(len(notes), 1)
        self.assertIs(result[-2], notes[0])
        self.assertEqual(result[-1]["content"], "second")

    def test_stage_directions_are_not_user_text(self):
        self.assertEqual(latest_user_text([{"role": "user", "content": "(The user just joined.)"}]), "")

    def test_trim_keeps_system_prompt_and_starts_on_user(self):
        messages = [{"role": "system", "content": "sys"}]
        for i in range(10):
            messages += [{"role": "user", "content": f"u{i}"}, {"role": "assistant", "content": f"a{i}"}]
        trimmed = trim_history(messages, 5)
        self.assertEqual(trimmed[0]["content"], "sys")
        self.assertEqual(trimmed[1]["role"], "user")
        self.assertLessEqual(len(trimmed), 6)

    def test_results_note_never_includes_urls(self):
        note = results_note("q", [WebResult("Title", "Snippet", "example.com")], "10 December 2026")
        self.assertIn("example.com", note)
        self.assertNotIn("http", note)


class BrainTests(unittest.TestCase):
    def setUp(self):
        self.memory = MemoryStore.load(Path(tempfile.mkdtemp()) / "memory.json")
        self.brain = B.Brain(self.memory)

    def _turn(self, text):
        return [{"role": "system", "content": "sys"}, {"role": "user", "content": text}]

    def test_remember_saves_fact_and_skips_search(self):
        with patch.object(B, "decide_route", new=AsyncMock()) as decide:
            messages, report = asyncio.run(self.brain.prepare_turn(self._turn("Remember that I run on Sundays")))
        decide.assert_not_called()
        self.assertEqual(report.remembered, "The user run on Sundays")
        self.assertEqual(self.memory.facts[0]["text"], "The user run on Sundays")
        self.assertTrue(self.memory.path.exists())
        self.assertIn("MEMORY", messages[-2]["content"])

    def test_search_runs_filler_then_adds_results(self):
        filler = AsyncMock()
        results = [WebResult("Result", "Rain expected.", "weather.com")]
        with (
            patch.object(B, "decide_route", new=AsyncMock(return_value=Route("search", "ipl final"))),
            patch.object(B.web_search, "search", new=AsyncMock(return_value=results)),
        ):
            messages, report = asyncio.run(
                self.brain.prepare_turn(self._turn("Who won the IPL final?"), on_lookup_start=filler)
            )
        filler.assert_awaited_once_with("Let me look that up.", "Searching the web for “ipl final”")
        self.assertEqual((report.search_query, report.search_results), ("ipl final", 1))
        self.assertIn("Rain expected.", messages[-2]["content"])

    def test_weather_uses_open_meteo_and_falls_back_to_search(self):
        filler = AsyncMock()
        with (
            patch.object(B, "decide_route", new=AsyncMock(return_value=Route("weather", "Pune"))),
            patch.object(B.weather, "weather_for", new=AsyncMock(return_value="WEATHER for Pune: 27°C")),
            patch.object(B.web_search, "search", new=AsyncMock()) as search,
        ):
            messages, report = asyncio.run(
                self.brain.prepare_turn(self._turn("Weather in Pune?"), on_lookup_start=filler)
            )
        search.assert_not_called()
        filler.assert_awaited_once_with("Let me check the weather.", "Checking the weather for Pune")
        self.assertEqual(report.weather_place, "Pune")
        self.assertIn("27°C", messages[-2]["content"])

        with (
            patch.object(B, "decide_route", new=AsyncMock(return_value=Route("weather", "Pune"))),
            patch.object(B.weather, "weather_for", new=AsyncMock(return_value=None)),
            patch.object(B.web_search, "search", new=AsyncMock(return_value=[])) as search,
        ):
            _, report = asyncio.run(self.brain.prepare_turn(self._turn("Weather in Pune?")))
        search.assert_awaited_once_with("weather Pune today", prefer_wikipedia=False)

    def test_end_session_stores_summary_and_new_facts(self):
        messages = self._turn("My dog is called Bruno.") + [{"role": "assistant", "content": "Cute!"}]
        reply = '{"summary": "Talked about Bruno.", "facts": ["Has a dog named Bruno"]}'
        with patch.object(B.llm, "complete", new=AsyncMock(return_value=reply)):
            asyncio.run(self.brain.end_session(messages))
        self.assertEqual(self.memory.facts[0]["text"], "Has a dog named Bruno")
        self.assertEqual(self.memory.sessions[0]["summary"], "Talked about Bruno.")


class WebSearchRetryTests(unittest.TestCase):
    def test_retries_other_engines_when_auto_finds_nothing(self):
        from astrix import web_search

        calls = []

        def fake(query, max_results, backend):
            calls.append(backend)
            if backend == "auto":
                raise RuntimeError("No results found.")
            return [WebResult("T", "S", "example.com")]

        with patch.object(web_search, "_search_sync", side_effect=fake):
            results = asyncio.run(web_search.search("q"))
        self.assertEqual(calls, ["auto", "bing,google,yandex"])
        self.assertEqual(len(results), 1)


class WeatherNoteTests(unittest.TestCase):
    def test_note_describes_now_and_next_days(self):
        from astrix.weather import Place, weather_note

        data = {
            "current": {"temperature_2m": 27.5, "apparent_temperature": 26.3, "relative_humidity_2m": 24,
                        "precipitation": 0.0, "weather_code": 2, "wind_speed_10m": 10.9},
            "daily": {"temperature_2m_min": [16.7, 15.9], "temperature_2m_max": [29.5, 29.7],
                      "precipitation_probability_max": [0, 10], "weather_code": [3, 61]},
        }
        note = weather_note(Place("Bengaluru", "Karnataka", "India", 12.97, 77.59), data)
        self.assertIn("Bengaluru, Karnataka, India", note)
        self.assertIn("partly cloudy, 27.5°C", note)
        self.assertIn("Tomorrow: light rain, 15.9–29.7°C, 10% chance of rain", note)

    def test_no_place_and_no_home_city_asks_the_user(self):
        from astrix import weather

        with patch.object(weather, "settings", type("S", (), {"home_city": ""})()):
            note = asyncio.run(weather.weather_for("here"))
        self.assertIn("Ask which city", note)


class ReminderParsingTests(unittest.TestCase):
    def setUp(self):
        from datetime import datetime
        from zoneinfo import ZoneInfo

        self.now = datetime(2026, 12, 10, 10, 30, tzinfo=ZoneInfo("Asia/Kolkata"))

    def _parse(self, text):
        from astrix.reminders import parse_new

        return parse_new(text, self.now)

    def test_durations_and_labels(self):
        cases = {
            "Set a timer for 5 minutes.": ("timer", "10:35", "Timer"),
            "Put a pasta timer for 8 minutes": ("timer", "10:38", "pasta"),
            "Start a timer for one hour and 30 minutes": ("timer", "12:00", "Timer"),
            "Remind me in 20 minutes to check the oven.": ("reminder", "10:50", "check the oven"),
            "Remind me to call mom in two hours": ("reminder", "12:30", "call mom"),
            "remind me in an hour and a half to leave": ("reminder", "12:00", "leave"),
            "Hey Astrix, remind me in half an hour to stretch": ("reminder", "11:00", "stretch"),
        }
        for text, (kind, due, label) in cases.items():
            r = self._parse(text)
            self.assertEqual((r.kind, r.due[11:16], r.text), (kind, due, label), text)

    def test_clock_times(self):
        cases = {
            "Remind me at 6 pm to call mom": ("12-10T18:00", "call mom"),
            "Remind me at 6 to go for a run": ("12-10T18:00", "go for a run"),  # next 6 o'clock
            "Remind me tomorrow at 9 to pay rent.": ("12-11T09:00", "pay rent"),
            "Set a reminder for 7:45 am tomorrow to catch the bus": ("12-11T07:45", "catch the bus"),
            "remind me by 5 pm to submit the report": ("12-10T17:00", "submit the report"),
            "Remind me at noon to eat lunch": ("12-10T12:00", "eat lunch"),
            "Wake me up at 7 in the morning": ("12-11T07:00", "wake up"),
        }
        for text, (due, label) in cases.items():
            r = self._parse(text)
            self.assertEqual((r.due[5:16], r.text), (due, label), text)

    def test_not_reminders_and_unclear(self):
        self.assertIsNone(self._parse("What's the weather like?"))
        self.assertIsNone(self._parse("Do you remember my sister?"))
        self.assertEqual(self._parse("Remind me to buy milk").status, "unclear")

    def test_list_and_cancel_detection(self):
        from astrix.reminders import cancel_target, is_list_request

        self.assertTrue(is_list_request("What reminders do I have?"))
        self.assertTrue(is_list_request("remind me what timers I have"))
        self.assertFalse(is_list_request("Remind me at 6 pm to check my reminders"))
        self.assertEqual(cancel_target("Cancel the reminder about the oven"), "oven")
        self.assertEqual(cancel_target("cancel my timer"), "")
        self.assertEqual(cancel_target("delete all reminders"), "*")
        self.assertIsNone(cancel_target("Can you stop talking?"))


class ReminderStoreTests(unittest.TestCase):
    def setUp(self):
        from datetime import datetime
        from zoneinfo import ZoneInfo

        from astrix.reminders import ReminderStore, parse_new

        self.now = datetime(2026, 12, 10, 10, 30, tzinfo=ZoneInfo("Asia/Kolkata"))
        self.path = Path(tempfile.mkdtemp()) / "reminders.json"
        self.store = ReminderStore(self.path)
        self.oven = parse_new("Remind me in 20 minutes to check the oven", self.now)
        self.timer = parse_new("Set a timer for 5 minutes", self.now)
        self.store.add(self.oven)
        self.store.add(self.timer)

    def test_due_items_fire_once_and_persist(self):
        from datetime import timedelta

        from astrix.reminders import ReminderStore

        self.assertEqual(self.store.take_due(self.now), [])
        fired = self.store.take_due(self.now + timedelta(minutes=6))
        self.assertEqual([r.text for r in fired], ["Timer"])
        self.assertEqual(self.store.take_due(self.now + timedelta(minutes=6)), [])
        reloaded = ReminderStore(self.path)
        self.assertEqual([r.text for r in reloaded.pending()], ["check the oven"])
        self.assertTrue(reloaded.acknowledge(self.timer.id))

    def test_cancel_by_words_kind_or_all(self):
        self.assertEqual([r.text for r in self.store.cancel("oven")], ["check the oven"])
        self.assertEqual([r.kind for r in self.store.cancel("timer")], ["timer"])
        self.assertEqual(self.store.pending(), [])

    def test_missed_while_off(self):
        from datetime import timedelta

        self.store.mark_missed_on_start(self.now + timedelta(hours=1))
        self.assertEqual({r.status for r in self.store.items}, {"missed"})

    def test_reminder_speech(self):
        from astrix.brain import reminder_speech

        self.assertEqual(reminder_speech(self.oven), "Reminder: check the oven.")
        self.assertEqual(reminder_speech(self.timer), "Your 5 minute timer is done.")


class BrainReminderTests(unittest.TestCase):
    def setUp(self):
        from astrix.reminders import ReminderStore

        self.store = ReminderStore(Path(tempfile.mkdtemp()) / "reminders.json")
        self.brain = B.Brain(None, self.store)

    def _turn(self, text):
        with patch.object(B, "decide_route", new=AsyncMock()) as decide:
            result = asyncio.run(self.brain.prepare_turn([{"role": "user", "content": text}]))
        return result, decide

    def test_set_list_and_cancel(self):
        (messages, report), decide = self._turn("Remind me in 20 minutes to check the oven")
        decide.assert_not_called()
        self.assertEqual(len(self.store.pending()), 1)
        self.assertIn("you set a reminder 'check the oven'", messages[-2]["content"])
        self.assertTrue(report.page_notes[0].startswith("Reminder set for"))

        (messages, _), _ = self._turn("What reminders do I have?")
        self.assertIn("check the oven", messages[-2]["content"])

        (messages, report), _ = self._turn("Cancel the oven reminder")
        self.assertEqual(self.store.pending(), [])
        self.assertEqual(report.page_notes, ["Cancelled: check the oven"])

    def test_unclear_request_asks_when(self):
        (messages, _), _ = self._turn("Remind me to buy milk")
        self.assertEqual(self.store.pending(), [])
        self.assertIn("Ask when", messages[-2]["content"])


class ModelCacheTests(unittest.TestCase):
    def test_same_arguments_reuse_one_instance(self):
        from astrix.models import _cached

        calls = []

        class Model:
            def __init__(self, name, device="cpu"):
                calls.append((name, device))

        build = _cached(Model)
        self.assertIs(build("a", device="cuda"), build("a", device="cuda"))
        self.assertIsNot(build("a", device="cuda"), build("b", device="cuda"))
        self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
