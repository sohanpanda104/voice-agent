"""Per-turn preparation shared by the live pipeline and the text check script.

Before the LLM answers a turn, the brain may handle a coaching request, a timer or
reminder, or a memory command, or run a lookup (weather, web search or, for the
Researcher, reading full pages). It hands the LLM short notes about what it did.
"""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from loguru import logger

from astrix import calc, coach, currency, debate, devil, documents, followups, games, llm, news, notes as notes_parsing, past, podcast, reader, rehearsal, saga, style, weather, web_search
from astrix.bilingual import has_devanagari, parse_translation, translation_note
from astrix import reminders as reminder_parsing
from astrix.config import settings
from astrix.memory import (
    EXTRACTION_PROMPT, TIDY_PROMPT, MemoryStore, parse_extraction, parse_forget, parse_remember,
    parse_style_notes, parse_tidy,
)
from astrix import history
from astrix.personas import PERSONAS, Persona, get_persona
from astrix.prompts import build_system_prompt
from astrix.reminders import Reminder, ReminderStore, describe_repeat, speak_delta, speak_time
from astrix.router import decide_route
from astrix.turns import latest_user_text, recent_dialogue, speaker_names_text, trim_history, with_turn_notes


def _now() -> datetime:
    try:
        from zoneinfo import ZoneInfo

        return datetime.now(ZoneInfo(settings.timezone))
    except Exception:  # no tz database on this machine: use local time
        return datetime.now()


def local_now() -> datetime:
    """The current time in Astrix's configured timezone."""
    return _now()


def now_text() -> str:
    return _now().strftime("%A, %d %B %Y, %I:%M %p")


@dataclass
class TurnReport:
    search_query: str | None = None
    search_results: int = 0
    weather_place: str | None = None
    sources: list[dict] = field(default_factory=list)
    page_notes: list[str] = field(default_factory=list)
    remembered: str | None = None
    forgotten: list[str] = field(default_factory=list)
    style_update: str | None = None
    topic: str | None = None
    # Set when other voices answer this turn instead of the LLM: a debate or the past self.
    voices: debate.Debate | past.PastCall | rehearsal.Rehearsal | saga.StoryNight | podcast.Show | None = None


def reminder_speech(reminder: Reminder) -> str:
    """What is said when a reminder, timer or focus session goes off."""
    if reminder.kind == "followup":
        return reminder.speech
    if reminder.kind == "timer":
        length = speak_delta(reminder.due_at - datetime.fromisoformat(reminder.created))
        length = length.replace("hours", "hour").replace("minutes", "minute").replace("seconds", "second")
        name = f"{reminder.text} timer" if reminder.text != "Timer" else f"{length} timer"
        return f"Your {name} is done."
    if reminder.kind == "focus":
        return f"Focus session done! Great work. Take a {coach.BREAK_MINUTES} minute break."
    if reminder.kind == "break":
        return "Break's over. Ready for another focus round?"
    if reminder.kind == "cue":
        return reminder.text
    if reminder.kind == "checkin":
        return "Check-in time! How did today go?"
    return f"Reminder: {reminder.text}."


def make_reminder(text: str, kind: str, due: datetime, now: datetime) -> Reminder:
    import uuid

    return Reminder(
        id=uuid.uuid4().hex[:8], text=text, kind=kind,
        due=due.isoformat(timespec="seconds"), created=now.isoformat(timespec="seconds"),
    )


class Brain:
    def __init__(
        self,
        memory: MemoryStore | None,
        reminders: ReminderStore | None = None,
        persona: Persona | None = None,
        habits: coach.HabitLog | None = None,
        notes: notes_parsing.NotesStore | None = None,
        follow_ups: followups.FollowUpStore | None = None,
    ):
        self.follow_ups = follow_ups
        self.shared_habits = habits  # the weekly show covers them whoever plays it
        self.notes = notes
        self.documents = documents.DocumentIndex()
        self.last_research: dict | None = None  # {"query", "sources"} for "save that"
        self.game: games.Game | None = None  # Nova's quiz or riddle in progress
        self.awaiting: str | None = None  # "remind me to call Mom", and she asked when
        self.just_set = None  # (store, item): a following "sorry, 15 seconds" changes it
        self.debate: debate.Debate | None = None  # the latest persona debate in this chat
        self.past_call: past.PastCall | None = None  # on the phone with the past self
        self.show: podcast.Show | None = None  # the weekly podcast, while it plays
        self.night: saga.StoryNight | None = None  # Nova's ongoing story, while it is being told
        self.rehearsal: rehearsal.Rehearsal | None = None  # practising an interview or hard talk
        self.last_rehearsal: rehearsal.Rehearsal | None = None
        self.pretended: set[str] = set()  # what the user said while practising or to their past self
        self.argued: set[str] = set()  # what the user said to a devil's advocate
        self.devil: devil.Devil | None = None  # playing devil's advocate about a plan
        self.memory = memory
        self.reminders = reminders
        self.persona = persona or get_persona(None)
        self.habits = habits if self.persona.coaching else None
        # Set by the live voice session so due reminders can be spoken in the chat.
        self.announce: Callable[[Reminder], Awaitable[None]] | None = None
        self.session = style.SessionStats()
        self.session_facts_changed = False

    def start_session(self) -> None:
        self.debate = None
        self.awaiting = self.just_set = None
        self.past_call = None
        self.devil, self.argued = None, set()
        self.rehearsal, self.last_rehearsal, self.pretended = None, None, set()
        self.night = self.show = None
        self.session = style.SessionStats()
        self.session_facts_changed = False

    def _worth_learning(self, dialogue: list[dict]) -> list[dict]:
        """The chat without the parts that are an act or a replay: those are not news about the user."""
        dialogue = past.without_replays(dialogue, _now())
        acting, real = False, []
        for message in dialogue:
            if message["role"] == "user":
                acting = message["content"] in self.pretended
            if not acting:
                real.append(message)
        dialogue = real
        return debate.without_debaters(devil.without_arguments(dialogue, self.argued))

    async def _tidy_facts(self) -> None:
        """Fix grammar and merge duplicates in saved facts; ignored if the result looks unsafe."""
        original = [f["text"] for f in self.memory.facts]
        try:
            reply = await llm.complete(
                [{"role": "system", "content": TIDY_PROMPT},
                 {"role": "user", "content": json.dumps({"facts": original}, ensure_ascii=False)}],
                max_tokens=600,
            )
        except Exception as error:
            logger.warning(f"Could not tidy memory: {error}")
            return
        tidied = parse_tidy(reply, original)
        if tidied and tidied != original:
            self.memory.replace_facts(tidied)
            logger.info(f"Memory tidied ({self.persona.id}): {len(original)} -> {len(tidied)} facts")

    def greeting_cue(self) -> str:
        now = _now()
        part = style.part_of_day(now.hour)
        cue = (
            f"(The user just opened a voice chat. It is {now.strftime('%I:%M %p').lstrip('0')}, "
            f"so it is {part}: "
            + ("say a warm hello to someone up late, never 'good night', which is a goodbye, in one short sentence"
               if part == "night" else f"greet them for the {part}, warmly, in one short sentence")
        )
        profile = self.memory.profile if self.memory else {}
        name = profile.get("prefs", {}).get("name")
        cue += (
            f", calling them {name}." if name
            else ". If their name is listed in what you know about them, use it; otherwise use no "
            "name at all (never a placeholder like 'none' or 'friend')."
        )
        question = self.follow_ups.open_question(self.persona.id, now) if self.follow_ups else None
        if question and question.text == podcast.OFFER:
            return cue + f" Then say exactly this: \"{question.question}\")"
        if question:
            # Asking about their life beats offering the usual topic.
            return cue + (f" Then, as a second short sentence, ask them exactly this: "
                          f"\"{question.question}\" It already happened and you do not know how it went; say nothing else.)")
        topic = style.usual_topic(profile.get("stats", {}), now.hour)
        if topic:
            cue += f" They often ask about {topic} at this time of day; offer it in a few words."
        return cue + ")"

    def system_prompt(self) -> str:
        block = self.memory.prompt_block(settings.memory_recent_summaries) if self.memory else ""
        learned = style.style_block(self.memory.profile) if self.memory else ""
        block = "\n\n".join(part for part in (block, learned) if part)
        extra, can_also = "", ""
        if self.persona.deep_research:
            extra = (
                "- Some turns include RESEARCH notes with passages you read on web pages; answer "
                "from them and name the source for key facts.\n"
            )
        if self.persona.coaching:
            extra = (
                "- Some turns include a COACH note: the code has already started or stopped a "
                "focus session, logged a habit or looked up streaks. Report it with energy. "
                "Never claim you logged or started something unless the note says so.\n"
            )
            can_also = ", run focus sessions and track habit streaks"
        return build_system_prompt(
            self.persona.name, now_text(), block,
            web_search=settings.web_search_enabled,
            personality=self.persona.personality,
            role=f"personal voice assistant ({self.persona.role.lower()})",
            extra=extra, can_also=can_also,
        )

    async def prepare_turn(
        self,
        messages: list[dict],
        on_lookup_start: Callable[[str, str], Awaitable[None]] | None = None,
    ) -> tuple[list[dict], TurnReport]:
        heard = debate.heard_text(messages)
        messages = trim_history(messages, settings.max_history_messages)
        # The LLM sees "Kai: ..." rather than the voice markers of a debate.
        messages = [
            {**m, "content": speaker_names_text(m["content"])}
            if m.get("role") == "assistant" and "⟦" in str(m.get("content")) and isinstance(m["content"], str) else m
            for m in messages
        ]
        report = TurnReport()
        text = latest_user_text(messages)
        if not text:
            return with_turn_notes(messages, []), report

        notes: list[str] = self._handle_rehearsal(text, messages, heard, report)
        if report.voices:
            self.session.add_turn(text, report.topic)
            return with_turn_notes(messages, []), report
        if not notes and self.notes is not None and (command := notes_parsing.parse_command(text)):
            note, page_note = notes_parsing.handle(self.notes, command)
            if note:
                notes.append(note)
                report.topic = "notes and lists"
            if page_note:
                report.page_notes.append(page_note)
        if not notes and not (self.game and not self.game.finished):
            notes += self._handle_show(text, messages, heard, report)
            if not notes and not report.voices:
                notes += self._handle_saga(text, heard, report)
            if not notes and not report.voices:
                notes += self._handle_past(text, report)
            if not notes and not report.voices:
                notes += self._handle_devil(text, messages, report)
                if notes and report.topic == "plans":
                    self.argued.add(text)
            if not notes and not report.voices:
                notes += self._handle_debate(text, messages, heard, report)
            if report.voices:
                self.session.add_turn(text, report.topic)
                return with_turn_notes(messages, []), report
        if not notes and self.persona.games:
            notes += await self._handle_games(text, report, on_lookup_start)
        if not notes:
            notes += await self._handle_extras(text, messages, report, on_lookup_start)
        if self.habits is not None and self.reminders and not notes:
            notes += self._handle_coaching(text, report)
        if not notes:
            notes += self._handle_timing(text, report)
        if self.memory and not notes and _ABOUT_ME.search(text):
            facts = [f for f in self.memory.real_facts()][-12:]
            notes.append(
                "ABOUT THE USER: they ask what you know about them. " + (
                    "This is all of it:\n" + "\n".join(f"- {f}" for f in facts) + "\nTell them the three to five most personal "
                    "things as one warm, flowing answer of at most four sentences, speaking to them as 'you'. Say each thing once, add "
                    "nothing that is not listed, then stop." if facts else
                    "Nothing yet. Say so in one sentence and ask them to tell you something about themselves."))
            report.topic = "about you"
        if self.memory and not notes and (update := style.parse_style_request(text)):
            self.memory.profile = style.apply_update(self.memory.profile, update)
            self.memory.save()
            report.style_update = update.confirm
            notes.append(
                f"STYLE: the user asked you to {update.confirm}. Do it starting with this reply, "
                "and confirm in a few words in that new style."
            )
        if self.memory and not notes:
            if fact := parse_remember(text):
                if self.memory.add_fact(fact):
                    self.memory.save()
                    self.session_facts_changed = True
                report.remembered = fact
                notes.append(f"MEMORY: you saved this about the user: {fact}")
            elif target := parse_forget(text):
                report.forgotten = self.memory.forget(target)
                if self.follow_ups is not None:
                    report.forgotten += [f"asking about {f.text}" for f in self.follow_ups.forget_about(target)]
                self.memory.save()
                notes.append(
                    f"MEMORY: you deleted: {'; '.join(report.forgotten)}"
                    if report.forgotten else f"MEMORY: nothing matching '{target}' was stored."
                )

        if not notes and news.is_briefing_request(text, _now().hour):
            notes.append(await self._briefing(on_lookup_start))
            report.topic = "daily briefing"
            report.page_notes.append("Daily briefing")
        if not notes and settings.web_search_enabled and (topic := news.news_topic(text)) is not None:
            if on_lookup_start:
                await on_lookup_start("Let me check the news.", f"Checking the news{' about ' + topic if topic else ''}")
            items = await news.headlines(topic)
            notes.append(news.news_note(topic, items))
            report.sources = [{"title": h.title, "url": h.url, "source": h.source} for h in items[:5]]
            report.topic = "news"
        if not notes and (wanted := parse_translation(text)):
            notes.append(translation_note(*wanted))
            report.topic = "translation"
        if not notes and settings.web_search_enabled and (money := await currency.answer(text)):
            notes.append(money)
            report.topic = "money"
        if not notes and (exact := calc.answer(text, _now())):
            notes.append(f"CALC: {exact} This is exact; give this answer naturally, saying numbers the way people speak.")
            report.topic = "maths and time"
        if not notes and (asked := self._just_asked(messages)) and followups.is_answer(text):
            notes.append(f"FOLLOW-UP: you asked the user about '{asked.text}' and this is their answer. React like a "
                         "friend who cares, to exactly what they said, in one or two short sentences.")
        if settings.web_search_enabled and not notes:
            notes += await self._lookup(messages, report, on_lookup_start)

        self.session.add_turn(text, report.topic or _topic_of(report))
        if has_devanagari(text):
            notes.append(
                "LANGUAGE: the user spoke Hindi. Reply in Hindi, written in Devanagari script, "
                "keeping names like Astrix and place names as they are."
            )
        elif self.memory and (reminder := style.reminder_line(self.memory.profile)):
            notes.append(reminder)
        return with_turn_notes(messages, notes), report

    async def _lookup(self, messages, report: TurnReport, on_lookup_start) -> list[str]:
        today = _now().strftime("%d %B %Y")
        route = await decide_route(messages, today, eager=self.persona.deep_research)
        query = route.value if route.kind == "search" else None
        notes: list[str] = []
        if route.kind == "weather":
            report.weather_place = route.value
            if on_lookup_start:
                await on_lookup_start("Let me check the weather.", f"Checking the weather for {route.value}")
            note = await weather.weather_for(route.value)
            if note:
                return [note]
            # Open-Meteo unreachable: fall back to a web search.
            from astrix import user_settings

            query = f"weather {route.value if route.value != 'here' else user_settings.home_city()} today".strip()
        if not query:
            return notes
        report.search_query = query
        deep = self.persona.deep_research
        if on_lookup_start and route.kind != "weather":
            if deep:
                await on_lookup_start("Let me dig into that.", f"Researching “{query}”")
            else:
                await on_lookup_start("Let me look that up.", f"Searching the web for “{query}”")
        results = await web_search.search(query, prefer_wikipedia=deep)
        report.search_results = len(results)
        if not deep:
            return [web_search.results_note(query, results, today)]
        sources = await reader.read_results(results, query) if results else []
        report.sources = [{"title": s["title"], "url": s["url"], "source": s["source"]} for s in sources]
        self.last_research = {"query": query, "sources": report.sources}
        return [reader.research_note(query, sources, today)]

    def saga_store(self) -> saga.SagaStore:
        folder = (self.memory.path if self.memory else settings.memory_path).parent
        return saga.SagaStore(folder / "saga.json")

    def _shows_path(self):
        return (self.memory.path if self.memory else settings.memory_path).with_name("podcast.json")

    def week_segments(self) -> list[podcast.Segment]:
        """This week's material from everything the user does with Astrix, all personas included."""
        now = _now()
        folder = (self.memory.path if self.memory else settings.memory_path).parent
        quotes = []
        for persona_id in PERSONAS:
            quotes += past.quotes_from(history.load(persona_id, limit=None, folder=folder), now)
        quotes.sort(key=lambda q: q.when)
        done, slipped = podcast.habit_facts(self.shared_habits, now.date())
        slipped += podcast.todo_facts(self.notes, now.date())
        ahead = []
        if self.follow_ups:
            ahead += [f"coming up {datetime.fromisoformat(f.event_at).strftime('on %A')}: {f.text}" for f in self.follow_ups.pending()
                      if f.text != podcast.OFFER and f.due_at <= now + timedelta(days=8)]
        if self.reminders:
            ahead += [f"reminder {r.due_at.strftime('on %A')}: {r.text}" for r in self.reminders.pending()
                      if r.kind == "reminder" and not r.repeat and r.due_at <= now + timedelta(days=8)]
        if self.shared_habits is not None:
            ahead += [f"open goal: {g['text']}" for g in self.shared_habits.goals if not g.get("done")]
        return podcast.plan_segments(podcast.week_quotes(quotes, now), done, slipped, ahead[:5])

    def enough_for_a_show(self) -> bool:
        """At least three facts, and something that already happened."""
        segments = self.week_segments()
        return sum(len(s.facts) for s in segments) >= 3 and segments[0].name != "next week on the show"

    def _handle_show(self, text: str, messages: list[dict], heard: str, report: TurnReport) -> list[str]:
        """The weekly podcast about the user, hosted by Kai and Nova whoever was asked."""
        show = self.show
        if show:
            show.sync(heard)
            if show.finished and not podcast.is_request(text):
                self.show = show = None
        offered = (asked := self._just_asked(messages)) is not None and asked.text == podcast.OFFER and podcast.is_yes(text)
        if show and not podcast.is_request(text):
            if debate.is_sensitive(text):
                self.show = None
                return [debate.SENSITIVE_NOTE]
            if self._is_side_request(text):
                return []  # the show waits
            if show.user_turn(text) == "stop":
                self.show = None
                report.page_notes.append("Show stopped")
                return [podcast.STOP_NOTE]
            self.argued.add(text)
            report.topic, report.voices = "the weekly show", show
            return []
        if not offered and not podcast.is_request(text):
            return []
        now, path = _now(), self._shows_path()
        week, made = podcast.week_id(now), podcast.load_shows(path)
        this_week = next((s for s in made if s["week"] == week), None)
        if podcast.wants_replay(text) and made:
            older = [s for s in made if s["week"] != week]
            chosen = older[-1] if "last week" in text.lower() and older else made[-1]
            self.show = podcast.Show.replay(path, chosen)
        elif this_week and offered and not podcast.wants_fresh(text):
            self.show = podcast.Show.replay(path, this_week)
        elif not self.enough_for_a_show():
            return [podcast.NOTHING_NOTE]
        else:
            self.show = podcast.Show(path, week, self.week_segments())
        self.argued.add(text)
        report.topic, report.voices = "the weekly show", self.show
        report.page_notes.append("Your weekly show")
        return []

    def _handle_saga(self, text: str, heard: str, report: TurnReport) -> list[str]:
        """Nova's ongoing night story: ask about the day, tell a chapter, keep the choice for next time."""
        wanted, night = saga.parse(text), self.night
        if not self.persona.games:
            if wanted and (wanted.kind != "continue" or self.saga_store().chapters):
                return [saga.ELSEWHERE_NOTE.format(nova=get_persona("nova").name)]
            return []
        when = _now().strftime("%Y-%m-%d %H:%M")
        if wanted and wanted.kind == "recap":
            return [saga.recap_note(self.saga_store())]
        if wanted and (night is None or wanted.kind == "new"):
            store = self.saga_store()
            if wanted.kind == "new" or not store.chapters:
                store.begin(wanted.theme)
                report.page_notes.append("A new story begins")
            self.night = report.voices = saga.StoryNight(store, when)
            self.argued.add(text)  # asking for a story says nothing lasting about the user
            report.topic = "our story"
            return []
        if night is None:
            return []
        if debate.is_sensitive(text):
            self.night = None
            return [debate.SENSITIVE_NOTE]
        if night.phase != "asking":
            night.sync(heard)
        report.topic = "our story"
        if saga.is_stop(text):
            self.night = None
            self.pretended.add(text)
            return [saga.GOOD_NIGHT_NOTE]
        if self._is_side_request(text):
            report.topic = None
            return []  # a timer or the time, and the story waits
        if night.phase == "asking":
            if not saga.day_detail(text):
                self.pretended.add(text)  # "nothing, just start"
            night.start(saga.day_detail(text))
            report.page_notes.append(f"Our story, chapter {len(night.store.chapters)}")
            report.voices = night
        elif night.phase == "telling":
            if not saga.is_go_on(text):
                night.wish = text
                self.pretended.add(text)
            report.voices = night
        elif saga.wants_more(text) or wanted:
            night.start("")
            report.page_notes.append(f"Our story, chapter {len(night.store.chapters)}")
            report.voices = night
        elif saga.is_choice(text):
            night.store.data["choice"] = text.strip()[:200]
            night.store.save()
            self.pretended.add(text)
            self.night = None
            report.page_notes.append("Choice saved for the next chapter")
            return [saga.choice_note(text.strip()[:200])]
        else:
            report.topic = None  # a question or something else: the chapter is told, so let the story go
            self.night = None
        return []

    def _handle_past(self, text: str, report: TurnReport) -> list[str]:
        """Questions about old chats, and calls with the user's past self."""
        if self.memory is None:
            return []
        now = _now()
        question = past.parse(text, now)
        call = self.past_call
        if call and not (question and question.kind == "call"):
            if past.is_hang_up(text):
                self.past_call = None
                report.page_notes.append("Call ended")
                return [f"PAST: the user just hung up a pretend call with their past self ({call.then}). Welcome them back "
                        "to the present in one short, warm sentence, without mentioning anything that was said. Do not continue the call."]
            if self._is_side_request(text):
                return []  # a timer set mid-call is for her; the line stays open
            call.user_turn(text)
            self.pretended.add(text)
            report.topic, report.voices = "old chats", call
            return []
        if question is None:
            return []
        quotes = self._old_quotes(now)
        report.topic = "old chats"
        if question.kind != "call":
            note = past.answer_note(question, quotes, now)
            if note is None:
                report.topic = None
                return []
            report.page_notes.append("Looking through your old chats")
            return [note]
        started = past.start_call(question, quotes, self.persona.id, now)
        if isinstance(started, str):
            return [started]
        self.past_call = report.voices = started
        report.page_notes.append(f"Calling your past self, {started.then}")
        return []

    def _handle_rehearsal(self, text: str, messages: list[dict], heard: str, report: TurnReport) -> list[str]:
        """Practise an interview or a hard conversation. While it runs, everything said is an answer."""
        now, current = _now(), self.rehearsal
        if current is None:
            again = self.last_rehearsal if rehearsal.wants_again(text) else None
            role = again.role.id if again else rehearsal.parse_start(text)
            if role is None:
                return []
            if again:
                situation = again.situation
            else:
                earlier = [m["content"] for m in recent_dialogue(messages, turns=6)[:-1] if m["role"] == "user"]
                situation = " ".join([*earlier[-2:], text])
            last = rehearsal.load_last(self._rehearsals_path(), role)
            self.rehearsal = report.voices = rehearsal.Rehearsal(rehearsal.ROLES[role], situation, self.persona.id, last)
            self.argued.add(text)
            report.topic = "rehearsals"
            report.page_notes.append(f"Rehearsal: {rehearsal.ROLES[role].name}")
            return []
        if debate.is_sensitive(text):
            self.rehearsal = None
            return [debate.SENSITIVE_NOTE]
        answer, ending = rehearsal.split_end(text)
        if answer:
            current.user_turn(answer, heard)
            self.pretended.add(text)
        else:
            self.argued.add(text)
        report.topic, report.voices = "rehearsals", current
        if ending or current.complete:
            card = current.finish()
            self.rehearsal, self.last_rehearsal = None, current
            if card["answers"]:
                report.page_notes.append(rehearsal.page_line(card))
                rehearsal.save(self._rehearsals_path(), current.role.id, card, now.strftime("%Y-%m-%d %H:%M"))
        return []

    def _rehearsals_path(self):
        return (self.memory.path if self.memory else settings.memory_path).with_name("rehearsals.json")

    def _old_quotes(self, now: datetime) -> list[past.Quote]:
        if self.memory is None:
            return []
        rows = history.load(self.persona.id, limit=None, folder=self.memory.path.parent)
        return past.quotes_from(rows, now)

    def _handle_devil(self, text: str, messages: list[dict], report: TurnReport) -> list[str]:
        """Devil's advocate: argue against the user's plan until they stop it or ask for a verdict."""
        now = _now()
        plan, current = devil.parse_start(text), self.devil
        if plan is None and current is None:
            return []
        if debate.is_sensitive(text):
            self.devil = None
            return [debate.SENSITIVE_NOTE]
        if current and plan is None:
            if debate.parse_start(text) is not None:
                self.devil = None
                return []
            kind = current.turn(text)
            if kind == "push" and (self._is_side_request(text) or not current.is_about_it(text)):
                return []  # something else for a moment; the argument stays open
            report.topic = "plans"
            if kind == "push":
                return [current.note(now, defence=text)]
            self.devil = None
            report.page_notes.append("Devil's advocate off")
            return [{"hurt": devil.CARE_NOTE, "stop": devil.STOP_NOTE, "verdict": current.verdict_note()}[kind]]
        if not plan:  # "play devil's advocate": about the last thing they told her
            earlier = [m["content"] for m in recent_dialogue(messages, turns=8)[:-1] if m["role"] == "user"]
            plan = next((t for t in reversed(earlier) if len(t.split()) >= 4 and devil.parse_start(t) is None),
                        current.plan if current else "")
        if not plan:
            return [devil.ASK_PLAN_NOTE]
        if debate.is_sensitive(plan):
            return [debate.SENSITIVE_NOTE]
        habits = ""
        if self.habits is not None and (related := coach.related_habits(plan, list(self.habits.habits))):
            week = sum(self.habits.week(related[0], now.date()))
            habits = f"{related[0]}: done on {week} of the last 7 days"
        self.devil = devil.Devil(plan, devil.evidence(plan, self._old_quotes(now), now), habits)
        report.topic = "plans"
        report.page_notes.append(f"Devil's advocate: {plan[:80]}")
        return [self.devil.note(now)]

    def _handle_debate(self, text: str, messages: list[dict], heard: str, report: TurnReport) -> list[str]:
        """Start a persona debate, or carry on with one the user just spoke into."""
        topic = debate.parse_start(text)
        current = self.debate
        if current:
            current.sync(heard)
        if current and (current.wants(text) or (topic is None and not current.finished and not current.paused)):
            if debate.is_sensitive(text):
                self.debate = None
                return [debate.SENSITIVE_NOTE]
            if not current.wants(text) and self._is_side_request(text):
                current.paused = True  # "what time is it?" is for her, not for the debaters
                return []
            if current.user_turn(text) == "stop":
                self.debate = None
                report.page_notes.append("Debate ended")
                return ["DEBATE: the user stopped the debate. Say okay in a few words; do not continue it."]
            report.topic, report.voices = "debates", current
            return []
        if topic is None:
            return []
        dialogue = recent_dialogue(messages, turns=8)
        earlier = [m["content"] for m in dialogue[:-1] if m["role"] == "user"]
        if not topic:  # "debate it": the last thing the user said is the topic
            topic = next((t for t in reversed(earlier) if len(t.split()) >= 4), "")
        if debate.is_sensitive(text) or debate.is_sensitive(topic):
            return [debate.SENSITIVE_NOTE]
        if not topic:
            return [debate.ASK_TOPIC_NOTE]
        background = "\n".join(f"- {t}" for t in earlier[-3:] if t != topic)
        self.debate = report.voices = debate.Debate(topic, background)
        report.topic = "debates"
        report.page_notes.append(f"Debate: {topic}")
        return []

    def _is_side_request(self, text: str) -> bool:
        now = _now()
        return bool(
            reminder_parsing.parse_new(text, now) or reminder_parsing.is_list_request(text)
            or reminder_parsing.cancel_target(text) is not None or calc.answer(text, now)
            or parse_remember(text) or parse_translation(text)
        )

    async def _handle_games(self, text: str, report: TurnReport, on_lookup_start) -> list[str]:
        """Nova: quizzes and riddles are marked in code; stories get room to breathe."""
        if self.game and not self.game.finished:
            if games.is_stop(text):
                game, self.game = self.game, None
                report.page_notes.append(f"{game.kind.title()} ended: {game.score} of {len(game.answered)}")
                answered = len(game.answered)
                return [f"{game.kind.upper()}: the user stopped. They answered {answered} and got exactly "
                        f"{game.score} right (score {game.score} of {answered}); say that number, not another. "
                        "Wrap up warmly in one sentence."]
            note = games.turn_note(self.game, text)
            report.page_notes.append(f"Score: {self.game.score} of {len(self.game.answered)}")
            if self.game.finished:
                self.game = None
            return [note]
        topic = games.quiz_topic(text)
        if topic is not None or games.is_riddle_request(text):
            kind = "quiz" if topic is not None else "riddle"
            if on_lookup_start:
                await on_lookup_start("Ooh, let me set that up.", f"Preparing a {kind}" + (f" on {topic}" if topic else ""))
            items = await games.generate(kind, topic or "", 5 if kind == "quiz" else 1)
            if not items:
                return [f"{kind.upper()}: could not prepare one right now. Apologise and offer a story instead."]
            self.game = games.Game(kind, topic or "", items)
            report.page_notes.append(f"{kind.title()} started" + (f": {topic}" if topic else ""))
            intro = (f"Introduce a {len(items)}-question quiz" + (f" on {topic}" if topic else "")
                     + " in one sentence. " if kind == "quiz" else "Introduce the riddle in a few words. ")
            return [f"{kind.upper()}: {intro}" + games.turn_note(self.game, None)]
        if (theme := games.story_request(text)) is not None:
            return [f"STORY: tell an original story{(' ' + theme) if theme else ''}, about eight to twelve spoken "
                    "sentences, with a vivid opening, a twist and a satisfying ending. No lists or headings."]
        return []

    async def _handle_extras(self, text, messages, report: TurnReport, on_lookup_start) -> list[str]:
        """Pasted links, "save that", the user's documents, and Sage's comparisons."""
        if url := reader.find_url(text):
            question = reader.URL_PATTERN.sub(" ", text).strip()
            if on_lookup_start:
                await on_lookup_start("Let me read that.", f"Reading {url}")
            page = await reader.read_url(url, question)
            if page:
                report.sources = [{"title": page["title"], "url": url, "source": page["source"]}]
                self.last_research = {"query": page["title"], "sources": report.sources}
            report.topic = "links"
            return [reader.page_note(page, url, question)]
        if _SAVE_THAT.search(text) and self.notes is not None:
            answer = next((m.get("content", "") for m in reversed(messages[:-1]) if m.get("role") == "assistant"), "")
            if not answer:
                return ["NOTES: there is no previous answer to save yet."]
            research = self.last_research or {}
            sources = ", ".join(s["source"] for s in research.get("sources", [])[:4])
            title = research.get("query") or "Saved answer"
            self.notes.add_note(f"{title}: {answer}" + (f" (sources: {sources})" if sources else ""))
            report.page_notes.append(f"Note saved: {title}")
            return ["NOTES: you saved your last answer to the user's notes. Confirm in a few words."]
        if documents.is_document_question(text):
            if on_lookup_start:
                await on_lookup_start("Let me check your documents.", "Searching your documents")
            import asyncio

            found = await asyncio.to_thread(self.documents.search, text)
            report.sources = [{"title": c.file, "url": "", "source": "your documents"} for c in found[:3]]
            report.topic = "documents"
            return [documents.documents_note(text, found, bool(self.documents.files()))]
        if self.persona.deep_research and settings.web_search_enabled and (pair := _compare_pair(text)):
            return [await self._compare(pair, report, on_lookup_start)]
        return []

    async def _compare(self, pair: tuple[str, str], report: TurnReport, on_lookup_start) -> str:
        import asyncio

        a, b = pair
        if on_lookup_start:
            await on_lookup_start("Let me research both.", f"Comparing {a} and {b}")

        async def research(item: str) -> list[dict]:
            results = await web_search.search(item, prefer_wikipedia=True)
            return await reader.read_results(results, f"{item} {a} {b}", pages=2) if results else []

        left, right = await asyncio.gather(research(a), research(b))
        report.sources = [{"title": s["title"], "url": s["url"], "source": s["source"]} for s in left + right]
        report.search_query = f"{a} vs {b}"
        self.last_research = {"query": f"{a} vs {b}", "sources": report.sources}
        today = _now().strftime("%d %B %Y")
        return (
            f"COMPARE {a} and {b}. Compare them on the points that matter most (two to four), "
            "then say which suits whom; use only these passages and name sources.\n"
            + reader.research_note(a, left, today) + "\n" + reader.research_note(b, right, today)
        )

    async def _briefing(self, on_lookup_start) -> str:
        """Weather, today's reminders, lists, habits and headlines, as one spoken run-down."""
        import asyncio

        now = _now().replace(microsecond=0)
        if on_lookup_start:
            await on_lookup_start("Let me pull together your day.", "Putting together your daily briefing")
        from astrix import user_settings

        home = user_settings.home_city()
        weather_task = weather.weather_for(home) if home else asyncio.sleep(0)
        news_task = news.headlines("", limit=3) if settings.web_search_enabled else asyncio.sleep(0, result=[])
        weather_note, headlines = await asyncio.gather(weather_task, news_task)
        parts = [f"BRIEFING for {now.strftime('%A, %d %B')}, {now.strftime('%I:%M %p').lstrip('0')}."]
        parts.append(weather_note if weather_note else "Weather: no home city is set (Settings on the page), so skip the weather.")
        if self.reminders:
            today = [r for r in self.reminders.pending() if r.due_at.date() == now.date()]
            parts.append(
                "Today's reminders: " + "; ".join(f"{r.text} at {speak_time(r.due_at, now)}" for r in today)
                if today else "Today's reminders: none."
            )
        if self.notes is not None:
            for name in ("to-do", "shopping"):
                items = self.notes.open_items(name)
                if items:
                    parts.append(f"{name} list: " + "; ".join(items[:6]))
        if self.habits is not None:
            undone = [r["habit"] for r in self.habits.summary(now.date()) if not r["done_today"]]
            if undone:
                parts.append("Habits not done yet today: " + ", ".join(undone))
        if headlines:
            parts.append("Headlines: " + "; ".join(f"{h.title} ({h.source})" for h in headlines))
        parts.append(
            "Give this as a warm, short spoken briefing of four to six sentences, most useful "
            "first; skip anything empty, and end by asking what they want to tackle first."
        )
        return "\n".join(parts)

    def _handle_coaching(self, text: str, report: TurnReport) -> list[str]:
        now = _now().replace(microsecond=0)
        today = now.date()
        if coach.is_workout_stop(text):
            cues = [r for r in self.reminders.pending() if r.kind == "cue"]
            for reminder in cues:
                reminder.status = "done"
            self.reminders.save()
            if cues:
                report.page_notes.append("Workout stopped")
            return ["COACH: you stopped the interval workout." if cues else "COACH: no workout was running."]
        if plan := coach.parse_intervals(text):
            rounds, on, off = plan
            for reminder in self.reminders.pending():
                if reminder.kind == "cue":
                    reminder.status = "done"
            for seconds, cue in coach.interval_cues(rounds, on, off, lead_in=8):
                self.reminders.add(make_reminder(cue, "cue", now + timedelta(seconds=seconds), now))
            total = rounds * on + (rounds - 1) * off
            report.page_notes.append(f"Interval workout: {rounds} × {on}s on / {off}s off")
            return [
                f"COACH: you started an interval workout: {rounds} rounds of {on} seconds on and {off} "
                f"seconds off, about {round(total / 60)} minutes. The first round starts in a few "
                "seconds and you will call out each round. Say one short, fired-up sentence."
            ]
        if rewritten := coach.check_in_request(text):
            check_in = reminder_parsing.parse_new(rewritten, now)
            if check_in and check_in.status == "pending":
                check_in.kind, check_in.text = "checkin", "Check-in"
                self.reminders.add(check_in)
                when = speak_time(check_in.due_at, now)
                report.page_notes.append(f"Check-in set {describe_repeat(check_in.repeat)} (next {when})")
                return [f"COACH: you will check in with the user {describe_repeat(check_in.repeat)}; the "
                        f"first is {when}. Confirm in one short sentence."]
        if goal := coach.parse_goal(text):
            added = self.habits.add_goal(goal, today)
            report.page_notes.append(f"Goal set: {goal}")
            related = coach.related_habits(goal, list(self.habits.habits))
            tip = (f" It connects to the habit {', '.join(related)}." if related
                   else " Suggest one small daily habit that would build towards it.")
            return [f"COACH: you saved the goal '{goal}'" + ("" if added else " (it was already saved)") + "." + tip]
        if coach.is_goal_done(text):
            reached = self.habits.complete_goal(text, today)
            if reached:
                report.page_notes.append(f"Goal reached: {reached}")
                return [f"COACH: the user reached their goal '{reached}'. Celebrate it properly, then ask what's next."]
            return ["COACH: no open goal matched. Ask which goal they mean."]
        if coach.is_goal_list(text):
            goals = [g for g in self.habits.goals if not g.get("done")]
            if not goals:
                return ["COACH: no goals are set. Suggest setting one, e.g. 'my goal is to run 5 km by March'."]
            lines = []
            for g in goals:
                related = coach.related_habits(g["text"], list(self.habits.habits))
                streaks = ", ".join(f"{h} streak {self.habits.streak(h, today)} days" for h in related)
                lines.append(f"- {g['text']} (set {g['set']})" + (f"; {streaks}" if streaks else ""))
            return ["COACH: the user's goals:\n" + "\n".join(lines)]
        if coach.is_weekly_review(text):
            rows = self.habits.summary(today)
            focus_days = sum(self.habits.week(coach.FOCUS_HABIT, today))
            goals = [g["text"] for g in self.habits.goals if not g.get("done")]
            reached = [g["text"] for g in self.habits.goals
                       if g.get("done") and g["done"] >= (today - timedelta(days=6)).isoformat()]
            lines = [f"- {r['habit']}: {r['this_week']} of 7 days, streak {r['streak']}" for r in rows]
            return [
                "COACH: weekly review.\n" + ("\n".join(lines) or "- no habits logged")
                + f"\nFocus-session days this week: {focus_days}."
                + (f"\nGoals reached this week: {'; '.join(reached)}." if reached else "")
                + (f"\nOpen goals: {'; '.join(goals)}." if goals else "")
                + "\nGive an honest, encouraging review in four sentences: the biggest win, what slipped, "
                "and one concrete focus for next week."
            ]
        if coach.is_focus_stop(text):
            stopped = [r for r in self.reminders.pending() if r.kind in {"focus", "break"}]
            for reminder in stopped:
                reminder.status = "done"
            self.reminders.save()
            if not stopped:
                return ["COACH: no focus session or break was running."]
            report.page_notes.append("Focus session stopped")
            return ["COACH: you stopped the focus session. It was not counted."]
        minutes = coach.parse_focus_start(text)
        if minutes:
            for reminder in self.reminders.pending():
                if reminder.kind in {"focus", "break"}:
                    reminder.status = "done"
            focus = make_reminder(coach.focus_reminder_text(minutes), "focus", now + timedelta(minutes=minutes), now)
            self.reminders.add(focus)
            ends = speak_time(focus.due_at, now)
            report.page_notes.append(f"Focus session: {minutes} minutes (until {ends})")
            return [
                f"COACH: you started a {minutes} minute focus session; it ends at {ends}, then a "
                f"{coach.BREAK_MINUTES} minute break starts automatically. Fire the user up in one "
                "or two short sentences and tell them to put distractions away."
            ]
        if (target := coach.parse_streak(text)) is not None:
            if target:
                streak = self.habits.streak(target, today)
                week = sum(self.habits.week(target, today))
                return [f"COACH: '{target}' streak is {streak} day(s); done {week} of the last 7 days."]
            rows = self.habits.summary(today)
            if not rows:
                return ["COACH: no habits are tracked yet. Suggest logging one, e.g. 'I did my workout'."]
            return ["COACH: streaks: " + "; ".join(f"{r['habit']} {r['streak']} day(s)" for r in rows)]
        if coach.is_summary_request(text):
            rows = self.habits.summary(today)
            if not rows:
                return ["COACH: no habits are tracked yet."]
            lines = [
                f"- {r['habit']}: {r['this_week']} of the last 7 days, streak {r['streak']}, "
                f"{'done' if r['done_today'] else 'not done'} today"
                for r in rows
            ]
            return ["COACH: this week's habits:\n" + "\n".join(lines)]
        habit = coach.parse_log(text, set(self.habits.habits))
        if habit:
            new = self.habits.log(habit, today)
            streak = self.habits.streak(habit, today)
            report.page_notes.append(f"Logged: {habit} (streak {streak} day{'s' if streak != 1 else ''})")
            return [
                f"COACH: you logged '{habit}' for today" + ("" if new else " (it was already logged)")
                + f". Current streak: {streak} day(s). Celebrate briefly."
            ]
        return []

    def _handle_timing(self, text: str, report: TurnReport) -> list[str]:
        """Follow-ups, timers and reminders, including the time said a moment later or corrected."""
        now = _now().replace(microsecond=0)
        awaiting, just_set, self.awaiting, self.just_set = self.awaiting, self.just_set, None, None
        when = reminder_parsing.new_time(text, now)
        fresh = reminder_parsing.parse_new(text, now) or followups.parse_request(text, now, self.persona.id)
        if when and not fresh and just_set and (reminder_parsing.is_correction(text) or len(text.split()) <= 4):
            store, item = just_set
            item.due, item.created = when.isoformat(timespec="seconds"), now.isoformat(timespec="seconds")
            item.status, self.just_set = "pending", just_set
            store.save()
            spoken = f"in {speak_delta(when - now)}" if when - now < timedelta(hours=1) else speak_time(when, now)
            report.page_notes.append(f"Changed: {item.text} ({spoken})")
            return [f"REMINDERS: you moved the {'question' if item.kind == 'followup' else item.kind} '{item.text}'; it now comes "
                    f"{spoken}. Confirm in a few words."]
        if when and not fresh and awaiting:  # "when?" - "in like 15 minutes"
            text = f"{awaiting.rstrip(' .!?')} {text}"
        notes: list[str] = []
        if self.follow_ups is not None:
            notes += self._handle_follow_ups(text, report)
        if self.reminders and not notes:
            notes += self._handle_reminders(text, report)
        return notes

    def _handle_follow_ups(self, text: str, report: TurnReport) -> list[str]:
        """'Ask me on Friday how my exam went', 'stop asking me about the exam'."""
        now = _now().replace(microsecond=0)
        if (target := followups.parse_stop(text)) is not None:
            dropped = self.follow_ups.cancel_about(target)
            if not dropped:
                return []
            topics = "; ".join(f.text for f in dropped)
            report.page_notes.append(f"Won't ask about: {topics}")
            return [f"FOLLOW-UP: you will no longer ask the user about: {topics}. Confirm in a few words."]
        wanted = followups.parse_request(text, now, self.persona.id)
        if wanted is None:
            return []
        if wanted == "when":
            self.awaiting = text
            return ["FOLLOW-UP: the user wants you to ask them about something later but did not say when. Ask when."]
        saved = self.follow_ups.add(wanted)
        self.just_set = (self.follow_ups, saved)
        soon = saved.due_at - now < timedelta(hours=1)
        when = f"in {speak_delta(saved.due_at - now)}" if soon else speak_time(saved.due_at, now)
        report.page_notes.append(f"Will ask about: {saved.text} ({when})")
        return [f"FOLLOW-UP: you will ask the user about '{saved.text}' {when}. Confirm in one short sentence, "
                "saying when. Do not ask about it now."]

    def _just_asked(self, messages: list[dict]) -> followups.FollowUp | None:
        asked = self.follow_ups.last_asked if self.follow_ups else None
        said = next((m.get("content") for m in reversed(messages) if m.get("role") == "assistant"), "")
        return asked if asked and followups.same_words(asked.question, str(said)) else None

    async def _note_events(self, dialogue: list[dict]) -> None:
        """After a chat: remember what is coming up, to ask how it went."""
        if self.follow_ups is None:
            return
        now = _now().replace(microsecond=0)
        said = [m["content"] for m in dialogue if m["role"] == "user"
                and m["content"] not in self.pretended and followups.parse_request(m["content"], now, self.persona.id) is None
                and followups.parse_stop(m["content"]) is None]
        for found in await followups.find_events(said, self.persona.id, now):
            saved = self.follow_ups.add(found)
            logger.info(f"Will ask ({self.persona.id}) {saved.question!r} at {saved.due}")

    def _handle_reminders(self, text: str, report: TurnReport) -> list[str]:
        # Whole seconds: due times are stored to the second, so "20 seconds" stays 20.
        now = _now().replace(microsecond=0)
        if reminder_parsing.is_list_request(text):
            pending = self.reminders.pending()
            if not pending:
                return ["REMINDERS: none are set."]
            lines = [
                f"- {r.kind}: {r.text}, due {speak_time(r.due_at, now)} "
                f"(in {speak_delta(r.due_at - now)})" + (f", repeats {describe_repeat(r.repeat)}" if r.repeat else "")
                for r in pending
            ]
            return ["REMINDERS currently set:\n" + "\n".join(lines)]
        target = reminder_parsing.cancel_target(text)
        if target is not None:
            cancelled = self.reminders.cancel(target)
            if not cancelled:
                return [f"REMINDERS: nothing matching '{target}' was set, so nothing was cancelled."]
            report.page_notes.append("Cancelled: " + "; ".join(r.text for r in cancelled))
            return ["REMINDERS: you cancelled: " + "; ".join(f"{r.kind} '{r.text}'" for r in cancelled)]
        reminder = reminder_parsing.parse_new(text, now)
        if reminder is None:
            return []
        if reminder.status == "unclear":
            self.awaiting = text
        if reminder.status == "unclear" and reminder.repeat:
            return [
                f"REMINDERS: the user wants a reminder {describe_repeat(reminder.repeat)} but did not say "
                "at what time. Ask what time; nothing was set yet."
            ]
        if reminder.status == "unclear":
            return [
                "REMINDERS: the user wants a reminder or timer but did not say when. "
                "Ask when (for example 'in 20 minutes' or 'at 6 pm'); nothing was set yet."
            ]
        self.reminders.add(reminder)
        self.just_set = None if reminder.repeat else (self.reminders, reminder)
        when = speak_time(reminder.due_at, now)
        delta = speak_delta(reminder.due_at - now)
        repeats = describe_repeat(reminder.repeat)
        report.page_notes.append(
            f"Timer set: {delta}" if reminder.kind == "timer"
            else f"Reminder set {repeats}: {reminder.text} (next {when})" if repeats
            else f"Reminder set for {when}: {reminder.text}"
        )
        if repeats:
            return [
                f"REMINDERS: you set a repeating reminder '{reminder.text}', {repeats}; the first one is "
                f"{when}. Confirm in one short sentence, saying how often and when."
            ]
        return [
            f"REMINDERS: you set a {reminder.kind} '{reminder.text}' for {when} (in {delta}). "
            "Confirm it in one short sentence, saying when. It rings on this computer while "
            "the Astrix page is open."
        ]

    async def end_session(self, messages: list[dict]) -> None:
        """Summarize the chat and keep any new facts about the user."""
        if not self.memory:
            return
        dialogue = recent_dialogue(messages, turns=40)
        if not any(m["role"] == "user" for m in dialogue):
            return
        await self._note_events(dialogue)
        if self.night and self.night.store.chapters:  # so the next "last time" is ready
            self.night.phase = "choosing"
            await self.night.store_recaps()
        self.night = None
        known = "\n".join(f"- {f['text']}" for f in self.memory.facts) or "(none)"
        transcript = "\n".join(f"{m['role']}: {m['content']}" for m in self._worth_learning(dialogue))
        try:
            reply = await llm.complete(
                [
                    {"role": "system", "content": EXTRACTION_PROMPT + known},
                    {"role": "user", "content": transcript},
                ],
                max_tokens=300,
            )
        except Exception as error:
            logger.warning(f"Could not update memory after the session: {error}")
            return
        summary, facts = parse_extraction(reply)
        self.memory.add_session(summary)
        added = [fact for fact in facts if self.memory.add_fact(fact)]
        profile = dict(self.memory.profile)
        profile["stats"] = style.merge_stats(profile.get("stats", {}), self.session, _now().hour)
        profile["notes"] = style.add_notes(profile.get("notes", []), parse_style_notes(reply))
        self.memory.profile = profile
        self.session = style.SessionStats()
        if len(self.memory.facts) >= 2 and (added or self.session_facts_changed):
            await self._tidy_facts()
        self.session_facts_changed = False
        self.memory.save()
        dialogue = [m | {"act": True} if m["content"] in self.pretended else m for m in dialogue]
        history.append(self.persona.id, summary, dialogue, folder=self.memory.path.parent)
        logger.info(f"Memory updated ({self.persona.id}): summary={summary!r} new_facts={added}")


_ABOUT_ME = re.compile(
    r"\bwhat (?:all |else |exactly )?(?:do|did|have) you (?:know|remember|learn(?:ed|t)?|got)(?: so far)? (?:about|on) me\b"
    r"|\btell me (?:something |everything |what you know )?about (?:me|myself)\b|\bwho am i\b|\bwhat am i like\b|\bdo you know (?:me|who i am)\b", re.I)
_SAVE_THAT = re.compile(
    r"^(?:hey\s+\w+[,.!]?\s+)?(?:please\s+)?(?:save|keep|store|note down)\s+(?:that|this|it)"
    r"(?:\s+(?:answer|research|info|information|for later|in my notes|to my notes))*[.!]?$",
    re.I,
)
_COMPARE = re.compile(
    r"\b(?:compare|comparison (?:of|between))\s+(?:the\s+)?(.+?)\s+(?:and|with|vs\.?|versus|to)\s+(?:the\s+)?(.+?)[?.!]*$"
    r"|^(?:which is better[,:]?\s+)?(.+?)\s+(?:vs\.?|versus)\s+(.+?)[?.!]*$",
    re.I,
)


def _compare_pair(text: str) -> tuple[str, str] | None:
    match = _COMPARE.search(text.strip())
    if not match:
        return None
    a, b = (match.group(1), match.group(2)) if match.group(1) else (match.group(3), match.group(4))
    a = re.sub(r"^(?:hey\s+\w+[,.!]?\s+|can you\s+|please\s+)", "", a.strip(), flags=re.I)
    return (a.strip(" ,"), b.strip(" ,")) if a and b and len(a) < 60 and len(b) < 60 else None


def _topic_of(report: TurnReport) -> str | None:
    """A coarse topic label for the habit patterns ('weather', 'news and facts', ...)."""
    if report.weather_place:
        return "weather"
    if report.search_query:
        return "news and facts"
    if any(n.startswith(("Timer", "Reminder", "Cancelled")) for n in report.page_notes):
        return "reminders"
    if any(n.startswith(("Focus", "Logged")) for n in report.page_notes):
        return "habits and focus"
    return None


def after_reminder_fired(reminder: Reminder, reminders: ReminderStore, habits: coach.HabitLog | None) -> None:
    """Repeating reminders schedule their next time; a finished focus session counts
    as a habit and starts its break."""
    if reminder.repeat:
        reminders.add(reminders.follow_on(reminder, _now()))
    if reminder.kind != "focus":
        return
    now = _now().replace(microsecond=0)
    if habits is not None:
        habits.log(coach.FOCUS_HABIT, now.date())
    reminders.add(make_reminder("Break", "break", now + timedelta(minutes=coach.BREAK_MINUTES), now))
