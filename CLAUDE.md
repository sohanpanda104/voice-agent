# CLAUDE.md

Astrix is a set of four personal voice assistants (features in README.md): Astrix (everyday),
Sage (researcher), Kai (coach) and Nova (storyteller), defined in `astrix/personas.py`; names,
voices and speeds can be overridden from the page (`user_settings`). There is one `Brain` per
persona, each with its own memory file and history. Reminders, notes, habits, goals and
follow-ups are shared stores.

Everything runs locally on free, open-source models. Never wire in a paid API or the OpenAI key
from `.env`; Astrix reads only `.env.astrix`.

## Commands

```bash
venv-voice/Scripts/python.exe -m astrix.server                      # run (http://127.0.0.1:8001)
venv-voice/Scripts/python.exe -m unittest discover -s tests -t .    # tests
venv-voice/Scripts/python.exe scripts/check_brain.py                # text-only check vs Ollama
```

For a live test, never use the real `data/`: set `ASTRIX_PORT` and `ASTRIX_MEMORY_PATH`,
`ASTRIX_REMINDERS_PATH`, `ASTRIX_HABITS_PATH`, `ASTRIX_NOTES_PATH`, `ASTRIX_FOLLOWUPS_PATH` to a
throwaway folder. History, `saga.json`, `podcast.json` and `rehearsals.json` sit beside the memory file.

## How a turn works

Browser mic (WebRTC) -> Whisper STT -> `TurnPreparation` (`pipeline.py`) -> `Brain.prepare_turn`
(`brain.py`) -> Qwen (Ollama) -> Kokoro. The first handler that claims a turn wins:

1. Rehearsal (while one runs, everything said is an answer)
2. Notes and lists
3. Weekly show, night story, past self, devil's advocate, debate (all skipped during a Nova quiz)
4. Nova's games; links, "save that", documents, Sage's comparisons; Kai's coaching
5. Follow-up commands, timers and reminders, style requests, remember/forget
6. Briefing, news, translation, currency, exact calc
7. The answer to a follow-up question (no lookup), else `router.decide_route` (weather, search, none)

A handler answers in one of two ways:

- **Notes:** strings put in a `TURN NOTES` system message just before the user's message, plus a
  `STYLE` or `LANGUAGE` line. The normal LLM then replies.
- **`TurnReport.voices`:** an object with an async `run()` yielding `Line(speaker, text)`. The turn
  never reaches the normal LLM. `TurnPreparation._run_voices` pushes each line as a `TTSSpeakFrame`
  marked `⟦speaker⟧ ...`; `/api/chat` returns them as `lines`. Used by `Debate`, `PastCall`,
  `Rehearsal`, `StoryNight` and `Show`.

After a chat, `Brain.end_session` notes upcoming events, summarizes, extracts facts, merges speaking
patterns and adds style observations (`style.py`).

## Working with a 4B model

- Use an instruct model. `qwen3:4b` (thinking) takes 10+ seconds per turn.
- It skips tool calls, so decisions (search, memory, timers, modes) are made in code, not through LLM
  tool calling.
- It follows style instructions only when they sit right before the user's message, hence the per-turn
  `STYLE` line. Examples must be content-neutral or it copies their content.
- It copies, invents and repeats. Anything that must be true (numbers, quotes, dates, scores) is
  computed or checked in code, and repeated sentences are filtered there too. Prompt wording alone
  does not fix this.
- When the pages Sage read do not state the answer, it falls back on its own, sometimes wrong, memory;
  better sources fix that, prompts do not.
- Nova's quizzes use the checked bank in `quiz_bank.py` first: LLM-written trivia has wrong answers.

## Setup gotchas

- Whisper (CTranslate2) and Kokoro (onnxruntime-gpu) need CUDA 12 DLLs from the `nvidia-*-cu12`
  wheels; `pipeline.py` adds every `nvidia/*/bin` folder to the DLL search path on Windows. Keep
  `onnxruntime-gpu==1.26.0` (newest CUDA 12 build) and never `pip install onnxruntime` (the CPU build
  overwrites the GPU one).
- GPU is a 6 GB RTX 3050: Ollama (~3.2 GB) + Whisper + Kokoro use ~5.4 GB in total.
- `models.py` caches the speech models across conversations, keeps the LLM loaded while the server
  runs, and unloads it on a clean shutdown.

## Voice pipeline and page

- The browser must add the audio transceiver before video, or the server cannot attach its audio track.
- Filler lines ("Let me look that up.") must use `append_to_context=False`, or the LLM sees its own
  filler after the user's message and replies with nothing.
- The transcript comes from Pipecat's RTVI events over the data channel (`user-input`, `bot-output`
  with `segment_id`/`spoken`, `bot-interrupted`, speaking states). Custom notes are `server-message`
  events with `{"type": "note", "text": ...}`, sent by `TurnPreparation._send_note`.
- Typed messages: in a call the page sends RTVI `send-text`; off a call it posts to `/api/chat`, whose
  idle chats are learned from after 15 minutes.
- Hands-free: `TurnPreparation` drops turns (and removes them from context) while `WakeState` is asleep
  and no persona name is heard; `/api/offer?mode=handsfree`.
- `⟦speaker⟧` markers (`turns.py`) are a persona id, a rehearsal role, `past` or `tale`. The TTS picks
  the voice, the page the bubble name (`STAGE_NAMES`), and the LLM sees "Kai: ..." instead. A new
  speaker needs all of: `speaker_names_text`, `run_tts`, `/api/say`, `STAGE_NAMES`.
- `voices` lines are written ahead of the audio. After an interruption, the heard lines are the ones in
  the chat context, and each class puts back the rest (`sync`, or `user_turn` in `Rehearsal`).
- Hindi: `EnglishHindiModel` restricts Whisper's detection to en/hi; Devanagari sentences go to Kokoro
  with lang `hi`. Kokoro's service stores `_settings.language` as a kokoro code ("en-us"), not a
  `Language`.
- Translations are marked «xx|phrase» by the LLM; `BilingualKokoroTTSService` speaks that piece in a
  native voice (`bilingual.VOICE_FOR_CODE`), carrying an open marker across sentence splits. The page
  and `/api/say` handle the markers too.

## Online services

- Never disguise requests as a browser; Wikipedia blocks generic User-Agents by policy.
  `ASTRIX_CONTACT` unlocks Wikipedia and is sent only there.
- Weather goes to Open-Meteo, not web search.
- Google News rate-limits (429); `news.headlines` falls back and caches for 10 minutes.

## Reminders and follow-ups

- Timers and reminders are parsed by regex in `reminders.py`, never by the LLM.
  `server._ring_due_reminders` checks every second: in a live chat `Brain.announce` speaks it; otherwise
  it stays `fired` until the page polls, rings and acknowledges it.
- Follow-ups (`followups.py`): at the end of a chat the LLM names upcoming events, but the date always
  comes from the user's own sentence, and the sentence must be about the user ("India plays tomorrow"
  is not). Same store class as reminders, separate file. `fired` = asked on the page, unanswered; the
  greeting, a typed message or "Not now" closes it. `Brain._just_asked` stops the answer triggering a
  web search.

## The unusual features

- **Debate** (`debate.py`): code picks speaker, side and order; the LLM writes one line per call.
  Debaters use `_MANNER`, not their everyday personalities, which pull the argument off course.
- **Past self** (`past.py`): code finds the period and quotes from history; the LLM only phrases them.
  Quotes from after the called period must never reach the prompt. `⟦past⟧` gets the `telephone` effect.
- **Devil's advocate** (`devil.py`): a note to the normal LLM. Keep `evidence` strict (same subject, or a
  still-open related worry): one loose quote and the model drags it into every reply.
- **Rehearsal** (`rehearsal.py`): `BilingualWhisperSTTService.run_stt` times the speech and swaps in
  `FILLER_PROMPT` (Whisper drops "um"s otherwise). Silences between clips count towards the pace.
  Measurements are spoken by code, never by the LLM.
- **Night story** (`saga.py`): code fixes the world and companion, picks a concrete event per chapter,
  splits it in three parts, drops repeated sentences and bans worn-out words. Without that the model
  writes mood and no plot.
- **Weekly show** (`podcast.py`): code picks facts and segments and reads the scoreboard; `parse_script`
  drops lines with quotes or numbers that are not in the facts. It is the one feature that reads every
  persona's chats. Never feed it saved notes (passwords). The Sunday offer is a `FollowUp` whose text is
  `podcast.OFFER`.
- **Sensitive topics:** `debate.is_sensitive` (self-harm) ends any of these modes with a caring note. Keep
  that check in every new mode.

## What may be remembered

Anything said as an act must not become a fact about the user. `Brain._worth_learning` filters the
dialogue before extraction:

- `Brain.argued`: user lines whose *reply* is an act (devil's advocate, starting a mode).
- `Brain.pretended`: user lines that are themselves an act (rehearsal answers, story choices, talking to
  the past self). These are also kept out of follow-ups, and flagged `act` in history so old-chat quotes
  skip them.
- `past.without_replays` and `debate.without_debaters` drop old news and other voices.

## Data and access

- Everything personal lives in `data/`, git-ignored. `/api/export` and `/api/import` cover every JSON store
  except `settings.json`, and not `documents/`. Add new stores to both, and to `DELETE /api/memory` if
  they quote the user.
- LAN mode (`lan.py`): a second uvicorn server on 0.0.0.0 with HTTPS and `lifespan="off"`; the middleware
  lets 127.0.0.1 through and wants the access-code cookie from anything else. The tray stops the server
  with `POST /api/shutdown` (laptop-only).
