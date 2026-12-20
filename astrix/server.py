"""Astrix's local server: the talk page, WebRTC signaling, personas, memory and reminders.

    venv-voice\\Scripts\\python.exe -m astrix.server

Needs Ollama running with the model pulled (`ollama pull qwen3:4b-instruct`).
Open http://127.0.0.1:8001, pick who to talk to, and click Talk.
"""

from __future__ import annotations

import asyncio
import io
import time
import uuid
from contextlib import asynccontextmanager

import uvicorn
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from pydantic import BaseModel
from fastapi.responses import FileResponse, Response
from loguru import logger
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.request_handler import (
    IceCandidate,
    SmallWebRTCPatchRequest,
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport

from astrix import history, llm
from astrix.brain import Brain, after_reminder_fired, local_now, reminder_speech
from astrix.debate import marked
from astrix.followups import FollowUpStore
from astrix.prompts import to_speakable
from astrix.coach import HabitLog
from astrix.config import ROOT, settings
from astrix.memory import MemoryStore
from astrix.notes import NotesStore
from astrix.models import keep_llm_loaded, set_llm_keep_alive
from astrix.personas import DEFAULT_PERSONA, PERSONAS, get_persona
from astrix.pipeline import _tts, kokoro_lang, preload_speech_models, run_voice_session
from astrix.reminders import ReminderStore, describe_repeat, speak_delta, speak_time
from astrix.style import describe as describe_style

STATE: dict = {}


def _load_data() -> None:
    """(Re)load everything personal from disk: on start, and after an import."""
    reminders = ReminderStore(settings.reminders_path) if settings.reminders_enabled else None
    if reminders:
        reminders.mark_missed_on_start(local_now())
        reminders.prune()
    habits = HabitLog(settings.habits_path)
    notes = NotesStore(settings.notes_path)
    follow_ups = FollowUpStore(settings.followups_path) if settings.followups_enabled else None
    if follow_ups:
        follow_ups.drop_stale(local_now())
        follow_ups.prune()
    STATE["follow_ups"] = follow_ups
    # One brain per persona: each has its own memory; reminders, habits and notes are shared.
    STATE["brains"] = {
        persona.id: Brain(
            MemoryStore.load(persona.memory_path, settings.memory_max_facts)
            if settings.memory_enabled else None,
            reminders, persona, habits, notes, follow_ups,
        )
        for persona in PERSONAS.values()
    }
    STATE["reminders"], STATE["habits"], STATE["notes"] = reminders, habits, notes


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _load_data()
    STATE["active"] = None  # the brain in the current conversation, if any
    STATE["text_chats"] = {}  # persona id -> {"messages": [...], "last": time.monotonic()}
    STATE["slot"] = asyncio.Semaphore(1)  # one conversation at a time
    STATE["handler"] = SmallWebRTCRequestHandler()
    await asyncio.to_thread(preload_speech_models)
    stop = asyncio.Event()
    keep_alive_task = asyncio.create_task(keep_llm_loaded(stop))
    reminder_task = asyncio.create_task(_ring_due_reminders(stop))
    logger.info(
        f"Ready on http://{settings.host}:{settings.port} with "
        f"{', '.join(p.name for p in PERSONAS.values())} (LLM {settings.llm_model}, "
        f"web search {'on' if settings.web_search_enabled else 'off'}, "
        f"memory {'on' if settings.memory_enabled else 'off'})"
    )
    yield
    stop.set()
    await keep_alive_task
    await reminder_task
    await STATE["handler"].close()
    try:
        await set_llm_keep_alive("0")  # free the GPU when Astrix stops
        logger.info("Unloaded the LLM from Ollama")
    except Exception as error:
        logger.warning(f"Could not unload the LLM: {error}")


app = FastAPI(lifespan=lifespan)


@app.middleware("http")
async def lan_access(request: Request, call_next):
    """Requests from the laptop itself pass; anything from the network needs the access code."""
    from fastapi.responses import HTMLResponse, RedirectResponse

    from astrix import lan

    client = request.client.host if request.client else ""
    if lan.is_local(client) or request.url.path in {"/login", "/api/login"}:
        return await call_next(request)
    if lan.valid_cookie(request.cookies.get(lan.COOKIE)):
        return await call_next(request)
    if request.url.path.startswith("/api/"):
        return Response('{"detail": "Access code needed."}', status_code=401, media_type="application/json")
    return RedirectResponse("/login", status_code=303)


@app.post("/api/shutdown")
async def shutdown(request: Request):
    """Clean shutdown, used by the tray app: finishes chats and unloads the LLM. Laptop only."""
    from astrix import lan

    if not lan.is_local(request.client.host if request.client else ""):
        raise HTTPException(403, "Only from this laptop.")
    for chat_state in list(STATE.get("text_chats", {}).items()):
        persona_id, data = chat_state
        STATE["text_chats"].pop(persona_id, None)
        await STATE["brains"][persona_id].end_session(data["messages"])
    for server in STATE.get("servers", []):
        server.should_exit = True
    return {"status": "shutting down"}


@app.get("/login")
async def login_page():
    from fastapi.responses import HTMLResponse

    from astrix import lan

    return HTMLResponse(lan.LOGIN_PAGE.replace("{error}", ""))


@app.post("/api/login")
async def login(request: Request):
    from urllib.parse import parse_qs

    from fastapi.responses import HTMLResponse, RedirectResponse

    from astrix import lan

    code = (parse_qs((await request.body()).decode("utf-8", "ignore")).get("code") or [""])[0]
    if not lan.check_code(code):
        await asyncio.sleep(1.5)  # slow down guessing
        return HTMLResponse(lan.LOGIN_PAGE.replace("{error}", '<p class="err">Wrong code.</p>'), status_code=401)
    response = RedirectResponse("/", status_code=303)
    response.set_cookie(lan.COOKIE, lan.token(settings.access_code), httponly=True, secure=True,
                        samesite="strict", max_age=60 * 60 * 24 * 90)
    return response


def _brain(persona_id: str | None) -> Brain:
    return STATE["brains"][get_persona(persona_id).id]


TEXT_CHAT_IDLE_SECONDS = 15 * 60


async def _finish_idle_text_chats() -> None:
    """A typed chat that has gone quiet is learned from like a finished voice call."""
    now = time.monotonic()
    for persona_id, chat in list(STATE["text_chats"].items()):
        if now - chat["last"] > TEXT_CHAT_IDLE_SECONDS:
            del STATE["text_chats"][persona_id]
            brain = STATE["brains"][persona_id]
            await brain.end_session(chat["messages"])


async def _ring_due_reminders(stop: asyncio.Event) -> None:
    """Every second: speak due reminders in a live chat, else leave them for the page."""
    while not stop.is_set():
        await _finish_idle_text_chats()
        await _ask_follow_ups()
        store: ReminderStore | None = STATE["reminders"]  # looked up each time: an import replaces it
        for reminder in store.take_due(local_now()) if store else []:
            logger.info(f"Reminder due: {reminder.kind} {reminder.text!r}")
            after_reminder_fired(reminder, store, STATE["habits"])
            active: Brain | None = STATE["active"]
            if active and active.announce:
                try:
                    await active.announce(reminder)
                    store.acknowledge(reminder.id)
                except Exception as error:
                    logger.warning(f"Could not announce reminder in the chat: {error}")
        try:
            await asyncio.wait_for(stop.wait(), timeout=1)
        except asyncio.TimeoutError:
            pass


def _offer_weekly_show(follow_ups: FollowUpStore) -> None:
    """Sunday evening, once, and only if the week gave the hosts something to talk about."""
    from astrix import podcast
    from astrix.followups import offer

    now = local_now()
    if now.weekday() != 6 or now.hour < 18 or STATE.get("show_checked") == now.date():
        return
    STATE["show_checked"] = now.date()
    today = now.date().isoformat()
    if any(f.text == podcast.OFFER and f.created.startswith(today) for f in follow_ups.items):
        return
    nova = _brain("nova")
    made = any(s["week"] == podcast.week_id(now) for s in podcast.load_shows(nova._shows_path()))
    if not made and nova.enough_for_a_show():
        follow_ups.add(offer(podcast.OFFER, podcast.OFFER_QUESTION, "nova", now))


async def _ask_follow_ups() -> None:
    """Speak first: in a call with the persona who heard about it, else on the page."""
    follow_ups: FollowUpStore | None = STATE["follow_ups"]
    active: Brain | None = STATE["active"]
    if follow_ups is None or (active and not active.announce):
        return
    _offer_weekly_show(follow_ups)
    for question in follow_ups.take_due(local_now()):
        logger.info(f"Asking ({question.persona}): {question.question}")
        if active and active.persona.id == question.persona:
            try:
                await active.announce(question)
                follow_ups.acknowledge(question.id)
            except Exception as error:
                logger.warning(f"Could not ask in the chat: {error}")


async def _session(connection, session_id: str, brain: Brain, hands_free: bool = False) -> None:
    async with STATE["slot"]:
        STATE["active"] = brain
        try:
            transport = SmallWebRTCTransport(
                webrtc_connection=connection,
                params=TransportParams(audio_in_enabled=True, audio_out_enabled=True),
            )
            await run_voice_session(transport, brain, session_id=session_id, hands_free=hands_free)
        finally:
            STATE["active"] = None


@app.get("/")
async def page():
    # no-cache: after an update the browser must not keep showing the old page.
    return FileResponse(ROOT / "web" / "index.html", headers={"Cache-Control": "no-cache"})


@app.post("/api/offer")
async def offer(
    request: Request, background_tasks: BackgroundTasks, persona: str | None = None, mode: str = "talk"
):
    body = await request.json()
    brain = _brain(persona)
    if not body.get("pc_id") and STATE["slot"].locked():
        active = STATE["active"]
        who = active.persona.name if active else "Someone"
        raise HTTPException(503, f"{who} is already in a conversation.")
    session_id = uuid.uuid4().hex

    async def on_connection(connection):
        background_tasks.add_task(_session, connection, session_id, brain, mode == "handsfree")

    return await STATE["handler"].handle_web_request(
        SmallWebRTCRequest.from_dict(body), on_connection
    )


@app.patch("/api/offer")
async def ice_candidate(request: Request):
    body = await request.json()
    await STATE["handler"].handle_patch_request(SmallWebRTCPatchRequest(
        pc_id=body["pc_id"],
        candidates=[IceCandidate(**candidate) for candidate in body.get("candidates", [])],
    ))
    return {"status": "ok"}


class ChatRequest(BaseModel):
    text: str
    persona: str | None = None
    new: bool = False


@app.post("/api/chat")
async def chat(request: ChatRequest):
    """Typed chat without a voice call: same brain, notes and lookups; text reply."""
    text = request.text.strip()[:1000]
    if not text:
        raise HTTPException(400, "Nothing to send.")
    brain = _brain(request.persona)
    chats = STATE["text_chats"]
    chat_state = chats.get(brain.persona.id)
    if request.new or chat_state is None:
        if chat_state:
            await brain.end_session(chat_state["messages"])
        brain.start_session()
        chat_state = {"messages": [{"role": "system", "content": brain.system_prompt()}], "last": time.monotonic()}
        chats[brain.persona.id] = chat_state
    follow_ups = STATE["follow_ups"]
    if follow_ups and (asked := follow_ups.open_question(brain.persona.id, local_now(), asked_only=True)):
        # Asked aloud on the page a moment ago: this message is probably the answer.
        chat_state["messages"].append({"role": "assistant", "content": asked.speech})
    chat_state["messages"].append({"role": "user", "content": text})
    page_events: list[dict] = []

    async def on_lookup_start(_filler: str, note: str):
        page_events.append({"type": "note", "text": note})

    messages, report = await brain.prepare_turn(chat_state["messages"], on_lookup_start=on_lookup_start)
    page_events += [{"type": "note", "text": n} for n in report.page_notes]
    if report.style_update:
        page_events.append({"type": "note", "text": f"Learned: {report.style_update}"})
    if report.remembered:
        page_events.append({"type": "note", "text": f"Saved to memory: {report.remembered}"})
    if report.voices:
        lines = [line async for line in report.voices.run()]
        messages += [{"role": "assistant", "content": marked(line)} for line in lines]
        chat_state["messages"], chat_state["last"] = messages, time.monotonic()
        spoken = [{"persona": line.speaker, "text": line.text} for line in lines]
        return {"reply": "\n".join(line.text for line in lines), "lines": spoken, "events": page_events,
                "sources": [], "persona": brain.persona.id}
    try:
        reply = to_speakable(await llm.complete(messages, max_tokens=400, temperature=0.6))
    except Exception as error:
        logger.warning(f"Text chat failed: {error}")
        raise HTTPException(503, "The language model is not reachable. Is Ollama running?")
    messages.append({"role": "assistant", "content": reply})
    chat_state["messages"], chat_state["last"] = messages, time.monotonic()
    return {"reply": reply, "events": page_events, "sources": report.sources, "persona": brain.persona.id}


class SettingsUpdate(BaseModel):
    personas: dict = {}
    home_city: str | None = None


@app.get("/api/settings")
async def get_settings():
    from astrix import user_settings

    return {
        "home_city": user_settings.home_city(),
        "voices": user_settings.available_voices(),
        "personas": [p.public() for p in PERSONAS.values()],
    }


@app.post("/api/settings")
async def update_settings(update: SettingsUpdate):
    from astrix import personas as persona_module
    from astrix import user_settings

    if STATE["slot"].locked():
        raise HTTPException(409, "Hang up the conversation before changing settings.")
    data = update.model_dump(exclude_none=True)
    user_settings.save(user_settings.clean_update(data, set(PERSONAS), set(user_settings.available_voices())))
    persona_module.reload_overrides()
    for persona_id, brain in STATE["brains"].items():
        brain.persona = PERSONAS[persona_id]
    return await get_settings()


@app.get("/api/personas")
async def personas():
    return {
        "default": get_persona(DEFAULT_PERSONA).id,
        "personas": [p.public() for p in PERSONAS.values()],
    }


@app.get("/api/info")
async def info():
    active = STATE["active"]
    return {
        "name": get_persona(DEFAULT_PERSONA).name,
        "busy": STATE["slot"].locked(),
        "active": active.persona.id if active else None,
    }


@app.get("/api/memory")
async def get_memory(persona: str | None = None):
    memory = _brain(persona).memory
    if memory is None:
        return {"enabled": False, "facts": [], "sessions": [], "style": []}
    return {
        "enabled": True, "facts": memory.facts, "sessions": memory.sessions,
        "style": describe_style(memory.profile),
        "chats": memory.profile.get("stats", {}).get("sessions", 0),
    }


@app.delete("/api/memory")
async def clear_memory(persona: str | None = None):
    brain = _brain(persona)
    if brain.memory is not None:
        brain.memory.clear()
        brain.memory.save()
    history.clear(brain.persona.id)
    brain._shows_path().unlink(missing_ok=True)  # old shows quote chats with every persona
    if STATE["follow_ups"]:
        STATE["follow_ups"].clear(brain.persona.id)
    if brain.persona.games:  # the night story holds things from the user's days
        brain.night = None
        brain.saga_store().path.unlink(missing_ok=True)
    return {"status": "cleared"}


class FactEdit(BaseModel):
    persona: str | None = None
    text: str
    new_text: str | None = None


@app.post("/api/memory/fact")
async def edit_fact(edit: FactEdit):
    """Edit one remembered fact, or delete it when new_text is empty."""
    memory = _brain(edit.persona).memory
    if memory is None:
        raise HTTPException(404, "Memory is turned off.")
    changed = memory.edit_fact(edit.text, edit.new_text) if (edit.new_text or "").strip() else memory.delete_fact(edit.text)
    if not changed:
        raise HTTPException(404, "No such fact.")
    memory.save()
    return {"status": "ok"}


@app.get("/api/history")
async def get_history(persona: str | None = None, q: str = ""):
    return {"chats": history.load(get_persona(persona).id, q.strip())}


_EXPORT_VERSION = 1


@app.get("/api/export")
async def export_everything():
    """Everything personal in one JSON file: memories, history, notes, reminders, habits."""
    import json as json_module

    def read(path):
        return json_module.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    payload = {
        "astrix_export": _EXPORT_VERSION,
        "exported": local_now().isoformat(timespec="seconds"),
        "memories": {p.id: read(p.memory_path) for p in PERSONAS.values()},
        "history": {p.id: history.raw(p.id) for p in PERSONAS.values()},
        "notes": read(settings.notes_path),
        "reminders": read(settings.reminders_path),
        "habits": read(settings.habits_path),
        "followups": read(settings.followups_path),
        "podcast": read(settings.memory_path.with_name("podcast.json")),
        "saga": read(settings.memory_path.with_name("saga.json")),
        "rehearsals": read(settings.memory_path.with_name("rehearsals.json")),
    }
    filename = f"astrix-backup-{local_now().strftime('%Y-%m-%d')}.json"
    return Response(
        json_module.dumps(payload, indent=2, ensure_ascii=False), media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/import")
async def import_everything(request: Request):
    """Restore a backup from /api/export (replaces current data)."""
    import json as json_module

    if STATE["slot"].locked():
        raise HTTPException(409, "Hang up the conversation before importing.")
    data = await request.json()
    if data.get("astrix_export") != _EXPORT_VERSION:
        raise HTTPException(400, "This is not an Astrix backup file.")

    def write(path, value):
        if value is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json_module.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")

    for persona in PERSONAS.values():
        write(persona.memory_path, (data.get("memories") or {}).get(persona.id))
        text = (data.get("history") or {}).get(persona.id)
        if isinstance(text, str):
            history.restore(persona.id, text)
    write(settings.notes_path, data.get("notes"))
    write(settings.reminders_path, data.get("reminders"))
    write(settings.habits_path, data.get("habits"))
    write(settings.followups_path, data.get("followups"))
    write(settings.memory_path.with_name("podcast.json"), data.get("podcast"))
    write(settings.memory_path.with_name("saga.json"), data.get("saga"))
    write(settings.memory_path.with_name("rehearsals.json"), data.get("rehearsals"))
    STATE["text_chats"] = {}
    _load_data()
    return {"status": "imported"}


def _reminders() -> ReminderStore:
    store = STATE["reminders"]
    if store is None:
        raise HTTPException(404, "Reminders are turned off.")
    return store


@app.get("/api/reminders")
async def get_reminders():
    if STATE["reminders"] is None:
        return {"enabled": False, "pending": [], "alerts": []}
    store, now = _reminders(), local_now()

    def view(reminder):
        return {
            "id": reminder.id, "kind": reminder.kind, "text": reminder.text,
            "due": reminder.due, "status": reminder.status,
            "when": speak_time(reminder.due_at, now), "speech": reminder_speech(reminder),
            "repeat": describe_repeat(reminder.repeat),
        }

    alerts = [r for r in store.items if r.status in {"fired", "missed"}]
    return {
        "enabled": True,
        "now": now.isoformat(timespec="seconds"),
        "pending": [view(r) | {"in": speak_delta(r.due_at - now)} for r in store.pending() if r.kind != "cue"],
        "workout_cues_left": sum(1 for r in store.pending() if r.kind == "cue"),
        "alerts": [view(r) for r in sorted(alerts, key=lambda r: r.due_at)],
    }


@app.post("/api/reminders/{reminder_id}/ack")
async def acknowledge_reminder(reminder_id: str):
    if not _reminders().acknowledge(reminder_id):
        raise HTTPException(404, "No ringing reminder with that id.")
    return {"status": "done"}


@app.delete("/api/reminders/{reminder_id}")
async def cancel_reminder(reminder_id: str):
    store = _reminders()
    for reminder in store.pending():
        if reminder.id == reminder_id:
            reminder.status = "done"
            store.save()
            return {"status": "cancelled"}
    raise HTTPException(404, "No pending reminder with that id.")


@app.get("/api/followups")
async def get_follow_ups():
    """What they plan to ask about, and a question asked aloud but not answered yet."""
    store, now = STATE["follow_ups"], local_now()
    if store is None:
        return {"pending": [], "asking": []}

    def view(item):
        return {"id": item.id, "text": item.text, "question": item.question, "speech": item.speech,
                "persona": item.persona, "when": speak_time(item.due_at, now)}

    return {"pending": [view(f) for f in store.pending()],
            "asking": [view(f) for f in store.items if f.status == "fired"]}


@app.delete("/api/followups/{item_id}")
async def drop_follow_up(item_id: str):
    store = STATE["follow_ups"]
    for item in store.items if store else []:
        if item.id == item_id and item.status != "done":
            item.status = "done"
            store.save()
            return {"status": "dropped"}
    raise HTTPException(404, "No such question.")


@app.get("/api/saga")
async def get_saga():
    """Nova's ongoing story, to read back on the page."""
    store = _brain("nova").saga_store()
    return {
        "setting": store.world.get("setting", ""), "companion": store.world.get("companion", ""),
        "chapters": [{"when": c["when"], "text": "\n\n".join(c["parts"]), "recap": c["recap"]} for c in store.chapters if c["parts"]],
    }


@app.get("/api/habits")
async def habits():
    log = STATE["habits"]
    return {"habits": log.summary(local_now().date()), "goals": log.goals}


@app.get("/api/documents")
async def list_documents():
    from astrix import documents

    return {"files": documents.DocumentIndex().files(), "folder": str(documents.folder())}


@app.post("/api/documents")
async def upload_document(request: Request, name: str):
    from astrix import documents

    safe = documents.safe_name(name)
    if not safe:
        raise HTTPException(400, f"Only {', '.join(sorted(documents.SUPPORTED))} files can be added.")
    body = await request.body()
    if not body or len(body) > documents.MAX_BYTES:
        raise HTTPException(400, "The file is empty or larger than 20 MB.")
    target = documents.folder() / safe
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(body)
    return {"status": "added", "name": safe}


@app.delete("/api/documents/{name}")
async def delete_document(name: str):
    from astrix import documents

    safe = documents.safe_name(name)
    target = documents.folder() / safe if safe else None
    if not target or not target.exists():
        raise HTTPException(404, "No such document.")
    target.unlink()
    return {"status": "deleted"}


@app.get("/api/notes")
async def get_notes():
    store: NotesStore = STATE["notes"]
    return {
        "lists": {name: items for name, items in store.lists.items() if items},
        "notes": list(reversed(store.notes)),
    }


@app.post("/api/notes/{item_id}/toggle")
async def toggle_note_item(item_id: str):
    if not STATE["notes"].toggle(item_id):
        raise HTTPException(404, "No list item with that id.")
    return {"status": "ok"}


@app.delete("/api/notes/{item_id}")
async def delete_note_item(item_id: str):
    if not STATE["notes"].delete(item_id):
        raise HTTPException(404, "No note or list item with that id.")
    return {"status": "deleted"}


@app.get("/api/say")
async def say(
    text: str, persona: str | None = None, voice_override: str | None = Query(None, alias="voice"), phone: bool = False,
):
    """Speak short text in a persona's voice (voice previews, reminders off-call)."""
    text = text.strip()[:800]
    if not text:
        raise HTTPException(400, "Nothing to say.")
    from astrix.rehearsal import ROLES

    chosen = get_persona(persona)
    voice, speed = (voice_override or chosen.voice), chosen.speaking_speed
    if persona == "tale":
        from astrix.saga import PACE

        nova = get_persona("nova")
        voice, speed = nova.voice, nova.speaking_speed * PACE
    if persona in ROLES:
        voice, speed = ROLES[persona].voice, ROLES[persona].speed

    def synthesize() -> bytes:
        import soundfile

        import numpy as np

        from astrix.bilingual import VOICE_FOR_CODE, kokoro_lang_for, split_foreign

        kokoro = _tts(voice)._kokoro  # cached model, already loaded
        parts, rate = [], 24000
        for piece, code in split_foreign(text)[0] or [(text, None)]:
            native_voice, native_lang = VOICE_FOR_CODE.get(code, (None, None)) if code else (None, None)
            audio, rate = kokoro.create(
                piece.strip(), voice=native_voice or voice,
                lang=native_lang or kokoro_lang_for(piece, kokoro_lang(voice)), speed=speed,
            )
            parts.append(audio)
        audio = np.concatenate(parts) if parts else np.zeros(1, dtype=np.float32)
        if phone:  # the user's past self, on an old phone line
            from astrix.past import telephone

            audio = telephone((audio * 32767).astype(np.int16), rate)
        buffer = io.BytesIO()
        soundfile.write(buffer, audio, rate, format="WAV")
        return buffer.getvalue()

    return Response(await asyncio.to_thread(synthesize), media_type="audio/wav")


async def _serve() -> None:
    """The laptop's http://127.0.0.1 server, plus HTTPS on the Wi-Fi when LAN mode is on."""
    from astrix import lan

    local = uvicorn.Server(uvicorn.Config(app, host=settings.host, port=settings.port))
    STATE["servers"] = [local]
    if not settings.lan_enabled:
        await local.serve()
        return
    if len(settings.access_code) < 6:
        raise SystemExit("ASTRIX_LAN=true needs ASTRIX_ACCESS_CODE (at least 6 characters) in .env.astrix.")
    cert, key = lan.ensure_certificate()
    phone = uvicorn.Server(uvicorn.Config(
        app, host="0.0.0.0", port=settings.lan_port, ssl_certfile=cert, ssl_keyfile=key, lifespan="off",
    ))
    STATE["servers"].append(phone)
    logger.info(f"Phone access: open https://{lan.lan_ip()}:{settings.lan_port} on a phone on the same Wi-Fi")
    await asyncio.gather(local.serve(), phone.serve())


if __name__ == "__main__":
    asyncio.run(_serve())
