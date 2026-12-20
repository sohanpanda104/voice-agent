"""Real-time voice pipeline (Pipecat): mic -> Whisper -> brain -> Qwen (Ollama) -> Kokoro."""

from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path


def _add_cuda12_dll_dirs() -> None:
    """Whisper (CTranslate2) and Kokoro (onnxruntime-gpu) need CUDA 12 DLLs.

    The nvidia-*-cu12 wheels (cuBLAS, cuDNN, CUDA runtime, cuFFT, cuRAND) put
    them under site-packages/nvidia/*/bin, which Windows does not search.
    """
    if sys.platform != "win32":
        return
    for base in map(Path, sys.path):
        for dll_dir in sorted((base / "nvidia").glob("*/bin")):
            os.add_dll_directory(str(dll_dir))
            os.environ["PATH"] = f"{dll_dir}{os.pathsep}{os.environ.get('PATH', '')}"


_add_cuda12_dll_dirs()

import numpy as np
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import EndFrame, Frame, LLMContextFrame, LLMRunFrame, TTSAudioRawFrame, TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi.frames import RTVIServerMessageFrame
from pipecat.services.kokoro.tts import KokoroTTSService
from pipecat.services.ollama.llm import OLLamaLLMService
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.transcriptions.language import Language

from astrix.bilingual import VOICE_FOR_CODE, EnglishHindiModel, kokoro_lang_for, split_foreign
from astrix.brain import Brain, reminder_speech
from astrix.config import settings
from astrix.debate import marked
from astrix.models import install_model_cache
from astrix.past import SPEAKER_ID as PAST, telephone
from astrix.personas import PERSONAS
from astrix.prompts import to_speakable
from astrix.rehearsal import FILLER_PROMPT, ROLES, speech_timing
from astrix.saga import PACE as TALE_PACE, SPEAKER_ID as TALE_ID
from astrix.turns import latest_user_text, split_speaker
from astrix.wake import AWAKE_SECONDS, WakeState

install_model_cache()

_LANGUAGES = {"en": Language.EN, "hi": Language.HI}


def voice_language(voice: str) -> Language:
    """Kokoro voices are made for one accent: 'b…' British, 'a…' American, 'h…' Hindi."""
    if voice.startswith("b"):
        return Language.EN_GB
    if voice.startswith("h") and settings.tts_language == "hi":
        return Language.HI
    return Language.EN


def kokoro_lang(voice: str) -> str:
    return {Language.EN_GB: "en-gb", Language.HI: "hi"}.get(voice_language(voice), "en-us")


class BilingualWhisperSTTService(WhisperSTTService):
    """Whisper that auto-detects, but only between English and Hindi."""

    def _load(self):
        super()._load()
        if settings.stt_language == "en+hi" and not isinstance(self._model, EnglishHindiModel):
            self._model = EnglishHindiModel(self._model)

    brain: Brain | None = None  # set for a live call

    async def run_stt(self, audio: bytes):
        """While the user rehearses, time their speech and keep their "um"s in the text."""
        practice = self.brain.rehearsal if self.brain else None
        usual_prompt = self._settings.initial_prompt
        if practice:
            timing = speech_timing(np.frombuffer(audio, dtype=np.int16))
            logger.debug(f"Rehearsal speech: {len(audio) / 32000:.1f}s clip, {timing[0]:.1f}s speaking, longest pause {timing[1]:.1f}s")
            practice.hear(timing[0], timing[1], time.monotonic() - timing[2])
            self._settings.initial_prompt = FILLER_PROMPT
        try:
            async for frame in super().run_stt(audio):
                yield frame
        finally:
            self._settings.initial_prompt = usual_prompt


class BilingualKokoroTTSService(KokoroTTSService):
    """Kokoro that speaks Devanagari with Hindi pronunciation, and translated phrases
    (marked «fr|...») in a native voice for that language."""

    _open_code: str | None = None  # a translation marker cut across two sentences

    async def run_tts(self, text: str, context_id: str):
        configured_voice = self._settings.voice
        configured_lang = self._settings.language  # a kokoro-onnx code such as "en-us"
        configured_speed = self._settings.speed
        base_voice, base_lang = configured_voice, configured_lang
        speaker, text = split_speaker(text)  # a debate line names who is talking
        if speaker in PERSONAS:
            base_voice = PERSONAS[speaker].voice
            base_lang = kokoro_lang(base_voice)
            self._settings.speed = PERSONAS[speaker].speaking_speed
        elif speaker == TALE_ID:  # Nova's night story, a little slower
            self._settings.speed = configured_speed * TALE_PACE
        elif speaker in ROLES:  # the other side of a rehearsal
            base_voice, self._settings.speed = ROLES[speaker].voice, ROLES[speaker].speed
            base_lang = kokoro_lang(base_voice)
        pieces, self._open_code = split_foreign(text, self._open_code)
        try:
            for piece, code in pieces or [(text, None)]:
                voice, lang = VOICE_FOR_CODE.get(code, (None, None)) if code else (None, None)
                self._settings.voice = voice or base_voice
                self._settings.language = lang or kokoro_lang_for(piece, base_lang)
                async for frame in super().run_tts(piece.strip(), context_id):
                    if speaker == PAST and isinstance(frame, TTSAudioRawFrame):
                        samples = np.frombuffer(frame.audio, dtype=np.int16)
                        frame.audio = telephone(samples, frame.sample_rate).tobytes()
                    yield frame
        finally:
            self._settings.voice, self._settings.language = configured_voice, configured_lang
            self._settings.speed = configured_speed


def _stt(name: str | None = None) -> WhisperSTTService:
    return BilingualWhisperSTTService(
        device=settings.stt_device,
        compute_type=settings.stt_compute_type,
        settings=WhisperSTTService.Settings(
            model=settings.stt_model,
            language=_LANGUAGES.get(settings.stt_language),  # None = auto-detect
            # Words it would otherwise mishear ("debate upon" became "date you upon"). On noise it can
            # echo the last phrase, so that one must be harmless.
            initial_prompt=(
                "Sage, Kai and Nova, debate this. Let's debate. Play devil's advocate. Call my past self. Mock interview. "
                f"Continue our story. Weekly podcast. Hey {name or settings.agent_name}."
            ),
        ),
    )


def _llm() -> OLLamaLLMService:
    return OLLamaLLMService(
        base_url=settings.llm_base_url,
        # Without a cap and a mild penalty the 4B model can loop for minutes ("You want to stay ...").
        # 450 tokens still leaves room for one of Nova's stories.
        settings=OLLamaLLMService.Settings(model=settings.llm_model, max_tokens=450, frequency_penalty=0.3),
    )


def _tts(voice: str | None = None, speed: float | None = None) -> KokoroTTSService:
    voice = voice or settings.tts_voice
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    # kokoro-onnx reads this when it builds its session; CPU stays as a fallback.
    os.environ["ONNX_PROVIDER"] = (
        "CUDAExecutionProvider" if settings.tts_device == "cuda" else "CPUExecutionProvider"
    )

    async def speakable(text: str, _text_type) -> str:
        return to_speakable(text)

    return BilingualKokoroTTSService(
        model_path=str(settings.models_dir / "kokoro-v1.0.onnx"),
        voices_path=str(settings.models_dir / "voices-v1.0.bin"),
        settings=KokoroTTSService.Settings(
            voice=voice,
            language=voice_language(voice),
            speed=speed or settings.tts_speed,
        ),
        text_transforms=[("*", speakable)],
    )


class TurnPreparation(FrameProcessor):
    """Runs the brain (memory commands, web search) before each LLM answer."""

    def __init__(self, brain: Brain, wake: WakeState | None = None):
        super().__init__()
        self._brain = brain
        self._wake = wake

    def _apply_wake_word(self, context) -> bool:
        """Hands-free: False means the turn is ignored (she is asleep, no name said)."""
        messages = context.get_messages()
        text = latest_user_text(messages)
        if not text:
            return True  # greeting cue or a reminder announcement
        if self._wake.awake:
            self._wake.keep_awake()
            return True
        span = self._wake.find_name(text)
        if not span:
            context.set_messages(messages[:-1])  # not for her: forget it
            return False
        self._wake.keep_awake()
        rest = self._wake.strip_name(text, span)
        messages[-1] = {
            "role": "user",
            "content": rest if len(rest.split()) >= 2 else
            "(The user said your name to get your attention. Reply with a very short 'Yes?' style answer.)",
        }
        context.set_messages(messages)
        return True

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame) and self._wake is not None:
            was_awake = self._wake.awake
            if not self._apply_wake_word(frame.context):
                return  # asleep: drop the turn, no reply
            if not was_awake:
                await self.push_frame(RTVIServerMessageFrame(data={"type": "wake", "awake": True}))
        if isinstance(frame, LLMContextFrame):

            async def on_lookup_start(filler: str, note: str):
                await self._send_note(note)
                # Not added to the chat history: if it landed after the user's message,
                # the LLM would think it had already answered and reply with nothing.
                await self.push_frame(
                    TTSSpeakFrame(filler, append_to_context=False), FrameDirection.DOWNSTREAM
                )

            messages, report = await self._brain.prepare_turn(
                frame.context.get_messages(), on_lookup_start=on_lookup_start
            )
            frame.context.set_messages(messages)
            for note in report.page_notes:
                await self._send_note(note)
            if report.sources:
                await self.push_frame(RTVIServerMessageFrame(data={"type": "sources", "items": report.sources}))
            if report.style_update:
                await self._send_note(f"Learned: {report.style_update}")
            if report.remembered:
                await self._send_note(f"Saved to memory: {report.remembered}")
            if report.forgotten:
                await self._send_note(f"Forgot: {'; '.join(report.forgotten)}")
            if report.search_query or report.weather_place or report.remembered or report.forgotten:
                logger.info(f"Turn: {report}")
            if report.voices:
                await self._run_voices(report.voices)
                return  # the debaters or the past self answered; the LLM has nothing to add
        await self.push_frame(frame, direction)

    async def _run_voices(self, voices) -> None:
        """Write and voice one line at a time. An interruption cancels this mid-debate, and
        the brain works out from the chat history which lines were heard."""
        seconds = 0.0
        async for line in voices.run():
            if self._wake is not None:  # stay awake until the last line has been spoken
                seconds += len(line.text) / 12
                self._wake.keep_awake(AWAKE_SECONDS + seconds)
            await self.push_frame(TTSSpeakFrame(marked(line), append_to_context=True))
            if line.speaker in ROLES:
                voices.role_spoke()  # the user's next words start a new answer

    async def _send_note(self, text: str) -> None:
        """A small status line for the page's transcript (search, weather, memory)."""
        await self.push_frame(RTVIServerMessageFrame(data={"type": "note", "text": text}))


def preload_speech_models() -> None:
    """Load Whisper and Kokoro now so the first conversation starts quickly."""
    _stt()
    tts = _tts()
    tts._kokoro.create("Warming up.", voice=settings.tts_voice, lang=kokoro_lang(settings.tts_voice))
    logger.info(f"Speech models loaded (Kokoro on {tts._kokoro.sess.get_providers()[0]})")


async def run_voice_session(
    transport, brain: Brain, *, session_id: str = "", hands_free: bool = False
) -> None:
    """Run one conversation on ``transport`` until the user leaves or time runs out.

    Hands-free: she stays asleep until she hears her name, then listens until about
    forty seconds pass without a turn.
    """
    persona = brain.persona
    wake = WakeState(persona.id, persona.name) if hands_free else None
    brain.start_session()
    stt, llm, tts = _stt(persona.name), _llm(), _tts(persona.voice, persona.speaking_speed)
    stt.brain = brain
    context = LLMContext(messages=[{"role": "system", "content": brain.system_prompt()}])
    aggregators = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
    )
    pipeline = Pipeline([
        transport.input(),
        stt,
        aggregators.user(),
        TurnPreparation(brain, wake),
        llm,
        tts,
        transport.output(),
        aggregators.assistant(),
    ])
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(enable_metrics=True),
        conversation_id=session_id or None,
    )

    async def announce(reminder) -> None:
        text = reminder_speech(reminder)
        if wake and reminder.kind == "followup":
            wake.keep_awake()  # she asked a question, so she must hear the answer
        await worker.queue_frames([
            RTVIServerMessageFrame(data={"type": "reminder", "id": reminder.id, "text": text, "kind": reminder.kind}),
            TTSSpeakFrame(text),
        ])

    @transport.event_handler("on_client_connected")
    async def on_client_connected(_transport, _client):
        logger.info(f"Session {session_id} connected{' (hands-free)' if wake else ''}")
        if wake:
            await worker.queue_frames([
                RTVIServerMessageFrame(data={"type": "wake", "awake": False}),
                TTSSpeakFrame(f"Say 'Hey {persona.name}' when you need me.", append_to_context=False),
            ])
            return
        context.add_message({
            "role": "user",
            "content": brain.greeting_cue(),
        })
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(_transport, _client):
        logger.info(f"Session {session_id} disconnected")
        await worker.cancel()

    async def watch_sleep():
        """Tell the page when hands-free mode dozes off again."""
        was_awake = False
        while True:
            await asyncio.sleep(2)
            if was_awake and not wake.awake:
                await worker.queue_frames([RTVIServerMessageFrame(data={"type": "wake", "awake": False})])
            was_awake = wake.awake

    async def hard_stop():
        # Hands-free calls are meant to stay open in the background for hours.
        await asyncio.sleep(settings.max_session_seconds * (8 if wake else 1))
        logger.info(f"Session {session_id} reached the time limit")
        await worker.queue_frames([
            TTSSpeakFrame("We've been talking a while, so I'll wrap up here. Talk soon!"),
            EndFrame(),
        ])

    timer = asyncio.create_task(hard_stop())
    sleeper = asyncio.create_task(watch_sleep()) if wake else None
    brain.announce = announce
    try:
        await PipelineRunner(handle_sigint=False).run(worker)
    finally:
        brain.announce = None
        timer.cancel()
        if sleeper:
            sleeper.cancel()
        # Learn from the chat after it ends, so it never slows a reply down.
        await brain.end_session(context.get_messages())
