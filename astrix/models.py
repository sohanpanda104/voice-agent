"""Load the speech models once per server, and keep the LLM warm while it runs.

Pipecat builds new STT/TTS services for every conversation, and each one would
reload its model (about 6 s for Whisper). Wrapping the model constructors with a
cache makes every conversation after the first reuse the loaded models.
"""

from __future__ import annotations

import asyncio
import threading

import httpx
from loguru import logger

from astrix.config import settings

_cache: dict[tuple, object] = {}
_lock = threading.Lock()


def _cached(factory):
    def build(*args, **kwargs):
        key = (factory.__name__, args, tuple(sorted(kwargs.items())))
        with _lock:
            if key not in _cache:
                _cache[key] = factory(*args, **kwargs)
            return _cache[key]

    build.__name__ = factory.__name__
    return build


def install_model_cache() -> None:
    """Make Pipecat's Whisper and Kokoro services share one loaded model each."""
    from pipecat.services.kokoro import tts as kokoro_tts
    from pipecat.services.whisper import stt as whisper_stt

    if not getattr(whisper_stt.WhisperModel, "_astrix_cached", False):
        whisper_stt.WhisperModel = _cached(whisper_stt.WhisperModel)
        whisper_stt.WhisperModel._astrix_cached = True
    if not getattr(kokoro_tts.Kokoro, "_astrix_cached", False):
        kokoro_tts.Kokoro = _cached(kokoro_tts.Kokoro)
        kokoro_tts.Kokoro._astrix_cached = True


def _ollama_url() -> str:
    return settings.llm_base_url.removesuffix("/").removesuffix("/v1")


async def set_llm_keep_alive(keep_alive: str) -> None:
    """Load (or with "0", unload) the model in Ollama without generating text."""
    async with httpx.AsyncClient(timeout=120) as client:
        response = await client.post(
            f"{_ollama_url()}/api/generate",
            json={"model": settings.llm_model, "keep_alive": keep_alive},
        )
        response.raise_for_status()


async def keep_llm_loaded(stop: asyncio.Event, every_seconds: int = 240) -> None:
    """Chats reset Ollama's unload timer to 5 minutes; keep re-pinning it."""
    while not stop.is_set():
        try:
            await set_llm_keep_alive("10m")
        except Exception as error:
            logger.warning(f"Could not reach Ollama at {_ollama_url()}: {error}")
        try:
            await asyncio.wait_for(stop.wait(), timeout=every_seconds)
        except asyncio.TimeoutError:
            pass
