"""Settings, read from environment variables and an optional `.env.astrix` file.

Astrix never reads `.env`, so no API keys there are used.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env.astrix")


def _bool(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    agent_name: str = os.getenv("ASTRIX_NAME", "Astrix").strip() or "Astrix"
    timezone: str = os.getenv("ASTRIX_TIMEZONE", "Asia/Kolkata")
    # Used for "what's the weather?" when no place is named. Empty: Astrix asks.
    home_city: str = os.getenv("ASTRIX_HOME_CITY", "").strip()

    # Speech-to-text: faster-whisper on the GPU.
    stt_model: str = os.getenv("ASTRIX_STT_MODEL", "deepdml/faster-whisper-large-v3-turbo-ct2")
    stt_device: str = os.getenv("ASTRIX_STT_DEVICE", "cuda")
    stt_compute_type: str = os.getenv("ASTRIX_STT_COMPUTE_TYPE", "int8_float16")
    # "en+hi" detects English or Hindi per sentence (default); "en" or "hi" to force one.
    stt_language: str = os.getenv("ASTRIX_STT_LANGUAGE", "en+hi").strip().lower()

    # LLM: Ollama. Use an instruct model; "thinking" models add 10+ s per turn.
    llm_base_url: str = os.getenv("ASTRIX_LLM_BASE_URL", "http://localhost:11434/v1")
    llm_model: str = os.getenv("ASTRIX_LLM_MODEL", "qwen3:4b-instruct")
    max_history_messages: int = int(os.getenv("ASTRIX_MAX_HISTORY_MESSAGES", "24"))

    # Text-to-speech: Kokoro-82M (ONNX). Hindi voices give English an Indian accent.
    tts_voice: str = os.getenv("ASTRIX_TTS_VOICE", "hf_alpha")
    # "cuda" runs Kokoro on the GPU (2-4x faster); "cpu" if the GPU is full.
    tts_device: str = os.getenv("ASTRIX_TTS_DEVICE", "cuda").strip().lower()
    tts_language: str = os.getenv("ASTRIX_TTS_LANGUAGE", "en").strip().lower()
    tts_speed: float = float(os.getenv("ASTRIX_TTS_SPEED", "1.0"))
    models_dir: Path = ROOT / os.getenv("ASTRIX_MODELS_DIR", "models/voice")

    # Web search (DuckDuckGo; needs internet, no key).
    web_search_enabled: bool = _bool("ASTRIX_WEB_SEARCH", "true")
    web_search_results: int = int(os.getenv("ASTRIX_WEB_SEARCH_RESULTS", "4"))
    web_search_region: str = os.getenv("ASTRIX_WEB_SEARCH_REGION", "in-en")
    # Optional contact (email or URL) sent in the User-Agent when reading web pages.
    # Wikipedia refuses automated requests without one, so Wikipedia pages and the
    # Wikipedia search fallback are only used when this is set.
    contact: str = os.getenv("ASTRIX_CONTACT", "").strip()
    web_search_timeout_seconds: float = float(os.getenv("ASTRIX_WEB_SEARCH_TIMEOUT", "10"))

    # Memory of you and past chats, stored locally as JSON.
    memory_enabled: bool = _bool("ASTRIX_MEMORY", "true")
    memory_path: Path = ROOT / os.getenv("ASTRIX_MEMORY_PATH", "data/memory.json")
    memory_max_facts: int = int(os.getenv("ASTRIX_MEMORY_MAX_FACTS", "60"))
    memory_recent_summaries: int = int(os.getenv("ASTRIX_MEMORY_RECENT_SUMMARIES", "3"))

    # Timers and reminders, stored locally as JSON.
    reminders_enabled: bool = _bool("ASTRIX_REMINDERS", "true")
    reminders_path: Path = ROOT / os.getenv("ASTRIX_REMINDERS_PATH", "data/reminders.json")
    habits_path: Path = ROOT / os.getenv("ASTRIX_HABITS_PATH", "data/habits.json")
    notes_path: Path = ROOT / os.getenv("ASTRIX_NOTES_PATH", "data/notes.json")

    # Asking how things went ("How did the interview go?").
    followups_enabled: bool = _bool("ASTRIX_FOLLOWUPS", "true")
    followups_path: Path = ROOT / os.getenv("ASTRIX_FOLLOWUPS_PATH", "data/followups.json")

    # Session and server.
    max_session_seconds: int = int(os.getenv("ASTRIX_MAX_SESSION_SECONDS", "1800"))
    host: str = os.getenv("ASTRIX_HOST", "127.0.0.1")
    port: int = int(os.getenv("ASTRIX_PORT", "8001"))
    # Phone access on your Wi-Fi: HTTPS on this port, protected by the access code.
    lan_enabled: bool = _bool("ASTRIX_LAN", "false")
    lan_port: int = int(os.getenv("ASTRIX_LAN_PORT", "8443"))
    access_code: str = os.getenv("ASTRIX_ACCESS_CODE", "").strip()


settings = Settings()
