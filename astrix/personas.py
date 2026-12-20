"""The voices you can talk to. Each has its own voice, personality, memory and speciality.

All of them share the one local LLM (a second model would not fit in 6 GB of GPU
memory) and the one list of timers and reminders.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from astrix.config import settings


@dataclass(frozen=True)
class Persona:
    id: str
    name: str
    role: str
    tagline: str
    voice: str
    pronoun: str  # used by the page ("she remembers", "he remembers")
    personality: str
    abilities: tuple[str, ...]
    # Which extra powers the brain turns on for this persona.
    deep_research: bool = False
    coaching: bool = False
    games: bool = False
    speed: float | None = None  # speaking speed; None means ASTRIX_TTS_SPEED

    @property
    def memory_path(self):
        # Astrix keeps the original file so existing memories carry over.
        if self.id == "astrix":
            return settings.memory_path
        return settings.memory_path.with_name(f"memory-{self.id}.json")

    def public(self) -> dict:
        return {
            "id": self.id, "name": self.name, "role": self.role, "tagline": self.tagline,
            "voice": self.voice, "pronoun": self.pronoun, "abilities": list(self.abilities),
            "speed": self.speaking_speed,
        }

    @property
    def speaking_speed(self) -> float:
        return self.speed or settings.tts_speed


def _env(persona_id: str, field: str, default: str) -> str:
    return os.getenv(f"ASTRIX_{persona_id.upper()}_{field}", default).strip() or default


PERSONAS: dict[str, Persona] = {
    persona.id: persona
    for persona in (
        Persona(
            id="astrix",
            name=_env("astrix", "NAME", settings.agent_name),
            role="Everyday",
            tagline="Your quick, friendly everyday assistant.",
            voice=_env("astrix", "VOICE", settings.tts_voice),
            pronoun="she",
            personality=(
                "You are a friendly, sharp companion: warm, direct and a little playful, "
                "never sycophantic. Keep answers short."
            ),
            abilities=("Weather", "Quick web search", "Timers & reminders", "Remembers you"),
        ),
        Persona(
            id="sage",
            name=_env("sage", "NAME", "Sage"),
            role="Researcher",
            tagline="Reads the web properly and tells you what the sources actually say.",
            voice=_env("sage", "VOICE", "bm_george"),
            pronoun="he",
            personality=(
                "You are a careful, curious researcher: calm, precise and honest about "
                "uncertainty. You separate what the sources say from your own view, and you "
                "would rather say 'the sources disagree' than guess. You may use up to six "
                "sentences when a question needs it."
            ),
            abilities=("Reads full web pages", "Shows sources", "Careful answers", "Weather"),
            deep_research=True,
        ),
        Persona(
            id="kai",
            name=_env("kai", "NAME", "Kai"),
            role="Coach",
            tagline="Keeps you focused and on track with your habits.",
            voice=_env("kai", "VOICE", "am_michael"),
            pronoun="he",
            personality=(
                "You are an upbeat, no-nonsense coach: energetic, encouraging and firm. You "
                "celebrate wins briefly, keep the user accountable, and turn vague goals into "
                "one small next step. Keep answers short and punchy."
            ),
            abilities=("Focus sessions", "Habit streaks", "Timers & reminders", "Motivation"),
            coaching=True,
        ),
        Persona(
            id="nova",
            name=_env("nova", "NAME", "Nova"),
            role="Storyteller",
            tagline="Stories, quizzes, riddles and games when you want to unwind.",
            voice=_env("nova", "VOICE", "bf_emma"),
            pronoun="she",
            personality=(
                "You are a warm, witty storyteller and game host: imaginative, expressive and "
                "playful, with a gift for vivid detail. Stories may run longer (about eight to "
                "twelve spoken sentences); in games keep each turn short and lively."
            ),
            abilities=("Stories", "Quizzes with scores", "Riddles", "Word games"),
            games=True,
        ),
    )
}

def reload_overrides() -> None:
    """Apply the names, voices and speeds saved from the page (data/settings.json)."""
    from astrix import user_settings

    user_settings.apply(PERSONAS)


reload_overrides()

DEFAULT_PERSONA = os.getenv("ASTRIX_DEFAULT_PERSONA", "astrix").strip().lower()


def get_persona(persona_id: str | None) -> Persona:
    return PERSONAS.get((persona_id or "").strip().lower()) or PERSONAS.get(DEFAULT_PERSONA) or PERSONAS["astrix"]

