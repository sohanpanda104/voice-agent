"""Settings changed from the page: each persona's name, voice and speed, and the home city.

Stored in data/settings.json; they override the .env.astrix defaults and apply at once.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import threading

from astrix.config import settings

_lock = threading.Lock()
_SPEED_RANGE = (0.6, 1.6)


def _path():
    return settings.memory_path.parent / "settings.json"


def load() -> dict:
    path = _path()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8") or "{}")
    except json.JSONDecodeError:
        return {}


def save(data: dict) -> None:
    with _lock:
        path = _path()
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(temp, path)


def home_city() -> str:
    return (load().get("home_city") or settings.home_city or "").strip()


def available_voices() -> list[str]:
    import numpy as np

    path = settings.models_dir / "voices-v1.0.bin"
    if not path.exists():
        return []
    return sorted(np.load(path).files)


def clean_update(data: dict, persona_ids: set[str], voices: set[str]) -> dict:
    """Validate what the page sent; unknown keys and bad values are dropped."""
    current = load()
    personas = dict(current.get("personas", {}))
    for persona_id, values in (data.get("personas") or {}).items():
        if persona_id not in persona_ids or not isinstance(values, dict):
            continue
        entry = dict(personas.get(persona_id, {}))
        name = str(values.get("name", "")).strip()
        if name and re.fullmatch(r"[\w' -]{1,24}", name):
            entry["name"] = name
        voice = str(values.get("voice", "")).strip()
        if voice in voices:
            entry["voice"] = voice
        try:
            speed = float(values.get("speed", entry.get("speed", 1.0)))
            entry["speed"] = round(min(max(speed, _SPEED_RANGE[0]), _SPEED_RANGE[1]), 2)
        except (TypeError, ValueError):
            pass
        personas[persona_id] = entry
    current["personas"] = personas
    if "home_city" in data:
        current["home_city"] = str(data.get("home_city") or "").strip()[:60]
    return current


def apply(personas: dict) -> None:
    """Rebuild the persona objects in place with the saved overrides."""
    overrides = load().get("personas", {})
    for persona_id, base in list(personas.items()):
        base = getattr(base, "_base", base)
        values = overrides.get(persona_id, {})
        updated = dataclasses.replace(
            base,
            name=values.get("name", base.name),
            voice=values.get("voice", base.voice),
            speed=values.get("speed", base.speed),
        )
        object.__setattr__(updated, "_base", base)
        personas[persona_id] = updated
