"""Past conversations, one JSON line per chat in data/history/<persona>.jsonl (local only)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from astrix.config import settings


def _path(persona_id: str, folder=None):
    """History lives beside the memory files (data/history/ by default)."""
    return (Path(folder) if folder else settings.memory_path.parent) / "history" / f"{persona_id}.jsonl"


def append(persona_id: str, summary: str, dialogue: list[dict], folder=None) -> None:
    turns = [{"role": m["role"], "text": m["content"]} | ({"act": True} if m.get("act") else {})
             for m in dialogue if m.get("content")]
    if not any(t["role"] == "user" for t in turns):
        return
    path = _path(persona_id, folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"when": datetime.now().strftime("%Y-%m-%d %H:%M"), "summary": summary, "turns": turns}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load(persona_id: str, query: str = "", limit: int | None = 50, folder=None) -> list[dict]:
    path = _path(persona_id, folder)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if query:
        q = query.lower()
        rows = [r for r in rows if q in r.get("summary", "").lower()
                or any(q in t.get("text", "").lower() for t in r.get("turns", []))]
    return list(reversed(rows))[:limit]


def clear(persona_id: str) -> None:
    path = _path(persona_id)
    if path.exists():
        path.unlink()


def raw(persona_id: str) -> str:
    path = _path(persona_id)
    return path.read_text(encoding="utf-8") if path.exists() else ""


def restore(persona_id: str, text: str) -> None:
    path = _path(persona_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
