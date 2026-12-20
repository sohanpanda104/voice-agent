"""Pure helpers for the conversation messages the LLM sees."""

from __future__ import annotations

import re

NOTE_MARKER = "TURN NOTES"

# In a debate one chat has several voices: each line starts with "⟦kai⟧". The TTS picks
# the voice from it, the page the name, and the LLM sees "Kai: ..." instead.
PAST_SELF = "Past you"  # ⟦past⟧: a call with the user's past self
TALE = "Nova's story"  # ⟦tale⟧: the ongoing night story
SPEAKER = re.compile(r"⟦(\w+)⟧\s*")


def mark_speaker(persona_id: str, text: str) -> str:
    return f"⟦{persona_id}⟧ {text}"


def split_speaker(text: str) -> tuple[str | None, str]:
    """('kai', 'Do it!') for '⟦kai⟧ Do it!'; (None, text) for ordinary speech."""
    match = SPEAKER.match(text.strip())
    return (match.group(1), text.strip()[match.end():]) if match else (None, text)


def speaker_names_text(text: str) -> str:
    """'⟦kai⟧ Do it!' -> 'Kai: Do it!', for the LLM, memory and past chats."""
    if "⟦" not in text:
        return text
    from astrix.personas import PERSONAS

    def name(match: re.Match) -> str:
        if match.group(1) == "past":
            return f"\n{PAST_SELF}: "
        if match.group(1) == "tale":
            return f"\n{TALE}: "
        from astrix.rehearsal import ROLES

        if match.group(1) in ROLES:
            return f"\n{ROLES[match.group(1)].name}: "
        persona = PERSONAS.get(match.group(1))
        return f"\n{persona.name if persona else match.group(1)}: "

    return SPEAKER.sub(name, text).strip()


def message_text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return speaker_names_text(content)
    if isinstance(content, list):
        return " ".join(
            part.get("text", "") for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


def is_stage_direction(text: str) -> bool:
    return text.strip().startswith("(")


def latest_user_text(messages: list[dict]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            text = message_text(message).strip()
            return "" if is_stage_direction(text) else text
    return ""


def recent_dialogue(messages: list[dict], turns: int = 4) -> list[dict]:
    """The last few user/assistant messages, without notes or stage directions."""
    dialogue = [
        {"role": m["role"], "content": message_text(m)}
        for m in messages
        if m.get("role") in {"user", "assistant"}
        and message_text(m).strip()
        and not is_stage_direction(message_text(m))
    ]
    return dialogue[-turns:]


def _is_note(message: dict) -> bool:
    return message.get("role") == "system" and message_text(message).startswith(NOTE_MARKER)


def with_turn_notes(messages: list[dict], notes: list[str]) -> list[dict]:
    """Drop older notes; put this turn's notes just before the latest user message."""
    kept = [m for m in messages if not _is_note(m)]
    if not notes:
        return kept
    last_user = max((i for i, m in enumerate(kept) if m.get("role") == "user"), default=None)
    if last_user is None:
        return kept
    note = {"role": "system", "content": f"{NOTE_MARKER}\n" + "\n\n".join(notes)}
    return [*kept[:last_user], note, *kept[last_user:]]


def trim_history(messages: list[dict], max_messages: int) -> list[dict]:
    """Keep the leading system prompt and the most recent messages."""
    head = []
    for message in messages:
        if message.get("role") == "system" and not _is_note(message):
            head.append(message)
        else:
            break
    rest = messages[len(head):]
    if len(rest) <= max_messages:
        return messages
    rest = rest[-max_messages:]
    while rest and rest[0].get("role") not in {"user"}:
        rest = rest[1:]  # never start mid-exchange (e.g. on an orphaned tool reply)
    return [*head, *rest]
