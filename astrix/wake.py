"""Hands-free mode: sleep until the user says the persona's name ("Hey Astrix ...")."""

from __future__ import annotations

import difflib
import re
import time

AWAKE_SECONDS = 40.0

# Ways Whisper tends to spell each name, besides the name itself.
_ALIASES = {
    "astrix": ("astrix", "asterix", "astrics", "astrex", "astrick", "astrix's", "asterisk"),
    "sage": ("sage", "saige", "sayge"),
    "kai": ("kai", "kye", "kyle", "ky", "kay"),
    "nova": ("nova", "noah", "novah", "nova's"),
}
_GREETING_WORDS = {"hey", "hi", "hello", "ok", "okay", "oi", "yo"}


class WakeState:
    def __init__(self, persona_id: str, name: str):
        self.names = {name.lower(), *_ALIASES.get(persona_id, ())}
        self.awake_until = 0.0

    @property
    def awake(self) -> bool:
        return time.monotonic() < self.awake_until

    def keep_awake(self, seconds: float = AWAKE_SECONDS) -> None:
        self.awake_until = time.monotonic() + seconds

    def sleep(self) -> None:
        self.awake_until = 0.0

    def find_name(self, text: str) -> tuple[int, int] | None:
        """Where the name (or a close mishearing) appears, as a character span."""
        for match in re.finditer(r"[a-z']+", text.lower()):
            word = match.group(0)
            if word in self.names:
                return match.span()
            if len(word) >= 5 and any(difflib.SequenceMatcher(None, word, n).ratio() >= 0.8
                                      for n in self.names if len(n) >= 5):
                return match.span()
        return None

    def strip_name(self, text: str, span: tuple[int, int]) -> str:
        """'Hey Astrix, what's the weather?' -> "what's the weather?"."""
        before = text[: span[0]].strip(" ,.!?")
        if before.lower() in _GREETING_WORDS or not before:
            before = ""
        rest = (before + " " + text[span[1]:]).strip(" ,.!?")
        return rest
