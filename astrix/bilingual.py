"""English + Hindi: listen in either language, speak Devanagari with Hindi pronunciation."""

from __future__ import annotations

import re

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
ALLOWED = ("en", "hi")


def has_devanagari(text: str) -> bool:
    return bool(_DEVANAGARI.search(text or ""))


class EnglishHindiModel:
    """Wraps a faster-whisper model so auto-detection can only pick English or Hindi.

    Whisper detects the language before decoding; if it guesses anything else (short
    English phrases are sometimes taken for Welsh or Nynorsk), the clip is redone in
    whichever of English and Hindi scored higher.
    """

    def __init__(self, model):
        self._model = model
        self.last_language = "en"

    def __getattr__(self, name):
        return getattr(self._model, name)

    def transcribe(self, audio, language=None, **kwargs):
        if language is not None:
            return self._model.transcribe(audio, language=language, **kwargs)
        segments, info = self._model.transcribe(audio, language=None, **kwargs)
        if info.language in ALLOWED:
            self.last_language = info.language
            return segments, info
        probabilities = dict(info.all_language_probs or [])
        best = max(ALLOWED, key=lambda code: probabilities.get(code, 0.0))
        self.last_language = best
        return self._model.transcribe(audio, language=best, **kwargs)


def kokoro_lang_for(text: str, default: str) -> str:
    """Kokoro phonemizes per language; Devanagari must go through the Hindi one."""
    return "hi" if has_devanagari(text) else default



# ---- Translation: speak the translated phrase in a native voice ------------------------

# language name -> (marker code, Kokoro voice, Kokoro language); voice None = no native voice
LANGUAGES = {
    "french": ("fr", "ff_siwis", "fr-fr"), "spanish": ("es", "ef_dora", "es"),
    "italian": ("it", "if_sara", "it"), "portuguese": ("pt", "pf_dora", "pt-br"),
    "brazilian portuguese": ("pt", "pf_dora", "pt-br"), "japanese": ("ja", "jf_alpha", "ja"),
    "chinese": ("zh", "zf_xiaoxiao", "cmn"), "mandarin": ("zh", "zf_xiaoxiao", "cmn"),
    "hindi": ("hi", "hf_alpha", "hi"),
    "german": ("de", None, None), "korean": ("ko", None, None), "arabic": ("ar", None, None),
    "russian": ("ru", None, None), "tamil": ("ta", None, None), "bengali": ("bn", None, None),
    "marathi": ("mr", None, None), "telugu": ("te", None, None), "kannada": ("kn", None, None),
    "gujarati": ("gu", None, None), "urdu": ("ur", None, None), "dutch": ("nl", None, None),
    "turkish": ("tr", None, None), "thai": ("th", None, None),
}
VOICE_FOR_CODE = {code: (voice, lang) for code, voice, lang in LANGUAGES.values() if voice}
_LANGUAGE_RE = "|".join(sorted(LANGUAGES, key=len, reverse=True))
_TRANSLATE = [
    re.compile(rf"\bhow (?:do|would|can) (?:you|i|we) say\s+[\"'“]?(.+?)[\"'”]?\s+in\s+({_LANGUAGE_RE})\b", re.I),
    re.compile(rf"\btranslate\s+[\"'“]?(.+?)[\"'”]?\s+(?:to|into|in)\s+({_LANGUAGE_RE})\b", re.I),
    re.compile(rf"\bwhat(?:'s| is)\s+[\"'“]?(.+?)[\"'”]?\s+in\s+({_LANGUAGE_RE})\b", re.I),
    re.compile(rf"\bsay\s+[\"'“]?(.+?)[\"'”]?\s+in\s+({_LANGUAGE_RE})\b", re.I),
]
MARKER = re.compile(r"«(?:(\w{2})\|)?([^»]*)»?")
# The language of the most recent translation request: the model sometimes writes
# «où est la gare» without the "fr|" code, which then means this language.
last_translation_code: str | None = None


def parse_translation(text: str) -> tuple[str, str] | None:
    """(phrase, language name) for 'how do you say thank you in Japanese?'."""
    for pattern in _TRANSLATE:
        if match := pattern.search(text):
            phrase = match.group(1).strip(" ,.!?\"'")
            if phrase:
                return phrase, match.group(2).lower()
    return None


def translation_note(phrase: str, language: str) -> str:
    global last_translation_code
    code, voice, _ = LANGUAGES[language]
    name = language.title()
    last_translation_code = code if voice else None
    if voice:
        return (
            f"TRANSLATE: translate '{phrase}' into {name}. Reply with one short lead-in sentence, then the "
            f"translation written in {name}'s own script and wrapped exactly like «{code}|translation» so "
            f"it is spoken in a native {name} voice, then at most one short pronunciation or usage tip."
        )
    return (
        f"TRANSLATE: translate '{phrase}' into {name}, written in its own script, then give an easy "
        "pronunciation guide in English sounds with the stressed part in capitals (for example 'ish "
        "LEE-buh dish'); there is no native voice for this language, so do not use « »."
    )


def split_foreign(text: str, open_code: str | None = None) -> tuple[list[tuple[str, str | None]], str | None]:
    """Split text into (piece, language code or None) around «xx|...» markers.

    Sentence splitting can cut a marker in two, so an unclosed marker is carried over:
    pass the returned code back in as ``open_code`` for the next piece.
    """
    pieces: list[tuple[str, str | None]] = []
    if open_code:
        end = text.find("»")
        if end < 0:
            return [(text, open_code)], open_code
        pieces.append((text[:end], open_code))
        text = text[end + 1:]
    position = 0
    for match in MARKER.finditer(text):
        if match.start() > position:
            pieces.append((text[position:match.start()], None))
        code = (match.group(1) or last_translation_code or "").lower() or None
        pieces.append((match.group(2), code))
        position = match.end()
        if not match.group(0).endswith("»"):
            return [p for p in pieces if p[0].strip()], code
    if position < len(text):
        pieces.append((text[position:], None))
    return [p for p in pieces if p[0].strip()], None


def strip_markers(text: str) -> str:
    return re.sub(r"«(?:\w{2}\|)?|»", "", text)
