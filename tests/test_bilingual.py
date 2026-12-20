import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from astrix import brain as B
from astrix.bilingual import EnglishHindiModel, has_devanagari, kokoro_lang_for
from astrix.personas import PERSONAS
from astrix.router import NO_LOOKUP


class FakeWhisper:
    def __init__(self, detected, probs):
        self.detected, self.probs, self.calls = detected, probs, []

    def transcribe(self, audio, language=None, **kwargs):
        self.calls.append(language)
        return iter([]), SimpleNamespace(language=language or self.detected, all_language_probs=self.probs)


class BilingualTests(unittest.TestCase):
    def test_keeps_english_or_hindi_detection(self):
        for lang in ("en", "hi"):
            fake = FakeWhisper(lang, [(lang, 0.9)])
            model = EnglishHindiModel(fake)
            model.transcribe(b"", language=None)
            self.assertEqual((fake.calls, model.last_language), ([None], lang))

    def test_other_languages_are_redone_as_best_of_english_and_hindi(self):
        fake = FakeWhisper("cy", [("cy", 0.5), ("en", 0.3), ("hi", 0.1)])  # Welsh guess for "hi there"
        model = EnglishHindiModel(fake)
        model.transcribe(b"", language=None)
        self.assertEqual((fake.calls, model.last_language), ([None, "en"], "en"))
        fake = FakeWhisper("ur", [("ur", 0.6), ("hi", 0.35), ("en", 0.05)])  # Urdu guess for Hindi
        model = EnglishHindiModel(fake)
        model.transcribe(b"", language=None)
        self.assertEqual(fake.calls, [None, "hi"])

    def test_devanagari_speaks_with_hindi_phonemes(self):
        self.assertTrue(has_devanagari("कल बारिश होगी"))
        self.assertFalse(has_devanagari("kal baarish hogi"))
        self.assertEqual(kokoro_lang_for("कल बारिश होगी।", "en-gb"), "hi")
        self.assertEqual(kokoro_lang_for("It will rain tomorrow.", "en-gb"), "en-gb")

    def test_hindi_turn_gets_hindi_reply_rule(self):
        brain = B.Brain(None, None, PERSONAS["astrix"])
        with patch.object(B, "decide_route", new=AsyncMock(return_value=NO_LOOKUP)):
            messages, _ = asyncio.run(brain.prepare_turn([{"role": "user", "content": "मुझे नींद नहीं आ रही"}]))
        self.assertIn("Reply in Hindi, written in Devanagari", messages[-2]["content"])


if __name__ == "__main__":
    unittest.main()
