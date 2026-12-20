import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from astrix import brain as B
from astrix import currency
from astrix.bilingual import parse_translation, split_foreign, strip_markers, translation_note
from astrix.personas import PERSONAS


class TranslationTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_translation("How do you say thank you in Japanese?"), ("thank you", "japanese"))
        self.assertEqual(parse_translation("translate good morning to French"), ("good morning", "french"))
        self.assertIsNone(parse_translation("what is the time in London"))

    def test_note_uses_marker_only_with_a_native_voice(self):
        self.assertIn("«ja|translation»", translation_note("thank you", "japanese"))
        self.assertNotIn("«de|", translation_note("thank you", "german"))

    def test_split_across_sentences(self):
        pieces, code = split_foreign("Here it is: «fr|Bonjour.")
        self.assertEqual((pieces, code), ([("Here it is: ", None), ("Bonjour.", "fr")], "fr"))
        pieces, code = split_foreign("Comment ça va ?» Try it.", code)
        self.assertEqual((pieces, code), ([("Comment ça va ?", "fr"), (" Try it.", None)], None))
        self.assertEqual(strip_markers("Say «es|Hola» now"), "Say Hola now")


class CurrencyTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(currency.parse("convert 100 dollars to rupees"), (100.0, "USD", "INR"))
        self.assertEqual(currency.parse("5 lakh rupees to dollars"), (500000.0, "INR", "USD"))
        self.assertEqual(currency.parse("Rs. 5000 in dollars"), (5000.0, "INR", "USD"))
        self.assertEqual(currency.parse("what is the dollar rate today"), (1.0, "USD", "INR"))
        self.assertIsNone(currency.parse("convert 5 pounds to kg"))
        self.assertIsNone(currency.parse("I have 100 dollars"))

    def test_answer_and_brain(self):
        with patch.object(currency, "rate", new=AsyncMock(return_value=92.42)):
            self.assertIn("100 US dollars is 9,242 rupees", asyncio.run(currency.answer("convert 100 dollars to rupees")))
            brain = B.Brain(None, None, PERSONAS["astrix"])
            with patch.object(B, "decide_route", new=AsyncMock()) as decide:
                messages, _ = asyncio.run(brain.prepare_turn([{"role": "user", "content": "100 dollars to rupees"}]))
            decide.assert_not_called()
            self.assertIn("CURRENCY:", messages[-2]["content"])


if __name__ == "__main__":
    unittest.main()
