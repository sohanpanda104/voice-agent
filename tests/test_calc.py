import asyncio
import unittest
from datetime import datetime
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

from astrix import brain as B
from astrix.calc import answer
from astrix.personas import PERSONAS

NOW = datetime(2026, 12, 11, 21, 15, tzinfo=ZoneInfo("Asia/Kolkata"))


class CalcTests(unittest.TestCase):
    def test_time_and_dates(self):
        self.assertEqual(answer("What time is it?", NOW), "It is 9:15 PM on Friday, 11 December 2026.")
        self.assertEqual(answer("what is the time in London", NOW), "In London it is 3:45 PM on Friday, 11 December.")
        self.assertIsNone(answer("what time is it in Narnia", NOW))
        self.assertIn("14 days away", answer("How many days until Christmas?", NOW))
        self.assertIn("83 days away", answer("how many days till 4 March", NOW))
        self.assertEqual(answer("what day is 26 January 2027", NOW), "26 January 2027 is a Tuesday.")
        self.assertIn("Monday, 21 December 2026", answer("what's the date in 10 days", NOW))

    def test_maths(self):
        self.assertEqual(answer("What's 18% of 2,450?", NOW), "18% of 2,450 is 441.")
        self.assertTrue(answer("what is 25 times 17", NOW).endswith("= 425."))
        self.assertTrue(answer("what's the square root of 144", NOW).endswith("= 12."))
        self.assertTrue(answer("what is 15 plus 27 minus 4", NOW).endswith("= 38."))
        self.assertTrue(answer("how much is 3 lakh times 12", NOW).endswith("= 3,600,000."))
        self.assertTrue(answer("What's 7 x 8", NOW).endswith("= 56."))

    def test_units(self):
        self.assertEqual(answer("convert 5 miles to km", NOW), "5 miles is 8.0467 km.")
        self.assertIn("86", answer("what is 30 degrees celsius in fahrenheit", NOW))
        self.assertEqual(answer("how many grams in a pound", NOW), "1 pound is 453.592 grams.")
        self.assertEqual(answer("how many ml in a cup", NOW), "1 cup is 240 ml.")

    def test_not_calc(self):
        for text in ["what's the weather tomorrow", "what is love", "who won 2 world cups", "I have 2 cats"]:
            self.assertIsNone(answer(text, NOW), text)

    def test_brain_uses_exact_answer_without_search(self):
        brain = B.Brain(None, None, PERSONAS["astrix"])
        with patch.object(B, "decide_route", new=AsyncMock()) as decide:
            messages, report = asyncio.run(brain.prepare_turn([{"role": "user", "content": "What's 18% of 2,450?"}]))
        decide.assert_not_called()
        self.assertIn("CALC: 18% of 2,450 is 441.", messages[-2]["content"])


if __name__ == "__main__":
    unittest.main()
