import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from astrix import brain as B
from astrix import games
from astrix.personas import PERSONAS


class GameTests(unittest.TestCase):
    def test_detection(self):
        self.assertEqual(games.quiz_topic("quiz me on cricket"), "cricket")
        self.assertEqual(games.quiz_topic("let's play a Bollywood quiz"), "Bollywood")
        self.assertEqual(games.quiz_topic("start a quiz"), "")
        self.assertIsNone(games.quiz_topic("what is a quiz?"))
        self.assertTrue(games.is_riddle_request("tell me a riddle"))
        self.assertEqual(games.story_request("tell me a story about a dragon"), "about a dragon")

    def test_marking(self):
        self.assertTrue(games.is_correct("I think it is Paris", "Paris"))
        self.assertTrue(games.is_correct("shakespear", "William Shakespeare"))
        self.assertTrue(games.is_correct("1947", "1947"))
        self.assertFalse(games.is_correct("it was 1950", "1947"))
        self.assertFalse(games.is_correct("no idea", "Jupiter"))

    def test_quiz_flow_scores_in_code(self):
        items = [{"q": "Capital of France?", "a": "Paris"}, {"q": "Largest planet?", "a": "Jupiter"}]
        brain = B.Brain(None, None, PERSONAS["nova"])
        with (
            patch.object(B.games, "generate", new=AsyncMock(return_value=items)),
            patch.object(B, "decide_route", new=AsyncMock()) as decide,
        ):
            messages, _ = asyncio.run(brain.prepare_turn([{"role": "user", "content": "quiz me on geography"}]))
            self.assertIn("Capital of France?", messages[-2]["content"])
            self.assertNotIn("Paris", messages[-2]["content"])  # answer stays hidden
            messages, report = asyncio.run(brain.prepare_turn([{"role": "user", "content": "Paris"}]))
            self.assertIn("is CORRECT", messages[-2]["content"])
            self.assertIn("Largest planet?", messages[-2]["content"])
            messages, report = asyncio.run(brain.prepare_turn([{"role": "user", "content": "Saturn"}]))
            self.assertIn("is WRONG", messages[-2]["content"])
            self.assertIn("final score 1 of 2", messages[-2]["content"])
        decide.assert_not_called()
        self.assertIsNone(brain.game)

    def test_other_personas_do_not_host_games(self):
        from astrix.router import NO_LOOKUP

        brain = B.Brain(None, None, PERSONAS["astrix"])
        with (
            patch.object(B.games, "generate", new=AsyncMock()) as generate,
            patch.object(B, "decide_route", new=AsyncMock(return_value=NO_LOOKUP)),
        ):
            asyncio.run(brain.prepare_turn([{"role": "user", "content": "quiz me on cricket"}]))
        generate.assert_not_called()
        self.assertIsNone(brain.game)

if __name__ == "__main__":
    unittest.main()
