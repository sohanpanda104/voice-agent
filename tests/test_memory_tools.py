import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from astrix import history
from astrix.memory import MemoryStore, parse_tidy


class TidyTests(unittest.TestCase):
    ORIGINAL = ["The user hate mornings", "The user's favorite color is green", "The user's favourite colour is green",
                "The user has a dog named Bruno"]

    def test_accepts_a_clean_merge(self):
        reply = json.dumps({"facts": ["The user hates mornings", "The user's favourite colour is green",
                                      "The user has a dog named Bruno"]})
        self.assertEqual(len(parse_tidy(reply, self.ORIGINAL)), 3)

    def test_rejects_lost_or_invented_facts(self):
        self.assertIsNone(parse_tidy(json.dumps({"facts": ["The user hates mornings"]}), self.ORIGINAL))
        dropped_dog = json.dumps({"facts": ["The user hates mornings", "The user likes green", "The user likes cats"]})
        self.assertIsNone(parse_tidy(dropped_dog, self.ORIGINAL))
        self.assertIsNone(parse_tidy("not json", self.ORIGINAL))

    def test_edit_delete_replace(self):
        store = MemoryStore.load(Path(tempfile.mkdtemp()) / "m.json")
        for fact in self.ORIGINAL:
            store.add_fact(fact)
        self.assertTrue(store.edit_fact("The user hate mornings", "The user hates mornings"))
        self.assertTrue(store.delete_fact("The user's favorite color is green"))
        self.assertFalse(store.delete_fact("nope"))
        store.replace_facts(["The user hates mornings", "The user has a dog named Bruno"])
        self.assertEqual([f["text"] for f in store.facts], ["The user hates mornings", "The user has a dog named Bruno"])


class HistoryTests(unittest.TestCase):
    def test_append_search_clear(self):
        folder = Path(tempfile.mkdtemp())
        fake_settings = type("S", (), {"memory_path": folder / "memory.json"})()
        with patch.object(history, "settings", fake_settings):
            history.append("astrix", "Talked about Bruno", [
                {"role": "user", "content": "My dog Bruno is sick"}, {"role": "assistant", "content": "Oh no!"}])
            history.append("astrix", "Weather chat", [{"role": "user", "content": "Rain tomorrow?"}])
            history.append("astrix", "Empty", [{"role": "assistant", "content": "Hello"}])  # no user turn: skipped
            self.assertEqual([c["summary"] for c in history.load("astrix")], ["Weather chat", "Talked about Bruno"])
            self.assertEqual(len(history.load("astrix", "bruno")), 1)
            self.assertEqual(history.load("kai"), [])
            history.clear("astrix")
            self.assertEqual(history.load("astrix"), [])


if __name__ == "__main__":
    unittest.main()
