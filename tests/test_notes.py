import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from astrix import brain as B
from astrix import coach
from astrix.notes import NotesStore, handle, parse_command
from astrix.personas import PERSONAS
from astrix.reminders import ReminderStore


class NoteParsingTests(unittest.TestCase):
    def test_commands(self):
        cases = {
            "Add milk and eggs to my shopping list": ("add", "shopping", ("milk", "eggs")),
            "add bread, butter and jam to the grocery list": ("add", "shopping", ("bread", "butter", "jam")),
            "put call the bank on my to-do list": ("add", "to-do", ("call the bank",)),
            "What's on my shopping list?": ("read", "shopping", ()),
            "Take milk off my shopping list": ("remove", "shopping", ("milk",)),
            "cross off eggs from the shopping list": ("remove", "shopping", ("eggs",)),
            "clear my shopping list": ("clear", "shopping", ()),
        }
        for text, (action, name, items) in cases.items():
            c = parse_command(text)
            self.assertEqual((c.action, c.list, c.items), (action, name, items), text)
        self.assertEqual(parse_command("Note that the wifi password is tiger123").text, "The wifi password is tiger123")
        self.assertEqual(parse_command("what are my notes").action, "read_notes")
        self.assertEqual(parse_command("delete the note about wifi").text, "wifi")
        for text in ["Remind me to buy milk", "What's the weather?", "I did my workout"]:
            self.assertIsNone(parse_command(text), text)

    def test_store_flow(self):
        store = NotesStore(Path(tempfile.mkdtemp()) / "notes.json")
        note, page = handle(store, parse_command("Add milk and eggs to my shopping list"))
        self.assertEqual(page, "Added to shopping: milk, eggs")
        note, page = handle(store, parse_command("add milk to my shopping list"))
        self.assertIsNone(page)  # duplicate
        handle(store, parse_command("Take milk off my shopping list"))
        self.assertEqual(store.open_items("shopping"), ["eggs"])
        handle(store, parse_command("Add sugar to the list"))  # last list used
        self.assertEqual(store.open_items("shopping"), ["eggs", "sugar"])
        handle(store, parse_command("Note that the wifi password is tiger123"))
        reloaded = NotesStore(store.path)
        self.assertEqual(reloaded.notes[0]["text"], "The wifi password is tiger123")
        self.assertTrue(reloaded.toggle(reloaded.lists["shopping"][1]["id"]))
        self.assertEqual(handle(reloaded, parse_command("delete the note about wifi"))[1], "Deleted a note")

    def test_brain_handles_lists_before_coaching(self):
        folder = Path(tempfile.mkdtemp())
        notes = NotesStore(folder / "notes.json")
        brain = B.Brain(None, ReminderStore(folder / "r.json"), PERSONAS["kai"], coach.HabitLog(folder / "h.json"), notes)
        notes.add_items("shopping", ["milk"])
        with patch.object(B, "decide_route", new=AsyncMock()) as decide:
            messages, report = asyncio.run(brain.prepare_turn(
                [{"role": "user", "content": "tick off milk from my shopping list"}]))
        decide.assert_not_called()
        self.assertEqual(notes.open_items("shopping"), [])
        self.assertEqual(brain.habits.habits, {})  # not logged as a habit
        self.assertEqual(report.page_notes, ["Ticked off: milk"])


if __name__ == "__main__":
    unittest.main()
