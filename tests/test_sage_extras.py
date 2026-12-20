import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from astrix import brain as B
from astrix import documents as D
from astrix.notes import NotesStore
from astrix.personas import PERSONAS
from astrix.reader import find_url, page_note


class LinkAndSaveTests(unittest.TestCase):
    def test_find_url(self):
        self.assertEqual(find_url("summarise https://example.org/a?b=1."), "https://example.org/a?b=1")
        self.assertIsNone(find_url("no link here"))

    def test_page_note(self):
        page = {"title": "Article", "source": "example.org", "url": "u", "passages": ["Body text."]}
        self.assertIn("Summarise it", page_note(page, "u", "summarise"))
        self.assertIn("Answer the user's question", page_note(page, "u", "what does it say about rates"))
        self.assertIn("could not read", page_note(None, "u", ""))

    def test_link_turn_and_save_that(self):
        notes = NotesStore(Path(tempfile.mkdtemp()) / "n.json")
        brain = B.Brain(None, None, PERSONAS["astrix"], None, notes)
        page = {"title": "Rates news", "source": "example.org", "url": "https://example.org/x", "passages": ["Rates rose."]}
        with (
            patch.object(B.reader, "read_url", new=AsyncMock(return_value=page)),
            patch.object(B, "decide_route", new=AsyncMock()) as decide,
        ):
            messages, report = asyncio.run(brain.prepare_turn(
                [{"role": "user", "content": "summarise https://example.org/x"}]))
            decide.assert_not_called()
            self.assertIn("PAGE 'Rates news'", messages[-2]["content"])
            history = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "Rates rose by a quarter point."},
                       {"role": "user", "content": "Save that"}]
            messages, report = asyncio.run(brain.prepare_turn(history))
        self.assertIn("Rates news: Rates rose by a quarter point. (sources: example.org)", notes.notes[0]["text"])


class DocumentTests(unittest.TestCase):
    def test_search_my_documents(self):
        folder = Path(tempfile.mkdtemp())
        fake = type("S", (), {"memory_path": folder / "memory.json"})()
        with patch.object(D, "settings", fake):
            (folder / "documents").mkdir()
            (folder / "documents" / "lease.txt").write_text(
                "Rental agreement.\n\nThe monthly rent is 25,000 rupees, due on the 5th.\n\n"
                "The security deposit is two months of rent.", encoding="utf-8")
            index = D.DocumentIndex()
            found = index.search("what do my documents say about the rent deposit")
            self.assertTrue(any("deposit" in c.text for c in found))
            self.assertEqual(index.files()[0]["name"], "lease.txt")
        self.assertTrue(D.is_document_question("What do my documents say about rent?"))
        self.assertFalse(D.is_document_question("What's the rent in Mumbai?"))
        self.assertIsNone(D.safe_name("evil.exe"))
        self.assertEqual(D.safe_name("../../my lease.pdf"), "my lease.pdf")


class CompareTests(unittest.TestCase):
    def test_sage_compares(self):
        brain = B.Brain(None, None, PERSONAS["sage"])
        sources = [{"title": "T", "url": "https://x", "source": "x.org", "passages": ["p"], "read": True}]
        with (
            patch.object(B.web_search, "search", new=AsyncMock(return_value=["r"])),
            patch.object(B.reader, "read_results", new=AsyncMock(return_value=sources)),
            patch.object(B, "decide_route", new=AsyncMock()) as decide,
        ):
            messages, report = asyncio.run(brain.prepare_turn([{"role": "user", "content": "Compare tea and coffee"}]))
        decide.assert_not_called()
        self.assertIn("COMPARE tea and coffee", messages[-2]["content"])
        self.assertEqual(report.search_query, "tea vs coffee")


if __name__ == "__main__":
    unittest.main()
