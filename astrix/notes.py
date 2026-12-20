"""Notes and lists ("add milk to my shopping list", "note that ..."), parsed in code.

Stored locally in data/notes.json and shared by all personas, like reminders.
"""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

_LIST_ALIASES = {
    "to do": "to-do", "todo": "to-do", "to-do": "to-do", "to dos": "to-do", "todos": "to-do",
    "task": "to-do", "tasks": "to-do", "grocery": "shopping", "groceries": "shopping",
    "shopping": "shopping",
}
_PREFIX = r"^(?:hey\s+\w+[,.!]?\s+)?(?:please\s+)?(?:can you\s+|could you\s+)?"
_ADD = re.compile(_PREFIX + r"(?:add|put|write)\s+(.+?)\s+(?:to|on|in|onto)\s+(?:my\s+|the\s+)?([\w -]+?)\s*list\b", re.I)
_REMOVE = re.compile(
    _PREFIX + r"(?:remove|delete|take|cross|tick|check|strike)\s+(?:off\s+)?(.+?)\s+(?:off|from|on)\s+(?:of\s+)?"
    r"(?:my\s+|the\s+)?([\w -]+?)\s*list\b", re.I,
)
_READ = re.compile(
    r"\b(?:what(?:'s| is| are)?|read(?: me)?|show(?: me)?|tell me|list)\b.*?\b(?:on|in)?\s*(?:my\s+|the\s+)?"
    r"([\w -]+?)\s*list\b|\bwhat lists\b|\bmy lists\b", re.I,
)
_CLEAR = re.compile(r"\b(?:clear|empty|wipe|delete)\s+(?:out\s+)?(?:my\s+|the\s+)?([\w -]+?)\s*list\b", re.I)
_NOTE = re.compile(_PREFIX + r"(?:take|make|write|save)?\s*(?:a\s+)?note(?:\s+that|\s*:|\s+down|\s+of)?\s+(.+)$", re.I)
_READ_NOTES = re.compile(r"\b(?:what(?:'s| are)?|read(?: me)?|show(?: me)?)\b.*\bnotes\b|\bmy notes\b", re.I)
_DELETE_NOTE = re.compile(r"\b(?:delete|remove|forget)\s+(?:the\s+|my\s+)?note\s+(?:about|on|that)?\s*(.+)$", re.I)


def list_name(raw: str) -> str:
    name = re.sub(r"\b(?:my|the|a|on|in|of)\b", " ", raw.lower()).strip(" -")
    name = re.sub(r"\s+", " ", name).strip()
    return _LIST_ALIASES.get(name, name)  # "" means "the list used last"


def split_items(raw: str) -> list[str]:
    parts = re.split(r",\s*|\s+and\s+|\s*&\s*", raw.strip(" .!?"))
    items = []
    for part in parts:
        part = re.sub(r"^(?:some|a|an|the)\s+", "", part.strip(), flags=re.I).strip(" .!?")
        if part:
            items.append(part)
    return items


@dataclass
class NoteCommand:
    action: str  # add, remove, read, read_all, clear, note, read_notes, delete_note
    list: str = ""
    items: tuple[str, ...] = ()
    text: str = ""


def parse_command(text: str) -> NoteCommand | None:
    text = (text or "").strip()
    if match := _ADD.search(text):
        return NoteCommand("add", list_name(match.group(2)), tuple(split_items(match.group(1))))
    if match := _REMOVE.search(text):
        return NoteCommand("remove", list_name(match.group(2)), tuple(split_items(match.group(1))))
    if match := _CLEAR.search(text):
        return NoteCommand("clear", list_name(match.group(1)))
    if match := _DELETE_NOTE.search(text):
        return NoteCommand("delete_note", text=match.group(1).strip(" .!?"))
    if _READ_NOTES.search(text):
        return NoteCommand("read_notes")
    if match := _READ.search(text):
        name = match.group(1)
        return NoteCommand("read", list_name(name)) if name else NoteCommand("read_all")
    if match := _NOTE.search(text):
        body = match.group(1).strip(" .!?")
        if len(body) >= 3:
            return NoteCommand("note", text=body[:1].upper() + body[1:])
    return None


class NotesStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self.lists: dict[str, list[dict]] = {}
        self.notes: list[dict] = []
        self.last_list = "to-do"
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8") or "{}")
            self.lists = data.get("lists", {})
            self.notes = data.get("notes", [])

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp = self.path.with_suffix(".tmp")
            temp.write_text(json.dumps({"lists": self.lists, "notes": self.notes}, indent=2, ensure_ascii=False),
                            encoding="utf-8")
            os.replace(temp, self.path)

    def add_items(self, name: str, items: list[str]) -> list[str]:
        entries = self.lists.setdefault(name, [])
        existing = {e["text"].lower() for e in entries if not e["done"]}
        added = []
        for item in items:
            if item.lower() not in existing:
                entries.append({"id": uuid.uuid4().hex[:8], "text": item, "done": False, "added": _today()})
                existing.add(item.lower())
                added.append(item)
        self.save()
        return added

    def remove_items(self, name: str, items: list[str]) -> list[str]:
        entries = self.lists.get(name, [])
        removed = []
        for item in items:
            words = set(re.findall(r"\w+", item.lower()))
            for entry in entries:
                if not entry["done"] and (entry["text"].lower() == item.lower()
                                          or (words and words <= set(re.findall(r"\w+", entry["text"].lower())))):
                    entry["done"] = True
                    removed.append(entry["text"])
                    break
        self.save()
        return removed

    def open_items(self, name: str) -> list[str]:
        return [e["text"] for e in self.lists.get(name, []) if not e["done"]]

    def clear(self, name: str) -> int:
        count = len(self.open_items(name))
        self.lists[name] = []
        self.save()
        return count

    def add_note(self, text: str) -> None:
        self.notes.append({"id": uuid.uuid4().hex[:8], "text": text, "added": _today()})
        self.save()

    def delete_note(self, about: str) -> list[str]:
        words = {w for w in re.findall(r"\w+", about.lower()) if len(w) > 2}
        gone = [n["text"] for n in self.notes if words and words & set(re.findall(r"\w+", n["text"].lower()))]
        self.notes = [n for n in self.notes if n["text"] not in gone]
        self.save()
        return gone

    # Page actions by id
    def toggle(self, item_id: str) -> bool:
        for entries in self.lists.values():
            for entry in entries:
                if entry["id"] == item_id:
                    entry["done"] = not entry["done"]
                    self.save()
                    return True
        return False

    def delete(self, item_id: str) -> bool:
        for name, entries in self.lists.items():
            kept = [e for e in entries if e["id"] != item_id]
            if len(kept) != len(entries):
                self.lists[name] = kept
                self.save()
                return True
        kept = [n for n in self.notes if n["id"] != item_id]
        if len(kept) != len(self.notes):
            self.notes = kept
            self.save()
            return True
        return False


def handle(store: NotesStore, command: NoteCommand) -> tuple[str, str | None]:
    """Carry out a command. Returns (note for the LLM, short line for the page or None)."""
    if command.action in {"add", "remove", "read", "clear"}:
        if not command.list:
            command.list = store.last_list
        store.last_list = command.list
    if command.action == "add":
        added = store.add_items(command.list, list(command.items))
        if not added:
            return f"LISTS: those are already on the {command.list} list.", None
        return (f"LISTS: you added {', '.join(added)} to the {command.list} list. Confirm in a few words.",
                f"Added to {command.list}: {', '.join(added)}")
    if command.action == "remove":
        removed = store.remove_items(command.list, list(command.items))
        if not removed:
            return f"LISTS: nothing like that is on the {command.list} list.", None
        return (f"LISTS: you ticked off {', '.join(removed)} on the {command.list} list.",
                f"Ticked off: {', '.join(removed)}")
    if command.action == "read":
        items = store.open_items(command.list)
        if not items:
            return f"LISTS: the {command.list} list is empty.", None
        return f"LISTS: the {command.list} list has: {'; '.join(items)}. Read them out naturally.", None
    if command.action == "read_all":
        names = [n for n in store.lists if store.open_items(n)]
        if not names:
            return "LISTS: all lists are empty.", None
        summary = "; ".join(f"{n} ({len(store.open_items(n))} items)" for n in names)
        return f"LISTS: the user has these lists: {summary}.", None
    if command.action == "clear":
        count = store.clear(command.list)
        return f"LISTS: you cleared the {command.list} list ({count} items).", f"Cleared the {command.list} list"
    if command.action == "note":
        store.add_note(command.text)
        return f"NOTES: you saved the note '{command.text}'. Confirm in a few words.", f"Note saved: {command.text}"
    if command.action == "read_notes":
        if not store.notes:
            return "NOTES: there are no notes.", None
        return "NOTES saved: " + "; ".join(n["text"] for n in store.notes[-10:]), None
    if command.action == "delete_note":
        gone = store.delete_note(command.text)
        if not gone:
            return f"NOTES: no note about '{command.text}'.", None
        return f"NOTES: you deleted: {'; '.join(gone)}.", "Deleted a note"
    return "", None


def _today() -> str:
    return datetime.now().strftime("%Y-%m-%d")
