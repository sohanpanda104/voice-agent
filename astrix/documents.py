"""Your own documents (PDF, text, markdown, HTML) in data/documents/, searched by keyword.

No embeddings: a small keyword index is rebuilt whenever the folder changes, which is
fast for a personal folder and needs no extra GPU memory.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from astrix.config import settings
from astrix.reader import _terms, extract_text

SUPPORTED = {".pdf", ".txt", ".md", ".markdown", ".html", ".htm"}
MAX_BYTES = 20 * 1024 * 1024
_CHUNK = 700
_ASK = re.compile(
    r"\b(?:my|the|in my|from my|according to my)\s+(?:documents?|docs|files|pdfs?|uploads?|papers?|notes? folder)\b"
    r"|\baccording to my\b|\bin (?:the|my) (?:document|pdf|file)\b",
    re.I,
)


@dataclass(frozen=True)
class Chunk:
    file: str
    text: str
    terms: frozenset


def folder() -> Path:
    return settings.memory_path.parent / "documents"


def safe_name(name: str) -> str | None:
    name = Path(name).name.strip()
    name = re.sub(r"[^\w .()-]", "_", name)[:120]
    return name if Path(name).suffix.lower() in SUPPORTED and not name.startswith(".") else None


def _read(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages[:300])
    raw = path.read_text(encoding="utf-8", errors="ignore")
    if suffix in {".html", ".htm"}:
        return "\n".join(extract_text(raw))
    return raw


def _chunks(file: str, text: str) -> list[Chunk]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n|(?<=[.!?])\s{2,}", text) if p.strip()]
    chunks, current = [], ""
    for paragraph in paragraphs:
        paragraph = re.sub(r"\s+", " ", paragraph)
        if len(current) + len(paragraph) + 1 <= _CHUNK:
            current = f"{current} {paragraph}".strip()
            continue
        if current:
            chunks.append(current)
        while len(paragraph) > _CHUNK:
            chunks.append(paragraph[:_CHUNK])
            paragraph = paragraph[_CHUNK:]
        current = paragraph
    if current:
        chunks.append(current)
    return [Chunk(file, c, frozenset(_terms(c))) for c in chunks]


class DocumentIndex:
    def __init__(self):
        self._lock = threading.Lock()
        self._signature: tuple = ()
        self._chunks: list[Chunk] = []

    def files(self) -> list[dict]:
        base = folder()
        if not base.exists():
            return []
        return [
            {"name": p.name, "size": p.stat().st_size}
            for p in sorted(base.iterdir()) if p.is_file() and p.suffix.lower() in SUPPORTED
        ]

    def _refresh(self) -> None:
        base = folder()
        paths = sorted(p for p in base.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED) if base.exists() else []
        signature = tuple((p.name, p.stat().st_mtime, p.stat().st_size) for p in paths)
        if signature == self._signature:
            return
        chunks = []
        for path in paths:
            try:
                chunks += _chunks(path.name, _read(path))
            except Exception as error:
                logger.warning(f"Could not read document {path.name}: {error}")
        self._chunks, self._signature = chunks, signature
        logger.info(f"Documents indexed: {len(paths)} files, {len(chunks)} passages")

    def search(self, question: str, limit: int = 4) -> list[Chunk]:
        with self._lock:
            self._refresh()
            wanted = _terms(question) - {"document", "documents", "docs", "files", "file", "pdf", "pdfs", "according", "say", "says"}
            if not wanted:
                return []
            scored = sorted(
                ((len(wanted & c.terms) / len(wanted), i, c) for i, c in enumerate(self._chunks) if wanted & c.terms),
                key=lambda item: (-item[0], item[1]),
            )
            return [c for score, _, c in scored[:limit] if score >= 0.25]


def is_document_question(text: str) -> bool:
    return bool(_ASK.search(text))


def documents_note(question: str, found: list[Chunk], have_files: bool) -> str:
    if not have_files:
        return ("DOCUMENTS: no documents are uploaded yet. Tell the user they can add PDFs or text "
                "files under 'Your documents' on the page.")
    if not found:
        return "DOCUMENTS: nothing in the user's documents matches this question. Say so."
    lines = "\n".join(f"[{c.file}] {c.text}" for c in found)
    return ("DOCUMENTS: passages from the user's own files. Answer only from them, naming the "
            "file for key points; say so if they do not answer it.\n" + lines)
