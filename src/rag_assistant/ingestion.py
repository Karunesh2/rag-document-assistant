"""Document ingestion: files on disk or raw text supplied via the API."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping

from .models import Document

SUPPORTED_SUFFIXES = {".txt", ".md"}


def load_documents(directory: str | Path) -> list[Document]:
    """Load every ``.txt`` / ``.md`` file in ``directory`` (non-recursive).

    The file name becomes the document's ``source`` and therefore part
    of every citation, e.g. ``[fall_detection.md#2]``. Files are read
    in sorted order so indexing is deterministic. Empty files are
    skipped.
    """
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"Document directory not found: {root}")

    documents: list[Document] = []
    for path in sorted(root.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            text = path.read_text(encoding="utf-8").strip()
            if text:
                documents.append(Document(source=path.name, text=text))
    return documents


def documents_from_texts(items: Iterable[Mapping[str, str]]) -> list[Document]:
    """Build documents from raw ``{"source": ..., "text": ...}`` mappings.

    This is the path used by ``POST /ingest``. Raises ``ValueError``
    on a missing/blank source or blank text so bad input fails loudly
    instead of silently indexing nothing.
    """
    documents: list[Document] = []
    for item in items:
        source = str(item.get("source", "")).strip()
        text = str(item.get("text", "")).strip()
        if not source:
            raise ValueError("Each document needs a non-empty 'source'.")
        if not text:
            raise ValueError(f"Document '{source}' has empty 'text'.")
        documents.append(Document(source=source, text=text))
    if not documents:
        raise ValueError("No documents supplied.")
    return documents
