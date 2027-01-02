"""Document ingestion: .txt/.md files, PDFs, or raw text via the API.

PDFs are ingested page by page: each page with extractable text
becomes a :class:`Document` carrying its 1-based ``page`` number, so
citations can point at ``[file.pdf p.3 #7]``. A PDF with no
extractable text at all (typically scanned/image-only) raises
``ValueError`` instead of silently indexing nothing — OCR is out of
scope and is not claimed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping

from .models import Document

SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf"}


def load_pdf(path: str | Path) -> list[Document]:
    """Load one PDF as one Document per page with extractable text."""
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    pdf_path = Path(path)
    try:
        reader = PdfReader(str(pdf_path))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
    except (PyPdfError, OSError, ValueError) as exc:
        raise ValueError(f"Could not read PDF '{pdf_path.name}': {exc}") from exc

    documents = [
        Document(source=pdf_path.name, text=text, page=index + 1)
        for index, text in enumerate(pages)
        if text
    ]
    if not documents:
        raise ValueError(
            f"PDF '{pdf_path.name}' has no extractable text "
            f"({len(pages)} page(s)); it may be scanned/image-only. "
            "OCR is not supported."
        )
    return documents


def load_documents(directory: str | Path) -> list[Document]:
    """Load every ``.txt`` / ``.md`` / ``.pdf`` file in ``directory``.

    ``directory`` may also be a single supported file (handy for
    ``--docs paper.pdf``). Non-recursive; sorted order for
    determinism. The file name becomes ``source`` in citations.
    Empty text files are skipped; a textless PDF raises.
    """
    root = Path(directory)
    if root.is_file():
        paths = [root]
    elif root.is_dir():
        paths = sorted(p for p in root.iterdir() if p.is_file())
    else:
        raise FileNotFoundError(f"Document directory not found: {root}")

    documents: list[Document] = []
    for path in paths:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            documents.extend(load_pdf(path))
        elif suffix in SUPPORTED_SUFFIXES:
            text = path.read_text(encoding="utf-8").strip()
            if text:
                documents.append(Document(source=path.name, text=text))
    return documents


def documents_from_texts(items: Iterable[Mapping[str, str]]) -> list[Document]:
    """Build documents from raw ``{"source": ..., "text": ...}`` mappings."""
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
