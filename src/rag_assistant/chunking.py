"""Word-based chunking with overlap; PDF page metadata is preserved."""

from __future__ import annotations

from .models import Chunk, Document

DEFAULT_CHUNK_SIZE = 120
DEFAULT_OVERLAP = 30


def chunk_document(
    document: Document,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    start_index: int = 0,
) -> list[Chunk]:
    """Split one document into overlapping word chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size.")

    words = document.text.split()
    if not words:
        return []

    step = chunk_size - overlap
    chunks: list[Chunk] = []
    for start in range(0, len(words), step):
        piece = words[start : start + chunk_size]
        chunks.append(
            Chunk(
                source=document.source,
                chunk_index=start_index + len(chunks),
                text=" ".join(piece),
                page=document.page,
            )
        )
        if start + chunk_size >= len(words):
            break
    return chunks


def chunk_documents(
    documents: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    """Chunk every document.

    Indices restart per source but continue across one PDF's pages,
    so ``[file.pdf p.2 #5]`` is unique within the file.
    """
    chunks: list[Chunk] = []
    next_index: dict[str, int] = {}
    for document in documents:
        start = next_index.get(document.source, 0)
        made = chunk_document(document, chunk_size, overlap, start_index=start)
        next_index[document.source] = start + len(made)
        chunks.extend(made)
    return chunks
