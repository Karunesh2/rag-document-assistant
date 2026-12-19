"""Word-based chunking with overlap.

Chunk size and overlap are measured in words, which keeps chunks
roughly uniform for TF-IDF regardless of line length. Overlap means a
fact that straddles a chunk boundary still appears whole in at least
one chunk.
"""

from __future__ import annotations

from .models import Chunk, Document

DEFAULT_CHUNK_SIZE = 120
DEFAULT_OVERLAP = 30


def chunk_document(
    document: Document,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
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
                chunk_index=len(chunks),
                text=" ".join(piece),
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
    """Chunk every document, preserving each source and chunk index."""
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(chunk_document(document, chunk_size, overlap))
    return chunks
