"""Core data models for the RAG document assistant.

The core package uses plain dataclasses so it has no web-framework
dependency. Pydantic models live only in :mod:`rag_assistant.api`.
"""

from __future__ import annotations

from dataclasses import dataclass, field


def format_citation(source: str, chunk_index: int, page: int | None = None) -> str:
    """Stable citation: ``[source#chunk]``, or ``[source p.N #chunk]`` for PDFs."""
    if page is not None:
        return f"[{source} p.{page} #{chunk_index}]"
    return f"[{source}#{chunk_index}]"


@dataclass(frozen=True)
class Document:
    """A single source document (or one PDF page) before chunking."""

    source: str
    text: str
    page: int | None = None


@dataclass(frozen=True)
class Chunk:
    """A retrievable passage cut from a :class:`Document`.

    ``chunk_index`` counts within its source (across PDF pages), so
    the citation is stable. ``page`` is set only for PDF chunks.
    """

    source: str
    chunk_index: int
    text: str
    page: int | None = None

    @property
    def citation(self) -> str:
        return format_citation(self.source, self.chunk_index, self.page)


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk plus its retrieval score (cosine similarity)."""

    chunk: Chunk
    score: float

    @property
    def citation(self) -> str:
        return self.chunk.citation


@dataclass(frozen=True)
class Passage:
    """One passage used in an answer, with its citation."""

    text: str
    source: str
    chunk_index: int
    score: float
    page: int | None = None

    @property
    def citation(self) -> str:
        return format_citation(self.source, self.chunk_index, self.page)


@dataclass(frozen=True)
class Answer:
    """An answer grounded in retrieved passages.

    By default answers are extractive (quoted passages). If the
    optional guarded generator is enabled, ``generation_mode`` says
    what produced the text; citations and refusal are preserved
    either way. ``refused`` is True when retrieval confidence fell
    below the configured threshold.
    """

    question: str
    answer: str
    passages: list[Passage] = field(default_factory=list)
    confidence: float = 0.0
    refused: bool = False
    generation_mode: str = "extractive"

    @property
    def citations(self) -> list[str]:
        return [p.citation for p in self.passages]
