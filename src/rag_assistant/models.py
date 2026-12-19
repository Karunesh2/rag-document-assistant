"""Core data models for the RAG document assistant.

The core package uses plain dataclasses so it has no web-framework
dependency. Pydantic models live only in :mod:`rag_assistant.api`.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Document:
    """A single source document before chunking."""

    source: str
    text: str


@dataclass(frozen=True)
class Chunk:
    """A retrievable passage cut from a :class:`Document`.

    ``chunk_index`` is the position of the chunk within its source
    document, so ``[source#chunk_index]`` is a stable citation.
    """

    source: str
    chunk_index: int
    text: str

    @property
    def citation(self) -> str:
        return f"[{self.source}#{self.chunk_index}]"


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk plus its retrieval score (cosine similarity, 0..1)."""

    chunk: Chunk
    score: float

    @property
    def citation(self) -> str:
        return self.chunk.citation


@dataclass(frozen=True)
class Passage:
    """One extractive passage in an answer, with its citation."""

    text: str
    source: str
    chunk_index: int
    score: float

    @property
    def citation(self) -> str:
        return f"[{self.source}#{self.chunk_index}]"


@dataclass(frozen=True)
class Answer:
    """An extractive answer: quoted passages, never generated text.

    ``refused`` is True when retrieval confidence fell below the
    configured threshold; in that case ``passages`` is empty and
    ``answer`` explains that the evidence is insufficient.
    """

    question: str
    answer: str
    passages: list[Passage] = field(default_factory=list)
    confidence: float = 0.0
    refused: bool = False

    @property
    def citations(self) -> list[str]:
        return [p.citation for p in self.passages]
