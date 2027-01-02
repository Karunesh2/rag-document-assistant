"""The ``RagAssistant`` facade: ingestion → chunking → retrieval →
answering, used by the API, CLI, demo, and evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping

from .answering import DEFAULT_MIN_CONFIDENCE, answer_question
from .chunking import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, chunk_documents
from .generation import AnswerGenerator
from .ingestion import documents_from_texts, load_documents
from .models import Answer, Document, RetrievedChunk
from .retrieval import Retriever, make_retriever


class RagAssistant:
    """A document QA system over an in-memory index.

    ``retriever`` may be a Retriever instance or a name
    ("tfidf" | "embeddings" | "hybrid"). ``generator`` is optional
    and off by default (extractive answers, no LLM, no cost).
    """

    def __init__(
        self,
        retriever: Retriever | str | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        overlap: int = DEFAULT_OVERLAP,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        generator: AnswerGenerator | None = None,
    ) -> None:
        if isinstance(retriever, str):
            retriever = make_retriever(retriever)
        # Explicit None check: an unindexed retriever has len() == 0
        # and would be falsy under `or`.
        self.retriever: Retriever = (
            retriever if retriever is not None else make_retriever("tfidf")
        )
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.min_confidence = min_confidence
        self.generator = generator
        self._documents: list[Document] = []

    @property
    def documents(self) -> list[Document]:
        return list(self._documents)

    @property
    def chunk_count(self) -> int:
        return len(getattr(self.retriever, "chunks", []))

    def _reindex(self) -> int:
        chunks = chunk_documents(self._documents, self.chunk_size, self.overlap)
        self.retriever.index(chunks)
        return len(chunks)

    def ingest_documents(
        self, documents: list[Document], replace: bool = False
    ) -> int:
        """Add (or replace with) ``documents``; returns total chunk count."""
        if replace:
            self._documents = list(documents)
        else:
            incoming = {doc.source for doc in documents}
            self._documents = [
                doc for doc in self._documents if doc.source not in incoming
            ] + list(documents)
        return self._reindex()

    def ingest_directory(self, directory: str | Path, replace: bool = False) -> int:
        return self.ingest_documents(load_documents(directory), replace=replace)

    def ingest_texts(
        self, items: Iterable[Mapping[str, str]], replace: bool = False
    ) -> int:
        return self.ingest_documents(documents_from_texts(items), replace=replace)

    def search(self, question: str, top_k: int = 3) -> list[RetrievedChunk]:
        return self.retriever.search(question, top_k=top_k)

    def ask(
        self, question: str, top_k: int = 3, generate: bool = False
    ) -> Answer:
        """Answer; ``generate=True`` uses the configured generator if any.

        With no generator configured this stays extractive — asking
        for generation never triggers a paid API call.
        """
        return answer_question(
            self.retriever,
            question,
            top_k=top_k,
            min_confidence=self.min_confidence,
            generator=self.generator if generate else None,
        )
