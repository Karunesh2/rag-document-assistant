"""The ``RagAssistant`` facade wiring ingestion → chunking → retrieval
→ answering into one object used by the API, CLI, and evaluation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping

from .answering import DEFAULT_MIN_CONFIDENCE, answer_question
from .chunking import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, chunk_documents
from .ingestion import documents_from_texts, load_documents
from .models import Answer, Document, RetrievedChunk
from .retrieval import Retriever, TfidfRetriever


class RagAssistant:
    """A document QA system over an in-memory index.

    Parameters let callers swap the retriever (the seam where an
    embedding model would go) and tune chunking / refusal behaviour
    without touching the answering or evaluation code.
    """

    def __init__(
        self,
        retriever: Retriever | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        overlap: int = DEFAULT_OVERLAP,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    ) -> None:
        self.retriever: Retriever = retriever or TfidfRetriever()
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.min_confidence = min_confidence
        self._documents: list[Document] = []

    # -- indexing -----------------------------------------------------

    @property
    def documents(self) -> list[Document]:
        return list(self._documents)

    @property
    def chunk_count(self) -> int:
        chunks = getattr(self.retriever, "chunks", [])
        return len(chunks)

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
            # A re-ingested source replaces its previous version so
            # citations never point at two copies of one document.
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

    # -- querying -----------------------------------------------------

    def search(self, question: str, top_k: int = 3) -> list[RetrievedChunk]:
        return self.retriever.search(question, top_k=top_k)

    def ask(self, question: str, top_k: int = 3) -> Answer:
        return answer_question(
            self.retriever,
            question,
            top_k=top_k,
            min_confidence=self.min_confidence,
        )
