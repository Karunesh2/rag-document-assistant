"""Retrieval layer.

``Retriever`` is the interface the rest of the system depends on.
``TfidfRetriever`` is the current implementation: TF-IDF vectors from
scikit-learn, ranked by cosine similarity. It is a deliberately
transparent baseline — no model download, no API key, fully
reproducible offline.

An embedding-based retriever (e.g. sentence-transformers + a vector
index) can replace it by implementing the same two methods; nothing
in answering, evaluation, the API, or the CLI needs to change.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .models import Chunk, RetrievedChunk


@runtime_checkable
class Retriever(Protocol):
    """Anything that can index chunks and search them by question."""

    def index(self, chunks: list[Chunk]) -> None:
        ...

    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        ...


class TfidfRetriever:
    """TF-IDF + cosine-similarity retriever.

    Unigrams and bigrams are indexed, English stop words are removed,
    and sublinear term frequency dampens repeated words. Scores are
    cosine similarities in ``[0, 1]`` for this non-negative TF-IDF.
    """

    name = "tfidf-cosine"

    def __init__(self, ngram_range: tuple[int, int] = (1, 2)) -> None:
        self._vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=ngram_range,
            sublinear_tf=True,
        )
        self._chunks: list[Chunk] = []
        self._matrix = None  # sparse TF-IDF matrix, rows = chunks

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def __len__(self) -> int:
        return len(self._chunks)

    def index(self, chunks: list[Chunk]) -> None:
        """(Re)build the index from ``chunks``."""
        self._chunks = list(chunks)
        if not self._chunks:
            self._matrix = None
            return
        self._matrix = self._vectorizer.fit_transform(
            [chunk.text for chunk in self._chunks]
        )

    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        """Return the ``top_k`` chunks most similar to ``query``.

        Only chunks with a positive score are returned, best first;
        ties break toward the earlier chunk for determinism.
        """
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        if not query.strip() or self._matrix is None:
            return []

        query_vector = self._vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self._matrix)[0]

        order = np.argsort(-scores, kind="stable")[:top_k]
        return [
            RetrievedChunk(chunk=self._chunks[i], score=float(scores[i]))
            for i in order
            if scores[i] > 0.0
        ]
