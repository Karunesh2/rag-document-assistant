"""Retrieval layer: TF-IDF baseline, LSA embeddings, and hybrid.

``Retriever`` is the interface the rest of the system depends on.

- ``TfidfRetriever`` — TF-IDF vectors, cosine similarity. Transparent
  baseline, no download, no API key.
- ``LsaEmbeddingRetriever`` — real local embeddings via truncated SVD
  (latent semantic analysis) over the TF-IDF matrix. Honest scope:
  these are LSA embeddings learned from the indexed corpus itself,
  NOT a pretrained transformer model (no sentence-transformers
  download). They capture some vocabulary mismatch that plain TF-IDF
  misses, and they run fully offline.
- ``HybridRetriever`` — average of TF-IDF and LSA cosine scores.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from .models import Chunk, RetrievedChunk


@runtime_checkable
class Retriever(Protocol):
    """Anything that can index chunks and search them by question."""

    def index(self, chunks: list[Chunk]) -> None:
        ...

    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        ...


def _rank(chunks: list[Chunk], scores: np.ndarray, top_k: int) -> list[RetrievedChunk]:
    order = np.argsort(-scores, kind="stable")[:top_k]
    return [
        RetrievedChunk(chunk=chunks[i], score=float(scores[i]))
        for i in order
        if scores[i] > 0.0
    ]


class TfidfRetriever:
    """TF-IDF + cosine-similarity retriever (unigrams + bigrams)."""

    name = "tfidf-cosine"

    def __init__(self, ngram_range: tuple[int, int] = (1, 2)) -> None:
        self._vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=ngram_range, sublinear_tf=True
        )
        self._chunks: list[Chunk] = []
        self._matrix = None

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def __len__(self) -> int:
        return len(self._chunks)

    def index(self, chunks: list[Chunk]) -> None:
        self._chunks = list(chunks)
        self._matrix = (
            self._vectorizer.fit_transform([c.text for c in self._chunks])
            if self._chunks
            else None
        )

    def _scores(self, query: str) -> np.ndarray | None:
        if not query.strip() or self._matrix is None:
            return None
        return cosine_similarity(
            self._vectorizer.transform([query]), self._matrix
        )[0]

    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        scores = self._scores(query)
        return [] if scores is None else _rank(self._chunks, scores, top_k)


class LsaEmbeddingRetriever:
    """LSA (truncated-SVD) embedding retriever, learned from the corpus."""

    name = "lsa-embeddings"

    def __init__(self, n_components: int = 64) -> None:
        self._max_components = n_components
        self._vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 1), sublinear_tf=True
        )
        self._svd: TruncatedSVD | None = None
        self._chunks: list[Chunk] = []
        self._embeddings: np.ndarray | None = None

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def __len__(self) -> int:
        return len(self._chunks)

    def index(self, chunks: list[Chunk]) -> None:
        self._chunks = list(chunks)
        self._embeddings = None
        self._svd = None
        if not self._chunks:
            return
        matrix = self._vectorizer.fit_transform([c.text for c in self._chunks])
        # SVD needs components < min(n_chunks, n_terms); tiny corpora
        # get a small embedding space, which is reported honestly.
        n_components = max(
            1, min(self._max_components, min(matrix.shape) - 1)
        )
        if n_components < 1 or matrix.shape[1] < 2:
            self._embeddings = normalize(matrix.toarray().astype(float))
            return
        self._svd = TruncatedSVD(n_components=n_components, random_state=42)
        self._embeddings = normalize(self._svd.fit_transform(matrix))

    def _embed_query(self, query: str) -> np.ndarray:
        vector = self._vectorizer.transform([query])
        if self._svd is None:
            return normalize(vector.toarray().astype(float))
        return normalize(self._svd.transform(vector))

    def _scores(self, query: str) -> np.ndarray | None:
        if not query.strip() or self._embeddings is None:
            return None
        return cosine_similarity(self._embed_query(query), self._embeddings)[0]

    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        scores = self._scores(query)
        return [] if scores is None else _rank(self._chunks, scores, top_k)


class HybridRetriever:
    """Average of TF-IDF and LSA-embedding cosine scores."""

    name = "hybrid-tfidf-lsa"

    def __init__(self, tfidf_weight: float = 0.5) -> None:
        if not 0.0 <= tfidf_weight <= 1.0:
            raise ValueError("tfidf_weight must be between 0 and 1.")
        self._weight = tfidf_weight
        self._tfidf = TfidfRetriever()
        self._lsa = LsaEmbeddingRetriever()
        self._chunks: list[Chunk] = []

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def __len__(self) -> int:
        return len(self._chunks)

    def index(self, chunks: list[Chunk]) -> None:
        self._chunks = list(chunks)
        self._tfidf.index(chunks)
        self._lsa.index(chunks)

    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        tfidf_scores = self._tfidf._scores(query)
        lsa_scores = self._lsa._scores(query)
        if tfidf_scores is None and lsa_scores is None:
            return []
        if tfidf_scores is None:
            scores = lsa_scores
        elif lsa_scores is None:
            scores = tfidf_scores
        else:
            scores = self._weight * tfidf_scores + (1 - self._weight) * lsa_scores
        return _rank(self._chunks, scores, top_k)


RETRIEVER_NAMES = ("tfidf", "embeddings", "hybrid")


def make_retriever(name: str) -> Retriever:
    """Build a retriever by name: tfidf | embeddings | hybrid."""
    key = name.strip().lower()
    if key in ("tfidf", "tfidf-cosine"):
        return TfidfRetriever()
    if key in ("embeddings", "lsa", "lsa-embeddings"):
        return LsaEmbeddingRetriever()
    if key in ("hybrid", "hybrid-tfidf-lsa"):
        return HybridRetriever()
    raise ValueError(
        f"Unknown retriever '{name}'. Choose one of: {', '.join(RETRIEVER_NAMES)}."
    )
