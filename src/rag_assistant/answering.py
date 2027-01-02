"""Answering: extractive by default, optionally guarded generation.

When the best retrieval score is below ``min_confidence`` the system
refuses rather than dressing up a weak match as an answer. Refusal
is decided before any generator runs and cannot be overridden by
one. See :mod:`rag_assistant.generation` for the guardrails.
"""

from __future__ import annotations

from .generation import AnswerGenerator, guarded_generate
from .models import Answer, Passage
from .retrieval import Retriever

DEFAULT_MIN_CONFIDENCE = 0.10

REFUSAL_TEXT = (
    "Insufficient evidence: no passage in the indexed documents "
    "matches this question closely enough to answer from."
)


def answer_question(
    retriever: Retriever,
    question: str,
    top_k: int = 3,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    generator: AnswerGenerator | None = None,
) -> Answer:
    """Answer ``question`` from ``retriever``'s index, with citations."""
    if not question.strip():
        raise ValueError("question must not be empty.")

    results = retriever.search(question, top_k=top_k)
    confidence = results[0].score if results else 0.0

    if not results or confidence < min_confidence:
        return Answer(
            question=question,
            answer=REFUSAL_TEXT,
            passages=[],
            confidence=confidence,
            refused=True,
        )

    passages = [
        Passage(
            text=result.chunk.text,
            source=result.chunk.source,
            chunk_index=result.chunk.chunk_index,
            score=result.score,
            page=result.chunk.page,
        )
        for result in results
        if result.score >= min_confidence
    ]
    answer_text, mode = guarded_generate(generator, question, passages)
    return Answer(
        question=question,
        answer=answer_text,
        passages=passages,
        confidence=confidence,
        refused=False,
        generation_mode=mode,
    )
