"""Extractive answering.

Answers are assembled by quoting retrieved passages verbatim, each
followed by its ``[source#chunk]`` citation. There is no language
model in this path and no generated text: if it is in the answer, it
is in a source document, and the citation says where.

When the best retrieval score is below ``min_confidence`` the system
refuses rather than dressing up a weak match as an answer. That
refusal behaviour is the guardrail a future LLM generation step
should keep: generate only from passages that clear the threshold,
and cite them.
"""

from __future__ import annotations

from .models import Answer, Passage
from .retrieval import Retriever

# Cosine similarity below this is treated as "no real evidence".
# Tuned against the bundled sample corpus: on-topic questions score
# well above it, off-topic questions score at or near zero.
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
) -> Answer:
    """Answer ``question`` extractively from ``retriever``'s index."""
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
        )
        for result in results
        if result.score >= min_confidence
    ]
    answer_text = "\n\n".join(
        f"{passage.text} {passage.citation}" for passage in passages
    )
    return Answer(
        question=question,
        answer=answer_text,
        passages=passages,
        confidence=confidence,
        refused=False,
    )
