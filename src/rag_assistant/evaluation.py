"""Evaluation harness over a labelled QA set.

Answerable items: ``{"question": ..., "expected_sources": [...]}``.
Refusal items: ``{"question": ..., "expect_refusal": true}`` —
off-topic questions the system must refuse.

Metrics over answerable questions are source-level: recall@k, MRR,
citation hit rate, and refusal rate (lower is better there).
``refusal_accuracy`` is measured over the refusal items (higher is
better). All numbers are measured by running the system; nothing is
tuned to the labels.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .service import RagAssistant

DEFAULT_KS = (1, 3, 5)


def load_qa_set(path: str | Path) -> list[dict[str, Any]]:
    """Load and validate a labelled QA set from JSON."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("QA set must be a non-empty JSON list.")
    for item in data:
        if not item.get("question"):
            raise ValueError("Each QA item needs a 'question'.")
        if not item.get("expected_sources") and not item.get("expect_refusal"):
            raise ValueError(
                "Each QA item needs 'expected_sources' or 'expect_refusal': true."
            )
    return data


def evaluate(
    assistant: RagAssistant,
    qa_set: list[dict[str, Any]],
    ks: tuple[int, ...] = DEFAULT_KS,
) -> dict[str, Any]:
    """Run ``qa_set`` against ``assistant`` and return measured metrics."""
    if not qa_set:
        raise ValueError("qa_set must not be empty.")
    max_k = max(ks)
    answerable = [i for i in qa_set if not i.get("expect_refusal")]
    refusal_items = [i for i in qa_set if i.get("expect_refusal")]

    recall_hits = {k: 0 for k in ks}
    reciprocal_ranks: list[float] = []
    citation_hits = 0
    refusals = 0
    per_question: list[dict[str, Any]] = []

    for item in answerable:
        question = item["question"]
        expected = set(item["expected_sources"])
        results = assistant.search(question, top_k=max_k)
        ranked_sources = [r.chunk.source for r in results]
        first_hit_rank = next(
            (i + 1 for i, s in enumerate(ranked_sources) if s in expected), None
        )
        for k in ks:
            if first_hit_rank is not None and first_hit_rank <= k:
                recall_hits[k] += 1
        reciprocal_ranks.append(1.0 / first_hit_rank if first_hit_rank else 0.0)

        answer = assistant.ask(question, top_k=3)
        cited_sources = {p.source for p in answer.passages}
        citation_hit = bool(cited_sources & expected) and not answer.refused
        citation_hits += int(citation_hit)
        refusals += int(answer.refused)
        per_question.append(
            {
                "question": question,
                "expected_sources": sorted(expected),
                "ranked_sources": ranked_sources,
                "first_hit_rank": first_hit_rank,
                "citation_hit": citation_hit,
                "refused": answer.refused,
                "confidence": round(answer.confidence, 4),
            }
        )

    correct_refusals = 0
    for item in refusal_items:
        answer = assistant.ask(item["question"], top_k=3)
        correct_refusals += int(answer.refused)
        per_question.append(
            {
                "question": item["question"],
                "expect_refusal": True,
                "refused": answer.refused,
                "confidence": round(answer.confidence, 4),
            }
        )

    n = len(answerable)
    metrics: dict[str, float] = {}
    if n:
        metrics.update(
            {
                **{f"recall@{k}": round(recall_hits[k] / n, 4) for k in ks},
                "mrr": round(sum(reciprocal_ranks) / n, 4),
                "citation_hit_rate": round(citation_hits / n, 4),
                "refusal_rate": round(refusals / n, 4),
            }
        )
    if refusal_items:
        metrics["refusal_accuracy"] = round(
            correct_refusals / len(refusal_items), 4
        )

    return {
        "num_questions": len(qa_set),
        "num_answerable": n,
        "num_refusal_questions": len(refusal_items),
        "retriever": getattr(
            assistant.retriever, "name", type(assistant.retriever).__name__
        ),
        "chunk_size_words": assistant.chunk_size,
        "overlap_words": assistant.overlap,
        "min_confidence": assistant.min_confidence,
        "metrics": metrics,
        "per_question": per_question,
    }
