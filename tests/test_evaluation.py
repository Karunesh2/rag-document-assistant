import pytest

from rag_assistant.evaluation import evaluate, load_qa_set
from tests.conftest import EVAL_QA


def test_evaluation_metrics_are_computed(assistant):
    qa_set = load_qa_set(EVAL_QA)
    results = evaluate(assistant, qa_set)

    assert results["num_questions"] == len(qa_set)
    metrics = results["metrics"]
    for key in ("recall@1", "recall@3", "recall@5", "mrr",
                "citation_hit_rate", "refusal_rate"):
        assert 0.0 <= metrics[key] <= 1.0
    # Recall is non-decreasing in k by construction.
    assert metrics["recall@1"] <= metrics["recall@3"] <= metrics["recall@5"]
    assert len(results["per_question"]) == len(qa_set)


def test_evaluation_on_sample_corpus_is_strong(assistant):
    """Regression guard: the bundled corpus should retrieve well.

    Thresholds are deliberately below the measured values in
    results/evaluation.json so the test catches real breakage,
    not harmless ranking wobble.
    """
    metrics = evaluate(assistant, load_qa_set(EVAL_QA))["metrics"]
    assert metrics["recall@3"] >= 0.85
    assert metrics["citation_hit_rate"] >= 0.85
    assert metrics["refusal_rate"] == 0.0


def test_evaluate_rejects_empty_qa_set(assistant):
    with pytest.raises(ValueError):
        evaluate(assistant, [])
