from pathlib import Path

import pytest

from rag_assistant import RagAssistant

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DOCS = REPO_ROOT / "data" / "sample_docs"
RMIT_DOCS = REPO_ROOT / "data" / "rmit_public"
EVAL_QA = REPO_ROOT / "data" / "eval_qa.json"


@pytest.fixture()
def assistant() -> RagAssistant:
    """Assistant indexed over sample docs + RMIT public summaries."""
    rag = RagAssistant()
    rag.ingest_directory(SAMPLE_DOCS)
    rag.ingest_directory(RMIT_DOCS)
    return rag
