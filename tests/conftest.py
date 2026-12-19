from pathlib import Path

import pytest

from rag_assistant import RagAssistant

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DOCS = REPO_ROOT / "data" / "sample_docs"
EVAL_QA = REPO_ROOT / "data" / "eval_qa.json"


@pytest.fixture()
def assistant() -> RagAssistant:
    """Assistant indexed over the bundled sample documents."""
    rag = RagAssistant()
    rag.ingest_directory(SAMPLE_DOCS)
    return rag
