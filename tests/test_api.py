from fastapi.testclient import TestClient

from rag_assistant import RagAssistant
from rag_assistant.api import create_app
from tests.conftest import SAMPLE_DOCS


def make_client() -> TestClient:
    assistant = RagAssistant()
    assistant.ingest_directory(SAMPLE_DOCS)
    return TestClient(create_app(assistant))


def test_health():
    response = make_client().get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["documents"] == 4
    assert body["chunks"] > 0
    assert body["retriever"] == "tfidf-cosine"


def test_ask_returns_cited_passages():
    response = make_client().post(
        "/ask",
        json={"question": "What is data leakage in model evaluation?", "top_k": 3},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is False
    assert body["citations"]
    assert body["passages"][0]["source"] == "ml_evaluation.md"
    assert body["confidence"] > 0


def test_ask_refuses_off_topic_question():
    response = make_client().post(
        "/ask", json={"question": "Who won the football match last night?"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is True
    assert body["passages"] == []


def test_ingest_then_ask_new_document():
    client = make_client()
    response = client.post(
        "/ingest",
        json={
            "documents": [
                {
                    "source": "astronomy.md",
                    "text": "Telescopes collect light from distant stars and "
                    "galaxies, letting astronomers measure spectra and "
                    "estimate how fast the universe is expanding.",
                }
            ]
        },
    )
    assert response.status_code == 200
    assert response.json()["documents_indexed"] == 5

    answer = client.post(
        "/ask", json={"question": "How do telescopes help astronomers study galaxies?"}
    ).json()
    assert answer["refused"] is False
    assert answer["passages"][0]["source"] == "astronomy.md"


def test_ask_validation_error_on_empty_question():
    response = make_client().post("/ask", json={"question": ""})
    assert response.status_code == 422
