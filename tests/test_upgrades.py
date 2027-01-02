"""Tests for PDF ingestion, LSA/hybrid retrieval, guarded generation,
demo route, and refusal evaluation."""

import io
import json

import pytest
from fastapi.testclient import TestClient

from rag_assistant import RagAssistant
from rag_assistant.api import create_app
from rag_assistant.evaluation import evaluate, load_qa_set
from rag_assistant.generation import OllamaGenerator, guarded_generate
from rag_assistant.ingestion import load_documents, load_pdf
from rag_assistant.models import Passage
from tests.conftest import EVAL_QA, RMIT_DOCS, SAMPLE_DOCS


def make_pdf(pages: list[str]) -> bytes:
    """Build a minimal multi-page text PDF (no external fixture file)."""
    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)  # 1-based object number

    font_id = 3 + 2 * len(pages)
    page_ids = []
    content_ids = []
    for i, text in enumerate(pages):
        escaped = text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
        stream = f"BT /F1 14 Tf 72 720 Td ({escaped}) Tj ET".encode()
        content_ids.append(4 + 2 * i)
        page_ids.append(3 + 2 * i)
        objects.append(b"")  # placeholder, filled below
        objects.append(
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n"
            + stream + b"\nendstream"
        )
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    header = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode(),
    ]
    all_objects = header + objects + [
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    ]
    for i, pid in enumerate(page_ids):
        all_objects[pid - 1] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {content_ids[i]} 0 R "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> >>"
        ).encode()

    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for num, body in enumerate(all_objects, start=1):
        offsets.append(out.tell())
        out.write(f"{num} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(all_objects) + 1}\n".encode())
    out.write(b"0000000000 65535 f \n")
    for off in offsets:
        out.write(f"{off:010d} 00000 n \n".encode())
    out.write(
        f"trailer\n<< /Size {len(all_objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n".encode()
    )
    return out.getvalue()


@pytest.fixture()
def pdf_path(tmp_path):
    path = tmp_path / "handbook.pdf"
    path.write_bytes(
        make_pdf(
            [
                "Orientation week helps new students find classrooms and support services on campus.",
                "The library offers study rooms research help and referencing workshops for students.",
            ]
        )
    )
    return path


def test_pdf_ingested_page_by_page_with_page_citations(pdf_path):
    docs = load_pdf(pdf_path)
    assert [d.page for d in docs] == [1, 2]
    rag = RagAssistant()
    rag.ingest_directory(pdf_path)
    answer = rag.ask("What does the library offer study rooms research help?")
    assert not answer.refused
    assert answer.passages[0].page == 2
    assert "handbook.pdf p.2" in answer.citations[0]
    assert answer.citations[0] in answer.answer


def test_textless_pdf_raises_honest_error(tmp_path):
    from pypdf import PdfWriter

    path = tmp_path / "scanned.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    with path.open("wb") as fh:
        writer.write(fh)
    with pytest.raises(ValueError, match="no extractable text"):
        load_documents(path)


def test_invalid_pdf_raises(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_text("this is not a pdf", encoding="utf-8")
    with pytest.raises(ValueError, match="Could not read PDF"):
        load_pdf(path)


@pytest.mark.parametrize(
    "retriever,expected_name",
    [("embeddings", "lsa-embeddings"), ("hybrid", "hybrid-tfidf-lsa")],
)
def test_embedding_and_hybrid_retrievers_answer_with_citations(
    retriever, expected_name
):
    rag = RagAssistant(retriever=retriever)
    assert rag.retriever.name == expected_name
    rag.ingest_directory(SAMPLE_DOCS)
    rag.ingest_directory(RMIT_DOCS)
    answer = rag.ask("How many credit points is the RMIT Master of Artificial Intelligence?")
    assert not answer.refused
    assert answer.passages[0].source == "rmit_master_ai_structure.md"
    assert answer.citations


def test_unknown_retriever_rejected():
    with pytest.raises(ValueError, match="Unknown retriever"):
        RagAssistant(retriever="magic")


class FakeGenerator:
    name = "fake-local"

    def __init__(self, text):
        self.text = text
        self.called = False

    def generate(self, question, passages):
        self.called = True
        return self.text


def _passages():
    return [
        Passage(
            text="The program requires 192 credit points.",
            source="rmit_master_ai_structure.md",
            chunk_index=0,
            score=0.42,
        )
    ]


def test_guarded_generation_accepts_cited_output():
    gen = FakeGenerator("It requires 192 credit points [rmit_master_ai_structure.md#0].")
    text, mode = guarded_generate(gen, "How many?", _passages())
    assert mode == "fake-local"
    assert "Sources:" in text and "[rmit_master_ai_structure.md#0]" in text


def test_guarded_generation_falls_back_without_citations():
    gen = FakeGenerator("Trust me, it is 999 credit points.")
    text, mode = guarded_generate(gen, "How many?", _passages())
    assert mode == "extractive-fallback"
    assert "192 credit points" in text and "999" not in text


def test_guarded_generation_falls_back_on_foreign_citation():
    gen = FakeGenerator("Answer [made_up.md#9].")
    _, mode = guarded_generate(gen, "How many?", _passages())
    assert mode == "extractive-fallback"


def test_refusal_never_calls_generator():
    gen = FakeGenerator("anything [x.md#0]")
    rag = RagAssistant(generator=gen)
    rag.ingest_directory(SAMPLE_DOCS)
    answer = rag.ask("What is the best sourdough bread recipe?", generate=True)
    assert answer.refused
    assert gen.called is False


def test_ollama_adapter_with_mocked_http():
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return json.dumps(
                {"response": "192 credit points [rmit_master_ai_structure.md#0]."}
            ).encode()

    def fake_opener(request, timeout=None):
        captured["url"] = request.full_url
        captured["payload"] = json.loads(request.data.decode())
        return FakeResponse()

    gen = OllamaGenerator(model="test-model", opener=fake_opener)
    text, mode = guarded_generate(gen, "How many?", _passages())
    assert mode == "ollama-local"
    assert captured["url"].endswith("/api/generate")
    assert captured["payload"]["model"] == "test-model"
    assert "ONLY the passages" in captured["payload"]["prompt"]
    assert "192" in text


def test_demo_page_and_ask_route():
    rag = RagAssistant()
    rag.ingest_directory(SAMPLE_DOCS)
    rag.ingest_directory(RMIT_DOCS)
    client = TestClient(create_app(rag))
    page = client.get("/")
    assert page.status_code == 200
    assert "RAG Document Assistant" in page.text
    assert "sourdough" in page.text  # refusal sample question button
    body = client.post(
        "/ask",
        json={"question": "How many credit points is the RMIT Master of Artificial Intelligence?"},
    ).json()
    assert body["refused"] is False
    assert body["generation_mode"] == "extractive"
    assert body["citations"]


def test_evaluation_set_size_and_refusal_accuracy(assistant):
    qa_set = load_qa_set(EVAL_QA)
    assert len(qa_set) >= 50
    results = evaluate(assistant, qa_set)
    assert results["num_answerable"] >= 50
    assert results["num_refusal_questions"] >= 5
    assert results["metrics"]["refusal_accuracy"] >= 0.8
