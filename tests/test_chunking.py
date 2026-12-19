import pytest

from rag_assistant.chunking import chunk_document, chunk_documents
from rag_assistant.models import Document


def test_chunking_preserves_source_and_index():
    doc = Document(source="notes.md", text=" ".join(f"w{i}" for i in range(50)))
    chunks = chunk_document(doc, chunk_size=20, overlap=5)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(c.source == "notes.md" for c in chunks)
    assert chunks[0].citation == "[notes.md#0]"


def test_chunking_overlap_shares_words():
    doc = Document(source="a.txt", text=" ".join(f"w{i}" for i in range(30)))
    chunks = chunk_document(doc, chunk_size=10, overlap=4)
    first = chunks[0].text.split()
    second = chunks[1].text.split()
    assert first[-4:] == second[:4]


def test_short_document_is_one_chunk():
    chunks = chunk_document(Document("a.txt", "only a few words"))
    assert len(chunks) == 1
    assert chunks[0].text == "only a few words"


def test_empty_document_yields_no_chunks():
    assert chunk_document(Document("a.txt", "   ")) == []


def test_invalid_overlap_rejected():
    with pytest.raises(ValueError):
        chunk_document(Document("a.txt", "some text here"), chunk_size=10, overlap=10)


def test_chunk_documents_keeps_sources_separate():
    docs = [
        Document("one.md", "alpha " * 40),
        Document("two.md", "beta " * 40),
    ]
    chunks = chunk_documents(docs, chunk_size=20, overlap=5)
    assert {c.source for c in chunks} == {"one.md", "two.md"}
    # Chunk indices restart per document.
    assert [c.chunk_index for c in chunks if c.source == "two.md"][0] == 0
