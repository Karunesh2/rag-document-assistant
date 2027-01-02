import pytest

from rag_assistant.ingestion import documents_from_texts, load_documents


def test_load_documents_reads_txt_and_md_only(tmp_path):
    (tmp_path / "a.md").write_text("# Alpha\ncontent", encoding="utf-8")
    (tmp_path / "b.txt").write_text("bravo content", encoding="utf-8")
    (tmp_path / "c.docx").write_text("not supported", encoding="utf-8")
    (tmp_path / "empty.md").write_text("   ", encoding="utf-8")

    docs = load_documents(tmp_path)
    assert [d.source for d in docs] == ["a.md", "b.txt"]


def test_load_documents_missing_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "nope")


def test_documents_from_texts_validates_input():
    docs = documents_from_texts([{"source": "x.md", "text": "hello world"}])
    assert docs[0].source == "x.md"

    with pytest.raises(ValueError):
        documents_from_texts([{"source": "", "text": "hello"}])
    with pytest.raises(ValueError):
        documents_from_texts([{"source": "x.md", "text": "  "}])
    with pytest.raises(ValueError):
        documents_from_texts([])
