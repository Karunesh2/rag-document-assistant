from rag_assistant import RagAssistant


def test_retrieval_finds_the_right_document(assistant):
    results = assistant.search(
        "Which accelerometer features describe a fall pattern?", top_k=3
    )
    assert results
    assert results[0].chunk.source == "fall_detection.md"
    assert 0.0 < results[0].score <= 1.0


def test_retrieval_scores_are_sorted_descending(assistant):
    results = assistant.search("chunking overlap citations retrieval", top_k=5)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_answer_contains_citations(assistant):
    answer = assistant.ask("Why should chunks overlap in a RAG system?")
    assert not answer.refused
    assert answer.passages
    assert answer.citations
    for passage in answer.passages:
        assert passage.citation == f"[{passage.source}#{passage.chunk_index}]"
        assert passage.citation in answer.answer
        # Extractive guarantee: quoted text comes from a source chunk.
        assert passage.text in answer.answer
    assert answer.confidence == answer.passages[0].score


def test_low_confidence_question_is_refused(assistant):
    answer = assistant.ask("What is the best recipe for sourdough bread?")
    assert answer.refused
    assert answer.passages == []
    assert "Insufficient evidence" in answer.answer


def test_empty_index_refuses():
    answer = RagAssistant().ask("Anything at all?")
    assert answer.refused
    assert answer.confidence == 0.0


def test_ingest_texts_then_ask():
    rag = RagAssistant()
    chunks = rag.ingest_texts(
        [
            {
                "source": "gardening.md",
                "text": "Tomatoes need full sun, regular watering, and "
                "support stakes as the vines grow tall through summer.",
            }
        ]
    )
    assert chunks >= 1
    answer = rag.ask("How much sun and watering do tomatoes need?")
    assert not answer.refused
    assert answer.citations[0].startswith("[gardening.md#")


def test_reingesting_a_source_replaces_it():
    rag = RagAssistant()
    rag.ingest_texts([{"source": "a.md", "text": "apples oranges bananas fruit"}])
    rag.ingest_texts([{"source": "a.md", "text": "quantum photons electrons physics"}])
    assert len(rag.documents) == 1
    assert "quantum" in rag.documents[0].text
