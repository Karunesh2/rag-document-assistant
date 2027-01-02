"""RAG document assistant: cited document QA, honest scope.

Retrieval: TF-IDF baseline, LSA embeddings, or hybrid — all local,
no model download, no API key. Answers are extractive by default;
an optional guarded local-LLM layer (Ollama) can rewrite answers
only from cited passages, with extractive fallback. PDFs are
ingested page by page with page citations.
"""

from .answering import answer_question
from .chunking import chunk_document, chunk_documents
from .evaluation import evaluate, load_qa_set
from .generation import ExtractiveGenerator, OllamaGenerator
from .ingestion import documents_from_texts, load_documents, load_pdf
from .models import Answer, Chunk, Document, Passage, RetrievedChunk
from .retrieval import (
    HybridRetriever,
    LsaEmbeddingRetriever,
    Retriever,
    TfidfRetriever,
    make_retriever,
)
from .service import RagAssistant

__all__ = [
    "Answer",
    "Chunk",
    "Document",
    "ExtractiveGenerator",
    "HybridRetriever",
    "LsaEmbeddingRetriever",
    "OllamaGenerator",
    "Passage",
    "RagAssistant",
    "RetrievedChunk",
    "Retriever",
    "TfidfRetriever",
    "answer_question",
    "chunk_document",
    "chunk_documents",
    "documents_from_texts",
    "evaluate",
    "load_documents",
    "load_pdf",
    "load_qa_set",
    "make_retriever",
]

__version__ = "0.2.0"
