"""RAG document assistant: retrieval baseline with cited, extractive answers.

Honest scope: this package retrieves passages with TF-IDF and quotes
them with citations. It does not generate text with a language model.
The retriever interface is the seam where embeddings, and later an
LLM generation step over retrieved passages, would slot in.
"""

from .answering import answer_question
from .chunking import chunk_document, chunk_documents
from .evaluation import evaluate, load_qa_set
from .ingestion import documents_from_texts, load_documents
from .models import Answer, Chunk, Document, Passage, RetrievedChunk
from .retrieval import Retriever, TfidfRetriever
from .service import RagAssistant

__all__ = [
    "Answer",
    "Chunk",
    "Document",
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
    "load_qa_set",
]

__version__ = "0.1.0"
