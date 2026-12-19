"""FastAPI application.

Run with::

    uvicorn rag_assistant.api:app --reload

Endpoints:
    GET  /health  — status plus index size
    POST /ask     — {"question": ..., "top_k": 3}
    POST /ingest  — {"documents": [{"source": ..., "text": ...}], "replace": false}

By default the index is built from ``data/sample_docs`` in the repo
root (override with the ``RAG_SAMPLE_DOCS`` environment variable).
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .service import RagAssistant


def _default_sample_dir() -> Path:
    override = os.environ.get("RAG_SAMPLE_DOCS")
    if override:
        return Path(override)
    # src/rag_assistant/api.py -> repo root is three levels up.
    return Path(__file__).resolve().parents[2] / "data" / "sample_docs"


def build_default_assistant() -> RagAssistant:
    assistant = RagAssistant()
    sample_dir = _default_sample_dir()
    if sample_dir.is_dir():
        assistant.ingest_directory(sample_dir)
    return assistant


# -- request / response schemas ---------------------------------------


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=20)


class PassageOut(BaseModel):
    text: str
    source: str
    chunk_index: int
    citation: str
    score: float


class AskResponse(BaseModel):
    question: str
    answer: str
    passages: list[PassageOut]
    citations: list[str]
    confidence: float
    refused: bool


class DocumentIn(BaseModel):
    source: str = Field(min_length=1)
    text: str = Field(min_length=1)


class IngestRequest(BaseModel):
    documents: list[DocumentIn] = Field(min_length=1)
    replace: bool = False


class IngestResponse(BaseModel):
    documents_indexed: int
    chunks_indexed: int
    sources: list[str]


class HealthResponse(BaseModel):
    status: str
    documents: int
    chunks: int
    retriever: str


# -- app ---------------------------------------------------------------


def create_app(assistant: RagAssistant | None = None) -> FastAPI:
    """Build the app around ``assistant`` (injectable for tests)."""
    app = FastAPI(
        title="RAG Document Assistant",
        description=(
            "Extractive document QA with citations. Retrieval baseline "
            "(TF-IDF); no LLM generation."
        ),
        version="0.1.0",
    )
    app.state.assistant = assistant or build_default_assistant()

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        current: RagAssistant = app.state.assistant
        return HealthResponse(
            status="ok",
            documents=len(current.documents),
            chunks=current.chunk_count,
            retriever=getattr(
                current.retriever, "name", type(current.retriever).__name__
            ),
        )

    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        current: RagAssistant = app.state.assistant
        try:
            answer = current.ask(request.question, top_k=request.top_k)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return AskResponse(
            question=answer.question,
            answer=answer.answer,
            passages=[
                PassageOut(
                    text=p.text,
                    source=p.source,
                    chunk_index=p.chunk_index,
                    citation=p.citation,
                    score=round(p.score, 4),
                )
                for p in answer.passages
            ],
            citations=answer.citations,
            confidence=round(answer.confidence, 4),
            refused=answer.refused,
        )

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(request: IngestRequest) -> IngestResponse:
        current: RagAssistant = app.state.assistant
        try:
            chunks = current.ingest_texts(
                [doc.model_dump() for doc in request.documents],
                replace=request.replace,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return IngestResponse(
            documents_indexed=len(current.documents),
            chunks_indexed=chunks,
            sources=[doc.source for doc in current.documents],
        )

    return app


app = create_app()
