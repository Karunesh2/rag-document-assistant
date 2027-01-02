"""FastAPI application + demo page.

Run with::

    uvicorn rag_assistant.api:app --reload
    # demo:  http://127.0.0.1:8000/
    # docs:  http://127.0.0.1:8000/docs

Endpoints:
    GET  /        — demo UI (ask, see answer/citations/confidence/refusal)
    GET  /health  — status plus index size and retriever
    POST /ask     — {"question": ..., "top_k": 3, "generate": false}
    POST /ingest  — {"documents": [{"source": ..., "text": ...}], "replace": false}

Default index: ``data/sample_docs`` + ``data/rmit_public``
(override with ``RAG_SAMPLE_DOCS`` = one directory).
Retriever: ``RAG_RETRIEVER`` = tfidf | embeddings | hybrid.
Optional local generation: ``RAG_GENERATOR=ollama`` (off by default;
extractive fallback if Ollama is not running; never a paid API).
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .generation import OllamaGenerator
from .service import RagAssistant

REPO_ROOT = Path(__file__).resolve().parents[2]


def build_default_assistant() -> RagAssistant:
    generator = None
    if os.environ.get("RAG_GENERATOR", "").lower() == "ollama":
        generator = OllamaGenerator(
            model=os.environ.get("RAG_OLLAMA_MODEL", "llama3.1"),
            base_url=os.environ.get("RAG_OLLAMA_URL", "http://localhost:11434"),
        )
    assistant = RagAssistant(
        retriever=os.environ.get("RAG_RETRIEVER", "tfidf"),
        generator=generator,
    )
    override = os.environ.get("RAG_SAMPLE_DOCS")
    doc_dirs = (
        [Path(override)]
        if override
        else [REPO_ROOT / "data" / "sample_docs", REPO_ROOT / "data" / "rmit_public"]
    )
    for doc_dir in doc_dirs:
        if doc_dir.exists():
            assistant.ingest_directory(doc_dir)
    return assistant


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=20)
    generate: bool = False


class PassageOut(BaseModel):
    text: str
    source: str
    chunk_index: int
    page: int | None = None
    citation: str
    score: float


class AskResponse(BaseModel):
    question: str
    answer: str
    passages: list[PassageOut]
    citations: list[str]
    confidence: float
    refused: bool
    generation_mode: str
    retriever: str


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


DEMO_HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RAG Document Assistant — Demo</title>
<style>
body{font-family:system-ui,sans-serif;max-width:820px;margin:2rem auto;padding:0 1rem;line-height:1.5}
h1{font-size:1.5rem} .sub{color:#555}
button{margin:.25rem;padding:.45rem .8rem;border:1px solid #888;border-radius:999px;background:#f4f4f4;cursor:pointer}
button:hover{background:#e8e8e8}
#q{width:100%;padding:.7rem;font-size:1rem;box-sizing:border-box}
#ask{background:#14532d;color:#fff;border-color:#14532d;font-weight:600}
.card{border:1px solid #ccc;border-radius:12px;padding:1rem;margin-top:1rem;white-space:pre-wrap}
.meta{color:#444;font-size:.92rem} .refused{border-color:#b91c1c;background:#fef2f2}
.cite{font-weight:600}
</style></head><body>
<h1>RAG Document Assistant</h1>
<p class="sub">Answers come only from the indexed documents (sample docs +
RMIT public summaries), with citations. If the documents do not contain
the answer, it refuses instead of guessing. Retriever: <span id="retriever">…</span></p>
<div id="samples"></div>
<p><input id="q" placeholder="Ask a question about the documents…"></p>
<p><button id="ask">Ask</button>
<label><input type="checkbox" id="gen"> Use local LLM if configured (guarded)</label></p>
<div id="out"></div>
<script>
const samples=[
 "How many credit points is the RMIT Master of Artificial Intelligence?",
 "Can I use AI to complete an RMIT assessment?",
 "What subjects are in Year One of the RMIT Master of AI?",
 "What is data leakage in model evaluation?",
 "Why should chunks overlap in a RAG system?",
 "What is the best recipe for sourdough bread?"];
const box=document.getElementById('samples');
samples.forEach(s=>{const b=document.createElement('button');b.textContent=s;
 b.onclick=()=>{document.getElementById('q').value=s;ask();};box.appendChild(b);});
fetch('/health').then(r=>r.json()).then(h=>{
 document.getElementById('retriever').textContent=h.retriever+
 ' · '+h.documents+' documents · '+h.chunks+' chunks';});
async function ask(){
 const q=document.getElementById('q').value.trim(); if(!q) return;
 const out=document.getElementById('out');
 out.innerHTML='<div class="card">Searching documents…</div>';
 const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({question:q,top_k:3,generate:document.getElementById('gen').checked})});
 const d=await r.json();
 const cites=d.citations.map(c=>'<span class="cite">'+c+'</span>').join(' ');
 out.innerHTML='<div class="card'+(d.refused?' refused':'')+'">'+
  '<div class="meta">Confidence: '+d.confidence+' · Refused: '+d.refused+
  ' · Mode: '+d.generation_mode+' · Retriever: '+d.retriever+'</div>'+
  '<p>'+d.answer.replace(/</g,'&lt;')+'</p>'+
  (cites?'<div class="meta">Citations: '+cites+'</div>':'')+'</div>';
}
document.getElementById('ask').onclick=ask;
document.getElementById('q').addEventListener('keydown',e=>{if(e.key==='Enter')ask();});
</script></body></html>"""


def create_app(assistant: RagAssistant | None = None) -> FastAPI:
    """Build the app around ``assistant`` (injectable for tests)."""
    app = FastAPI(
        title="RAG Document Assistant",
        description=(
            "Document QA with citations and refusal. TF-IDF / LSA "
            "embeddings / hybrid retrieval; extractive by default, "
            "optional guarded local-LLM generation."
        ),
        version="0.2.0",
    )
    app.state.assistant = assistant or build_default_assistant()

    @app.get("/", response_class=HTMLResponse)
    def demo() -> str:
        return DEMO_HTML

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
            answer = current.ask(
                request.question, top_k=request.top_k, generate=request.generate
            )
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
                    page=p.page,
                    citation=p.citation,
                    score=round(p.score, 4),
                )
                for p in answer.passages
            ],
            citations=answer.citations,
            confidence=round(answer.confidence, 4),
            refused=answer.refused,
            generation_mode=answer.generation_mode,
            retriever=getattr(
                current.retriever, "name", type(current.retriever).__name__
            ),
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
