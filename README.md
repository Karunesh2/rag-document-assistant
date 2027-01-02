# RAG Document Assistant

[![Tests](https://github.com/Karunesh2/rag-document-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/Karunesh2/rag-document-assistant/actions/workflows/tests.yml)

Document question-answering with **citations, measured evaluation, and a
refusal guardrail**. Ask questions over text, Markdown, and PDF documents;
every answer points at the exact passage it came from — or refuses when the
documents do not contain the answer.

Built by Karunesh (Ragnar), Master of Artificial Intelligence student at RMIT
University, Melbourne (2027 intake).

> **Honest scope**
> - Default answers are **extractive**: quoted passages with citations, no
>   language model, no API key, no cost.
> - Retrieval options are TF-IDF, **LSA embeddings** (truncated SVD learned
>   from the indexed corpus — real local embeddings, but *not* a pretrained
>   transformer / sentence-transformers model), or a hybrid of both.
> - Optional answer generation via a **local Ollama** model exists behind
>   guardrails (cited passages only, citation validation, extractive
>   fallback). It is **off by default** and never calls a paid API.
> - PDFs need extractable text. Scanned/image-only PDFs raise a clear error;
>   OCR is not supported or claimed.
> - Bundled RMIT documents are original summaries of public RMIT pages with
>   source URLs and a checked date — not copied RMIT text, and not a
>   substitute for official RMIT advice.

## What it does

- **Ingestion** — `.txt`, `.md`, and `.pdf` (page by page, so citations look
  like `[handbook.pdf p.2 #1]`).
- **Chunking** — 120-word chunks, 30-word overlap, source + page metadata kept.
- **Retrieval** — `--retriever tfidf | embeddings | hybrid`, cosine ranking.
- **Answering** — cited passages, confidence score, refusal below threshold
  (default 0.10) instead of guessing.
- **Demo UI** — FastAPI serves a demo page at `/` with sample questions
  (including a refusal example), answer, citations, confidence, and mode.
- **Evaluation** — 60 labelled questions (54 answerable + 6 refusal checks)
  across 6 documents, comparing all three retrievers on the same set.

## Quickstart

Requires Python 3.10+.

```bash
git clone https://github.com/Karunesh2/rag-document-assistant.git
cd rag-document-assistant
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Windows one-file test/run: double-click **`Test-RAG-Project.bat`** and follow
**`TEST-IT-YOURSELF.md`**.

### Ask from the CLI

Default documents are `data/sample_docs` + `data/rmit_public`.

```bash
python -m rag_assistant.cli ask "How many credit points is the RMIT Master of Artificial Intelligence?"
python -m rag_assistant.cli ask "Can I use AI to complete an RMIT assessment?" --retriever hybrid
python -m rag_assistant.cli ask "What does the library offer?" --docs path/to/handbook.pdf
python -m rag_assistant.cli ask "What is the best recipe for sourdough bread?"   # refuses
```

### Run the demo / API

```bash
uvicorn rag_assistant.api:app --reload
# Demo UI:  http://127.0.0.1:8000/
# API docs: http://127.0.0.1:8000/docs
```

| Endpoint | Body | Returns |
| --- | --- | --- |
| `GET /` | — | Demo page |
| `GET /health` | — | status, document/chunk counts, retriever |
| `POST /ask` | `{"question": "...", "top_k": 3, "generate": false}` | answer, passages, citations, confidence, refused, generation_mode |
| `POST /ingest` | `{"documents": [{"source": "x.md", "text": "..."}], "replace": false}` | updated index counts and sources |

Configuration (environment variables): `RAG_RETRIEVER=tfidf|embeddings|hybrid`,
`RAG_SAMPLE_DOCS=<dir>`, and optional `RAG_GENERATOR=ollama` with
`RAG_OLLAMA_MODEL` / `RAG_OLLAMA_URL` for guarded local generation.

### Optional local LLM generation (Ollama)

```bash
ollama serve && ollama pull llama3.1   # local only, your machine
python -m rag_assistant.cli ask "How many credit points is the RMIT Master of AI?" --generate
```

The generator only sees passages that cleared the confidence threshold, must
cite them, and its output is validated — missing/foreign citations or a
stopped Ollama server fall back to the extractive answer. Refusal is decided
before generation and cannot be overridden.

## Evaluation (measured)

```bash
python -m rag_assistant.cli evaluate   # compares all retrievers, writes results/evaluation.json
```

Corpus: 4 original sample documents + 2 RMIT public-source summaries
(22 chunks). Labelled set: **54 answerable questions + 6 off-topic refusal
checks**. Measured 2027-01-02, same set and threshold (0.10) for all:

| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR | Citation hit | Refusal rate (answerable) | Refusal accuracy (off-topic) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF (`tfidf-cosine`) | 0.9815 | 1.000 | 1.000 | 0.9907 | 0.9815 | 0.000 | 0.8333 |
| LSA embeddings (`lsa-embeddings`) | 0.9815 | 1.000 | 1.000 | 0.9907 | 1.000 | 0.000 | 0.1667 |
| Hybrid (`hybrid-tfidf-lsa`) | 0.9815 | 1.000 | 1.000 | 0.9907 | 1.000 | 0.000 | 0.1667 |

Honest reading: ranking quality is effectively tied on this small, clean
corpus, and LSA/hybrid cite the expected source slightly more often. But
their dense cosine scores run high even for off-topic questions, so at the
shared 0.10 threshold their refusal accuracy is poor — **TF-IDF remains the
default** because its refusal behaviour is far safer. These numbers validate
the pipeline on a tiny self-labelled corpus; they are not evidence of
real-world performance. A larger, independently labelled corpus is the next
honest step.

## Deployment notes (not deployed)

A `Dockerfile` is included for local/container runs:

```bash
docker build -t rag-document-assistant .
docker run -p 8000:8000 rag-document-assistant
# http://127.0.0.1:8000/
```

The same image/command works on Hugging Face Spaces (Docker SDK, port 8000)
or Render (web service, start command
`uvicorn rag_assistant.api:app --host 0.0.0.0 --port $PORT`). No public
deployment is claimed here; the index is in-memory and rebuilds from the
bundled documents at startup.

## Project structure

```
rag-document-assistant/
├── src/rag_assistant/
│   ├── ingestion.py    # .txt/.md/.pdf (page-level) loading
│   ├── chunking.py     # word chunking with overlap, page metadata
│   ├── retrieval.py    # TF-IDF, LSA embeddings, hybrid
│   ├── answering.py    # cited answers + refusal guardrail
│   ├── generation.py   # optional guarded Ollama generation + fallback
│   ├── evaluation.py   # recall@k, MRR, citation hit, refusal metrics
│   ├── service.py      # RagAssistant facade
│   ├── api.py          # FastAPI demo UI + /health /ask /ingest
│   └── cli.py          # ask / evaluate commands
├── data/
│   ├── sample_docs/    # 4 original sample documents
│   ├── rmit_public/    # 2 original RMIT public-source summaries
│   └── eval_qa.json    # 60 labelled questions (54 + 6 refusal)
├── results/evaluation.json
├── tests/              # pytest suite
├── Test-RAG-Project.bat / TEST-IT-YOURSELF.md
└── Dockerfile
```

## Tests

```bash
python -m pytest -q
```

37 tests covering chunking, ingestion (including generated multi-page PDF
fixtures, textless/scanned PDF error, invalid PDF), TF-IDF/LSA/hybrid
retrieval, cited answering, refusal, guarded generation (citation
validation, fallback, mocked Ollama HTTP, refusal never calls the
generator), evaluation metrics, and the demo/API routes.

## Limitations

- Small, clean, self-labelled corpus — metrics will drop on bigger, messier
  documents. That is expected and useful.
- LSA embeddings are corpus-learned, not pretrained semantic embeddings;
  refusal calibration for dense retrievers needs a bigger corpus.
- No OCR for scanned PDFs; no persistence (in-memory index); single process.
- Confidence threshold is corpus-specific, not a universal constant.
- RMIT summaries can go stale — source URL + checked date are in each file;
  always confirm fees/visa/enrolment decisions on official RMIT pages.

## Roadmap

1. Larger real corpus + independently labelled questions.
2. Pretrained embedding model comparison (sentence-transformers) behind the
   same `Retriever` interface, measured on the same harness.
3. Persistent vector index and per-retriever refusal calibration.
4. Public demo deployment with honest uptime/cost notes.

## License

MIT
