"""Command-line interface.

Examples::

    python -m rag_assistant.cli ask "How many credit points is the RMIT Master of AI?"
    python -m rag_assistant.cli ask "..." --docs data/rmit_public --retriever hybrid
    python -m rag_assistant.cli ask "..." --docs paper.pdf
    python -m rag_assistant.cli evaluate            # compares all retrievers
    python -m rag_assistant.cli evaluate --retriever tfidf
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .evaluation import evaluate, load_qa_set
from .generation import OllamaGenerator
from .retrieval import RETRIEVER_NAMES
from .service import RagAssistant

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DOC_DIRS = [
    REPO_ROOT / "data" / "sample_docs",
    REPO_ROOT / "data" / "rmit_public",
]
DEFAULT_QA = REPO_ROOT / "data" / "eval_qa.json"
DEFAULT_OUTPUT = REPO_ROOT / "results" / "evaluation.json"


def _assistant_from(docs: list[Path], retriever: str, generate: bool = False) -> RagAssistant:
    generator = None
    if generate:
        # Optional local Ollama only; never a paid API. If the server
        # is not running, answering falls back to extractive.
        generator = OllamaGenerator(
            model=os.environ.get("RAG_OLLAMA_MODEL", "llama3.1"),
            base_url=os.environ.get("RAG_OLLAMA_URL", "http://localhost:11434"),
        )
    assistant = RagAssistant(retriever=retriever, generator=generator)
    for doc_path in docs:
        if Path(doc_path).exists():
            assistant.ingest_directory(doc_path)
    return assistant


def cmd_ask(args: argparse.Namespace) -> int:
    assistant = _assistant_from(args.docs, args.retriever, generate=args.generate)
    answer = assistant.ask(args.question, top_k=args.top_k, generate=args.generate)
    print(answer.answer)
    print(
        f"\nconfidence: {answer.confidence:.3f}  refused: {answer.refused}"
        f"  retriever: {assistant.retriever.name}  mode: {answer.generation_mode}"
    )
    return 0


def _print_metrics(label: str, results: dict) -> None:
    m = results["metrics"]
    print(
        f"{label:<22} recall@1={m.get('recall@1')} recall@3={m.get('recall@3')} "
        f"recall@5={m.get('recall@5')} mrr={m.get('mrr')} "
        f"citation_hit={m.get('citation_hit_rate')} "
        f"refusal_rate={m.get('refusal_rate')} "
        f"refusal_accuracy={m.get('refusal_accuracy')}"
    )


def cmd_evaluate(args: argparse.Namespace) -> int:
    qa_set = load_qa_set(args.qa)
    names = list(RETRIEVER_NAMES) if args.retriever == "all" else [args.retriever]
    comparison: dict[str, dict] = {}
    for name in names:
        assistant = _assistant_from(args.docs, name)
        comparison[name] = evaluate(assistant, qa_set)
        _print_metrics(comparison[name]["retriever"], comparison[name])
    primary = comparison[names[0]]
    print(
        f"({primary['num_questions']} questions: "
        f"{primary['num_answerable']} answerable + "
        f"{primary['num_refusal_questions']} refusal checks)"
    )
    if args.output:
        payload = dict(primary)
        payload["comparison"] = {
            name: {
                "retriever": r["retriever"],
                "metrics": r["metrics"],
                "num_questions": r["num_questions"],
                "num_answerable": r["num_answerable"],
                "num_refusal_questions": r["num_refusal_questions"],
            }
            for name, r in comparison.items()
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-assistant",
        description="Document QA with citations (TF-IDF / LSA embeddings / hybrid).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="Ask a question over the indexed documents.")
    ask.add_argument("question")
    ask.add_argument(
        "--docs", type=Path, action="append", default=None,
        help="Directory or single file (.txt/.md/.pdf). Repeatable. "
        "Default: data/sample_docs + data/rmit_public.",
    )
    ask.add_argument("--top-k", type=int, default=3)
    ask.add_argument("--retriever", choices=RETRIEVER_NAMES, default="tfidf")
    ask.add_argument(
        "--generate", action="store_true",
        help="Use optional local Ollama generation (guarded, extractive fallback).",
    )
    ask.set_defaults(func=cmd_ask)

    ev = sub.add_parser("evaluate", help="Run the labelled QA evaluation.")
    ev.add_argument("--docs", type=Path, action="append", default=None)
    ev.add_argument("--qa", type=Path, default=DEFAULT_QA)
    ev.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ev.add_argument(
        "--retriever", choices=[*RETRIEVER_NAMES, "all"], default="all",
        help="Default 'all' compares tfidf vs embeddings vs hybrid.",
    )
    ev.set_defaults(func=cmd_evaluate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if getattr(args, "docs", None) is None:
        args.docs = list(DEFAULT_DOC_DIRS)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
