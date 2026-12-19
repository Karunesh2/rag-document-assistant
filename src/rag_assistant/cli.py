"""Command-line interface.

Examples::

    python -m rag_assistant.cli ask "Why do chunks overlap?"
    python -m rag_assistant.cli ask "..." --docs path/to/docs --top-k 5
    python -m rag_assistant.cli evaluate
    python -m rag_assistant.cli evaluate --output results/evaluation.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .evaluation import evaluate, load_qa_set
from .service import RagAssistant

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DOCS = REPO_ROOT / "data" / "sample_docs"
DEFAULT_QA = REPO_ROOT / "data" / "eval_qa.json"
DEFAULT_OUTPUT = REPO_ROOT / "results" / "evaluation.json"


def _assistant_from(docs: Path) -> RagAssistant:
    assistant = RagAssistant()
    assistant.ingest_directory(docs)
    return assistant


def cmd_ask(args: argparse.Namespace) -> int:
    assistant = _assistant_from(args.docs)
    answer = assistant.ask(args.question, top_k=args.top_k)
    print(answer.answer)
    print(f"\nconfidence: {answer.confidence:.3f}  refused: {answer.refused}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    assistant = _assistant_from(args.docs)
    results = evaluate(assistant, load_qa_set(args.qa))
    print(json.dumps(results["metrics"], indent=2))
    print(
        f"({results['num_questions']} questions, "
        f"retriever={results['retriever']})"
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-assistant",
        description="Extractive document QA with citations (TF-IDF baseline).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="Ask a question over the indexed documents.")
    ask.add_argument("question")
    ask.add_argument("--docs", type=Path, default=DEFAULT_DOCS)
    ask.add_argument("--top-k", type=int, default=3)
    ask.set_defaults(func=cmd_ask)

    ev = sub.add_parser("evaluate", help="Run the labelled QA evaluation.")
    ev.add_argument("--docs", type=Path, default=DEFAULT_DOCS)
    ev.add_argument("--qa", type=Path, default=DEFAULT_QA)
    ev.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ev.set_defaults(func=cmd_evaluate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
