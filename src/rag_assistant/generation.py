"""Optional guarded answer generation.

Default behaviour stays extractive: quoted passages with citations,
no language model, no API key, no cost.

An optional generator (e.g. a local Ollama model) may rewrite the
answer, but only under guardrails enforced here:

- it receives ONLY the retrieved passages that cleared the
  confidence threshold, each with its citation;
- the prompt forbids facts outside those passages;
- the output is validated: it must cite at least one allowed
  citation and must not cite anything outside the allowed set;
- any failure (server down, bad output, missing citations) falls
  back to the extractive answer. Refusal is decided before
  generation and is never overridden by a generator.

Ollama is optional and NOT enabled by default; nothing here calls a
paid API.
"""

from __future__ import annotations

import json
import re
import urllib.request
from typing import Callable, Protocol, runtime_checkable

from .models import Passage

_CITATION_RE = re.compile(r"\[[^\[\]]+?#\d+\]|\[[^\[\]]+? p\.\d+ #\d+\]")


@runtime_checkable
class AnswerGenerator(Protocol):
    """Anything that can draft an answer from cited passages."""

    name: str

    def generate(self, question: str, passages: list[Passage]) -> str:
        ...


def extractive_text(passages: list[Passage]) -> str:
    return "\n\n".join(f"{p.text} {p.citation}" for p in passages)


class ExtractiveGenerator:
    """No-model fallback: quote the passages verbatim with citations."""

    name = "extractive"

    def generate(self, question: str, passages: list[Passage]) -> str:
        return extractive_text(passages)


def build_prompt(question: str, passages: list[Passage]) -> str:
    blocks = "\n\n".join(f"{p.citation} {p.text}" for p in passages)
    return (
        "Answer the question using ONLY the passages below. "
        "Do not add any fact that is not in the passages. "
        "Cite every claim with its passage citation, exactly as shown. "
        "If the passages do not answer the question, say so.\n\n"
        f"Passages:\n{blocks}\n\nQuestion: {question}\nAnswer:"
    )


class OllamaGenerator:
    """Adapter for a local Ollama server (optional, off by default).

    ``opener`` is injectable so tests can mock the HTTP call; no real
    server is contacted in tests and no paid API is ever used.
    """

    name = "ollama-local"

    def __init__(
        self,
        model: str = "llama3.1",
        base_url: str = "http://localhost:11434",
        timeout: float = 60.0,
        opener: Callable[..., object] | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._opener = opener or urllib.request.urlopen

    def generate(self, question: str, passages: list[Passage]) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "prompt": build_prompt(question, passages),
                "stream": False,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._opener(request, timeout=self.timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
        text = str(data.get("response", "")).strip()
        if not text:
            raise ValueError("Ollama returned an empty response.")
        return text


def validate_generated(text: str, passages: list[Passage]) -> bool:
    """True only if text cites allowed passages and nothing else."""
    allowed = {p.citation for p in passages}
    cited = set(_CITATION_RE.findall(text))
    return bool(cited) and cited <= allowed


def guarded_generate(
    generator: AnswerGenerator | None,
    question: str,
    passages: list[Passage],
) -> tuple[str, str]:
    """Return (answer_text, generation_mode), falling back safely."""
    if generator is None or isinstance(generator, ExtractiveGenerator):
        return extractive_text(passages), "extractive"
    try:
        text = generator.generate(question, passages).strip()
    except Exception:
        return extractive_text(passages), "extractive-fallback"
    if not text or not validate_generated(text, passages):
        return extractive_text(passages), "extractive-fallback"
    # Always append the full source list so citations are preserved
    # even if the model cited only some passages inline.
    sources = " ".join(p.citation for p in passages)
    return f"{text}\n\nSources: {sources}", generator.name
