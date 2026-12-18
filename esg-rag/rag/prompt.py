"""Evidence-grounded prompt construction for ESG question answering."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document

from rag.utils import load_yaml, resolve_path


LOGGER = logging.getLogger(__name__)


class ESGPromptBuilder:
    """Combines a configured system instruction, evidence, and user question."""

    def __init__(self, system_prompt: str) -> None:
        self._system_prompt = system_prompt.strip()

    @classmethod
    def from_config(cls, config_path: str | Path) -> "ESGPromptBuilder":
        """Load the configured QA system prompt."""
        config_file = Path(config_path).resolve()
        config = load_yaml(config_file)
        prompt_path = resolve_path(config_file, config["prompt"]["system_prompt"])
        LOGGER.info("Loading QA system prompt from %s", prompt_path)
        return cls(prompt_path.read_text(encoding="utf-8"))

    def build(self, question: str, documents: Iterable[Document]) -> str:
        """Create the complete text prompt supplied to the language model."""
        if not question.strip():
            raise ValueError("Question cannot be empty")
        evidence = "\n\n".join(_format_document(index, document) for index, document in enumerate(documents, start=1))
        return f"{self._system_prompt}\n\nEvidence:\n{evidence or '(no retrieved evidence)'}\n\nQuestion: {question.strip()}\n\nAnswer:"


def _format_document(index: int, document: Document) -> str:
    metadata = document.metadata
    provenance = ", ".join(
        f"{key}={metadata[key]}" for key in ("company", "report_id", "page", "chunk_id") if key in metadata
    )
    return f"[Evidence {index}: {provenance}]\n{document.page_content}"
