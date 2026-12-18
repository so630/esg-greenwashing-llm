"""Orchestration layer for evidence-grounded ESG question answering."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import logging
from pathlib import Path

from langchain_core.documents import Document

from rag.llm import OllamaGenerator
from rag.prompt import ESGPromptBuilder
from rag.retriever import ReportRetriever
from rag.utils import configure_logging, load_yaml


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class QAResult:
    """The generated answer and the evidence used to produce it."""

    answer: str
    evidence: list[Document]


class ESGQA:
    """Coordinates retrieval, prompt construction, and answer generation."""

    def __init__(self, retriever: ReportRetriever, prompt_builder: ESGPromptBuilder, llm: LlamaGenerator) -> None:
        self._retriever = retriever
        self._prompt_builder = prompt_builder
        self._llm = llm

    @classmethod
    def from_config(cls, config_path: str | Path) -> "ESGQA":
        """Create the complete QA pipeline from a single configuration file."""
        LOGGER.info("Starting ESG QA pipeline")
        return cls(
            retriever=ReportRetriever.from_config(config_path),
            prompt_builder=ESGPromptBuilder.from_config(config_path),
            llm=OllamaGenerator.from_config(config_path),
        )

    def answer(
        self,
        question: str,
        company: str | None = None,
        year: int | None = None,
    ) -> QAResult:
        """Answer one question and return its retrieved evidence."""
        LOGGER.info("Answering question")
        evidence = self._retriever.retrieve(
            question,
            company=company,
            year=year,
        )
        LOGGER.info("Retrieved %d evidence chunks", len(evidence))
        prompt = self._prompt_builder.build(question, evidence)
        print('='*100)
        print(prompt)
        print('='*100)
        answer = self._llm.generate(prompt)
        LOGGER.info("Answer generation complete")
        return QAResult(answer=answer, evidence=evidence)


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer an ESG question using the local RAG pipeline")
    parser.add_argument("question", help="Question to answer")
    parser.add_argument("--config", default="conf/rag.yaml", help="Path to the RAG configuration file")
    parser.add_argument("--company", help="Company name")
    parser.add_argument("--year", type=int, help="Report year")
    args = parser.parse_args()
    configure_logging(str(load_yaml(args.config)["logging"]["level"]))
    result = ESGQA.from_config(args.config).answer(
        args.question,
        company=args.company,
        year=args.year,
    )
    print(result.answer)


if __name__ == "__main__":
    main()
