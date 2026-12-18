"""Cross-encoder reranking of retrieved report chunks."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder


LOGGER = logging.getLogger(__name__)


class DocumentReranker:
    """Scores query-document pairs and retains the strongest evidence chunks."""

    def __init__(self, model: CrossEncoder, batch_size: int) -> None:
        self._model = model
        self._batch_size = batch_size

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "DocumentReranker":
        """Load the configured cross-encoder model."""
        LOGGER.info("Loading reranker model: %s", config["model"])
        model = CrossEncoder(str(config["model"]), device=str(config["device"]))
        return cls(model=model, batch_size=int(config["batch_size"]))

    def rerank(self, question: str, documents: list[Document], top_k: int) -> list[Document]:
        """Return the ``top_k`` documents with the highest cross-encoder scores."""
        if not documents:
            return []
        scores = self._model.predict(
            [(question, document.page_content) for document in documents],
            batch_size=self._batch_size,
            show_progress_bar=False,
        )
        ranked = sorted(zip(documents, scores, strict=True), key=lambda item: float(item[1]), reverse=True)
        return [document for document, _ in ranked[:top_k]]
