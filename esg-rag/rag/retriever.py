"""FAISS-backed retrieval for ESG report chunks."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from rag.reranker import DocumentReranker
from rag.utils import load_yaml, read_json, resolve_path

from itertools import zip_longest
from collections import defaultdict

LOGGER = logging.getLogger(__name__)


class ReportRetriever:
    """Routes a query to relevant report stores before retrieving evidence."""

    def __init__(
        self,
        router_store: FAISS,
        store_paths: dict[str, Path],
        store_entries: list[dict[str, Any]],
        embeddings: HuggingFaceEmbeddings,
        retriever_config: dict[str, Any],
        reranker: DocumentReranker | None,
    ) -> None:
        self._router_store = router_store
        self._store_paths = store_paths
        self._store_entries = store_entries
        self._embeddings = embeddings
        self._retriever_config = retriever_config
        self._reranker = reranker
        self._loaded_stores: dict[str, FAISS] = {}
        self._ordered_chunks: dict[str, list[Document]] = {}
        self._rank_by_chunk_id: dict[str, dict[str, int]] = {}

    @classmethod
    def from_config(cls, config_path: str | Path, load_reranker: bool = True) -> "ReportRetriever":
        """Construct a retriever from the configured FAISS store and embedding model."""
        config_file = Path(config_path).resolve()
        config = load_yaml(config_file)
        vectorstore_config = config["vectorstore"]
        if str(vectorstore_config["provider"]).casefold() != "faiss":
            raise ValueError("Only the configured 'faiss' vectorstore provider is supported")
        LOGGER.info("Loading embedding model for retrieval: %s", config["embedding"]["model"])
        embeddings = _create_embeddings(config["embedding"])
        persist_path = resolve_path(config_file, vectorstore_config["persist_directory"])
        store_manifest = read_json(persist_path / vectorstore_config["store_manifest_filename"])
        if not isinstance(store_manifest, list):
            raise ValueError("Vector-store manifest must contain a list of report stores")
        if not store_manifest:
            raise ValueError(f"No report vector stores found in {persist_path}")
        store_paths = {str(entry["vectorstore_id"]): persist_path / str(entry["vectorstore_id"]) for entry in store_manifest}
        router_path = persist_path / vectorstore_config["router_directory"]
        LOGGER.info("Loading report router with %d available report stores from %s", len(store_paths), router_path)
        router_store = FAISS.load_local(str(router_path), embeddings, allow_dangerous_deserialization=True)
        reranker_config = config["reranker"]
        reranker = (
            DocumentReranker.from_config(reranker_config)
            if load_reranker and bool(reranker_config["enabled"])
            else None
        )
        LOGGER.info("Retriever ready; report stores will load on demand")
        return cls(router_store, store_paths, store_manifest, embeddings, dict(config["retriever"]), reranker)

    def _store_ids_from_company_year(
        self,
        company: str,
        year: int | str | None,
    ) -> list[str]:
        """
        Return vector store IDs matching the given company and optional year.
        """

        company = company.casefold().strip()

        matches = []

        for entry in self._store_entries:

            if str(entry["company"]).casefold() != company:
                continue

            if year is not None and str(entry["year"]) != str(year):
                continue

            matches.append(str(entry["vectorstore_id"]))

        return matches

    def retrieve(
        self,
        question: str,
        company: str | None = None,
        year: int | str | None = None,
    ) -> list[Document]:
        """Return the configured top-ranked chunks for a non-empty question."""
        if not question.strip():
            raise ValueError("Question cannot be empty")
        search_type = str(self._retriever_config["search_type"])
        k = int(self._retriever_config["k"])
        candidate_k = int(self._retriever_config["candidate_k"])
        if candidate_k < k:
            raise ValueError("retriever.candidate_k must be at least retriever.k")
        router_k = int(self._retriever_config["router_k"])
        if router_k <= 0:
            raise ValueError("retriever.router_k must be greater than zero")
        if company is not None:
            store_ids = self._store_ids_from_company_year(company, year)

            if store_ids:
                LOGGER.info(
                    "Using explicit company/year routing: %s %s",
                    company,
                    year,
                )
            else:
                LOGGER.warning(
                    "No exact store found for %s %s. Falling back to semantic router.",
                    company,
                    year,
                )
                store_ids = self._route_store_ids(question, router_k)
        else:
            store_ids = self._route_store_ids(question, router_k)
        
        report_ids = [
            str(entry["report_id"])
            for entry in self._store_entries
            if str(entry["vectorstore_id"]) in store_ids
        ]
        LOGGER.info("Router selected %d report stores: %s", len(store_ids), ", ".join(report_ids))
        stores = [self._load_store(store_id) for store_id in store_ids]
        LOGGER.info("Retrieving %d candidates with %s search", candidate_k, search_type)
        if search_type == "similarity":
            candidates = _similarity_retrieve(stores, question, candidate_k)
        elif search_type == "mmr":
            candidates = _mmr_retrieve(stores, question, candidate_k, int(self._retriever_config["fetch_k"]))
        else:
            raise ValueError(f"Unsupported retrieval search_type: {search_type}")
        if self._reranker is None:
            selected = candidates[:k]
        else:
            LOGGER.info("Reranking %d retrieved candidates", len(candidates))
            selected = self._reranker.rerank(question, candidates, k)

        # group selected docs by store, expand + reorder each group, then recombine
        by_store: dict[str, list[Document]] = defaultdict(list)
        for doc in selected:
            by_store[str(doc.metadata["vectorstore_id"])].append(doc)

        final_docs: list[Document] = []
        for store_id, docs in by_store.items():
            expanded = self._expand_with_neighbors(store_id, docs, window=1)
            final_docs.extend(self._restore_document_order(store_id, expanded))
        return final_docs

    def retrieve_scored(
        self, question: str, source_report_id: str | None = None
    ) -> list[tuple[Document, float]]:
        """Retrieve FAISS-scored chunks, optionally constrained to a source report."""
        if not question.strip():
            raise ValueError("Question cannot be empty")
        k = int(self._retriever_config["k"])
        store_ids = self._store_ids_for_source_report(source_report_id) if source_report_id else []
        if store_ids:
            LOGGER.info("Using source-report metadata to select %d stores", len(store_ids))
        else:
            store_ids = self._route_store_ids(question, int(self._retriever_config["router_k"]))
        candidates = [
            result
            for store_id in store_ids
            for result in self._load_store(store_id).similarity_search_with_relevance_scores(question, k=k)
        ]
        return sorted(candidates, key=lambda item: item[1], reverse=True)[:k]

    def _store_ids_for_source_report(self, source_report_id: str | None) -> list[str]:
        if not source_report_id:
            return []
        return [
            str(entry["vectorstore_id"])
            for entry in self._store_entries
            if source_report_id in str(entry.get("source_report_ids", "")).split("|")
        ]

    def _route_store_ids(self, question: str, router_k: int) -> list[str]:
        """Use exact company/year routing when possible, otherwise semantic routing."""
        exact_matches = _exact_metadata_matches(question, self._store_entries)
        if 0 < len(exact_matches) <= router_k:
            LOGGER.info("Exact metadata router matched %d report stores", len(exact_matches))
            return [str(entry["vectorstore_id"]) for entry in exact_matches]

        routed_documents = self._router_store.similarity_search(question, k=router_k)
        semantic_ids = [str(document.metadata["vectorstore_id"]) for document in routed_documents]
        if not exact_matches:
            LOGGER.info("Semantic router selected report stores")
            return semantic_ids

        allowed_ids = {str(entry["vectorstore_id"]) for entry in exact_matches}
        filtered_ids = [store_id for store_id in semantic_ids if store_id in allowed_ids]
        LOGGER.info("Exact metadata router narrowed semantic routing to %d report stores", len(filtered_ids))
        return filtered_ids or [str(entry["vectorstore_id"]) for entry in exact_matches[:router_k]]

    def _load_store(self, store_id: str) -> FAISS:
        if store_id not in self._loaded_stores:
            store_path = self._store_paths.get(store_id)
            if store_path is None:
                raise ValueError(f"Router selected unknown vector store: {store_id}")
            LOGGER.info("Loading routed report store %s", store_id)
            store = FAISS.load_local(str(store_path), self._embeddings, allow_dangerous_deserialization=True)
            self._loaded_stores[store_id] = store
            ordered_docs = sorted(store.docstore._dict.values(), key=_chunk_position)
            self._ordered_chunks[store_id] = ordered_docs
            self._rank_by_chunk_id[store_id] = {
                str(doc.metadata.get("chunk_id")): rank for rank, doc in enumerate(ordered_docs)
            }
        return self._loaded_stores[store_id]

    def _expand_with_neighbors(self, store_id: str, documents: list[Document], window: int = 1) -> list[Document]:
        """Add chunks adjacent in document order, using rank rather than raw position to avoid gaps."""
        ordered_docs = self._ordered_chunks[store_id]
        rank_by_id = self._rank_by_chunk_id[store_id]
        expanded: dict[str, Document] = {}
        for document in documents:
            chunk_id = str(document.metadata.get("chunk_id"))
            rank = rank_by_id.get(chunk_id)
            if rank is None:
                expanded[chunk_id] = document  # no position info; keep as-is
                continue
            for offset in range(-window, window + 1):
                neighbor_rank = rank + offset
                if 0 <= neighbor_rank < len(ordered_docs):
                    neighbor = ordered_docs[neighbor_rank]
                    expanded[str(neighbor.metadata.get("chunk_id"))] = neighbor
        return list(expanded.values())

    def _restore_document_order(self, store_id: str, documents: list[Document]) -> list[Document]:
        rank_by_id = self._rank_by_chunk_id.get(store_id, {})
        return sorted(documents, key=lambda d: rank_by_id.get(str(d.metadata.get("chunk_id")), 0))


def _exact_metadata_matches(question: str, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Match explicit company and optional four-digit year mentions in a question."""
    normalized_question = question.casefold()
    mentioned_years = set(re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", normalized_question))
    matches = []
    for entry in entries:
        company = str(entry["company"]).casefold()
        company_pattern = rf"(?<!\w){re.escape(company)}(?!\w)"
        if not re.search(company_pattern, normalized_question):
            continue
        if mentioned_years and str(entry["year"]) not in mentioned_years:
            continue
        matches.append(entry)
    return matches


def _create_embeddings(config: dict[str, Any]) -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=str(config["model"]),
        model_kwargs={"device": str(config["device"])},
        encode_kwargs={
            "normalize_embeddings": bool(config["normalize_embeddings"]),
            "batch_size": int(config["batch_size"]),
        },
        show_progress=bool(config["show_progress"]),
    )


def _similarity_retrieve(stores: list[FAISS], question: str, k: int) -> list[Document]:
    """Rank similarly scored results from independent report indexes globally."""
    candidates = [
        item
        for store in stores
        for item in store.similarity_search_with_relevance_scores(question, k=k)
    ]
    return [document for document, _ in sorted(candidates, key=lambda item: item[1], reverse=True)[:k]]


def _mmr_retrieve(stores: list[FAISS], question: str, k: int, fetch_k: int) -> list[Document]:
    """Apply MMR per report, then interleave across stores so no store is starved."""
    per_store_results = [
        store.max_marginal_relevance_search(question, k=k, fetch_k=fetch_k) for store in stores
    ]
    merged: list[Document] = []
    for round_docs in zip_longest(*per_store_results):
        for document in round_docs:
            if document is not None:
                merged.append(document)
    return merged[:k]

_CHUNK_POSITION_RE = re.compile(r":(\d+)$")

def _chunk_position(document: Document) -> int:
    """Extract the numeric position suffix from chunk_id (e.g. 'report:page:42' -> 42)."""
    chunk_id = str(document.metadata.get("chunk_id", ""))
    match = _CHUNK_POSITION_RE.search(chunk_id)
    return int(match.group(1)) if match else -1
