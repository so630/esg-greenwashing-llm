"""Build and persist the FAISS index for ESG report documents."""

from __future__ import annotations

import argparse
import hashlib
import logging
import shutil
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.loader import load_documents
from rag.utils import configure_logging, ensure_directory, load_yaml, resolve_path, write_json


LOGGER = logging.getLogger(__name__)


def build_index(config_path: str | Path) -> Path:
    """Create a FAISS index and return its configured persistence directory."""
    config_file = Path(config_path).resolve()
    config = load_yaml(config_file)
    _validate_config(config)
    source_path = resolve_path(config_file, config["data"]["reports_path"])
    persist_path = resolve_path(config_file, config["vectorstore"]["persist_directory"])

    LOGGER.info("Loading report documents from %s", source_path)
    source_documents = load_documents(source_path)
    canonical_documents = _canonicalize_reports(source_documents)
    LOGGER.info("Chunking %d source documents from %d canonical reports", len(canonical_documents), len({document.metadata['report_id'] for document in canonical_documents}))
    chunks = _chunk_documents(canonical_documents, config["chunking"])
    LOGGER.info("Loading embedding model %s", config["embedding"]["model"])
    embeddings = _create_embeddings(config["embedding"])

    LOGGER.info("Embedding and indexing %d chunks across report-specific stores", len(chunks))
    _replace_directory(persist_path)
    manifest_path = persist_path / config["vectorstore"]["manifest_filename"]
    store_manifest_path = persist_path / config["vectorstore"]["store_manifest_filename"]
    stores = _build_report_stores(chunks, embeddings, persist_path)
    LOGGER.info("Building lightweight report-routing index")
    _build_router_store(
        stores,
        chunks,
        embeddings,
        persist_path / config["vectorstore"]["router_directory"],
        int(config["vectorstore"]["router_preview_characters"]),
    )
    write_json(manifest_path, [_manifest_entry(chunk) for chunk in chunks])
    write_json(store_manifest_path, stores)
    LOGGER.info("Indexed %d chunks from %d source documents into %d stores at %s", len(chunks), len(source_documents), len(stores), persist_path)
    return persist_path


def _chunk_documents(documents: list[Document], chunking_config: dict[str, Any]) -> list[Document]:
    chunk_size = int(chunking_config["chunk_size"])
    chunk_overlap = int(chunking_config["chunk_overlap"])
    if chunk_size <= 0 or not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(documents)
    for position, chunk in enumerate(chunks):
        metadata = dict(chunk.metadata)
        metadata["chunk_id"] = _chunk_id(metadata, position)
        chunk.metadata = metadata
    if not chunks:
        raise ValueError("No non-empty chunks were created from the report documents")
    return chunks


def _canonicalize_reports(documents: list[Document]) -> list[Document]:
    """Collapse duplicate JSON records representing the same report content."""
    documents_by_source_id: dict[str, list[Document]] = defaultdict(list)
    for document in documents:
        documents_by_source_id[str(document.metadata["report_id"])].append(document)

    grouped_reports: dict[tuple[str, str, str], tuple[list[Document], list[str], str, str, str]] = {}
    for source_report_id, report_documents in documents_by_source_id.items():
        company = str(report_documents[0].metadata["company"])
        year = _report_year(source_report_id)
        content_hash = _report_content_hash(report_documents)
        deduplication_key = (company.casefold(), year, content_hash)
        if deduplication_key not in grouped_reports:
            grouped_reports[deduplication_key] = (
                report_documents,
                [source_report_id],
                company,
                year,
                _canonical_report_id(company, year, content_hash),
            )
        else:
            grouped_reports[deduplication_key][1].append(source_report_id)

    canonical_documents: list[Document] = []
    for report_documents, source_report_ids, company, year, report_id in grouped_reports.values():
        for document in report_documents:
            metadata = dict(document.metadata)
            metadata.update(
                {
                    "report_id": report_id,
                    "report_year": year,
                    "source_report_id": source_report_ids[0],
                    "source_report_ids": "|".join(source_report_ids),
                }
            )
            canonical_documents.append(Document(page_content=document.page_content, metadata=metadata))
    LOGGER.info("Deduplicated %d source report records into %d canonical reports", len(documents_by_source_id), len(grouped_reports))
    return canonical_documents


def _report_year(report_id: str) -> str:
    match = re.search(r"(?<!\d)((?:19|20)\d{2})(?!\d)", report_id)
    return match.group(1) if match else "unknown"


def _report_content_hash(documents: list[Document]) -> str:
    normalized_text = "\n".join(" ".join(document.page_content.split()) for document in documents)
    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()


def _canonical_report_id(company: str, year: str, content_hash: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", company).strip("-").casefold() or "report"
    return f"{slug}-{year}-{content_hash[:12]}"


def _chunk_id(metadata: dict[str, Any], position: int) -> str:
    report_id = str(metadata.get("report_id", "unknown-report"))
    page = str(metadata.get("page", "document"))
    return f"{report_id}:{page}:{position}"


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


def _manifest_entry(document: Document) -> dict[str, Any]:
    return {"text": document.page_content, "metadata": document.metadata}


def _build_report_stores(
    chunks: list[Document], embeddings: HuggingFaceEmbeddings, persist_path: Path
) -> list[dict[str, str]]:
    """Persist one FAISS index per report and return its lookup manifest."""
    chunks_by_report: dict[str, list[Document]] = defaultdict(list)
    for chunk in chunks:
        chunks_by_report[str(chunk.metadata["report_id"])].append(chunk)

    stores: list[dict[str, str]] = []
    for report_id, report_chunks in chunks_by_report.items():
        store_id = _store_id(report_id)
        company = str(report_chunks[0].metadata["company"])
        year = str(report_chunks[0].metadata["report_year"])
        source_report_ids = str(report_chunks[0].metadata["source_report_ids"])
        for chunk in report_chunks:
            chunk.metadata["vectorstore_id"] = store_id
        FAISS.from_documents(report_chunks, embeddings).save_local(str(persist_path / store_id))
        stores.append(
            {
                "report_id": report_id,
                "company": company,
                "year": year,
                "source_report_ids": source_report_ids,
                "vectorstore_id": store_id,
            }
        )
    return stores


def _build_router_store(
    stores: list[dict[str, str]],
    chunks: list[Document],
    embeddings: HuggingFaceEmbeddings,
    router_path: Path,
    preview_characters: int,
) -> None:
    """Create one compact routing document per report-specific FAISS store."""
    previews = _report_previews(chunks, preview_characters)
    router_documents = [
        Document(
            page_content=_router_text(store, previews[store["report_id"]]),
            metadata=store,
        )
        for store in stores
    ]
    FAISS.from_documents(router_documents, embeddings).save_local(str(router_path))


def _report_previews(chunks: list[Document], preview_characters: int) -> dict[str, str]:
    """Collect the beginning of each report once for compact router profiles."""
    if preview_characters <= 0:
        raise ValueError("vectorstore.router_preview_characters must be greater than zero")
    previews: dict[str, str] = {}
    for chunk in chunks:
        report_id = str(chunk.metadata["report_id"])
        current = previews.get(report_id, "")
        if len(current) < preview_characters:
            previews[report_id] = f"{current} {chunk.page_content}"[:preview_characters]
    return previews


def _router_text(store: dict[str, str], preview: str) -> str:
    """Create a compact semantic profile that helps route topic-specific queries."""
    return f"Company: {store['company']}\nYear: {store['year']}\nReport ID: {store['report_id']}\nReport preview: {preview}"


def _store_id(report_id: str) -> str:
    """Return a filesystem-safe, deterministic directory name for a report."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", report_id).strip("-").casefold() or "report"
    digest = hashlib.sha256(report_id.encode("utf-8")).hexdigest()[:12]
    return f"{slug}-{digest}"


def _replace_directory(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    ensure_directory(path)


def _validate_config(config: dict[str, Any]) -> None:
    required_sections = ("data", "embedding", "vectorstore", "chunking")
    if any(not isinstance(config.get(section), dict) for section in required_sections):
        raise ValueError(f"Configuration must define mapping sections: {', '.join(required_sections)}")
    if str(config["vectorstore"].get("provider", "")).casefold() != "faiss":
        raise ValueError("Only the configured 'faiss' vectorstore provider is supported")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the ESG FAISS vector index")
    parser.add_argument("--config", default="conf/rag.yaml", help="Path to the RAG configuration file")
    args = parser.parse_args()
    configure_logging(str(load_yaml(args.config)["logging"]["level"]))
    build_index(args.config)


if __name__ == "__main__":
    main()
