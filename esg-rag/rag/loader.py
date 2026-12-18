"""Document loading boundary for ESG report sources.

Dataset-specific JSON handling is deliberately contained here.  Indexing,
retrieval, prompting, and generation only ever receive LangChain Documents.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from langchain_core.documents import Document


_TEXT_FIELDS = ("background knowledge", "pages", "report_text", "text", "content", "document")
_COMPANY_FIELDS = ("company", "company_name", "organization", "organisation", "issuer")
_PAGE_TEXT_FIELDS = ("text", "content", "page_content", "body")


def load_documents(source_path: str | Path) -> list[Document]:
    """Load a supported report source into unchunked LangChain Documents.

    Each document represents a page when the source exposes page boundaries.
    Supporting a new source type only requires adding a loader here; callers
    retain the same ``list[Document]`` interface.
    """
    path = Path(source_path).resolve()
    if path.suffix.casefold() == ".json":
        return _load_json_reports(path)
    if path.suffix.casefold() == ".pdf":
        return _load_pdf_report(path)
    raise ValueError(f"Unsupported report source type: {path.suffix or '<none>'}")


def _load_json_reports(path: Path) -> list[Document]:
    with path.open("r", encoding="utf-8") as file:
        raw_data = json.load(file)

    documents: list[Document] = []
    for fallback_report_id, record in _iter_records(raw_data):
        if not isinstance(record, Mapping):
            continue
        report_id = str(_lookup(record, "report_id") or fallback_report_id)
        company = _extract_company(record, report_id)
        for text, page in _extract_pages(record):
            metadata: dict[str, str] = {
                "report_id": report_id,
                "company": company,
                "source": str(path),
            }
            if page is not None:
                metadata["page"] = page
            documents.append(Document(page_content=text, metadata=metadata))

    if not documents:
        raise ValueError(f"No report text could be extracted from {path}")
    return documents


def _load_pdf_report(path: Path) -> list[Document]:
    """Load one PDF while keeping its page number and source metadata."""
    from langchain_community.document_loaders import PyPDFLoader

    report_id = path.stem
    company = _company_from_report_id(report_id)
    pages = PyPDFLoader(str(path)).load()
    documents: list[Document] = []
    for page in pages:
        metadata = {
            "report_id": report_id,
            "company": company,
            "source": str(path),
            # PyPDFLoader uses zero-based page indices.
            "page": str(int(page.metadata.get("page", 0)) + 1),
        }
        if page.page_content.strip():
            documents.append(Document(page_content=page.page_content.strip(), metadata=metadata))
    if not documents:
        raise ValueError(f"No text could be extracted from PDF {path}")
    return documents


def _iter_records(raw_data: Any) -> Iterator[tuple[str, Any]]:
    if isinstance(raw_data, list):
        for index, record in enumerate(raw_data):
            record_id = _lookup(record, "report_id") if isinstance(record, Mapping) else None
            yield str(record_id or index), record
        return
    if not isinstance(raw_data, Mapping):
        raise ValueError("Report JSON must contain an object or list")
    wrapped_reports = _lookup(raw_data, "reports")
    if isinstance(wrapped_reports, list):
        yield from _iter_records(wrapped_reports)
        return
    for report_id, record in raw_data.items():
        yield str(report_id), record


def _extract_company(record: Mapping[str, Any], report_id: str) -> str:
    for field in _COMPANY_FIELDS:
        value = _lookup(record, field)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return _company_from_report_id(report_id)


def _company_from_report_id(report_id: str) -> str:
    without_sequence = re.sub(r"^\d+[_\-\s]+", "", report_id).strip()
    without_year = re.sub(r"\s+(?:19|20)\d{2}(?:\s+.*)?$", "", without_sequence).strip()
    return without_year or report_id


def _extract_pages(record: Mapping[str, Any]) -> Iterator[tuple[str, str | None]]:
    source = next((_lookup(record, field) for field in _TEXT_FIELDS if _lookup(record, field) is not None), None)
    if isinstance(source, str):
        yield from _nonempty_text(source, None)
    elif isinstance(source, Mapping):
        for page, value in source.items():
            yield from _page_value(value, str(page))
    elif isinstance(source, list):
        for position, value in enumerate(source, start=1):
            yield from _page_value(value, str(position))


def _page_value(value: Any, fallback_page: str | None) -> Iterator[tuple[str, str | None]]:
    if isinstance(value, str):
        yield from _nonempty_text(value, fallback_page)
        return
    if isinstance(value, Mapping):
        text = next((_lookup(value, field) for field in _PAGE_TEXT_FIELDS if _lookup(value, field) is not None), None)
        page = _lookup(value, "page") or fallback_page
        if isinstance(text, str):
            yield from _nonempty_text(text, str(page) if page is not None else None)


def _nonempty_text(text: str, page: str | None) -> Iterator[tuple[str, str | None]]:
    cleaned = text.strip()
    if cleaned:
        yield cleaned, page


def _lookup(record: Mapping[str, Any], name: str) -> Any:
    target = name.casefold()
    for key, value in record.items():
        if str(key).casefold() == target:
            return value
    return None
