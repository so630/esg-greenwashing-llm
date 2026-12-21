"""Answer from retrieved pages, citing a page on every sentence (ALCE-style)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from docqa.common import chat, company_year, is_not_provided, resolve

CITATION_RE = re.compile(r"\[\s*(?:pp?\.?|pages?)\s*([0-9][0-9,\s\-–andp.]*)\]", re.IGNORECASE)
NOT_PROVIDED = "Not provided."


def format_evidence(pages: list[dict]) -> str:
    blocks = []
    for page in pages:
        title = f"[p. {page['page']}]" + (f" {page['heading']}" if page.get("heading") else "")
        blocks.append(f"{title}\n{page['text']}")
    return "\n\n".join(blocks)


def build_messages(system_prompt: str, report: str, question: str, pages: list[dict]) -> list[dict[str, str]]:
    company, year = company_year(report)
    user = (f"Report: {company} {year} ESG report\n\nEvidence pages:\n\n{format_evidence(pages)}\n\n"
            f"Question: {question.strip()}")
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": user}]


def cited_pages(sentence: str) -> list[str]:
    pages: list[str] = []
    for group in CITATION_RE.findall(sentence):
        for a, b in _ranges(group):
            pages.extend(str(p) for p in range(int(a), int(b) + 1))
    return list(dict.fromkeys(pages))


def _ranges(group: str) -> list[tuple[str, str]]:
    """'14, 15-17' -> [('14','14'), ('15','17')]"""
    out = []
    for m in re.finditer(r"(\d+)(?:\s*[-–]\s*(\d+))?", group):
        start, end = m.group(1), m.group(2) or m.group(1)
        if int(end) - int(start) <= 10:
            out.append((start, end))
    return out


def strip_citations(text: str) -> str:
    return re.sub(r"\s+([.,;])", r"\1", CITATION_RE.sub("", text)).strip()


def split_sentences(text: str) -> list[str]:
    """Sentence split that keeps '[p. 14].' with its sentence and ignores decimals/abbreviations."""
    text = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])", text)
    sentences: list[str] = []
    for part in parts:
        if sentences and (len(part) < 15 or re.search(r"\b(?:e\.g|i\.e|etc|vs|No|approx|Inc|Co|U\.S)\.$", sentences[-1])):
            sentences[-1] += " " + part
        else:
            sentences.append(part)
    return [s for s in sentences if s.strip()]


@dataclass
class Answer:
    raw: str
    sentences: list[dict]  # {"text", "pages"}
    refused: bool


def parse_answer(raw: str) -> Answer:
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    sentences = [{"text": s, "pages": cited_pages(s)} for s in split_sentences(raw)]
    return Answer(raw=raw, sentences=sentences, refused=is_not_provided(raw))


class Reader:
    def __init__(self, config: dict):
        self.cfg = config["generation"]
        self.system_prompt = resolve(self.cfg["prompt"]).read_text(encoding="utf-8").strip()

    def answer(self, report: str, question: str, pages: list[dict]) -> Answer:
        if not pages:
            return parse_answer(NOT_PROVIDED)
        raw = chat(self.cfg["model"], build_messages(self.system_prompt, report, question, pages),
                   num_ctx=self.cfg["num_ctx"], max_tokens=self.cfg["max_tokens"], think=self.cfg["think"])
        return parse_answer(raw)
