"""Two-step reader: extract verbatim evidence first, then answer only from it.

Why two steps: a one-shot reader with thinking off commits to "Not provided"
on its first token, before it has matched the question to the pages (36/228
wrong refusals in the base run). Here the model must first copy the evidence;
quotes are checked against the page text, so a quote cannot be invented. The
answer is written from the verified quotes alone. If nothing verifiable is
found, the question is rewritten into a search query and retrieval runs once
more (corrective retrieval, as in CRAG) before the system says "Not provided".
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable

from pydantic import BaseModel, Field, ValidationError
from rapidfuzz import fuzz

from docqa.common import chat, company_year, resolve
from docqa.generate import NOT_PROVIDED, Answer, format_evidence, parse_answer

MIN_QUOTE_CHARS = 12
MATCH_THRESHOLD = 90


class Quote(BaseModel):
    page: str
    quote: str


class Extraction(BaseModel):
    evidence: list[Quote] = Field(default_factory=list)
    coverage: str = "none"


class Rewrite(BaseModel):
    query: str


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")


def verify_quote(quote: str, page_text: str) -> bool:
    """Quote must be at least MIN_QUOTE_CHARS and appear (near-)verbatim in the page.

    Fuzzy matching tolerates PDF spacing/hyphenation noise in words, but never in
    numbers: every number in the quote must occur in the matched stretch of the
    page, so a label glued to a number from elsewhere ("Directors (#) 12") fails.
    """
    q, p = _squash(quote), _squash(page_text)
    if len(q) < MIN_QUOTE_CHARS:
        return False
    if q in p:
        return True
    alignment = fuzz.partial_ratio_alignment(q, p)
    if alignment is None or alignment.score < MATCH_THRESHOLD:
        return False
    window = p[max(0, alignment.dest_start - 5): alignment.dest_end + 5]
    return set(NUM_RE.findall(q)) <= set(NUM_RE.findall(window))


def _json_call(model: str, system: str, user: str, schema: type[BaseModel], *, num_ctx: int, think: bool | None,
               max_tokens: int, retries: int = 1) -> BaseModel | None:
    """LegalSim-style contract: output must validate against the schema; retry once, then give up."""
    for _ in range(retries + 1):
        raw = chat(model, [{"role": "system", "content": system}, {"role": "user", "content": user}],
                   num_ctx=num_ctx, max_tokens=max_tokens, think=think, response_format=schema.model_json_schema())
        try:
            return schema.model_validate(json.loads(raw))
        except (json.JSONDecodeError, ValidationError):
            continue
    return None


@dataclass
class ReaderTrace:
    quotes: list[dict] = field(default_factory=list)       # verified: {"page", "quote"}
    rejected: list[dict] = field(default_factory=list)     # failed the verbatim check
    coverage: str = "none"
    retried: bool = False
    retry_query: str = ""
    retry_pages: list[str] = field(default_factory=list)


class TwoStepReader:
    def __init__(self, config: dict, retrieve: Callable[[str, str, list[str]], list[dict]] | None = None):
        """retrieve(report, query, exclude_pages) -> pages; used only for the corrective retry."""
        self.cfg = config["generation"]
        self.model = self.cfg["model"]
        self.num_ctx = self.cfg["num_ctx"]
        self.extract_think = self.cfg.get("extract_think", False)
        self.prompts = {name: resolve(f"prompts/{name}.txt").read_text(encoding="utf-8").strip()
                        for name in ("extract_evidence", "answer_from_evidence", "rewrite_query")}
        self.retrieve = retrieve

    # -- step 1
    def extract(self, report: str, question: str, pages: list[dict]) -> tuple[list[dict], list[dict], str]:
        company, year = company_year(report)
        user = (f"Report: {company} {year} ESG report\n\nEvidence pages:\n\n{format_evidence(pages)}\n\n"
                f"Question: {question.strip()}")
        result = _json_call(self.model, self.prompts["extract_evidence"], user, Extraction, num_ctx=self.num_ctx,
                            think=self.extract_think, max_tokens=4096 if self.extract_think else 2048)
        if result is None:
            return [], [], "none"
        texts = {p["page"]: p["text"] for p in pages}
        verified, rejected = [], []
        for q in result.evidence[:8]:
            page = re.sub(r"\D", "", q.page)
            ok = page in texts and verify_quote(q.quote, texts[page])
            if not ok:  # model sometimes cites the wrong page: accept if the quote is on any given page
                hit = next((p for p, t in texts.items() if verify_quote(q.quote, t)), None)
                page, ok = (hit, True) if hit else (page, False)
            (verified if ok else rejected).append({"page": page, "quote": q.quote.strip()})
        return verified, rejected, result.coverage

    # -- step 2
    def answer_from_quotes(self, report: str, question: str, quotes: list[dict]) -> str:
        company, year = company_year(report)
        lines = "\n".join(f"[p. {q['page']}] {q['quote']}" for q in quotes)
        user = (f"Report: {company} {year} ESG report\n\nQuoted evidence:\n{lines}\n\n"
                f"Question: {question.strip()}")
        return chat(self.model, [{"role": "system", "content": self.prompts["answer_from_evidence"]},
                                 {"role": "user", "content": user}],
                    num_ctx=self.num_ctx, max_tokens=1024, think=False)

    def rewrite(self, report: str, question: str) -> str:
        company, year = company_year(report)
        result = _json_call(self.model, self.prompts["rewrite_query"],
                            f"Company: {company} ({year} ESG report)\nQuestion: {question.strip()}", Rewrite,
                            num_ctx=4096, think=False, max_tokens=256)
        return result.query if result else question

    def answer(self, report: str, question: str, pages: list[dict]) -> tuple[Answer, ReaderTrace]:
        trace = ReaderTrace()
        if pages:
            trace.quotes, trace.rejected, trace.coverage = self.extract(report, question, pages)
        if (not trace.quotes or trace.coverage == "none") and self.retrieve is not None:
            trace.retried = True
            trace.retry_query = self.rewrite(report, question)
            extra = self.retrieve(report, trace.retry_query, [p["page"] for p in pages])
            trace.retry_pages = [p["page"] for p in extra]
            if extra:
                quotes, rejected, coverage = self.extract(report, question, extra)
                if quotes:
                    trace.quotes, trace.coverage = trace.quotes + quotes, coverage
                trace.rejected += rejected
        if not trace.quotes:
            return parse_answer(NOT_PROVIDED), trace
        raw = self.answer_from_quotes(report, question, trace.quotes)
        return parse_answer(raw), trace
