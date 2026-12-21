"""Evidence by passage selection: the model picks passages by id instead of copying sentences.

Why: the sentence-quoting extractor behaves like an answerer. It keeps the few sentences that most
directly answer the question and drops the rest of the relevant text, and in about 1 question in 10 it
keeps nothing usable (results/evidence/diagnosis_gold5.json). Picking whole indexed passages
(about 1,000 characters each, with their page and heading) keeps text verbatim by construction (no
invented quotes are possible), keeps context around each fact, and makes the model's job a relevance
judgement. This stage is tuned for recall: extra evidence is acceptable, missing evidence is not.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from docqa.common import company_year, read_json, resolve
from docqa.reader import _json_call

BATCH = 30   # passages per model call; larger sets are split and the selections combined


class Judgement(BaseModel):
    relevance: int = Field(ge=0, le=3)


class Selection(BaseModel):
    selected: list[str] = Field(default_factory=list)
    coverage: str = "none"


@dataclass
class Selected:
    passages: list[dict]                         # merged evidence: {"page", "quote", "ids"}
    coverage: str
    invalid: list[str] = field(default_factory=list)   # ids the model returned that were not offered
    offered: int = 0


def merge_overlap(a: str, b: str, max_overlap: int = 400) -> str:
    """Join two consecutive passages of a page, dropping the text they share (passages overlap)."""
    for n in range(min(max_overlap, len(a), len(b)), 20, -1):
        if a.endswith(b[:n]):
            return a + b[n:]
    return a + " " + b


class PassageSelector:
    def __init__(self, config: dict, think: bool = False):
        self.cfg = config["generation"]
        self.think = think
        self.prompt = resolve("prompts/select_passages.txt").read_text(encoding="utf-8").strip()
        self.judge_prompt = resolve("prompts/judge_passage.txt").read_text(encoding="utf-8").strip()
        index_dir = resolve(config["paths"]["index_dir"])
        self.by_page: dict[tuple[str, str], list[dict]] = {}
        for i, p in enumerate(read_json(index_dir / "passages.json")):
            self.by_page.setdefault((p["report"], p["page"]), []).append({**p, "order": i})

    def candidates(self, report: str, pages: list[str]) -> list[dict]:
        return [p for page in sorted(pages, key=int) for p in self.by_page.get((report, page), [])]

    def select(self, report: str, question: str, pages: list[str], always: list[str] = ()) -> Selected:
        """Pick passages of `pages`; ids in `always` (passage ids) are added regardless (recall safety net)."""
        cands = self.candidates(report, pages)
        company, year = company_year(report)
        chosen: set[str] = set()
        invalid: list[str] = []
        coverages = []
        for start in range(0, len(cands), BATCH):
            batch = cands[start: start + BATCH]
            label = {f"P{start + j + 1}": c for j, c in enumerate(batch)}
            listing = "\n\n".join(f"[{k}] (p. {c['page']}: {c['context'].split(' - ', 1)[-1]})\n{c['text']}"
                                  for k, c in label.items())
            user = f"Report: {company} {year} ESG report\n\nPassages:\n\n{listing}\n\nQuestion: {question.strip()}"
            result = _json_call(self.cfg["model"], self.prompt, user, Selection, num_ctx=self.cfg["num_ctx"],
                                think=self.think, max_tokens=4096 if self.think else 512)
            if result is None:
                coverages.append("none")
                continue
            coverages.append(result.coverage)
            for raw in result.selected:
                key = "P" + re.sub(r"\D", "", raw)
                (chosen.add(label[key]["id"]) if key in label else invalid.append(raw))
        chosen |= {c["id"] for c in cands if c["id"] in set(always)}
        coverage = "full" if "full" in coverages else "partial" if "partial" in coverages else "none"
        return Selected(self._merge([c for c in cands if c["id"] in chosen]), coverage, invalid, len(cands))

    def judge(self, report: str, question: str, passage: dict) -> int | None:
        """Pointwise relevance 0-3 of one passage (None if the model's output never validated)."""
        company, year = company_year(report)
        user = (f"Report: {company} {year} ESG report\n\nPassage (p. {passage['page']}: "
                f"{passage['context'].split(' - ', 1)[-1]}):\n{passage['text']}\n\nQuestion: {question.strip()}")
        result = _json_call(self.cfg["model"], self.judge_prompt, user, Judgement, num_ctx=4096,
                            think=self.think, max_tokens=2048 if self.think else 32)
        return None if result is None else result.relevance

    @staticmethod
    def _merge(passages: list[dict]) -> list[dict]:
        merged: list[dict] = []
        for p in sorted(passages, key=lambda x: x["order"]):
            last = merged[-1] if merged else None
            if last and last["page"] == p["page"] and p["order"] == last["last_order"] + 1:
                last["quote"] = merge_overlap(last["quote"], p["text"])
                last["ids"].append(p["id"])
                last["last_order"] = p["order"]
            else:
                merged.append({"page": p["page"], "quote": p["text"], "ids": [p["id"]], "last_order": p["order"]})
        for m in merged:
            m.pop("last_order")
        return merged
