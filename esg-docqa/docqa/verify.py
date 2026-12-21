"""Sentence-level grounding check with MiniCheck (Tang et al., EMNLP 2024).

Bespoke-MiniCheck-7B answers one question: is this claim supported by this
document? (Yes/No). The pipeline uses it twice:
  - verification: each answer sentence is checked against the pages it cites
    (all evidence pages if it cites none); unsupported sentences are removed,
    and if nothing supported is left the answer becomes "Not provided.";
  - evaluation: each gold nugget is checked against the system's answer.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from docqa.common import chat
from docqa.generate import NOT_PROVIDED, Answer, strip_citations


class MiniCheck:
    def __init__(self, model: str = "bespoke-minicheck:7b", num_ctx: int = 16384, cache: dict | None = None):
        self.model, self.num_ctx = model, num_ctx
        self.cache = cache if cache is not None else {}

    def supported(self, document: str, claim: str) -> bool:
        key = hashlib.sha1(f"{self.model}\n{document}\n\x00{claim}".encode()).hexdigest()
        if key not in self.cache:
            reply = chat(self.model, [{"role": "user", "content": f"Document: {document}\nClaim: {claim}"}],
                         num_ctx=self.num_ctx, max_tokens=2)
            self.cache[key] = reply.strip().lower().startswith("yes")
        return self.cache[key]


@dataclass
class Verified:
    text: str               # final answer after removing unsupported sentences
    refused: bool
    sentences: list[dict]   # {"text", "pages", "supported", "checked_against"}
    support_rate: float | None  # share of non-refusal sentences supported (citation support)


def verify(answer: Answer, pages: list[dict], checker: MiniCheck, company: str) -> Verified:
    page_text = {p["page"]: f"[p. {p['page']}] {p['text']}" for p in pages}
    checked = []
    for i, sentence in enumerate(answer.sentences):
        if i == 0 and answer.refused:
            checked.append({**sentence, "supported": None, "checked_against": []})  # the refusal itself
            continue
        cited = [p for p in sentence["pages"] if p in page_text]
        against = cited or list(page_text)
        document = f"From {company}'s report.\n" + "\n\n".join(page_text[p] for p in against)
        claim = strip_citations(sentence["text"])
        ok = checker.supported(document, claim) if claim and against else False
        checked.append({**sentence, "supported": ok, "checked_against": against})

    judged = [s for s in checked if s["supported"] is not None]
    rate = sum(s["supported"] for s in judged) / len(judged) if judged else None
    kept = [s["text"] for s in checked if s["supported"] or s["supported"] is None]
    if answer.refused:
        text = " ".join(kept) if kept else NOT_PROVIDED
        return Verified(text, True, checked, rate)
    if not kept:
        return Verified(NOT_PROVIDED, True, checked, rate)
    return Verified(" ".join(kept), False, checked, rate)
