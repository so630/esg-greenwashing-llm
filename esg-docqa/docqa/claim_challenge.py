"""A challenger for claims the parts check accepted although the plain verdict rejected them.

It is the same model in a fresh conversation, so it needs no extra memory. It looks for one contradiction and may search
the report for it. Code checks that the detail is in the claim and the quote is in the report, and hands a bad citation
back. A second fresh call, which sees only that paragraph and the objection, rules on it. The claim is rejected only if
the citation is real, does not itself state the disputed figures, and the ruling is "contradicts"; otherwise the acceptance stands.
"""

from __future__ import annotations

import re
from typing import Callable, Literal

from pydantic import BaseModel

from docqa.claim_check import FIGURE_RE, in_text, render
from docqa.common import resolve
from docqa.reader import _json_call

MAX_STEPS = 4
MAX_SEARCHES = 2
MIN_QUOTE = 8          # characters: a shorter quote says nothing
REASONS = 2500         # last characters of the plain verdict's reasoning that are shown


class Challenge(BaseModel):
    action: Literal["contradiction", "search", "none"]
    claim_text: str
    quote: str
    paragraph: int | None
    why: str
    query: str


class Ruling(BaseModel):
    reason: str
    ruling: Literal["contradicts", "consistent", "different_subject"]


class TieBreak(BaseModel):
    reason: str
    label: Literal["entailed", "refuted"]


def triggered(checked: dict) -> bool:
    """Accepted by the parts check, not accepted by the plain verdict."""
    return checked["label"] == "entailed" and checked["decided_by"] == "parts" and checked["cot"] != "entailed"


def plain_text(text: str) -> str:
    """Letters, digits and signs only, so that spacing, table bars and quote marks do not decide a match."""
    return re.sub(r"[^\w.%()-]+", " ", text.replace("\u2212", "-")).strip(" .").lower()


def locate(quote: str, paras: dict[int, str], cited: int | None) -> int | None:
    """The paragraph that contains the quote, the cited one first."""
    target = plain_text(quote)
    if len(target) < MIN_QUOTE:
        return None
    order = ([cited] if cited in paras else []) + [i for i in paras if i != cited]
    return next((i for i in order if target in plain_text(paras[i])), None)


def problem(c: Challenge, claim: str, paras: dict[int, str]) -> str:
    if not plain_text(c.claim_text) or plain_text(c.claim_text) not in plain_text(claim):
        return "claim_text is not copied exactly from the claim"
    if locate(c.quote, paras, c.paragraph) is None:
        return "the quote is not copied exactly from one of the paragraphs"
    return ""


def restated(claim_text: str, quote: str) -> bool:
    """The passage gives every figure of the disputed detail, so it cannot show that one of them is wrong."""
    figures = FIGURE_RE.findall(claim_text)
    return bool(figures) and all(in_text(f, quote) for f in figures)


def verdict(row: dict) -> str:
    """Rejected only for a contradiction that was upheld and does not itself state the disputed figures."""
    last = row["steps"][-1]
    upheld = row["ruling"] is not None and row["ruling"]["ruling"] == "contradicts"
    return "refuted" if upheld and not restated(last["claim_text"], last["quote"]) else "entailed"


class Challenger:
    def __init__(self, config: dict):
        self.model = config["generation"]["model"]
        self.prompts = {n: resolve(f"prompts/challenge_{n}.txt").read_text(encoding="utf-8").strip()
                        for n in ("step", "rule", "tiebreak")}

    def _ask(self, prompt: str, user: str, schema, num_ctx: int):
        return _json_call(self.model, self.prompts[prompt], user, schema, num_ctx=num_ctx, think=False,
                          max_tokens=512, retries=1)

    @staticmethod
    def case(claim: str, paras: dict[int, str], reasons: str) -> str:
        return (f"Paragraphs:\n{render(paras)}\n\nClaim: {claim}\n\n"
                f"Reasons of the reviewer who rejected it:\n{reasons[-REASONS:]}")

    def tiebreak(self, claim: str, paras: dict[int, str], reasons: str, size: Callable[[str], int]) -> dict | None:
        """The comparison: one ordinary extra call on the same material, with no search, quote or ruling."""
        user = self.case(claim, paras, reasons)
        answer = self._ask("tiebreak", user, TieBreak, size(user))
        return answer.model_dump() if answer else None

    def challenge(self, claim: str, paras: dict[int, str], reasons: str, find: Callable[[str, set[int]], dict[int, str]],
                  size: Callable[[str], int]) -> dict:
        """{"label", "steps", "ruling"}; the label stays "entailed" unless a contradiction is cited and upheld."""
        steps, notes, searches = [], [], 0
        for _ in range(MAX_STEPS):
            user = self.case(claim, paras, reasons)
            if notes:
                user += "\n\nSo far:\n" + "\n".join(f"- {n}" for n in notes)
            answer = self._ask("step", user, Challenge, size(user))
            if answer is None:
                steps.append({"action": "unreadable"})
                break
            steps.append(answer.model_dump())
            if answer.action == "none":
                break
            if answer.action == "search":
                if searches == MAX_SEARCHES or not answer.query.strip():
                    notes.append("No more searches are possible: answer with contradiction or none.")
                    continue
                searches += 1
                new = find(answer.query, set(paras))
                steps[-1]["found"] = sorted(new)
                paras = paras | new
                notes.append(f"You searched '{answer.query}'. New paragraphs: {sorted(new) or 'none'}.")
                continue
            wrong = problem(answer, claim, paras)
            steps[-1]["problem"] = wrong
            if wrong:
                notes.append(f"Your contradiction could not be used: {wrong}. Correct it, or answer none.")
                continue
            where = locate(answer.quote, paras, answer.paragraph)
            user = (f"Claim: {claim}\n\nDetail in question: {answer.claim_text}\n\nParagraph {where}:\n{paras[where]}\n\n"
                    f"Passage: {answer.quote}\n\nObjection: {answer.why}")
            ruling = self._ask("rule", user, Ruling, size(user))
            row = {"steps": steps, "ruling": ruling.model_dump() if ruling else None}
            return {"label": verdict(row), **row}
        return {"label": "entailed", "steps": steps, "ruling": None}
