"""A second audit of claims the pipeline rejected without its signals agreeing. Same model, fresh conversation.

Two versions that see the same evidence, may search equally often and have their sums run by the same code:
  repair       may call a claim wrong only with a corrected detail. Code checks that the original is in the claim and the
               quote in the report; a fresh call, seeing only that paragraph, rules whether the two really conflict.
  second_look  the comparison: simply says right, wrong or evidence missing.
In both, "right" counts only if every figure that failed the calculation check comes out as claimed when Python runs the
sum the model wrote. The model is told when a sum cannot be run, never that its result does not match.
Outcome: "right" (confirmed), "wrong" (shown wrong) or "open" (neither).
"""
from __future__ import annotations

import re
from typing import Callable, Literal

from pydantic import BaseModel

from docqa.claim_challenge import Ruling, locate, plain_text
from docqa.claim_check import FIGURE_RE, equal_at_precision, evaluate, in_text, parse_number, render
from docqa.common import resolve
from docqa.reader import _json_call

MAX_TURNS = 3
CONSTANTS = {0, 1, 2, 3, 4, 100, 1000, 1000000}


class Sum(BaseModel):
    claimed: str
    arithmetic: str


class Fix(BaseModel):
    original: str
    replacement: str
    quote: str
    paragraph: int | None


class Look(BaseModel):
    reasoning: str
    sums: list[Sum]
    outcome: Literal["right", "wrong", "evidence_missing"]
    missing: str


class Repair(Look):
    fix: Fix | None


def run_sum(arithmetic: str, paras: dict[int, str]) -> float | None:
    """The result, if it is plain arithmetic on at least two figures printed in the paragraphs."""
    text = re.sub(r"(?<=\d),(?=\d{3})", "", arithmetic.replace("\u2212", "-").replace("\u00d7", "*"))
    text = re.sub(r"[$%]", "", text.split("=")[0])
    figures = [f.rstrip(",") for f in FIGURE_RE.findall(text)]
    inputs = [f for f in figures if float(f.replace(",", "")) not in CONSTANTS]
    if len(inputs) < 2 or not all(any(in_text(f, t) for t in paras.values()) for f in inputs):
        return None
    try:
        return evaluate(text.strip(), {})
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, TypeError):
        return None


def sums_say(disputed: list[str], sums: list[Sum], paras: dict[int, str]) -> tuple[str, list[dict]]:
    """'match' if every disputed figure is reproduced, 'mismatch' if one comes out otherwise, 'no_sum' if one was not run."""
    rows, states = [], []
    for figure in disputed:
        target = abs(parse_number(figure))
        mine = [s for s in sums if (v := parse_number(s.claimed)) is not None and abs(v) == target]
        results = [y for s in mine if (y := run_sum(s.arithmetic, paras)) is not None]
        state = "no_sum" if not results else "match" if any(equal_at_precision(y, figure) for y in results) else "mismatch"
        states.append(state)
        rows.append({"claimed": figure, "computed": [round(y, 6) for y in results], "state": state})
    for state in ("mismatch", "no_sum"):
        if state in states:
            return state, rows
    return "match", rows


def fix_problem(fix: Fix | None, claim: str, paras: dict[int, str]) -> str:
    if fix is None or not plain_text(fix.replacement):
        return "no corrected detail was given"
    if not plain_text(fix.original) or plain_text(fix.original) not in plain_text(claim):
        return "original is not copied exactly from the claim"
    if plain_text(fix.original) == plain_text(fix.replacement):
        return "the replacement is the same as the original"
    if locate(fix.quote, paras, fix.paragraph) is None:
        return "the quote is not copied exactly from one of the paragraphs"
    return ""


class Auditor:
    def __init__(self, config: dict, version: Literal["repair", "second_look"]):
        self.model, self.version = config["generation"]["model"], version
        self.schema = Repair if version == "repair" else Look
        self.prompts = {"audit": resolve(f"prompts/audit_{version}.txt").read_text(encoding="utf-8").strip(),
                        "rule": resolve("prompts/challenge_rule.txt").read_text(encoding="utf-8").strip()}

    def _ask(self, prompt: str, user: str, schema, num_ctx: int):
        return _json_call(self.model, self.prompts[prompt], user, schema, num_ctx=num_ctx, think=False,
                          max_tokens=900, retries=1)

    def audit(self, claim: str, paras: dict[int, str], disputed: list[str], find: Callable[[str, set[int]], dict[int, str]],
              size: Callable[[str], int]) -> dict:
        """{"outcome", "why", "steps"}; `disputed` are the claimed figures that failed the calculation check."""
        steps, notes = [], []

        def end(outcome: str, why: str) -> dict:
            return {"outcome": outcome, "why": why, "steps": steps}

        for _ in range(MAX_TURNS):
            user = f"Paragraphs:\n{render(paras)}\n\nClaim: {claim}"
            if notes:
                user += "\n\nSo far:\n" + "\n".join(f"- {n}" for n in notes)
            answer = self._ask("audit", user, self.schema, size(user))
            if answer is None:
                steps.append({"outcome": "unreadable"})
                return end("open", "unreadable")
            step = answer.model_dump()
            steps.append(step)
            if answer.outcome == "evidence_missing":
                new = find(answer.missing or claim, set(paras))
                step["found"] = sorted(new)
                if not new:
                    return end("open", "nothing more to find")
                paras = paras | new
                notes.append(f"You searched '{answer.missing}'. New paragraphs: {sorted(new)}.")
                continue
            if answer.outcome == "right":
                state, step["checked"] = sums_say(disputed, answer.sums, paras)
                if state == "match":
                    return end("right", "confirmed")
                if state == "mismatch":
                    return end("wrong", "sum")
                missing = [r["claimed"] for r in step["checked"] if r["state"] == "no_sum"]
                notes.append(f"No usable sum was given for {', '.join(missing)}: write it in sums, using only numbers "
                             "exactly as printed in the paragraphs.")
                continue
            if self.version == "second_look":
                return end("wrong", "said")
            step["problem"] = fix_problem(answer.fix, claim, paras)
            if step["problem"]:
                notes.append(f"Your correction could not be used: {step['problem']}. Audit the claim again.")
                continue
            where = locate(answer.fix.quote, paras, answer.fix.paragraph)
            user = (f"Claim: {claim}\n\nDetail in question: {answer.fix.original}\n\nParagraph {where}:\n{paras[where]}\n\n"
                    f"Passage: {answer.fix.quote}\n\nObjection: it should say: {answer.fix.replacement}")
            ruling = self._ask("rule", user, Ruling, size(user))
            step["ruling"] = ruling.model_dump() if ruling else None
            if ruling and ruling.ruling == "contradicts":
                return end("wrong", "correction")
            notes.append(f"The passage does not show that '{answer.fix.original}' is wrong. Audit the claim again.")
        return end("open", "turns used")
