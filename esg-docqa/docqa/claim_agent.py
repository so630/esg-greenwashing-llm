"""A loop around the claim checks (docqa/claim_check.py) for small models: search again, then recalculate.

search       when a check cannot be grounded or a stated fact was not found, the model chooses to search the report
             or to stop; new paragraphs are added and the checks run again (at most MAX_SEARCHES times).
recalculate  when the computed figure does not match the claimed one, or could not be computed, the model tries
             again (at most MAX_ROUNDS times), in one of two ways that see the same evidence and answer in the same form:
  open       it is shown its calculation, the result, and the claimed figure it has to match. The usual
             self-correction loop; the risk is that it looks for any formula that fits a false claim.
  blind      the claimed figure is masked and it derives the figure afresh. It is told about a figure or formula
             that code could not use, never whether its result matches. A match is then independent evidence.
Code runs every calculation and makes every decision.
"""

from __future__ import annotations

import re
from typing import Callable, Literal

from pydantic import BaseModel

from docqa.claim_check import (FIGURE_RE, Calculation, Check, ClaimChecker, Operand, Parts, _is_calculation, _parses, in_text,
                               run_checks)
from docqa.common import resolve
from docqa.reader import _json_call

MAX_SEARCHES = 2
MAX_ROUNDS = 2
MAX_FIGURES = 2      # figures recalculated per claim
NEW_PARAGRAPHS = 3   # added per search
MASK = "[?]"


class Step(BaseModel):
    action: Literal["search", "stop"]
    query: str


class Derivation(BaseModel):
    operands: list[Operand]
    formula: str


def mask_figure(claim: str, claimed: str) -> str:
    """The claim with every occurrence of the claimed figure (as a whole number, not inside another) hidden."""
    figure = FIGURE_RE.search(claimed)
    if not figure:
        return claim
    target = figure.group(0).replace(",", "")
    return FIGURE_RE.sub(lambda m: MASK if m.group(0).replace(",", "") == target else m.group(0), claim)


def needs_calculation(row: dict) -> bool:
    """Not a figure the claim merely repeats from the document ('70 shares'): the parts check judges those."""
    return not _parses(row["formula"]) or _is_calculation(row["formula"])


def open_points(results: list[dict] | None, parts: list[dict] | None) -> list[str]:
    """What the checks could not settle for lack of evidence. A mismatch is not one: that is for recalculation."""
    points = [f"no usable figures were found to calculate {r['claimed']}" for r in results or []
              if r["holds"] is None and needs_calculation(r)]
    points += [f"not found in the paragraphs: {p['text']}" for p in parts or []
               if p["status"] == "not_stated" and p["kind"] != "inference"]
    return points


def to_recalculate(results: list[dict] | None, claim: str) -> list[int]:
    """Indexes of checks that failed or could not be computed, for a figure the claim does state."""
    return [n for n, r in enumerate(results or [])
            if r["holds"] is not True and needs_calculation(r) and in_text(r["claimed"], claim)
            and len(FIGURE_RE.findall(r["claimed"])) == 1][:MAX_FIGURES]


def usable_problem(row: dict, derivation: Derivation) -> str:
    """Why code could not run a calculation. Says nothing about whether a result matched the claim."""
    if not derivation.operands or not derivation.formula.strip():
        return "no calculation was given"
    return ("the formula could not be run on figures found in the document: use at least two figures copied exactly "
            "from the paragraphs, and only their names in the formula")


class ClaimAgent(ClaimChecker):
    def __init__(self, config: dict):
        super().__init__(config)
        for name in ("agent_step", "agent_derive", "agent_revise"):
            self.prompts[name] = resolve(f"prompts/{name}.txt").read_text(encoding="utf-8").strip()

    def _ask(self, prompt: str, user: str, schema, num_ctx: int, max_tokens: int = 1024):
        return _json_call(self.model, self.prompts[prompt], user, schema, num_ctx=num_ctx, think=False,
                          max_tokens=max_tokens, retries=1)

    def checks(self, paras: dict[int, str], claim: str, num_ctx: int) -> dict:
        context = render(paras)
        calc, parts = self.calculation(context, claim, num_ctx), self.parts(context, claim, num_ctx)
        return state(calc, parts, paras, claim)

    def search(self, now: dict, paras: dict[int, str], claim: str, find: Callable[[str, set[int]], dict[int, str]],
               size: Callable[[str], int]) -> tuple[dict, dict[int, str], list[dict]]:
        """Returns the state of the checks, the paragraphs and the steps after searching."""
        steps = []
        for _ in range(MAX_SEARCHES):
            points = open_points(now["results"], now["parts"])
            if not points:
                break
            user = f"{self.user_turn(render(paras), claim)}\n\nOpen points:\n" + "\n".join(f"- {p}" for p in points)
            if steps:
                user += "\n\nQueries already tried: " + "; ".join(s["query"] for s in steps)
            step = self._ask("agent_step", user, Step, size(user), 128)
            if step is None or step.action == "stop" or not step.query.strip() \
                    or step.query in [s["query"] for s in steps]:
                steps.append({"action": "stop", "query": "", "found": []})
                break
            new = find(step.query, set(paras))
            steps.append({"action": "search", "query": step.query, "found": sorted(new)})
            if not new:
                break
            paras = paras | new
            now = self.checks(paras, claim, size(render(paras) + claim))
        return now, paras, steps

    def recalculate(self, now: dict, paras: dict[int, str], claim: str, mode: Literal["open", "blind"],
                    num_ctx: int) -> tuple[list[dict] | None, list[dict]]:
        """Returns the check results with recalculated ones replaced, and every attempt."""
        results = [dict(r) for r in now["results"]] if now["results"] is not None else None
        attempts = []
        context = render(paras)
        for n in to_recalculate(results, claim):
            row, operands = results[n], now["calculation"]["operands"]
            problem = ""
            for _ in range(MAX_ROUNDS):
                if mode == "blind":
                    user = f"Document:\n{context}\n\nStatement: {mask_figure(claim, row['claimed'])}"
                    user += f"\n\nYour last attempt could not be used: {problem}." if problem else ""
                    answer = self._ask("agent_derive", user, Derivation, num_ctx)
                else:
                    used = "\n".join(f"{o['name']} = {o['value']}  ({o['quote'][:120]})" for o in operands)
                    outcome = (f"The computer got {row['computed']:g}, which does not match the claimed figure."
                               if row["computed"] is not None else f"It failed: {problem or 'the figures could not be used'}.")
                    user = (f"{self.user_turn(context, claim)}\n\nFigure to check: {row['claimed']}\n\n"
                            f"Earlier calculation:\n{used}\nformula: {row['formula']}\n{outcome}")
                    answer = self._ask("agent_revise", user, Derivation, num_ctx)
                if answer is None:
                    break
                check = Check(claimed=row["claimed"], relation=row["relation"], formula=answer.formula)
                new = run_checks(Calculation(operands=answer.operands, checks=[check], other_assertions=True), paras, claim)[0]
                attempts.append({"check": n, **new, "operands": [o.model_dump() for o in answer.operands]})
                if new["holds"] is not None:
                    repeated = row["computed"] is not None and new["computed"] == row["computed"]
                    row = new
                    operands = attempts[-1]["operands"]
                    if new["holds"] or mode == "blind" or repeated:
                        break      # blind: one usable answer is final, or a second try would reveal the outcome
                else:
                    problem = usable_problem(new, answer)
            results[n] = row
        return results, attempts


def render(paras: dict[int, str]) -> str:
    return "\n".join(f"[paragraph id = {i}] {t}" for i, t in paras.items())


def state(calc: Calculation | None, parts: Parts | None, paras: dict[int, str], claim: str) -> dict:
    return {"calculation": calc.model_dump() if calc else None,
            "results": run_checks(calc, paras, claim) if calc else None,
            "parts": [p.model_dump() for p in parts.parts] if parts else None}
