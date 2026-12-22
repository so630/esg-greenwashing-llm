"""Targeted claim checks that sit on top of a chain-of-thought verdict (docs: FinDVer error analysis).

Two failure kinds on FinDVer with gold paragraphs, 17 of 27 errors:
  - the model "computes" a percentage in its head and finds the claimed figure, which is off in the 2nd decimal;
  - the model refutes a true claim because its interpretive part ("strategic", "indicating ...") is not stated.
Two checks, each one model call whose output is checked in code:
  calculation  the model writes operands (quoted from a paragraph) and a formula; Python computes it and
               compares it with the claimed figure at the precision the claim states;
  parts        the claim is split into facts, calculations and inferences, each supported / contradicted /
               not stated; an inference only has to be a reasonable reading of the facts.
`combine` decides in code and falls back to the chain-of-thought label when the checks are not decisive.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from typing import Literal

from pydantic import BaseModel

from docqa.common import resolve
from docqa.reader import _json_call

NUMBER_RE = re.compile(r"\(?-?\$?\s?\d[\d,]*(?:\.\d+)?\)?")
FIGURE_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


class Operand(BaseModel):
    name: str
    value: str
    paragraph: int
    quote: str


class Check(BaseModel):
    claimed: str
    relation: Literal["equal", "more_than", "less_than"]
    formula: str


class Calculation(BaseModel):
    operands: list[Operand]
    checks: list[Check]
    other_assertions: bool


class Part(BaseModel):
    text: str
    kind: Literal["fact", "calculation", "inference"]
    status: Literal["supported", "contradicted", "not_stated"]
    paragraph: int | None
    note: str


class Parts(BaseModel):
    parts: list[Part]


# ---------------------------------------------------------------- numbers
def parse_number(text: str) -> float | None:
    """'$(1,234.5)' -> -1234.5, '12.91%' -> 12.91; None if there is no number."""
    match = NUMBER_RE.search(text.replace("\u2212", "-"))
    if not match:
        return None
    raw = match.group(0)
    negative = raw.startswith("(") and raw.endswith(")") or "-" in raw
    digits = FIGURE_RE.search(raw)
    value = float(digits.group(0).replace(",", ""))
    return -value if negative else value


def decimals(text: str) -> int:
    """Precision the claim states: '95.87%' -> 2, '$6,772' -> 0."""
    digits = FIGURE_RE.search(text)
    if not digits or "." not in digits.group(0):
        return 0
    return len(digits.group(0).split(".")[1])


def in_text(value: str, text: str) -> bool:
    """The operand's figure occurs in the paragraph (commas and currency ignored)."""
    figure = FIGURE_RE.search(value)
    if not figure:
        return False
    plain = lambda s: s.replace(",", "")
    target = plain(figure.group(0))
    return any(plain(f) == target for f in FIGURE_RE.findall(text))


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"abs": abs, "round": round, "min": min, "max": max, "sum": lambda *xs: sum(xs)}


def evaluate(formula: str, names: dict[str, float]) -> float:
    """Arithmetic only: numbers, operand names, + - * / **, abs/round/min/max/sum."""
    def run(node):
        if isinstance(node, ast.Expression):
            return run(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name) and node.id in names:
            return names[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](run(node.left), run(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](run(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
            return _FUNCS[node.func.id](*(run(a) for a in node.args))
        raise ValueError(f"not allowed: {ast.dump(node)[:60]}")
    return float(run(ast.parse(formula, mode="eval")))


def run_checks(calc: Calculation, paragraphs: dict[int, str]) -> list[dict]:
    """Each check -> {"claimed", "computed", "holds": True/False/None}; None when it cannot be run or grounded."""
    values, grounded = {}, {}
    for op in calc.operands:
        value = parse_number(op.value)
        if value is not None:
            values[op.name] = value
            grounded[op.name] = in_text(op.value, paragraphs.get(op.paragraph, ""))
    results = []
    for check in calc.checks:
        row = {"claimed": check.claimed, "relation": check.relation, "formula": check.formula,
               "computed": None, "holds": None}
        claimed = parse_number(check.claimed)
        used = {n.id for n in ast.walk(ast.parse(check.formula, mode="eval")) if isinstance(n, ast.Name)} \
            if _parses(check.formula) else set()
        used -= set(_FUNCS)
        if not _is_calculation(check.formula):
            results.append(row)   # a figure read off the page: the parts check judges it, with its scale
            continue
        if not _single_figure(check.claimed):
            results.append(row)   # 'lower revenue in 2023' or two figures at once: nothing to compare against
            continue
        if claimed is None or not used or not used <= set(values) or not all(grounded[n] for n in used):
            results.append(row)   # an operand missing or not found in its paragraph: no decision
            continue
        try:
            computed = evaluate(check.formula, values)
        except (ValueError, ZeroDivisionError, OverflowError, TypeError):
            results.append(row)
            continue
        if math.isnan(computed) or math.isinf(computed):
            results.append(row)
            continue
        row["computed"] = round(computed, 6)
        if check.relation == "more_than":
            row["holds"] = computed > claimed
        elif check.relation == "less_than":
            row["holds"] = computed < claimed
        else:   # equal at the claim's precision: half a unit of its last digit
            tolerance = 0.5 * 10 ** -decimals(check.claimed) + 1e-9
            row["holds"] = abs(abs(computed) - abs(claimed)) <= tolerance
        results.append(row)
    return results


def _is_calculation(formula: str) -> bool:
    """Arithmetic on at least two operands. One operand, bare or scaled ('x / 1000', 'abs(x)'), is a figure read
    off the page: its scale is the parts check's to judge, since a wrong guess at it would refute a true claim."""
    if not _parses(formula):
        return False
    tree = ast.parse(formula, mode="eval")
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} - set(_FUNCS)
    return len(names) >= 2 and any(isinstance(n, (ast.BinOp, ast.Call)) for n in ast.walk(tree))


def _single_figure(claimed: str) -> bool:
    """'95.87%', 'over $1,000.0 million': one figure with at most a few words of unit or scale."""
    words = re.findall(r"[A-Za-z]+", claimed)
    return len(FIGURE_RE.findall(claimed)) == 1 and len(words) <= 3


def _parses(formula: str) -> bool:
    try:
        ast.parse(formula, mode="eval")
        return True
    except SyntaxError:
        return False


# ---------------------------------------------------------------- the checker
class ClaimChecker:
    def __init__(self, config: dict):
        self.model = config["generation"]["model"]
        self.prompts = {n: resolve(f"prompts/{n}.txt").read_text(encoding="utf-8").strip()
                        for n in ("claim_calculation", "claim_parts")}

    @staticmethod
    def user_turn(context: str, claim: str) -> str:
        return f"Document:\n{context}\n\nClaim: {claim}"

    def calculation(self, context: str, claim: str, num_ctx: int) -> Calculation | None:
        return _json_call(self.model, self.prompts["claim_calculation"], self.user_turn(context, claim), Calculation,
                          num_ctx=num_ctx, think=False, max_tokens=2048, retries=1)

    def parts(self, context: str, claim: str, num_ctx: int) -> Parts | None:
        return _json_call(self.model, self.prompts["claim_parts"], self.user_turn(context, claim), Parts,
                          num_ctx=num_ctx, think=False, max_tokens=2048, retries=1)


def decide_calculation(results: list[dict], other_assertions: bool) -> str | None:
    """A grounded check that fails refutes; all checks holding entail a claim that says nothing else."""
    if any(r["holds"] is False for r in results):
        return "refuted"
    if results and all(r["holds"] for r in results) and not other_assertions:
        return "entailed"
    return None


def decide_parts(parts: list[dict], calculations_hold: bool) -> str | None:
    """Any contradicted part refutes; every fact supported (and no inference contradicted) entails.
    Calculation parts are left to code when code checked them."""
    judged = [p for p in parts if not (p["kind"] == "calculation" and calculations_hold)]
    if not judged:
        return None
    if any(p["status"] == "contradicted" for p in judged):
        return "refuted"
    facts = [p for p in judged if p["kind"] != "inference"]
    if facts and all(p["status"] == "supported" for p in facts):
        return "entailed"
    return None


def combine(cot_label: str | None, calc: list[dict] | None, other_assertions: bool,
            parts: list[dict] | None, use: tuple[str, ...] = ("calculation", "parts")) -> tuple[str | None, str]:
    """Final label and which step decided it."""
    if "calculation" in use and calc is not None:
        label = decide_calculation(calc, other_assertions)
        if label:
            return label, "calculation"
    if "parts" in use and parts is not None:
        holds = bool(calc) and all(r["holds"] for r in calc) if "calculation" in use else False
        label = decide_parts(parts, holds)
        if label:
            return label, "parts"
    return cot_label, "cot"
