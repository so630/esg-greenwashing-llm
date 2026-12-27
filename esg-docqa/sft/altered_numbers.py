"""Altered-number claims for fine-tuning the calculation step, from filings outside FinDVer.

Source: beibeifeng/edgar-verified-tables (CC0): tables of 100 10-K filings whose figures carry their XBRL label,
period, scale and sign, so the right row and period of every figure is known. Companies in FinDVer are dropped (by
SEC company id and by ticker).

For each fact (a change, share, sum, ...) code computes the answer and writes a pair of claims with the same wording
and precision: one true, one with a single altered figure. The pair's wording being equal, the label cannot be read
off the style. Alterations: near miss, swapped digits, wrong base, wrong row, wrong period, flipped direction.
Every claim is checked by docqa.claim_check.run_checks, the code that uses the model's output at test time.

python -m sft.altered_numbers download
python -m sft.altered_numbers build
python -m sft.altered_numbers audit
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal

from docqa.claim_check import Calculation, evaluate, parse_number, run_checks
from docqa.common import resolve

SOURCE = "datasets/beibeifeng/edgar-verified-tables/data/"
RAW = resolve("data/external/edgar_tables")
OUT = resolve("data/sft/altered_numbers")
FINDVER = resolve("data/external/findver/financial_reports")
MAX_TABLE, MAX_CONTEXT = 3500, 9000      # characters; figures cost about a token per digit
PER_TABLE, PER_COMPANY = 4, 60           # facts, so that no table or company dominates
VAL_SHARE = 0.12                         # of companies
GENERIC = re.compile(r"^(total|other|others|balance|beginning balance|ending balance|net|subtotal|thereafter|"
                     r"amount|value|basic|diluted|current|noncurrent|non-current|u\.?s\.?|foreign|federal|state|domestic|"
                     r"international|low|high|cost|gross|minimum|maximum|carrying (amount|value)|fair value|20\d\d)\b.{0,12}$",
                     re.IGNORECASE)
VAGUE = re.compile(r"^(consolidated|as (reported|of)\b.*|balances?,? (at|as of)\b.*|.*\b(december|january|june|september) \d*,?$|"
                   r"(the )?(united states|united kingdom|canada|china|japan|germany|europe|asia|emea|americas|"
                   r"north america|latin america|asia pacific|rest of (the )?world|all other|corporate|eliminations?)"
                   r"( and .*)?)$", re.IGNORECASE)
MONTHS = "January February March April May June July August September October November December".split()


# ---------------------------------------------------------------- source
def download() -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem(token=False)
    RAW.mkdir(parents=True, exist_ok=True)
    columns = {"tables": ["table_id", "filing_id", "table_index", "title", "unit_header", "statement_category",
                          "grid_json"], "filings": None, "cells": None, "equations": None}
    for name, keep in columns.items():
        parts = []
        for path in sorted(fs.glob(f"{SOURCE}{name}/*.parquet")):
            with fs.open(path, block_size=1 << 20) as handle:      # the image column is never fetched
                parts.append(pq.ParquetFile(handle).read(columns=keep))
        pq.write_table(pa.concat_tables(parts), RAW / f"{name}.parquet")
        print(name, sum(p.num_rows for p in parts))


def load(name: str) -> list[dict]:
    import pyarrow.parquet as pq
    return pq.read_table(RAW / f"{name}.parquet").to_pylist()


def findver_companies() -> tuple[set[int], set[str]]:
    ciks, tickers = set(), set()
    for path in FINDVER.glob("*.json"):
        with path.open(encoding="utf-8") as handle:
            match = re.search(r"edgar/data/(\d+)/", handle.read(3000))
        if not match:
            raise ValueError(f"no company id in {path.name}: cannot rule out overlap")
        ciks.add(int(match.group(1)))
        tickers.add(re.split(r"-20\d\d-", path.name)[0].split("-")[0])
    return ciks, tickers


# ---------------------------------------------------------------- tables in FinDVer's text format
def render(table: dict) -> str:
    """'| Sales | $ | 541.5 | $ | 506.2 |', with '$', ')' and '%' in cells of their own and empty cells dropped."""
    lines = []
    for row in json.loads(table["grid_json"]):
        cells = []
        for cell in row:
            text = re.sub(r"\s+", " ", cell["text"]).strip()
            match = re.fullmatch(r"(\$)?\s*(\(?-?[\d,.]+)\s*(\))?\s*(%)?\s*(\))?", text)
            if match and re.search(r"\d", text):
                cells += [g for g in match.groups() if g]
            elif text:
                cells.append(text)
        if cells:
            lines.append("| " + " | ".join(cells) + " |")
    head = " ".join(t for t in (table["title"], table["unit_header"]) if t).strip()
    return (head + "\n\n" if head else "") + "\n".join(lines)


def clean_label(text: str) -> str:
    text = re.sub(r"\s*\((?:\d{1,2}|[a-z])\)", "", text or "")          # footnote marks
    return re.sub(r"\s+", " ", text).strip(" :*†-–—")


def lower_first(label: str) -> str:
    first, *rest = label.split(" ")
    if rest and rest[0][:1].isupper():
        return label                                       # a proper name or a title: 'United States', 'Azure Cloud'
    if label.isupper():
        return label.lower()
    return label[0].lower() + label[1:] if first[1:].islower() and len(first) > 1 else label


def company_name(text: str) -> str:
    text = re.sub(r"\s*/[A-Z]{2,3}/?$", "", text)
    text = re.sub(r"[,.]? (Inc|Corp|Corporation|Co|Company|plc|Ltd)\b\.?", "", text, flags=re.IGNORECASE).strip(" ,&.")
    return " ".join(w.capitalize() if len(w) > 3 else w for w in text.split()) if text.isupper() and " " in text else text


def slug(label: str, year: str) -> str:
    words = re.findall(r"[a-z0-9]+", label.lower())[:6]
    name = "_".join(words)
    return f"{'x_' if name[:1].isdigit() else ''}{name}_{year}"


# ---------------------------------------------------------------- facts
def series(cells: list[dict], text: str) -> list[dict]:
    """Rows of one table as {label, tag, scale, unit, points: [{year, when, value, text, ...}]}, newest first.
    A row is kept only if each period has one figure and the label says what the figure is."""
    rows = defaultdict(list)
    for c in cells:
        rows[c["row_idx"]].append(c)
    out = []
    for idx, row in rows.items():
        label = clean_label(row[0]["row_label"])
        if not 4 <= len(label) <= 90 or GENERIC.match(label) or re.search(r"\b(19|20)\d\d\b", label) or not re.search(r"[A-Za-z]{3}", label):
            continue
        if len({(c["gaap_tag"], c["unit"], c["ix_scale"], c["dimensions_json"]) for c in row}) != 1:
            continue
        dims = json.loads(row[0]["dimensions_json"] or "[]")
        words = set(re.findall(r"[a-z]{4,}", label.lower()))
        if dims and not all(any(w[:5] in d["member"].lower() for w in words) for d in dims):
            continue                                       # a segment the label does not name
        name = re.sub(r"^(add|less|plus|deduct)\s*:\s*|\s*\(notes? [\w, ]+\)", "", label, flags=re.IGNORECASE)   # how a claim calls it: 'net sales for iPhone'
        measure = clean_label(re.sub(r"\[.*?\]", "", row[0]["gaap_label"] or ""))
        if dims:
            if not 4 <= len(measure) <= 50 or "," in measure or GENERIC.match(measure):
                continue
            if not set(re.findall(r"[a-z]{4,}", measure.lower())) & words:
                name = f"{lower_first(measure)} for {label}"
        if len(name) < 4 or VAGUE.match(name) or GENERIC.match(name):
            continue
        points = [p for p in map(point, row) if p]
        spans = {p["kind"] for p in points}
        if len(points) != len(row) or len(spans) != 1 or len({p["year"] for p in points}) != len(points):
            continue
        out.append({"row": idx, "label": label, "name": name, "tag": row[0]["gaap_tag"], "unit": row[0]["unit"],
                    "scale": row[0]["ix_scale"] or 0, "points": sorted(points, key=lambda p: p["end"], reverse=True)})
    counts = Counter(clean_label(x.split(" | ")[0].lstrip("| ")).lower() for x in text.splitlines())   # every row
    return [r for r in out if counts[r["label"].lower()] == 1]


def point(c: dict) -> dict | None:
    value = parse_number(re.sub(r"\$\s*", "", c["raw_display_text"] or ""))
    header = c["col_header"] or ""
    years = re.findall(r"\b(20\d\d)\b", re.sub(r",(?=20\d\d)", ", ", header))
    if value is None or value == 0 or len(set(years)) != 1 or not c["end_date"]:
        return None
    y, m, d = (int(x) for x in c["end_date"].split("-"))
    if int(years[0]) != y and not (m <= 2 and int(years[0]) == y - 1):
        return None                                        # the header and the tag disagree on the period
    if c["period_type"] == "duration":
        from datetime import date
        s = date.fromisoformat(c["start_date"])
        if not 350 <= (date(y, m, d) - s).days <= 380:
            return None
        when = years[0] if m == 12 else f"fiscal {years[0]}"
        kind = "year"
    else:
        dated = MONTHS[m - 1].lower() in header.lower() and str(d) in header
        if m != 12 and not dated:
            return None
        when, kind = f"{MONTHS[m - 1]} {d}, {y}", "date"
    shown = re.sub(r"[\s$%]", "", c["raw_display_text"])
    if value < 0 and not shown.endswith(")"):
        shown += ")" if shown.startswith("(") else ""
    return {"year": years[0], "end": c["end_date"], "when": when, "kind": kind, "value": value, "text": shown,
            "cell": c["cell_id"]}


def rounded(x: float, places: int) -> Decimal:
    return Decimal(repr(x)).quantize(Decimal(1).scaleb(-places), ROUND_HALF_UP)


def fmt(x: Decimal) -> str:
    return f"{abs(x):,}"


def same_sign(points: list[dict]) -> bool:
    return len({p["value"] > 0 for p in points}) == 1


def magnitude_ok(row: dict, points: list[dict]) -> bool:
    """Negative figures only where the label reads as an amount: 'net cash used in ...', 'net loss'."""
    return same_sign(points) and (points[0]["value"] > 0
                                  or bool(re.search(r"\bused\b|\bloss(es)?\b|purchase|payment|repurchase", row["label"], re.I)))


SCALE = {0: "", 3: "thousand", 6: "million", 9: "billion"}


def money(x: Decimal, scale: int) -> str:
    return f"${fmt(x)}" + (f" {SCALE[scale]}" if scale else "")


def operand(row: dict, p: dict, table: int) -> dict:
    return {"name": slug(row["label"], p["year"]), "value": p["text"], "paragraph": table,
            "quote": f"{row['label']} | {p['text']}"}


def fact(rng: random.Random, kind: str, rows: list[dict], table: int, equations: list) -> dict | None:
    """One computed statement: wording with {figure} slots, the formula of each slot, and wrong-but-plausible values."""
    pick = lambda pool: rng.choice(pool) if pool else None
    multi = [r for r in rows if len(r["points"]) >= 2]
    usd = [r for r in multi if r["unit"] == "USD" and r["scale"] in SCALE]

    if kind in ("pct_change", "difference", "change_both"):
        row = pick([r for r in (multi if kind == "pct_change" else usd) if magnitude_ok(r, r["points"])
                    and "percent" not in r["label"].lower() and r["unit"] not in ("pure", "")])
        if not row:
            return None
        i, j = sorted(rng.sample(range(len(row["points"])), 2)) if rng.random() < .3 else (0, 1)
        new, old = row["points"][i], row["points"][j]
        a, b = operand(row, new, table), operand(row, old, table)
        up = abs(new["value"]) > abs(old["value"])
        hi, lo = (a, b) if up else (b, a)
        if new["value"] == old["value"]:
            return None
        sign = "" if new["value"] > 0 else "-"             # both negative: change in the amount
        pct = {"formula": f"({hi['name']} - {lo['name']}) / {b['name']} * 100", "type": "%"}
        amount = {"formula": f"{sign}({hi['name']} - {lo['name']})", "type": "$", "scale": row["scale"]}
        near_rows = [r for r in multi if r is not row and len(r["points"]) > j and magnitude_ok(r, r["points"])]
        n, o = abs(new["value"]), abs(old["value"])
        wrong = lambda x, y: {"%": abs(x - y) / y * 100, "$": abs(x - y)}
        traps = {"wrong_base": {"%": abs(n - o) / n * 100}}
        if near_rows:
            r = rng.choice([r for r in near_rows if r["scale"] == row["scale"]] or near_rows)
            traps["wrong_row"] = wrong(abs(r["points"][i]["value"]), abs(r["points"][j]["value"]))
        rest = [p for k, p in enumerate(row["points"]) if k not in (i, j)]
        if rest:
            other = abs(rest[0]["value"])
            traps["wrong_period"] = wrong(n, other) if rng.random() < .5 else wrong(o, other)
        slots = {"pct_change": [pct], "difference": [amount], "change_both": [amount, pct]}[kind]
        return {"rows": [row], "operands": [a, b], "slots": slots, "traps": traps, "up": up, "new": new, "old": old}

    if kind in ("share", "share_change"):
        by_cell = {p["cell"]: (r, p) for r in rows for p in r["points"]}
        options = []
        for eq in equations:
            parent = by_cell.get(eq["parent_cell_id"])
            for term in json.loads(eq["terms_json"]):
                child = by_cell.get(term["child_cell_id"])
                if parent and child and term["weight"] == 1 and 0 < child[1]["value"] < parent[1]["value"]:
                    options.append((child, parent))
        if not options:
            return None
        (child, cp), (parent, pp) = rng.choice(options)
        ops = [operand(child, cp, table), operand(parent, pp, table)]
        if kind == "share":
            traps = {}
            others = [c for (c, p), (q, qp) in options if q is parent and qp is pp and c is not child]
            if others:
                o = next(p for p in rng.choice(others)["points"] if p["year"] == pp["year"])
                traps["wrong_row"] = {"%": o["value"] / pp["value"] * 100}
            for c2 in child["points"]:
                p2 = next((p for p in parent["points"] if p["year"] == c2["year"]), None)
                if c2 is not cp and p2 and c2["value"] > 0 and p2["value"] > 0:
                    traps["wrong_period"] = {"%": c2["value"] / p2["value"] * 100}
            return {"rows": [child, parent], "operands": ops, "traps": traps, "up": None, "new": cp, "old": None,
                    "slots": [{"formula": f"{ops[0]['name']} / {ops[1]['name']} * 100", "type": "%"}]}
        prev = [(c, p) for c in child["points"] for p in parent["points"]
                if c["year"] == p["year"] and c["end"] < cp["end"] and 0 < c["value"] < p["value"]]
        if not prev:
            return None
        c2, p2 = prev[0]
        ops += [operand(child, c2, table), operand(parent, p2, table)]
        now, then = cp["value"] / pp["value"] * 100, c2["value"] / p2["value"] * 100
        x, y = f"{ops[0]['name']} / {ops[1]['name']}", f"{ops[2]['name']} / {ops[3]['name']}"
        up = now > then
        return {"rows": [child, parent], "operands": ops, "up": up, "new": cp, "old": c2,
                "traps": {"wrong_base": {"pp": abs(now - then) / then * 100}},
                "slots": [{"formula": f"({x} - {y}) * 100" if up else f"({y} - {x}) * 100", "type": "pp"}]}

    if kind == "average":
        row = pick([r for r in usd if len(r["points"]) >= 3 and magnitude_ok(r, r["points"])
                    and r["points"][0]["kind"] == "year"])
        if not row:
            return None
        pts = row["points"][:3]
        ops = [operand(row, p, table) for p in pts]
        sign = "" if pts[0]["value"] > 0 else "-"
        v = [abs(p["value"]) for p in pts]
        return {"rows": [row], "operands": ops, "up": None, "new": pts[0], "old": pts[-1],
                "traps": {"wrong_base": {"$": sum(v) / 2}, "wrong_period": {"$": (v[0] + v[1]) / 2}},
                "slots": [{"formula": f"{sign}({' + '.join(o['name'] for o in ops)}) / 3", "type": "$",
                           "scale": row["scale"]}]}

    if kind == "sum":
        first = pick([r for r in usd if r["points"][0]["value"] > 0])
        others = [r for r in usd if first and r is not first and r["scale"] == first["scale"] and "total" not in
                  (r["label"] + first["label"]).lower() and r["points"][0]["value"] > 0
                  and r["points"][0]["end"] == first["points"][0]["end"]
                  and r["points"][0]["kind"] == first["points"][0]["kind"] and abs(r["row"] - first["row"]) <= 4]
        if not others:
            return None
        second = rng.choice(others)
        k = rng.randrange(min(len(first["points"]), len(second["points"])))
        p, q = first["points"][k], second["points"][k]
        if p["year"] != q["year"] or min(p["value"], q["value"]) <= 0:
            return None
        ops = [operand(first, p, table), operand(second, q, table)]
        traps = {"wrong_base": {"$": abs(p["value"] - q["value"])}}
        k2 = 1 - k if k < 2 else 0
        if k2 < min(len(first["points"]), len(second["points"])):
            traps["wrong_period"] = {"$": abs(first["points"][k2]["value"] + second["points"][k2]["value"])}
        return {"rows": [first, second], "operands": ops, "traps": traps, "up": None, "new": p, "old": None,
                "slots": [{"formula": f"{ops[0]['name']} + {ops[1]['name']}", "type": "$", "scale": first["scale"]}]}
    return None


# ---------------------------------------------------------------- wording
def word(rng: random.Random, kind: str, f: dict, company: str, about: str) -> str:
    """A sentence with {0}, {1} for the figures and {up}/{Up}/{rose} for the direction."""
    c = rng.random()
    own = rng.choice([f"{company}'s ", "the Company's ", "the company's "]) if c < .55 else "the " if c < .85 else ""
    names = [lower_first(r["name"]) for r in f["rows"]]
    x = own + names[0]
    new, old = f["new"], f["old"]
    year = new["kind"] == "year"
    at = "in" if year else "as of"
    a = about + " " if about else ""
    if kind in ("pct_change", "difference", "change_both"):
        span = f"from {old['when']} to {new['when']}"
        pool = [f"The {{up}} in {x} {span} was {a}{{0}}.", f"{x} {{rose}} by {a}{{0}} {span}.",
                f"{span}, {x} {{rose}} by {a}{{0}}.", f"Between {old['when']} and {new['when']}, {x} {{rose}} by {a}{{0}}.",
                f"{x} {{rose}} {a}{{0}} {at} {new['when']} compared to {old['when']}."]
        if kind == "pct_change":
            pool += [f"The percentage {{up}} in {x} {span} is {a}{{0}}.", f"The percentage {{up}} of {x} {span} was {a}{{0}}."]
        if kind == "change_both":
            pool = [f"{x} {{rose}} by {{0}} {span}, which is {a}{{1}}.", f"{span}, {x} {{rose}} by {{0}}, or {a}{{1}}.",
                    f"The {{up}} in {x} {span} was {{0}}, representing {a}{{1}}."]
    elif kind == "share":
        y = names[1]
        pool = [f"{x} represented {a}{{0}} of {y} {at} {new['when']}.", f"{at} {new['when']}, {x} accounted for {a}{{0}} of {y}.",
                f"{x} as a percentage of {y} {at} {new['when']} was {a}{{0}}."]
    elif kind == "share_change":
        y = names[1]
        pool = [f"{x} as a percentage of {y} {{rose}} by {a}{{0}} from {old['when']} to {new['when']}.",
                f"The share of {names[0]} in {y} {{rose}} by {a}{{0}} between {old['when']} and {new['when']}."]
    elif kind == "average":
        pool = [f"The average annual {names[0]} from {old['when']} to {new['when']} was {a}{{0}}.",
                f"Over the three years {old['when']} to {new['when']}, {x} averaged {a}{{0}} per year."]
    else:
        pool = [f"The sum of {names[0]} and {names[1]} {at} {new['when']} was {a}{{0}}.",
                f"{at} {new['when']}, {names[0]} and {names[1]} together totaled {a}{{0}}.",
                f"The combined {names[0]} and {names[1]} {at} {new['when']} amounted to {a}{{0}}."]
    text = rng.choice(pool)
    return text[0].upper() + text[1:]


def fill(text: str, figures: list[str], up: bool | None, verbs: tuple[str, str, str, str]) -> str:
    out = text.replace("{up}", verbs[0] if up else verbs[1]).replace("{rose}", verbs[2] if up else verbs[3])
    for i, figure in enumerate(figures):
        out = out.replace(f"{{{i}}}", figure)
    return out


# ---------------------------------------------------------------- alterations
def alter(rng: random.Random, kind: str, true: Decimal, places: int, slot: dict, traps: dict) -> Decimal | None:
    unit = Decimal(1).scaleb(-places)
    if kind == "near":
        room = max(1, int(abs(true) * Decimal("0.005") / unit))     # up to 0.5% away, at least one last digit
        value = true + rng.choice((-1, 1)) * unit * rng.randint(1, min(room, 30))
    elif kind == "swap":
        digits = str(abs(true))
        spots = [i for i in range(len(digits) - 1) if digits[i].isdigit() and digits[i + 1].isdigit()
                 and digits[i] != digits[i + 1] and not (i == 0 and digits[1] == "0")]
        if not spots:
            return None
        i = rng.choice(spots)
        value = Decimal(digits[:i] + digits[i + 1] + digits[i] + digits[i + 2:])
    elif kind in traps and slot["type"] in traps[kind]:
        x = traps[kind][slot["type"]] / slot.get("divide", 1)
        value = rounded(x, places)
    else:
        return None
    return value if value > 0 and value != true and value < 10 ** 9 else None


# ---------------------------------------------------------------- targets
def reasoning(f: dict, texts: list[str], values: list[float], ok: list[bool], flipped: bool, label: str) -> str:
    """The verdict target: figures read, formula, result, comparison, in the authors' closing format."""
    lines = ["Figures from the document:"]
    lines += [f"- {o['name']} = {o['value']} (paragraph {o['paragraph']})" for o in f["operands"]]
    lines.append("Calculation and comparison with the statement:")
    for slot, text, value, good in zip(f["slots"], texts, values, ok):
        lines.append(f"- {slot['formula']} = {value:,.4f}. The statement says {text}: "
                     + ("this matches at the stated precision." if good else "this does not match at the stated precision."))
    if f["up"] is not None:
        lines.append(f"- The figure {'increased' if f['up'] else 'decreased'} over the period, "
                     + ("the opposite of" if flipped else "in line with") + " the direction in the statement.")
    lines.append(f"Therefore, the statement is {label}.")
    return "\n".join(lines)


# ---------------------------------------------------------------- build
KINDS = {"pct_change": 38, "difference": 18, "change_both": 10, "share": 14, "share_change": 6, "average": 6, "sum": 8}
ALTERATIONS = {"near": 40, "swap": 10, "wrong_base": 14, "wrong_row": 14, "wrong_period": 12, "flip": 10}


def make_context(rng: random.Random, gold: dict, tables: list[dict], rows: list[dict]) -> list[dict] | None:
    """The gold table among others of the same filing (nearest and same-topic first), in random order. A table that
    gives another figure under the same label is left out: the claim would be ambiguous."""
    labels = {r["label"].lower() for r in rows}
    known = {(r["label"].lower(), p["year"]): abs(p["value"]) for r in rows for p in r["points"]}
    size, chosen = len(gold["text"]), [gold]
    want = rng.randint(3, 9)
    pool = sorted((t for t in tables if t is not gold),
                  key=lambda t: abs(t["index"] - gold["index"]) + rng.uniform(0, 12) - 8 * bool(labels & t["labels"]))
    for t in pool:
        clash = any((lab, yr) in known and abs(val) != known[lab, yr] for lab, yr, val in t["figures"])
        loose = labels & t["labels"] and not any((lab, yr) in known for lab, yr, _ in t["figures"])
        if clash or loose or size + len(t["text"]) > MAX_CONTEXT:
            continue
        chosen.append(t)
        size += len(t["text"])
        if len(chosen) > want:
            break
    rng.shuffle(chosen)
    return chosen if len(chosen) >= 2 else None


def build(seed: int, target: int) -> None:
    rng = random.Random(seed)
    ciks, tickers = findver_companies()
    filings = load("filings")
    kept = [f for f in filings if int(f["cik"]) not in ciks and re.split(r"[-.]", f["ticker"])[0] not in tickers]
    dropped = sorted(f["ticker"] for f in filings if f not in kept)
    companies = sorted({f["cik"] for f in kept})
    val = set(rng.sample(companies, round(len(companies) * VAL_SHARE)))
    cells, equations = defaultdict(list), defaultdict(list)
    for c in load("cells"):
        cells[c["table_id"]].append(c)
    for e in load("equations"):
        if e["passed"]:
            equations[e["table_id"]].append(e)
    by_filing = defaultdict(list)
    ids = {f["filing_id"] for f in kept}
    for t in load("tables"):
        if t["filing_id"] not in ids:
            continue
        text = render(t)
        if not 80 <= len(text) <= MAX_TABLE:
            continue
        facts = cells[t["table_id"]]
        figures = {(clean_label(c["row_label"]).lower(), y, parse_number(c["raw_display_text"] or "") or 0.0)
                   for c in facts for y in set(re.findall(r"20\d\d", c["col_header"] or ""))}
        by_filing[t["filing_id"]].append({"id": t["table_id"], "index": t["table_index"], "text": text,
                                          "labels": {clean_label(c["row_label"]).lower() for c in facts},
                                          "figures": figures, "rows": series(facts, text)})
    prompt = resolve("prompts/claim_calculation.txt").read_text(encoding="utf-8").strip()
    from evaluation.findver import COT_SYSTEM
    rejected, out, seen = Counter(), [], set()
    quota = Counter()
    names = {f["filing_id"]: f for f in kept}
    order = [(fid, t) for fid, ts in by_filing.items() for t in ts if t["rows"]] * PER_TABLE
    rng.shuffle(order)
    for fid, table in order:
        if len(out) >= 2 * target:
            break
        if quota[fid] >= PER_COMPANY:
            continue
        kind = rng.choices(list(KINDS), KINDS.values())[0]
        f = fact(rng, kind, table["rows"], table["index"], equations[table["id"]])
        if f is None:
            rejected["no such fact in table"] += 1
            continue
        key = (table["id"], kind, tuple(sorted(o["name"] for o in f["operands"])))
        if key in seen or len({o["name"] for o in f["operands"]}) != len(f["operands"]):
            rejected["duplicate"] += 1
            continue
        context = make_context(rng, table, by_filing[fid], f["rows"])
        if context is None:
            rejected["no context"] += 1
            continue
        pair = make_pair(rng, kind, f, names[fid], context)
        if isinstance(pair, str):
            rejected[pair] += 1
            continue
        seen.add(key)
        quota[fid] += 1
        for row in pair:
            row.update(pair=f"an-{len(out) // 2:05d}", company=names[fid]["company_name"], cik=names[fid]["cik"],
                       filing=names[fid]["accession_number"], split="val" if names[fid]["cik"] in val else "train")
        out += pair
    OUT.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        rows = [r for r in out if r["split"] == split]
        rng.shuffle(rows)
        for n, r in enumerate(rows):
            r["id"] = f"{r['pair']}-{'t' if r['label'] == 'entailed' else 'f'}"
        with (OUT / f"{split}.jsonl").open("w", encoding="utf-8") as h:
            h.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        for task in ("calculation", "verdict"):
            with (OUT / f"{split}_{task}_messages.jsonl").open("w", encoding="utf-8") as h:
                for r in rows:
                    document = "\n".join(f"[paragraph id = {p['id']}] {p['text']}" for p in r["context"])
                    if task == "calculation":     # as docqa.claim_check.ClaimChecker sends it
                        system, user = prompt, f"Document:\n{document}\n\nClaim: {r['claim']}"
                        answer = json.dumps(r["calculation"], ensure_ascii=False)
                    else:                         # as evaluation.findver verify sends it
                        system = COT_SYSTEM
                        user = (f"Financial Document:\n{document}\n\nStatement to verify: {r['claim']}\n\n"
                                "Let's think step by step to verify the given statement.")
                        answer = r["reasoning"]
                    h.write(json.dumps({"id": r["id"], "messages": [{"role": "system", "content": system},
                            {"role": "user", "content": user}, {"role": "assistant", "content": answer}]},
                            ensure_ascii=False) + "\n")
    print(f"companies {len(filings)}, dropped for FinDVer overlap {len(dropped)}: {dropped}")
    print("claims", Counter((r["split"], r["label"]) for r in out))
    print("rejected", dict(rejected))


def make_pair(rng: random.Random, kind: str, f: dict, filing: dict, context: list[dict]) -> list[dict] | str:
    names = {o["name"]: parse_number(o["value"]) for o in f["operands"]}
    texts, places = [], []
    for slot in f["slots"]:
        if slot["type"] == "$":
            scale = slot["scale"]
            value = abs(evaluate(slot["formula"], names))
            if scale in (3, 6) and value >= 1000 and rng.random() < .35:     # restated one scale up
                slot.update(formula=f"({slot['formula']}) / 1000", divide=1000, scale=scale + 3)
                places.append(rng.choice((1, 2)))
            else:
                shown = max(len(o["value"].strip("()").partition(".")[2]) for o in f["operands"])
                places.append(1 if kind == "average" and rng.random() < .6 else shown)
        else:
            places.append(rng.choices((2, 1, 0), (70, 22, 8))[0])
    values = [evaluate(s["formula"], names) for s in f["slots"]]
    if any(v <= 0 for v in values):
        return "sign"
    true = [rounded(v, p) for v, p in zip(values, places)]
    if any(t == 0 or (s["type"] != "$" and t > 1000) for t, s in zip(true, f["slots"])):
        return "zero or huge figure"
    # the claim's precision must decide it: a value on the rounding edge is left out
    if any(abs(abs(Decimal(repr(v)) - t) - Decimal("0.5").scaleb(-p)) < Decimal("1e-6") for v, t, p in zip(values, true, places)):
        return "rounding edge"
    show = lambda x, s: money(x, s["scale"]) if s["type"] == "$" else f"{fmt(x)}%" if s["type"] == "%" \
        else f"{fmt(x)} percentage points"
    order = rng.sample(list(ALTERATIONS), len(ALTERATIONS))
    first = rng.choices(list(ALTERATIONS), ALTERATIONS.values())[0]
    slot_at = rng.randrange(len(true))
    cut = Decimal(repr(values[slot_at])).quantize(Decimal(1).scaleb(-places[slot_at]), ROUND_DOWN)
    wrong, used = None, None
    for alteration in [first, *[a for a in order if a not in (first, "flip")]]:
        if alteration == "flip":
            if f["up"] is not None:
                wrong, used = list(true), "flip"
                break
            continue
        x = alter(rng, alteration, true[slot_at], places[slot_at], f["slots"][slot_at], f["traps"])
        if x == cut:
            continue                      # 3.7157 given as 3.71: truncated, which annotators often accept as true
        if x is not None and (f["slots"][slot_at]["type"] == "$" or x <= 1000):
            wrong, used = [x if i == slot_at else t for i, t in enumerate(true)], alteration
            break
    if wrong is None:
        return "no alteration"
    gap = abs(wrong[slot_at] - true[slot_at]) / true[slot_at]
    about = rng.choice(["approximately", "approximately", "about"]) if (used == "flip" or gap > Decimal("0.03")) \
        and rng.random() < .3 else rng.choice(["", "", "", "exactly"]) if rng.random() < .15 else ""
    verbs = rng.choice([("increase", "decrease", "increased", "decreased"), ("increase", "decrease", "rose", "fell"),
                        ("increase", "decline", "grew", "declined")])
    template = word(rng, kind, f, company_name(filing["company_name"]), about)
    paragraphs = {t["index"]: t["text"] for t in context}
    pair = []
    for figures, label in ((true, "entailed"), (wrong, "refuted")):
        flipped = label == "refuted" and used == "flip"
        shown = [show(x, s) for x, s in zip(figures, f["slots"])]
        up = (not f["up"]) if flipped else f["up"]
        claim = fill(template, shown, up, verbs)
        ops = {o["name"]: o for o in f["operands"]}
        formulas = [s["formula"] for s in f["slots"]]
        if flipped:       # what the claim asserts: the change the other way round, which computes to a negative number
            formulas = [f"-({x})" for x in formulas]
        calc = {"operands": list(ops.values()),
                "checks": [{"claimed": s, "relation": "equal", "formula": x} for s, x in zip(shown, formulas)],
                "other_assertions": False}
        results = run_checks(Calculation(**calc), paragraphs, claim)
        holds = [r["holds"] for r in results]
        if None in holds:
            return "check cannot run"
        if not flipped and all(holds) != (label == "entailed"):
            return "check disagrees"
        ok = [h and not flipped for h in holds] if not flipped else [True] * len(holds)
        pair.append({"claim": claim, "label": label, "kind": kind, "alteration": used if label == "refuted" else None,
                     "paired_with": used, "calculation": calc,
                     "gold_paragraphs": sorted({o["paragraph"] for o in f["operands"]}),
                     "computed": [round(v, 6) for v in values],
                     "context": [{"id": t["index"], "text": t["text"]} for t in context],
                     "reasoning": reasoning(f, shown, values, ok, flipped, label)})
    return pair if pair[0]["claim"] != pair[1]["claim"] else "same text"


# ---------------------------------------------------------------- audit
def audit(show: int) -> None:
    """Counts, FinDVer overlap, and how well the label can be guessed from the claim alone (should be ~50%)."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_score
    rows = [json.loads(x) for s in ("train", "val") for x in (OUT / f"{s}.jsonl").open(encoding="utf-8")]
    ciks, _ = findver_companies()
    assert not {int(r["cik"]) for r in rows} & ciks
    assert not {r["cik"] for r in rows if r["split"] == "train"} & {r["cik"] for r in rows if r["split"] == "val"}
    for r in rows:      # strict: each operand is on its own labelled row of the paragraph it cites
        text = {p["id"]: p["text"] for p in r["context"]}
        for o in r["calculation"]["operands"]:
            label, value = o["quote"].rsplit(" | ", 1)
            lines = [x for x in text[o["paragraph"]].splitlines() if clean_label(x.split(" | ")[0].lstrip("| ")).lower() == label.lower()]
            assert len(lines) == 1 and value.strip("()-") in re.findall(r"[\d,.]+", lines[0]), (r["id"], o)
        assert (r["label"] == "entailed") == r["reasoning"].endswith("entailed.")
    print(len(rows), "claims,", len({r["cik"] for r in rows}), "companies,", len({r["claim"] for r in rows}), "distinct texts")
    for field in ("split", "label", "kind", "alteration"):
        print(field, dict(Counter(r[field] for r in rows).most_common()))
    size = [sum(len(p["text"]) for p in r["context"]) for r in rows]
    print("context chars median/max", int(np.median(size)), max(size), "| paragraphs median",
          int(np.median([len(r["context"]) for r in rows])))
    y = np.array([r["label"] == "entailed" for r in rows])
    groups = np.array([r["cik"] for r in rows])
    for name, vec in (("words", TfidfVectorizer(ngram_range=(1, 2), min_df=3)),
                      ("characters", TfidfVectorizer(analyzer="char", ngram_range=(1, 4), min_df=5))):
        x = vec.fit_transform([r["claim"] for r in rows])
        acc = cross_val_score(LogisticRegression(max_iter=500), x, y, groups=groups, cv=GroupKFold(5))
        print(f"label from claim alone, {name}: {100 * acc.mean():.1f}% (folds {np.round(100 * acc, 1)})")
    for r in random.Random(3).sample(rows, show):
        print(f"\n[{r['label']}, {r['kind']}, {r['alteration']}] {r['claim']}\n   {[(o['name'], o['value']) for o in r['calculation']['operands']]}"
              f"\n   {[c['formula'] for c in r['calculation']['checks']]} = {r['computed']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cmd", choices=["download", "build", "audit"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target", type=int, default=4000, help="pairs")
    parser.add_argument("--show", type=int, default=12)
    args = parser.parse_args()
    download() if args.cmd == "download" else build(args.seed, args.target) if args.cmd == "build" else audit(args.show)
