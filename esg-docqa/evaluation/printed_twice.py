"""How often does a filing print the same two-period comparison twice, exact in a table and rounded in the text, and
how often do the two versions give a different percentage change? Code only; no claims or labels are used.

A match: one sentence with two amounts ('$6.5 million', '$5.6 million') and one table row in which two figures round to
exactly those amounts, at one common scale, with a content word of the row's label in the sentence.
Control: the same count with each filing's text set against another filing's tables, for matches by chance.

python -m evaluation.printed_twice --group unused --show 30
"""
import argparse
import json
import random
import re
from collections import Counter

from docqa.common import resolve

ROOT = resolve("data/external/findver")
AMOUNT = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)\s*(million|billion)", re.I)
PERCENT = re.compile(r"(?<![\d.])(\d[\d,]*(?:\.\d+)?)\s?(?:%|percent\b)")
CELL = re.compile(r"\(?-?\d[\d,]*(?:\.\d+)?")
STOP = set("total other net and the for from with less income loss (loss) expense expenses in of to by at on cash "
           "ended months three nine six year years december september june march amount per share".split())
SCALE = {"million": 6, "billion": 9}


def groups() -> dict[str, list[str]]:
    used = {s: {e["report"] for e in json.loads((ROOT / "data" / f"{s}.json").read_text())} for s in ("testmini", "test")}
    every = {p.name for p in (ROOT / "financial_reports").glob("*.json")}
    return {"unused": sorted(every - used["testmini"] - used["test"]), "dev_only": sorted(used["testmini"] - used["test"])}


def read(name: str) -> tuple[list[str], list[tuple[str, list[str]]]]:
    """Sentences of the text, and table rows as (label, figures)."""
    sentences, rows = [], []
    for part in json.loads((ROOT / "financial_reports" / name).read_text())["context"]:
        for line in part["context"].split("\n"):
            if line.count("|") >= 2:
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                label = cells[0]
                figures = [m.group(0).strip("(") for c in cells[1:] if (m := CELL.fullmatch(c.replace("$", "").strip()))]
                if len(figures) >= 2 and re.search("[A-Za-z]{3}", label):
                    rows.append((label, figures))
            else:
                sentences += re.split(r"(?<=[a-z)%\d])\.\s+(?=[A-Z])", line)
    return sentences, rows


def places(text: str) -> int:
    return len(text.split(".")[1]) if "." in text else 0


def rounds_to(exact: float, printed: str, unit: int, scale: int) -> bool:
    """exact (in 10^scale dollars) rounds to printed (in 10^unit dollars) and is not the same figure."""
    y, x = exact * 10.0 ** (scale - unit), float(printed.replace(",", ""))
    return x > 0 and 1e-9 < abs(y - x) <= 0.5 * 10 ** -places(printed) + 1e-9


def change(new: float, old: float) -> float:
    return 100 * (new - old) / old


def matches(sentences, rows) -> list[dict]:
    words = [{w for w in re.findall(r"[a-z]{4,}", label.lower())} - STOP for label, _ in rows]
    values = [[abs(float(f.strip("-").replace(",", ""))) for f in figures] for _, figures in rows]
    found = {}
    for s in sentences:
        amounts = [(a, SCALE[u.lower()]) for a, u in AMOUNT.findall(s)]
        if len(amounts) < 2:
            continue
        low = s.lower()
        for (a, ua), (b, ub) in zip(amounts, amounts[1:]):
            if a == b and ua == ub:
                continue
            for (label, _), w, vs in zip(rows, words, values):
                if not any(x in low for x in w):
                    continue
                hit = next(((x, y, k) for k in (0, 3, 6) for n, x in enumerate(vs) if rounds_to(x, a, ua, k)
                            for y in vs[max(0, n - 1):n] + vs[n + 1:n + 2] if rounds_to(y, b, ub, k)), None)
                if hit:
                    x, y, k = hit
                    ra, rb = float(a.replace(",", "")) * 10 ** (ua - k), float(b.replace(",", "")) * 10 ** (ub - k)
                    found.setdefault((a, b, label.lower()[:30]), {
                        "label": label, "sentence": s.strip(), "exact": (x, y), "rounded": (ra, rb),
                        "from_exact": change(x, y), "from_rounded": change(ra, rb),
                        "stated": [float(p.replace(",", "")) for p in PERCENT.findall(s)],
                        "stated_text": PERCENT.findall(s)})
                    break
    return list(found.values())


def differ(m: dict, d: int) -> bool:
    return round(abs(m["from_exact"]), d) != round(abs(m["from_rounded"]), d)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--group", choices=["unused", "dev_only"], default="unused")
    p.add_argument("--show", type=int, default=0)
    args = p.parse_args()
    names = groups()[args.group]
    docs = {n: read(n) for n in names}
    real = {n: matches(*docs[n]) for n in names}
    other = {n: matches(docs[n][0], docs[names[(i + 1) % len(names)]][1]) for i, n in enumerate(names)}
    every = [m for ms in real.values() for m in ms]
    pairs = sum(len(AMOUNT.findall(s)) >= 2 for d in docs.values() for s in d[0])
    print(f"{args.group}: {len(names)} filings, {pairs} sentences with two amounts in millions or billions")
    print(f"printed twice: {len(every)} comparisons in {sum(bool(m) for m in real.values())} filings; "
          f"control {sum(map(len, other.values()))} in {sum(bool(m) for m in other.values())}")
    if not every:
        return
    counts = sorted(map(len, real.values()))
    print("per filing: median", counts[len(counts) // 2], "max", counts[-1])
    for d in (2, 1, 0):
        k = [m for m in every if differ(m, d)]
        print(f"  the two versions differ at {d} decimals: {len(k)} ({100 * len(k) / len(every):.0f}%), "
              f"in {sum(any(differ(m, d) for m in ms) for ms in real.values())} filings")
    gaps = sorted(abs(abs(m["from_exact"]) - abs(m["from_rounded"])) for m in every)
    print(f"  gap in percentage points: median {gaps[len(gaps) // 2]:.2f}, 90th percentile {gaps[int(.9 * len(gaps))]:.2f}")
    own = Counter()
    for m in every:
        for value, text in zip(m["stated"], m["stated_text"]):
            tol = 0.5 * 10 ** -places(text) + 1e-9
            e, r = (abs(abs(m[k]) - value) <= tol for k in ("from_exact", "from_rounded"))
            if e or r:
                own["both" if e and r else "exact figures only" if e else "rounded figures only"] += 1
                break
    print("  the filing's own percentage in that sentence fits:", dict(own))
    for m in random.Random(0).sample(every, min(args.show, len(every))):
        print(f"\n- [{m['label'][:60]}] {m['exact']} | {m['rounded']} | {m['from_exact']:.2f} vs {m['from_rounded']:.2f}\n  {m['sentence'][:260]}")


if __name__ == "__main__":
    main()
