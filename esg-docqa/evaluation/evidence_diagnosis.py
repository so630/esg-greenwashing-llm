"""Why does the extractor miss gold facts that are on the page? Classify every missed fact.

A missed fact is a gold nugget that MiniCheck finds supported by the full gold pages (the ceiling) but not
by the extracted quotes. Each is assigned the first cause that explains it:

  E  gold noise      the nugget is about the report itself ("detailed in the ... section", "the report ...")
  C  check too strict  the extractor quoted it, but the verbatim check rejected the quote
  D  context         the kept quotes support it once each carries its page heading (year/section/entity)
  A1 span too narrow it is supported once each kept quote is widened to +-400 characters of its page
  B  table           its numbers appear on the gold pages only on number-only lines (column-wise table text)
  A2 skipped         it is on one gold page as ordinary text and no quote covers it
  A3 spread          no single gold page supports it, only the gold pages together

Uses the gold5 extraction (gold pages always given), so retrieval plays no part.

python -m evaluation.evidence_diagnosis [--mode gold5] [--ids data/cache/evidence_sample_ids.json]
"""

from __future__ import annotations

import argparse
import random
import re
from collections import Counter

from rapidfuzz import fuzz

from docqa.common import company_year, load_config, read_json, report_name, resolve, setup_logging, write_json
from docqa.verify import MiniCheck
from evaluation.evidence import CACHE, Data

META_RE = re.compile(r"\b(section|chapter|appendix|index|the report (?:details|outlines|provides|mentions|includes|"
                     r"describes|states)|is (?:detailed|described|outlined|discussed|reported) in|not (?:explicitly )?"
                     r"(?:mentioned|provided|specified|stated|disclosed))\b", re.I)
NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
CAUSES = {"E": "gold noise", "C": "check too strict", "D": "context missing", "A1": "span too narrow",
          "B": "table", "A2": "skipped", "A3": "spread across pages"}


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def widen(quote: str, page_text: str, chars: int = 400) -> str:
    """The quote's stretch of the page, widened by `chars` on each side (fuzzy-located)."""
    q, p = squash(quote), squash(page_text)
    alignment = fuzz.partial_ratio_alignment(q.lower(), p.lower())
    if alignment is None or alignment.score < 80:
        return quote
    return p[max(0, alignment.dest_start - chars): alignment.dest_end + chars]


def table_only(fact: str, pages: list[str]) -> bool:
    """True if the fact has numbers and each occurs on the pages only on lines with no word of 3+ letters."""
    numbers = [n for n in NUM_RE.findall(fact) if len(n.replace(",", "").replace(".", "")) >= 2
               and not re.fullmatch(r"(19|20)\d\d", n)]
    if not numbers:
        return False
    found_any = False
    for n in numbers:
        lines = [line for text in pages for line in text.splitlines() if re.search(rf"(?<![\d.,]){re.escape(n)}(?![\d])", line)]
        if not lines:
            continue
        found_any = True
        if any(re.search(r"[A-Za-z]{3,}", line) for line in lines):
            return False
    return found_any


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", default="gold5")
    parser.add_argument("--ids", default="data/cache/evidence_sample_ids.json")
    parser.add_argument("--hand-check", type=int, default=20)
    args = parser.parse_args()
    setup_logging()
    cfg = load_config("conf/docqa.yaml")
    data = Data(cfg, "rrf_qwen")
    extraction = read_json(CACHE / f"{args.mode}.json")
    mc_path = resolve("data/cache/minicheck.json")
    checker = MiniCheck(cfg["verification"]["model"], cfg["verification"]["num_ctx"], read_json(mc_path))

    missed, captured, total = [], 0, 0
    for sample_id in read_json(resolve(args.ids)):
        if not data.answerable(sample_id) or not data.gold(sample_id) or sample_id not in extraction:
            continue
        report = report_name(sample_id)
        company, year = company_year(report)
        head = f"From {company}'s {year} ESG report.\n"
        ex = extraction[sample_id]
        gold = sorted(data.gold(sample_id), key=int)
        gold_text = {p: data.page_text(report, p) for p in gold}
        heading = {p: data.pages[report]["pages"].get(p, {}).get("heading", "") for p in ex["pages"]}
        page_text = {p: data.page_text(report, p) for p in ex["pages"]}
        quotes = ex["quotes"]
        evidence = head + "\n".join(f"[p. {q['page']}] {q['quote']}" for q in quotes)
        gold_doc = head + "\n\n".join(f"[p. {p}] {gold_text[p]}" for p in gold)
        for fact in data.nuggets.get(sample_id, []):
            if not checker.supported(gold_doc, fact):
                continue                                   # beyond the ceiling: not on the gold pages
            total += 1
            if quotes and checker.supported(evidence, fact):
                captured += 1
                continue
            case = {"id": sample_id, "question": data.dataset[sample_id]["Question"], "fact": fact,
                    "quotes": [q["quote"][:300] for q in quotes], "rejected": [q["quote"][:300] for q in ex["rejected"]]}
            if META_RE.search(fact):
                cause = "E"
            elif ex["rejected"] and checker.supported(
                    head + "\n".join(f"[p. {q['page']}] {q['quote']}" for q in ex["rejected"]), fact):
                cause = "C"
            elif quotes and checker.supported(
                    head + "\n".join(f"[p. {q['page']} - {heading.get(q['page'], '')}] {q['quote']}" for q in quotes), fact):
                cause = "D"
            elif quotes and checker.supported(
                    head + "\n".join(f"[p. {q['page']}] {widen(q['quote'], page_text.get(q['page'], ''))}" for q in quotes), fact):
                cause = "A1"
            elif table_only(fact, list(gold_text.values())):
                cause = "B"
            else:
                single = [p for p in gold if checker.supported(head + f"[p. {p}] {gold_text[p]}", fact)]
                cause = "A2" if single else "A3"
                case["supporting_pages"] = single
            case["cause"] = cause
            missed.append(case)
        write_json(mc_path, checker.cache)

    counts = Counter(c["cause"] for c in missed)
    print(f"\ngold facts confirmable from the gold pages: {total}; captured by quotes: {captured} "
          f"({100 * captured / total:.1f}%); missed: {len(missed)}")
    for code in CAUSES:
        n = counts.get(code, 0)
        print(f"  {code:3s} {CAUSES[code]:22s} {n:3d}  ({100 * n / max(len(missed), 1):.0f}% of missed, "
              f"{100 * n / total:.1f}% of all facts)")
    rng = random.Random(0)
    sample = rng.sample(missed, min(args.hand_check, len(missed)))
    out = resolve("results/evidence")
    write_json(out / f"diagnosis_{args.mode}.json", {"total": total, "captured": captured,
                                                     "counts": dict(counts), "missed": missed})
    lines = ["# Hand check: missed facts (random sample)\n",
             "For each case: is the automatic cause right? Mark agree / disagree + the right cause.\n"]
    for i, c in enumerate(sample, 1):
        lines.append(f"## {i}. `{c['id']}`: auto cause **{c['cause']} ({CAUSES[c['cause']]})**\n")
        lines.append(f"- Question: {c['question']}\n- Missed fact: {c['fact']}\n- Kept quotes:")
        lines += [f"  - {q}" for q in c["quotes"]] or ["  - (none)"]
        if c["rejected"]:
            lines.append("- Rejected quotes:")
            lines += [f"  - {q}" for q in c["rejected"]]
        lines.append("- Verdict: \n")
    (out / f"diagnosis_{args.mode}_handcheck.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"details: results/evidence/diagnosis_{args.mode}.json; hand check: "
          f"results/evidence/diagnosis_{args.mode}_handcheck.md")


if __name__ == "__main__":
    main()
