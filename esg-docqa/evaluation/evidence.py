"""Evidence-extraction stage on ESG-Bench: does the extractor copy the right evidence, and none invented?

Stage 5 of the stage-by-stage evaluation (results and design: docs/evidence.md). Extractors (--extractor):

  quotes        TwoStepReader.extract: the model copies verbatim quotes, each checked against the page text
                (thinking on, one pass, no corrective retry)
  select        PassageSelector.select: the model lists the useful indexed passages, 30 at a time
  select_top3   select, plus the retriever's top-3 passages
  judge         PassageSelector.judge: each passage rated 0-3 on its own; keep rating >= 1 (the default choice)
  judge_strict  the same ratings; keep rating >= 2
  judge_top3    judge, plus the retriever's top-3 passages
  all           every passage of the input pages (upper bound for passage-based extractors)

Two input modes:

  retrieved  the top-5 pages of the default retriever (RRF of BM25 + Qwen3 + reranker), in page order
  retrieved10, retrieved15   the same with the top 10 / 15 pages (more input for the judge to filter)
  gold5      the question's gold pages, filled up to 5 with the best-ranked retrieved non-gold pages
             (same context size as `retrieved`, so the gap between the two = cost of retrieval misses)

When both modes give the same page set, the extraction is shared. Questions whose gold pages are all
empty in the dataset are scored as "no text" and kept out of the answerable averages.

Metrics (no LLM judge; MiniCheck for support, code for numbers):
  page hit          a verified quote comes from a gold page
  number recall     share of the gold answer's numbers (>= 2 digits, page references excluded) found in the evidence
  nugget coverage   share of gold nuggets (atomic facts) supported by the quotes (MiniCheck)
  quote precision   share of quotes that support at least one gold nugget (MiniCheck, quote by quote)
  fabrication rate  share of the model's quotes rejected as not verbatim on any given page
  ceiling           share of gold nuggets MiniCheck finds supported by the full gold pages (label quality bound)
  unanswerable      share of the 42 "Not provided" questions where the extractor keeps no quote / says "none"

python -m evaluation.evidence extract --mode retrieved --ids data/cache/evidence_sample_ids.json
python -m evaluation.evidence extract --mode gold5 --ids data/cache/evidence_sample_ids.json
python -m evaluation.evidence score --ids data/cache/evidence_sample_ids.json
python -m evaluation.evidence sample            # writes the fixed 60-question development sample
python -m evaluation.evidence heldout           # writes the other 210 questions (held-out test set)
"""

from __future__ import annotations

import argparse
import logging
import random
import re
import time

from docqa.common import (company_year, gold_pages, is_not_provided, load_config, read_json, report_name,
                          resolve, setup_logging, write_json)
from evaluation.metrics import bootstrap_ci, mean, number_recall

LOGGER = logging.getLogger("evidence")
# page references in gold answers ("see page 27", "pp. 12-14") are not figures: drop them before number recall
PAGE_REF_RE = re.compile(r"\b(?:pages?|pp?\.)\s*\d+(?:\s*(?:[-–,&]|and|to)\s*\d+)*", re.I)
CACHE = resolve("data/cache/evidence")
MODES = ("retrieved", "gold5", "retrieved10", "retrieved15")   # retrievedN: top N pages instead of top_pages


class Data:
    def __init__(self, config: dict, retrieval_tag: str):
        self.cfg = config
        self.dataset = read_json(resolve(config["paths"]["dataset"]))
        self.pages = read_json(resolve(config["paths"]["index_dir"]) / "pages.json")
        self.retrieval = read_json(resolve(f"data/cache/retrieval_{retrieval_tag}.json"))
        self.nuggets = read_json(resolve("data/cache/nuggets.json"))
        self.k = config["retrieval"]["top_pages"]

    def page_text(self, report: str, page: str) -> str:
        return self.pages[report]["pages"].get(page, {}).get("text", "")

    def gold(self, sample_id: str) -> list[str]:
        """Gold pages that have text in the index."""
        report = report_name(sample_id)
        return [p for p in gold_pages(self.dataset[sample_id]) if len(self.page_text(report, p).strip()) >= 20]

    def answerable(self, sample_id: str) -> bool:
        return not is_not_provided(self.dataset[sample_id]["Correct Answer"])

    def page_set(self, sample_id: str, mode: str) -> list[str]:
        ranking = [p for p, _ in self.retrieval[sample_id]["page_ranking"]]
        if mode.startswith("retrieved"):
            chosen = ranking[: int(mode[len("retrieved"):] or self.k)]
        elif not self.answerable(sample_id):
            chosen = ranking[: self.k]
        else:
            gold = self.gold(sample_id)
            chosen = gold[: self.k] + [p for p in ranking if p not in gold][: max(0, self.k - len(gold))]
        return sorted(set(chosen), key=int)

    def pages_for(self, sample_id: str, page_ids: list[str]) -> list[dict]:
        report = report_name(sample_id)
        return [{"page": p, "heading": self.pages[report]["pages"][p]["heading"], "text": self.page_text(report, p)}
                for p in page_ids if p in self.pages[report]["pages"]]


def make_sample(data: Data, n_answerable: int = 48, n_unanswerable: int = 12, seed: int = 0) -> list[str]:
    ids = sorted(data.dataset, key=lambda k: int(k.split("_")[0]))
    ans = [i for i in ids if data.answerable(i) and data.gold(i)]
    una = [i for i in ids if not data.answerable(i)]
    rng = random.Random(seed)
    return sorted(rng.sample(ans, n_answerable) + rng.sample(una, n_unanswerable), key=lambda k: int(k.split("_")[0]))


EXTRACTORS = ("quotes", "select", "select_top3", "judge", "judge_strict", "judge_top3", "all")
JUDGE_THRESHOLD = {"judge": 1, "judge_strict": 2, "judge_top3": 1}   # fixed in advance; recall-skewed default 1


def cache_path(mode: str, extractor: str):
    return CACHE / (f"{mode}.json" if extractor == "quotes" else f"{mode}_{extractor}.json")


def extract_passages(data: Data, mode: str, extractor: str, ids: list[str], think: bool) -> None:
    """Passage-level evidence. select: model picks passages; select_top3: + the retriever's 3 best passages;
    all: every passage of the pages (recall upper bound, no model)."""
    from docqa.selector import PassageSelector

    selector = PassageSelector(data.cfg, think=think)
    path = cache_path(mode, extractor)
    cache = read_json(path) if path.exists() else {}
    base = read_json(cache_path(mode, "select")) if extractor == "select_top3" else {}
    judged_path = CACHE / "judgements.json"           # (sample id || passage id) -> 0-3, shared by modes
    judged = read_json(judged_path) if judged_path.exists() else {}
    start, done = time.time(), 0
    for n, sample_id in enumerate(ids, 1):
        if sample_id in cache:
            continue
        report, question = report_name(sample_id), data.dataset[sample_id]["Question"]
        page_ids = data.page_set(sample_id, mode)
        cands = selector.candidates(report, page_ids)
        def top3() -> list[str]:
            by_text = {(c["page"], c["text"]): c["id"] for c in cands}
            return [by_text[(p["page"], p["text"])] for p in data.retrieval[sample_id]["passages"]
                    if (p["page"], p["text"]) in by_text][:3]

        if extractor == "all":
            chosen, coverage, invalid = [c["id"] for c in cands], "n/a", []
        elif extractor.startswith("judge"):
            scores = {}
            for c in cands:
                key = f"{sample_id}||{c['id']}"
                if key not in judged:
                    judged[key] = selector.judge(report, question, c)
                    done += 1
                scores[c["id"]] = judged[key]
            write_json(judged_path, judged)
            valid = [v for v in scores.values() if v is not None]
            top = max(valid, default=0)
            coverage = "full" if top == 3 else "partial" if top == 2 else "none"
            chosen = [i for i, v in scores.items() if v is not None and v >= JUDGE_THRESHOLD[extractor]]
            if extractor == "judge_top3":
                chosen = list(dict.fromkeys(chosen + top3()))
            invalid = [i for i, v in scores.items() if v is None]
        elif extractor == "select_top3":
            if sample_id not in base:
                raise SystemExit("run --extractor select first: select_top3 adds to its selection")
            chosen = list(dict.fromkeys(base[sample_id]["ids"] + top3()))
            coverage, invalid = base[sample_id]["coverage"], []
        else:
            picked = selector.select(report, question, page_ids)
            chosen = [i for m in picked.passages for i in m["ids"]]
            coverage, invalid = picked.coverage, picked.invalid
            done += 1
        merged = selector._merge([c for c in cands if c["id"] in set(chosen)])
        cache[sample_id] = {"pages": page_ids, "quotes": [{"page": m["page"], "quote": m["quote"]} for m in merged],
                            "rejected": [{"page": "?", "quote": str(x)} for x in invalid], "coverage": coverage,
                            "ids": chosen, "offered": len(cands)}
        write_json(path, cache)
        if n % 10 == 0 or n == len(ids):
            LOGGER.info("%s/%s %d/%d (%d model calls, %.2fs each)", mode, extractor, n, len(ids), done,
                        (time.time() - start) / max(done, 1))


def extract(data: Data, mode: str, ids: list[str]) -> None:
    from docqa.reader import TwoStepReader

    data.cfg["generation"]["extract_think"] = True
    reader = TwoStepReader(data.cfg)
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{mode}.json"
    cache = read_json(path) if path.exists() else {}
    shared = {m: read_json(CACHE / f"{m}.json") for m in MODES if m != mode and (CACHE / f"{m}.json").exists()}
    start, done = time.time(), 0
    for n, sample_id in enumerate(ids, 1):
        if sample_id in cache:
            continue
        page_ids = data.page_set(sample_id, mode)
        reuse = next((c[sample_id] for c in shared.values() if sample_id in c and c[sample_id]["pages"] == page_ids), None)
        if reuse is not None:
            cache[sample_id] = {**reuse, "shared": True}
        else:
            pages = data.pages_for(sample_id, page_ids)
            quotes, rejected, coverage = (reader.extract(report_name(sample_id), data.dataset[sample_id]["Question"], pages)
                                          if pages else ([], [], "none"))
            cache[sample_id] = {"pages": page_ids, "quotes": quotes, "rejected": rejected, "coverage": coverage}
            done += 1
        write_json(path, cache)
        if n % 5 == 0 or n == len(ids):
            LOGGER.info("%s %d/%d (%d extracted, %.1fs each)", mode, n, len(ids), done,
                        (time.time() - start) / max(done, 1))


def score(data: Data, ids: list[str], samples: int, out_dir: str = "results/evidence") -> dict:
    from docqa.verify import MiniCheck

    mc_path = resolve("data/cache/minicheck.json")
    checker = MiniCheck(data.cfg["verification"]["model"], data.cfg["verification"]["num_ctx"],
                        read_json(mc_path) if mc_path.exists() else {})
    results: dict = {}
    rows_by_mode: dict = {}
    for mode, extractor in [(m, e) for e in EXTRACTORS for m in MODES]:
        path = cache_path(mode, extractor)
        if not path.exists():
            continue
        run = mode if extractor == "quotes" else f"{mode}/{extractor}"
        cache = read_json(path)
        rows = []
        for sample_id in ids:
            if sample_id not in cache:
                continue
            ex, sample = cache[sample_id], data.dataset[sample_id]
            company, year = company_year(report_name(sample_id))
            quotes = ex["quotes"]
            n_model = len(quotes) + len(ex["rejected"])
            row = {"id": sample_id, "answerable": data.answerable(sample_id), "n_quotes": len(quotes),
                   "fabrication": len(ex["rejected"]) / n_model if n_model else None, "coverage": ex["coverage"]}
            if row["answerable"]:
                gold = set(data.gold(sample_id))
                facts = data.nuggets.get(sample_id, [])
                head = f"From {company}'s {year} ESG report.\n"
                evidence = head + "\n".join(f"[p. {q['page']}] {q['quote']}" for q in quotes)
                row["no_text"] = not gold
                row["gold_in_pages"] = bool(gold & set(ex["pages"]))
                row["page_hit"] = float(any(q["page"] in gold for q in quotes))
                row["number_recall"] = number_recall(" ".join(q["quote"] for q in quotes),
                                                     PAGE_REF_RE.sub(" ", sample["Correct Answer"]))
                if facts:
                    support = [checker.supported(evidence, f) for f in facts] if quotes else [False] * len(facts)
                    row["nugget_coverage"] = sum(support) / len(facts)
                    gold_doc = head + "\n\n".join(f"[p. {p}] {data.page_text(report_name(sample_id), p)}"
                                                  for p in sorted(gold, key=int))
                    row["ceiling"] = (sum(checker.supported(gold_doc, f) for f in facts) / len(facts)) if gold else 0.0
                    if quotes:
                        row["quote_precision"] = sum(
                            any(checker.supported(head + f"[p. {q['page']}] {q['quote']}", f) for f in facts)
                            for q in quotes) / len(quotes)
            else:
                row["abstained"] = float(not quotes)
                row["said_none"] = float(ex["coverage"] == "none")
            rows.append(row)
        write_json(mc_path, checker.cache)
        if not rows:
            continue
        rows_by_mode[run] = rows

        def agg(key: str, subset: list[dict]) -> dict:
            vals = [r[key] for r in subset if r.get(key) is not None]
            ci = bootstrap_ci(vals, samples)
            return {"mean": round(100 * mean(vals), 1) if vals else None, "n": len(vals),
                    "ci": [round(100 * c, 1) for c in ci] if ci else None}

        ans = [r for r in rows if r["answerable"] and not r["no_text"]]
        una = [r for r in rows if not r["answerable"]]
        results[run] = {
            "answerable": len(ans), "unanswerable": len(una),
            "gold_page_in_input": agg("gold_in_pages", ans),
            **{k: agg(k, ans) for k in ("page_hit", "number_recall", "nugget_coverage", "quote_precision", "ceiling")},
            "fabrication_rate": agg("fabrication", rows),
            "quotes_per_question": round(mean([r["n_quotes"] for r in rows]), 2),
            "evidence_chars_per_question": round(mean([sum(len(q["quote"]) for q in cache[r["id"]]["quotes"])
                                                       for r in rows])),
            "unanswerable_no_quotes": agg("abstained", una),
            "unanswerable_said_none": agg("said_none", una),
        }
    out = resolve(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "summary.json", results)
    write_json(out / "per_example.json", rows_by_mode)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cmd", choices=["sample", "heldout", "extract", "score"])
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--extractor", choices=EXTRACTORS, default="quotes")
    parser.add_argument("--think", action="store_true", help="thinking on for the passage selector")
    parser.add_argument("--ids", help="JSON list of sample ids (default: all 270)")
    parser.add_argument("--config", default="conf/docqa.yaml")
    parser.add_argument("--retrieval-tag", default="rrf_qwen")
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--out", default="results/evidence", help="folder for summary.json and per_example.json")
    args = parser.parse_args()
    setup_logging()
    data = Data(load_config(args.config), args.retrieval_tag)
    if args.cmd == "sample":
        ids = make_sample(data)
        write_json(resolve("data/cache/evidence_sample_ids.json"), ids)
        print(f"{len(ids)} ids -> data/cache/evidence_sample_ids.json")
        return
    if args.cmd == "heldout":
        dev = set(read_json(resolve("data/cache/evidence_sample_ids.json")))
        ids = sorted((k for k in data.dataset if k not in dev), key=lambda k: int(k.split("_")[0]))
        write_json(resolve("data/cache/evidence_heldout_ids.json"), ids)
        print(f"{len(ids)} ids -> data/cache/evidence_heldout_ids.json")
        return
    ids = read_json(resolve(args.ids)) if args.ids else sorted(data.dataset, key=lambda k: int(k.split("_")[0]))
    if args.cmd == "extract":
        if args.extractor == "quotes":
            extract(data, args.mode, ids)
        else:
            extract_passages(data, args.mode, args.extractor, ids, args.think)
        return
    results = score(data, ids, args.samples, args.out)
    keys = ["gold_page_in_input", "page_hit", "number_recall", "nugget_coverage", "quote_precision", "ceiling",
            "fabrication_rate", "unanswerable_no_quotes", "unanswerable_said_none"]
    modes = list(results)
    print(f"{'metric':26s}" + "".join(f"{m:>28s}" for m in modes))
    for k in keys:
        cells = []
        for m in modes:
            v = results[m][k]
            cells.append(f"{v['mean']} [{v['ci'][0]}, {v['ci'][1]}] n={v['n']}" if v["ci"] else f"{v['mean']} n={v['n']}")
        print(f"{k:26s}" + "".join(f"{c:>28s}" for c in cells))
    print("evidence per question (pieces / characters): " + "; ".join(
        f"{m} {results[m]['quotes_per_question']} / {results[m]['evidence_chars_per_question']}" for m in modes))


if __name__ == "__main__":
    main()
