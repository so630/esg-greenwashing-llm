"""The search-and-recalculate loop (docqa/claim_agent.py) on FinDVer development claims, with a small model.

Every claim gets the plain verdict, the fixed checks, the search loop, and both kinds of recalculation from the same
state, so the variants differ in one step at a time:
  plain / fixed / search / search+open / search+blind
Development only: testmini sample A (150), then B. The other 400 testmini claims stay unused for confirmation.

python -m evaluation.findver_agent run --model qwen3:8b --split testmini
python -m evaluation.findver_agent score --model qwen3:8b --split testmini
"""

from __future__ import annotations

import argparse
import logging
import time

import numpy as np
from rank_bm25 import BM25Okapi

from docqa.claim_agent import NEW_PARAGRAPHS, ClaimAgent, render
from docqa.claim_check import combine
from docqa.common import chat, load_config, read_json, setup_logging, write_json
from docqa.retrieve import bm25_tokens
from evaluation import findver as F
from evaluation.metrics import paired_diff_ci

LOGGER = logging.getLogger("findver_agent")
VARIANTS = ("plain", "fixed", "search", "search+open", "search+blind")


def size(text: str) -> int:
    """At least 16k, so that Ollama does not reload the model whenever a search lengthens the context."""
    return max(16384, F.context_size(len(text) + 4000, 2048))


def cache_path(model: str, split: str):
    return F.CACHE / "agent" / f"{model.replace(':', '_').replace('/', '_')}_{split}.json"


def finder(texts: list[str]):
    bm25 = BM25Okapi([bm25_tokens(t) for t in texts])

    def find(query: str, seen: set[int]) -> dict[int, str]:
        scores = bm25.get_scores(bm25_tokens(query))
        best = [int(i) for i in np.argsort(-scores, kind="stable") if scores[i] > 0 and int(i) not in seen]
        return {i: texts[i] for i in best[:NEW_PARAGRAPHS]}
    return find


def run(cfg: dict, split: str, limit: int | None, loop: bool = True) -> None:
    model = cfg["generation"]["model"]
    path = cache_path(model, split)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = read_json(path) if path.exists() else {}
    rankings = read_json(F.CACHE / "rankings.json")
    keep = set(F.sample_ids(split, F.FIRST_SAMPLE))
    todo = [e for e in F.examples(split) if e["example_id"] in keep and e["example_id"] not in done]
    np.random.default_rng(0).shuffle(todo)   # a partial run is then a fair sample of the claim types
    agent = ClaimAgent(cfg)
    start = time.time()
    try:
        for n, ex in enumerate(todo[:limit], 1):
            claim, texts = ex["statement"], F.paragraphs(ex["report"])
            first = {i: texts[i] for i in rankings[ex["example_id"]]["ours"][:10]}
            t = time.time()
            user = (f"Financial Document:\n{render(first)}\n\nStatement to verify: {claim}\n\n"
                    "Let's think step by step to verify the given statement.")
            raw = chat(model, [{"role": "system", "content": F.COT_SYSTEM}, {"role": "user", "content": user}],
                       num_ctx=size(user), max_tokens=2048, think=False)
            labels = F.LABEL_RE.findall(raw)
            row = {"plain": labels[-1].lower() if labels else None}
            row["fixed"] = agent.checks(first, claim, size(user))
            row["seconds_fixed"] = round(time.time() - t, 1)
            if not loop:
                done[ex["example_id"]] = row
                if n % 5 == 0 or n == len(todo):
                    write_json(path, done)
                    LOGGER.info("%s %s %d/%d (%.1fs/claim)", model, split, n, len(todo), (time.time() - start) / n)
                continue
            now, paras, row["steps"] = agent.search(row["fixed"], first, claim, finder(texts), size)
            row["search"], row["context"] = now, list(paras)
            row["seconds_search"] = round(time.time() - t, 1)
            for mode in ("open", "blind"):
                t2 = time.time()
                row[mode], row[f"{mode}_attempts"] = agent.recalculate(now, paras, claim, mode, size(render(paras) + claim))
                row[f"seconds_{mode}"] = round(time.time() - t2, 1)
            done[ex["example_id"]] = row
            if n % 5 == 0 or n == len(todo):
                write_json(path, done)
                LOGGER.info("%s %s %d/%d (%.1fs/claim)", model, split, n, len(todo), (time.time() - start) / n)
    finally:
        write_json(path, done)


def label(row: dict, variant: str) -> str | None:
    if variant == "plain":
        return row["plain"]
    s = row["fixed" if variant == "fixed" else "search"]
    results = row[variant.split("+")[1]] if "+" in variant else s["results"]
    other = s["calculation"]["other_assertions"] if s["calculation"] else True
    return combine(row["plain"], results, other, s["parts"])[0]


def score(model: str, split: str) -> None:
    rows = read_json(cache_path(model, split))
    exs = {e["example_id"]: e for e in F.examples(split) if e["example_id"] in rows}
    gold = {i: "entailed" if e["entailment_label"] else "refuted" for i, e in exs.items()}
    ids = list(exs)
    right = {v: [float(label(rows[i], v) == gold[i]) for i in ids] for v in VARIANTS}
    ref = F.CACHE / f"verify_{split}_ours+checked.json"
    if ref.exists() and set(ids) <= set(read_json(ref)):
        big = read_json(ref)
        right["(14B fixed)"] = [float(big[i]["label"] == gold[i]) for i in ids]
    print(f"{model} {split}: {len(ids)} claims, {sum(g == 'entailed' for g in gold.values())} true")
    for v, r in right.items():
        by = lambda key, value: f"{sum(x for x, i in zip(r, ids) if key(i) == value):.0f}/{sum(key(i) == value for i in ids)}"
        print(f"{v:13s} {100 * np.mean(r):5.1f} ", *(f"{s} {by(lambda i: exs[i]['subset'], s)}" for s in ("ie", "knowledge", "numeric")),
              *(f"{g} {by(gold.get, g)}" for g in ("entailed", "refuted")), sep="  ")
    for a, b in (("fixed", "plain"), ("search", "fixed"), ("search+open", "search"), ("search+blind", "search"),
                 ("search+blind", "search+open"), ("search+blind", "fixed")):
        print(f"{a} - {b}:", [round(100 * float(x), 1) for x in paired_diff_ci(right[b], right[a], 5000)])
    for mode in ("open", "blind"):   # does a failed figure come to 'match' more often for true claims than for false ones?
        for g in ("entailed", "refuted"):
            tried = [(old, new) for i in ids if gold[i] == g and rows[i]["search"]["results"]
                     for old, new in zip(rows[i]["search"]["results"], rows[i][mode]) if old["holds"] is False]
            print(f"{mode}: figures that failed in {g} claims {len(tried)}, now match {sum(n['holds'] is True for _, n in tried)}")
    searched = [i for i in ids if any(s["action"] == "search" for s in rows[i]["steps"])]
    missing = [i for i in ids if not set(exs[i]["relevant_context"]) <= set(rows[i]["context"][:10])]
    filled = [i for i in missing if set(exs[i]["relevant_context"]) <= set(rows[i]["context"])]
    print(f"searched on {len(searched)} claims; expert paragraphs missing at first in {len(missing)}, all found after search in {len(filled)}")
    print("median seconds:", {k: float(np.median([r[k] for r in rows.values()])) for k in ("seconds_fixed", "seconds_search", "seconds_open", "seconds_blind")})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=["run", "score"])
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--split", choices=["testmini", F.HOLDOUT, F.CONFIRM], default="testmini")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-loop", action="store_true", help="plain verdict and fixed checks only")
    parser.add_argument("--config", default="conf/docqa.yaml")
    args = parser.parse_args()
    setup_logging()
    cfg = load_config(args.config)
    cfg["generation"]["model"] = args.model
    run(cfg, args.split, args.limit, not args.no_loop) if args.cmd == "run" else score(args.model, args.split)


if __name__ == "__main__":
    main()
