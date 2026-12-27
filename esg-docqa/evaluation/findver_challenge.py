"""The challenger (docqa/claim_challenge.py) on FinDVer development claims, against one ordinary extra call.

It runs only on claims the parts check accepted and the plain verdict did not; every other claim keeps its label.
Prompts are written on samples A and B, then testmini-c is run with them unchanged.

python -m evaluation.findver_challenge run --split testmini
python -m evaluation.findver_challenge score --split testmini testmini-b
"""

from __future__ import annotations

import argparse
import logging
import time
from collections import Counter

import numpy as np

from docqa.claim_challenge import Challenger, triggered, verdict
from docqa.common import load_config, read_json, setup_logging, write_json
from evaluation import findver as F
from evaluation.findver import finder
from evaluation.metrics import paired_diff_ci

LOGGER = logging.getLogger("findver_challenge")
SPLITS = ("testmini", F.HOLDOUT, F.CONFIRM)


def cache_path(split: str, retrieval: str):
    return F.CACHE / "challenge" / f"{split}_{retrieval}.json"


def load(split: str, retrieval: str) -> tuple[dict, dict]:
    return (read_json(F.CACHE / f"verify_{split}_{retrieval}.json"),
            read_json(F.CACHE / f"verify_{split}_{retrieval}+checked.json"))


def size(text: str) -> int:
    return F.context_size(len(text) + 2500, 512)


def run(cfg: dict, split: str, retrieval: str, limit: int | None) -> None:
    path = cache_path(split, retrieval)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = read_json(path) if path.exists() else {}
    plain, checked = load(split, retrieval)
    todo = [e for e in F.examples(split) if e["example_id"] in checked and triggered(checked[e["example_id"]])
            and e["example_id"] not in done][:limit]
    judge = Challenger(cfg)
    start = time.time()
    for n, ex in enumerate(todo, 1):
        i, claim, texts = ex["example_id"], ex["statement"], F.paragraphs(ex["report"])
        paras = {j: texts[j] for j in plain[i]["context"]}
        t = time.time()
        row = judge.challenge(claim, paras, plain[i]["output"], finder(texts), size)
        row["seconds"] = round(time.time() - t, 1)
        row["tiebreak"] = judge.tiebreak(claim, paras, plain[i]["output"], size)
        done[i] = row
        write_json(path, done)
        LOGGER.info("%s %d/%d (%.1fs/claim)", split, n, len(todo), (time.time() - start) / n)


def score(splits: list[str], retrieval: str) -> None:
    right = {k: [] for k in ("plain", "checked", "tiebreak", "challenger")}
    table, actions, seconds = Counter(), Counter(), []
    for split in splits:
        rows = read_json(cache_path(split, retrieval))
        _, checked = load(split, retrieval)
        for ex in F.examples(split):
            i = ex["example_id"]
            if i not in checked:
                continue
            gold = "entailed" if ex["entailment_label"] else "refuted"
            base = checked[i]["label"]
            said = {"plain": checked[i]["cot"], "checked": base, "tiebreak": base, "challenger": base}
            if triggered(checked[i]):
                row = rows[i]
                said["challenger"] = verdict(row)
                said["tiebreak"] = row["tiebreak"]["label"] if row["tiebreak"] else base
                seconds.append(row["seconds"])
                actions[row["steps"][-1]["action"] + (f" -> {row['ruling']['ruling']}" if row["ruling"] else "")] += 1
                for k in ("challenger", "tiebreak"):
                    table[(k, "true claim" if gold == "entailed" else "false claim", said[k])] += 1
            for k, v in said.items():
                right[k].append(float(v == gold))
    print(f"{' + '.join(splits)}, {retrieval}: {len(right['plain'])} claims, challenged {len(seconds)}, "
          f"median {np.median(seconds):.0f}s each")
    for k, v in right.items():
        print(f"  {k:11s} {100 * np.mean(v):.1f}  ({sum(v):.0f})")
    for k, v in sorted(table.items()):
        print("  ", *k, v)
    print("  last step:", dict(actions))
    for a, b in (("challenger", "checked"), ("tiebreak", "checked"), ("challenger", "tiebreak")):
        print(f"  {a} - {b}:", [round(100 * float(x), 1) for x in paired_diff_ci(right[b], right[a], 5000)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=["run", "score"])
    parser.add_argument("--split", nargs="+", choices=SPLITS, default=["testmini"])
    parser.add_argument("--retrieval", default="ours", choices=["ours", "top10+judged"])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    setup_logging()
    if args.cmd == "score":
        score(args.split, args.retrieval)
    else:
        for split in args.split:
            run(load_config("conf/docqa.yaml"), split, args.retrieval, args.limit)


if __name__ == "__main__":
    main()
