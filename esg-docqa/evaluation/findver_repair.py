"""The second audit (docqa/claim_repair.py) on the 96 development rejections where the pipeline's signals do not agree.

Rules fixed before the first run (2026-12-26). Main score: "right" accepts, "wrong" and "open" keep the rejection.
Also shown: "open" accepts, i.e. reject only with proof. The correction step earns its place only if repair beats
second_look; both must beat accepting the 40 undecided claims, which needs no agent. These claims shaped the design,
so a gain here is not a result until it holds on test claims.

python -m evaluation.findver_repair run
python -m evaluation.findver_repair score
"""
from __future__ import annotations

import argparse
import logging
import random
import time
from collections import Counter

import numpy as np

from docqa.claim_repair import Auditor
from docqa.common import load_config, read_json, setup_logging, write_json
from evaluation import findver as F
from evaluation import findver_challenge as D
from evaluation.findver import finder
from evaluation.metrics import paired_diff_ci

LOGGER = logging.getLogger("findver_repair")
VERSIONS = ("repair", "second_look")
PATH = F.CACHE / "challenge" / "repair_v2_qwen3_14b.json"


def contested(row: dict) -> bool:
    """Rejected although the plain verdict accepts, or only because the checks could not decide."""
    return row["label"] == "refuted" and (row["decided_by"] == "cot" or row["cot"] == "entailed")


def load() -> tuple[dict, dict, dict]:
    base, context, disputed = {}, {}, {}
    for split in D.SPLITS:
        plain, checked = D.load(split, "ours")
        checks = read_json(F.CACHE / f"checks_{split}_ours.json")
        for i, row in checked.items():
            base[i], context[i] = row, plain[i]["context"]
            disputed[i] = [r["claimed"] for r in checks[i]["results"] or [] if r["holds"] is False]
    return base, context, disputed


def run() -> None:
    cfg = load_config("conf/docqa.yaml")
    cfg["generation"]["model"] = "qwen3:14b"
    exs = {e["example_id"]: e for e in F.examples("testmini")}
    base, context, disputed = load()
    ids = sorted(i for i in base if contested(base[i]))
    random.Random(1).shuffle(ids)
    done = read_json(PATH) if PATH.exists() else {}
    auditors = {v: Auditor(cfg, v) for v in VERSIONS}
    start, ran = time.time(), 0
    for n, i in enumerate(ids, 1):
        texts = F.paragraphs(exs[i]["report"])
        for v in VERSIONS:
            if v in done.get(i, {}):
                continue
            t = time.time()
            out = auditors[v].audit(exs[i]["statement"], {j: texts[j] for j in context[i]}, disputed[i], finder(texts),
                                    lambda text: F.context_size(len(text) + 3500, 900))
            done.setdefault(i, {})[v] = {**out, "seconds": round(time.time() - t, 1)}
            write_json(PATH, done)
            ran += 1
        if n % 5 == 0 or n == len(ids):
            LOGGER.info("%d/%d claims (%.1fs/audit)", n, len(ids), (time.time() - start) / max(ran, 1))


def score() -> None:
    gold = {e["example_id"]: "entailed" if e["entailment_label"] else "refuted" for e in F.examples("testmini")}
    base, _, _ = load()
    done = read_json(PATH)
    ids = sorted(base)
    target = [i for i in ids if contested(base[i])]
    full = {i: r for i, r in done.items() if len(r) == len(VERSIONS)}
    print(f"{len(full)} of {len(target)} claims audited by both versions")
    said = {"pipeline": {}, "accept undecided 40": {i: "entailed" for i in target if base[i]["decided_by"] == "cot"}}
    for v in VERSIONS:
        said[v] = {i: "entailed" if r[v]["outcome"] == "right" else "refuted" for i, r in full.items()}
        said[v + ", open accepts"] = {i: "refuted" if r[v]["outcome"] == "wrong" else "entailed" for i, r in full.items()}
        for g in ("entailed", "refuted"):
            print(f"  {v:12s} {'true ' if g == 'entailed' else 'false'}",
                  dict(Counter(f"{r[v]['outcome']}/{r[v]['why']}" for i, r in full.items() if gold[i] == g)))
    right = {k: np.array([float(s.get(i, base[i]["label"]) == gold[i]) for i in ids]) for k, s in said.items()}
    b = right["pipeline"]
    for k, v in right.items():
        print(f"{k:28s} {100 * v.mean():.1f}  fixed {int((v > b).sum())} broken {int((v < b).sum())}",
              [round(100 * float(x), 1) for x in paired_diff_ci(b, v, 5000)])
    for a, c in (("repair", "second_look"), ("repair, open accepts", "second_look, open accepts"),
                 ("repair", "accept undecided 40"), ("second_look", "accept undecided 40")):
        print(f"{a} - {c}:", [round(100 * float(x), 1) for x in paired_diff_ci(right[c], right[a], 5000)])
    print("seconds per claim:", {v: round(float(np.mean([r[v]["seconds"] for r in full.values()])), 1) for v in VERSIONS})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=["run", "score"])
    setup_logging()
    run() if parser.parse_args().cmd == "run" else score()
