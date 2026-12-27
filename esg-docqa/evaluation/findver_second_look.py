"""The second look (docqa/second_look.py) on the 96 development rejections where the pipeline's signals do not agree.

Main score: "right" accepts, "wrong" and "open" keep the rejection. It must beat accepting the 40 undecided claims, which
needs no agent. These claims shaped the design, so the result that counts is the one on the test claims
(evaluation/findver_second_look_test.py).

python -m evaluation.findver_second_look run
python -m evaluation.findver_second_look score
"""
from __future__ import annotations

import argparse
import logging
import random
import time
from collections import Counter

import numpy as np

from docqa.common import load_config, read_json, setup_logging, write_json
from docqa.second_look import SecondLook
from evaluation import findver as F
from evaluation import findver_challenge as D
from evaluation.findver import finder
from evaluation.metrics import paired_diff_ci

LOGGER = logging.getLogger("findver_second_look")
KEY = "second_look"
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
    auditor = SecondLook(cfg)
    start, ran = time.time(), 0
    for n, i in enumerate(ids, 1):
        if KEY in done.get(i, {}):
            continue
        texts, t = F.paragraphs(exs[i]["report"]), time.time()
        out = auditor.audit(exs[i]["statement"], {j: texts[j] for j in context[i]}, disputed[i], finder(texts),
                            lambda text: F.context_size(len(text) + 3500, 900))
        done.setdefault(i, {})[KEY] = {**out, "seconds": round(time.time() - t, 1)}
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
    looked = {i: r[KEY] for i, r in done.items() if KEY in r}
    print(f"{len(looked)} of {len(target)} claims looked at again")
    said = {"pipeline": {}, "accept undecided 40": {i: "entailed" for i in target if base[i]["decided_by"] == "cot"},
            "second look": {i: "entailed" if r["outcome"] == "right" else "refuted" for i, r in looked.items()},
            "second look, open accepts": {i: "refuted" if r["outcome"] == "wrong" else "entailed" for i, r in looked.items()}}
    for g in ("entailed", "refuted"):
        print(f"  {'true ' if g == 'entailed' else 'false'}",
              dict(Counter(f"{r['outcome']}/{r['why']}" for i, r in looked.items() if gold[i] == g)))
    right = {k: np.array([float(s.get(i, base[i]["label"]) == gold[i]) for i in ids]) for k, s in said.items()}
    b = right["pipeline"]
    for k, v in right.items():
        print(f"{k:28s} {100 * v.mean():.1f}  fixed {int((v > b).sum())} broken {int((v < b).sum())}",
              [round(100 * float(x), 1) for x in paired_diff_ci(b, v, 5000)])
    print("second look - accept undecided 40:",
          [round(100 * float(x), 1) for x in paired_diff_ci(right["accept undecided 40"], right["second look"], 5000)])
    print("seconds per claim:", round(float(np.mean([r["seconds"] for r in looked.values()])), 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=["run", "score"])
    setup_logging()
    run() if parser.parse_args().cmd == "run" else score()
