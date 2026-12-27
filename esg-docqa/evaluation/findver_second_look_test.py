"""The frozen second look on the 1,700 FinDVer test claims. Plan: results/findver/second_look_test_plan.md.
`run` never reads a label; `score` refuses to run until every claim is done.

python -m evaluation.findver_second_look_test run [--limit N]
python -m evaluation.findver_second_look_test score
"""
import sys
import time
from collections import Counter

import numpy as np

from docqa.claim_challenge import verdict
from docqa.common import load_config, read_json, setup_logging, write_json
from docqa.second_look import SecondLook
from evaluation import findver as F
from evaluation import findver_challenge as D
from evaluation.findver import finder
from evaluation.findver_challenge_test import BASE, RETRIEVAL, load
from evaluation.findver_second_look import LOGGER, contested
from evaluation.metrics import paired_diff_ci

PATH = F.CACHE / "challenge" / "second_look_test_qwen3_14b.json"


def size(text: str) -> int:
    return F.context_size(len(text) + 3500, 900)


def run(limit: int | None) -> None:
    done = read_json(PATH) if PATH.exists() else {}
    plain, checked = load("test", RETRIEVAL)
    checks = read_json(BASE / f"checks_test_{RETRIEVAL}.json")
    cfg = load_config("conf/docqa.yaml")
    cfg["generation"]["model"] = "qwen3:14b"
    auditor, jobs = SecondLook(cfg), []
    for ex in F.examples("test"):
        i = ex["example_id"]
        if contested(checked[i]) and i not in done:
            texts = F.paragraphs(ex["report"])
            paras = {j: texts[j] for j in plain[i]["context"]}
            jobs.append((sum(map(len, paras.values())), i, ex["statement"], paras, texts))
    jobs.sort(key=lambda j: j[:2])   # by length, so that Ollama reloads the model as little as possible
    start = time.time()
    for n, (_, i, claim, paras, texts) in enumerate(jobs[:limit], 1):
        t = time.time()
        disputed = [r["claimed"] for r in checks[i]["results"] or [] if r["holds"] is False]
        done[i] = {**auditor.audit(claim, paras, disputed, finder(texts), size), "seconds": round(time.time() - t, 1)}
        write_json(PATH, done)
        if n % 5 == 0 or n == len(jobs):
            LOGGER.info("test %d/%d (%.1fs/claim)", n, len(jobs), (time.time() - start) / n)


def score() -> None:
    _, checked = load("test", RETRIEVAL)
    done, challenged = read_json(PATH), read_json(D.cache_path("test", RETRIEVAL))
    target = [i for i in checked if contested(checked[i])]
    assert set(target) <= set(done), f"{len(set(target) - set(done))} claims still to run"
    gold = {e["example_id"]: "entailed" if e["entailment_label"] else "refuted" for e in F.examples("test")}
    ids = sorted(checked)
    look = {i: "entailed" if done[i]["outcome"] == "right" else "refuted" for i in target}
    said = {"pipeline": {},
            "accept undecided": {i: "entailed" for i in target if checked[i]["decided_by"] == "cot"},
            "second look": look,
            "second look, open accepts": {i: "refuted" if done[i]["outcome"] == "wrong" else "entailed" for i in target},
            "second look + challenger": look | {i: verdict(r) for i, r in challenged.items()}}
    print(f"{len(ids)} test claims; audited {len(target)}:", dict(Counter(gold[i] for i in target)))
    for g in ("entailed", "refuted"):
        print(f"  {g}:", dict(Counter(f"{checked[i]['decided_by']} {done[i]['outcome']}/{done[i]['why']}" for i in target if gold[i] == g)))
    right = {k: np.array([float(s.get(i, checked[i]["label"]) == gold[i]) for i in ids]) for k, s in said.items()}
    b = right["pipeline"]
    for k, v in right.items():
        print(f"{k:27s} {100 * v.mean():.1f}  fixed {int((v > b).sum())} broken {int((v < b).sum())}",
              [round(100 * float(x), 1) for x in paired_diff_ci(b, v, 5000)])
    print("second look - accept undecided:", [round(100 * float(x), 1) for x in paired_diff_ci(right["accept undecided"], right["second look"], 5000)])
    for kind in ("ie", "numeric", "knowledge"):
        at = [n for n, i in enumerate(ids) if i.startswith(kind)]
        print(f"  {kind} ({len(at)}): {100 * b[at].mean():.1f} -> {100 * right['second look'][at].mean():.1f}")
    print("searched:", sum(any("found" in s for s in done[i]["steps"]) for i in target),
          " seconds per claim:", round(float(np.mean([done[i]["seconds"] for i in target])), 1))


if __name__ == "__main__":
    setup_logging()
    if sys.argv[1] == "score":
        score()
    else:
        run(int(sys.argv[3]) if "--limit" in sys.argv else None)
