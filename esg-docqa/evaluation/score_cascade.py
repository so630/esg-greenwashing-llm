"""Cascade: the small model's answer when its plain and checked verdicts agree, else the 14B pipeline's verdict.
The rule and the pass marks were fixed in results/findver/cascade_plan.md before the confirmation claims were run.

python -m evaluation.score_cascade testmini      # where the rule was found
python -m evaluation.score_cascade testmini-c    # 400 unused claims, once
"""
import sys

import numpy as np

from docqa.common import read_json
from evaluation import findver as F
from evaluation.findver_agent import cache_path, label
from evaluation.metrics import paired_diff_ci


def main(split: str) -> None:
    rows = read_json(cache_path("qwen3:8b", split))
    big_plain, big = (read_json(F.CACHE / f"verify_{split}_ours{s}.json") for s in ("", "+checked"))
    ids = F.sample_ids(split, None if split == F.CONFIRM else F.FIRST_SAMPLE)
    assert set(ids) <= set(rows) & set(big), "not finished"
    exs = {e["example_id"]: e for e in F.examples(split)}
    gold = {i: "entailed" if exs[i]["entailment_label"] else "refuted" for i in ids}
    plain, fixed = ({i: label(rows[i], v) for i in ids} for v in ("plain", "fixed"))
    agree = {i: plain[i] is not None and plain[i] == fixed[i] for i in ids}
    said = {"8B plain": plain, "8B + checks": fixed, "14B plain": {i: big_plain[i]["label"] for i in ids},
            "14B + checks": {i: big[i]["label"] for i in ids},
            "cascade": {i: fixed[i] if agree[i] else big[i]["label"] for i in ids}}
    right = {n: np.array([float(v[i] == gold[i]) for i in ids]) for n, v in said.items()}
    sub = np.array([exs[i]["subset"] for i in ids])
    gt = np.array([gold[i] for i in ids])
    for n, r in right.items():
        print(f"{n:13s} {100 * r.mean():.1f}  " + "  ".join(f"{s} {r[sub == s].sum():.0f}/{(sub == s).sum()}" for s in ("ie", "knowledge", "numeric"))
              + "  " + "  ".join(f"{g} {r[gt == g].sum():.0f}/{(gt == g).sum()}" for g in ("entailed", "refuted")))
    a = np.array([agree[i] for i in ids])
    print(f"agree {a.sum()} of {len(ids)}: right {right['8B plain'][a].sum():.0f} ({100 * right['8B plain'][a].mean():.1f}%)")
    print(f"disagree {(~a).sum()}: plain right {right['8B plain'][~a].sum():.0f}, checks right {right['8B + checks'][~a].sum():.0f}, "
          f"14B + checks right {right['14B + checks'][~a].sum():.0f}")
    print(f"14B + checks where the 8B agrees: {100 * right['14B + checks'][a].mean():.1f}%")
    for x, y in (("cascade", "14B + checks"), ("cascade", "8B plain"), ("14B + checks", "14B plain"), ("8B + checks", "8B plain")):
        print(f"{x} - {y}:", [round(100 * float(v), 1) for v in paired_diff_ci(list(right[y]), list(right[x]), 5000)])


if __name__ == "__main__":
    main(sys.argv[1])
