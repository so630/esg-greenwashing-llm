"""Each stage of the final system on the 1,700 FinDVer test claims, from saved verdicts (no model calls).

python -m evaluation.final_table
"""
import numpy as np

from docqa.claim_challenge import verdict
from docqa.common import read_json
from evaluation import findver as F
from evaluation import findver_challenge as D
from evaluation.findver_challenge_test import RETRIEVAL, load
from evaluation.findver_second_look import contested
from evaluation.findver_second_look_test import PATH
from evaluation.metrics import bootstrap_ci, paired_diff_ci


def main() -> None:
    plain, checked = load("test", RETRIEVAL)
    looked, challenged = read_json(PATH), read_json(D.cache_path("test", RETRIEVAL))
    examples = F.examples("test")
    base = {i: r["label"] for i, r in checked.items()}
    look = {i: "entailed" if looked[i]["outcome"] == "right" else "refuted" for i in checked if contested(checked[i])}
    said = {"plain 14B": {i: r["label"] for i, r in plain.items()}, "+ checks": base, "+ second look": base | look,
            "+ challenger (final)": base | look | {i: verdict(r) for i, r in challenged.items()},
            "GPT-4o (authors' run)": F.their_verify("test")["gpt-4o"]}
    right = {k: [float(s.get(e["example_id"]) == ("entailed" if e["entailment_label"] else "refuted")) for e in examples]
             for k, s in said.items()}
    pct = lambda xs: [round(100 * float(x), 1) for x in xs]
    for k, v in right.items():
        kinds = {t: round(100 * float(np.mean([x for x, e in zip(v, examples) if e["subset"] == t])), 1) for t in ("ie", "numeric", "knowledge")}
        print(f"{k:24s} {100 * np.mean(v):.1f} {pct(bootstrap_ci(v))} {kinds}")
    final = right["+ challenger (final)"]
    for k in ("plain 14B", "+ checks", "GPT-4o (authors' run)"):
        print(f"final - {k}:", pct(paired_diff_ci(right[k], final, 5000)))
    print("+ checks - plain 14B:", pct(paired_diff_ci(right["plain 14B"], right["+ checks"], 5000)))
    print("agents run on", len(look) + len(challenged), "of", len(examples), "claims")


if __name__ == "__main__":
    main()
