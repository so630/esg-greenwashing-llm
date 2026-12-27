"""The frozen challenger on the 1,700 FinDVer test claims, on top of the best pipeline (qwen3:14b + checks, top10+judged).
Plan and pass marks: results/findver/challenger_test_plan.md. `run` never reads a label; `score` is for one use at the end.

python -m evaluation.findver_challenge_test run [--limit N]
python -m evaluation.findver_challenge_test score
"""
import sys
import time

from docqa.claim_challenge import Challenger, triggered
from docqa.common import load_config, read_json, setup_logging, write_json
from evaluation import findver as F
from evaluation import findver_challenge as D
from evaluation.findver import finder

RETRIEVAL = "top10+judged"
BASE = F.CACHE / "openrouter"   # the pipeline's test verdicts were made with the hosted fp8 model; the challenger runs locally


def load(split: str, retrieval: str) -> tuple[dict, dict]:
    return read_json(BASE / f"verify_{split}_{retrieval}.json"), read_json(BASE / f"verify_{split}_{retrieval}+checked.json")


def run(limit: int | None) -> None:
    path = D.cache_path("test", RETRIEVAL)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = read_json(path) if path.exists() else {}
    plain, checked = load("test", RETRIEVAL)
    judge = Challenger(load_config("conf/docqa.yaml"))
    jobs = []
    for ex in F.examples("test"):
        i = ex["example_id"]
        if triggered(checked[i]) and i not in done:
            texts = F.paragraphs(ex["report"])
            paras = {j: texts[j] for j in plain[i]["context"]}
            jobs.append((D.size(judge.case(ex["statement"], paras, plain[i]["output"])), i, ex["statement"], paras, texts))
    jobs.sort(key=lambda j: j[:2])   # by context size, so that Ollama reloads the model as little as possible
    start = time.time()
    for n, (ctx, i, claim, paras, texts) in enumerate(jobs[:limit], 1):
        t = time.time()
        row = judge.challenge(claim, paras, plain[i]["output"], finder(texts), D.size)
        row["seconds"] = round(time.time() - t, 1)
        row["tiebreak"] = judge.tiebreak(claim, paras, plain[i]["output"], D.size)
        done[i] = row
        write_json(path, done)
        if n % 5 == 0 or n == len(jobs):
            D.LOGGER.info("test %d/%d (%.1fs/claim, context %d)", n, len(jobs), (time.time() - start) / n, ctx)


if __name__ == "__main__":
    setup_logging()
    if sys.argv[1] == "score":
        D.load = load
        D.score(["test"], RETRIEVAL)
    else:
        run(int(sys.argv[3]) if "--limit" in sys.argv else None)
