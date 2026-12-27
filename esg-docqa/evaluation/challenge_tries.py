"""Is there room to train the challenger? Each model's own pipeline on the 700 development claims: the challenger once at
temperature 0 (the baseline), then TRIES times with sampling. Only the challenger's own steps are sampled, since those are
what would be trained; the ruling stays at temperature 0. Prompts and rules are those of docqa/claim_challenge.py, version 1.

If a contradiction missed at temperature 0 turns up in some tries, there is behaviour to reinforce; if never, there is not.

python -m evaluation.challenge_tries greedy --model qwen3:8b
python -m evaluation.challenge_tries tries  --model qwen3:14b
python -m evaluation.challenge_tries score  --model qwen3:8b
"""
from __future__ import annotations

import argparse
import logging
import time
from collections import Counter

import numpy as np
import ollama

from docqa.claim_challenge import Challenger, triggered, verdict
from docqa.claim_check import combine
from docqa.common import chat, load_config, read_json, setup_logging, write_json
from evaluation import findver as F
from evaluation import findver_challenge as D
from evaluation.findver_agent import cache_path, finder, render, size as plain_size
from evaluation.metrics import paired_diff_ci

LOGGER = logging.getLogger("challenge_tries")
SPLITS = ("testmini", F.HOLDOUT, F.CONFIRM)
TRIES = 8
TEMPERATURE = 0.8
REDRAWS = 6


class SampledChallenger(Challenger):
    """The same challenger; its steps are drawn at TEMPERATURE with a fixed seed, its rulings are not."""
    seed = 0

    def _ask(self, prompt, user, schema, num_ctx):
        if prompt != "step":
            return super()._ask(prompt, user, schema, num_ctx)
        for _ in range(2):
            self.seed += 1
            raw = ollama.chat(model=self.model, think=False, format=schema.model_json_schema(),
                              messages=[{"role": "system", "content": self.prompts[prompt]}, {"role": "user", "content": user}],
                              options={"temperature": TEMPERATURE, "seed": self.seed, "num_ctx": num_ctx, "num_predict": 512})
            try:
                return schema.model_validate_json(raw["message"]["content"])
            except ValueError:
                continue
        return None


def out_path(model: str, kind: str):
    return F.CACHE / "challenge" / f"{kind}_{model.replace(':', '_')}.json"


def pipeline(model: str) -> dict[str, dict]:
    """id -> {"label", "decided_by", "cot"} of the model's own plain verdict and checks, on every development claim."""
    out = {}
    for split in SPLITS:
        if model == "qwen3:14b":
            out |= D.load(split, "ours")[1]
            continue
        for i, v in read_json(cache_path(model, split)).items():
            s = v["fixed"]
            other = s["calculation"]["other_assertions"] if s["calculation"] else True
            label, by = combine(v["plain"], s["results"], other, s["parts"])
            out[i] = {"label": label, "decided_by": by, "cot": v["plain"]}
    return out


def reasons(model: str, ids: list[str], exs: dict, paras: dict) -> dict[str, str]:
    """The plain verdict's text. The 8B run kept only its label, so the call is repeated for the claims that need it."""
    if model == "qwen3:14b":
        return {i: v["output"] for split in SPLITS for i, v in D.load(split, "ours")[0].items() if i in ids}
    path = out_path(model, "reasons")
    done = read_json(path) if path.exists() else {}
    for i in ids:
        if i not in done:
            user = (f"Financial Document:\n{render(paras[i])}\n\nStatement to verify: {exs[i]['statement']}\n\n"
                    "Let's think step by step to verify the given statement.")
            done[i] = rejecting(model, [{"role": "system", "content": F.COT_SYSTEM}, {"role": "user", "content": user}],
                                plain_size(user))
            write_json(path, done)
    LOGGER.info("reasons: %d claims, %d needed a redraw, %d never rejected again", len(ids),
                sum(done[i]["draws"] > 1 for i in ids), sum(not done[i]["rejects"] for i in ids))
    return {i: done[i]["text"] for i in ids}


def rejecting(model: str, messages: list[dict], num_ctx: int) -> dict:
    """Reasons that do reject the claim, as the recorded verdict did. A repeat at temperature 0 can come out the other
    way on a close call; then it is drawn again with sampling, up to REDRAWS times."""
    text = chat(model, messages, num_ctx=num_ctx, max_tokens=2048, think=False)
    for draw in range(1, REDRAWS + 2):
        if (F.LABEL_RE.findall(text) or [""])[-1].lower() == "refuted":
            return {"text": text, "draws": draw, "rejects": True}
        if draw <= REDRAWS:
            text = ollama.chat(model=model, think=False, messages=messages,
                               options={"temperature": TEMPERATURE, "seed": draw, "num_ctx": num_ctx, "num_predict": 2048})["message"]["content"]
    return {"text": text, "draws": draw, "rejects": False}


def run(model: str, kind: str, limit: int | None) -> None:
    cfg = load_config("conf/docqa.yaml")
    cfg["generation"]["model"] = model
    exs = {e["example_id"]: e for e in F.examples("testmini")}
    ids = sorted(i for i, v in pipeline(model).items() if triggered(v))
    rankings = read_json(F.CACHE / "rankings.json")
    texts = {i: F.paragraphs(exs[i]["report"]) for i in ids}
    paras = {i: {j: texts[i][j] for j in rankings[i]["ours"][:10]} for i in ids}
    why = reasons(model, ids[:limit], exs, paras)
    path = out_path(model, kind)
    done = read_json(path) if path.exists() else {}
    judge = (SampledChallenger if kind == "tries" else Challenger)(cfg)
    want = TRIES if kind == "tries" else 1
    ctx = {i: D.size(judge.case(exs[i]["statement"], paras[i], why[i])) for i in ids[:limit]}
    todo = sorted((i for i in ids[:limit] if len(done.get(i, [])) < want), key=lambda i: (ctx[i], i))
    start = time.time()
    for n, i in enumerate(todo, 1):
        rows = done.setdefault(i, [])
        while len(rows) < want:
            judge.seed = 1000 * (len(rows) + 1)
            t = time.time()
            row = judge.challenge(exs[i]["statement"], paras[i], why[i], finder(texts[i]), D.size)
            rows.append({**row, "seconds": round(time.time() - t, 1)})
            write_json(path, done)
        if n % 5 == 0 or n == len(todo):
            LOGGER.info("%s %s %d/%d (%.1fs/claim)", kind, model, n, len(todo), (time.time() - start) / n)


def score(model: str) -> None:
    exs = {e["example_id"]: e for e in F.examples("testmini")}
    gold = {i: "entailed" if e["entailment_label"] else "refuted" for i, e in exs.items()}
    base = pipeline(model)
    ids = sorted(base)
    trig = [i for i in ids if triggered(base[i])]
    greedy = read_json(out_path(model, "greedy"))
    said = {"plain": {i: base[i]["cot"] for i in ids}, "checks": {i: base[i]["label"] for i in ids}}
    said["challenger"] = said["checks"] | {i: verdict(greedy[i][0]) for i in trig}
    print(f"{model}: {len(ids)} development claims, challenger runs on {len(trig)} "
          f"({sum(gold[i] == 'refuted' for i in trig)} false, {sum(gold[i] == 'entailed' for i in trig)} true)")
    right = {k: [float(v[i] == gold[i]) for i in ids] for k, v in said.items()}
    for k, v in right.items():
        print(f"  {k:11s} {100 * np.mean(v):.1f}  ({sum(v):.0f})")
    for a, b in (("challenger", "checks"), ("challenger", "plain"), ("checks", "plain")):
        print(f"  {a} - {b}:", [round(100 * float(x), 1) for x in paired_diff_ci(right[b], right[a], 5000)])
    path = out_path(model, "tries")
    if not path.exists():
        return
    tries = read_json(path)
    for g, name in (("refuted", "false claims (rejecting is right)"), ("entailed", "true claims (rejecting is wrong)")):
        mine = [i for i in trig if gold[i] == g and len(tries.get(i, [])) == TRIES]
        hits = {i: sum(verdict(r) == "refuted" for r in tries[i]) for i in mine}
        cited = {i: any(verdict(r) == "refuted" and r["steps"][-1]["paragraph"] in exs[i]["relevant_context"] for r in tries[i])
                 for i in mine}
        once = {i for i in mine if verdict(greedy[i][0]) == "refuted"}
        print(f"\n  {name}: {len(mine)}; rejected at temperature 0: {len(once)}; mean share of tries rejecting "
              f"{100 * np.mean([h / TRIES for h in hits.values()]):.0f}%")
        print("    tries rejecting -> claims:", dict(sorted(Counter(hits.values()).items())))
        print(f"    rejected at least once {sum(h > 0 for h in hits.values())}, of these not at temperature 0 "
              f"{sum(h > 0 and i not in once for i, h in hits.items())}; citing an expert paragraph {sum(cited.values())}")
    flat = [r for v in tries.values() for r in v]
    print(f"\n  tries that searched: {sum(any(s['action'] == 'search' for s in r['steps']) for r in flat)} of {len(flat)}")
    for k in range(1, TRIES + 1):   # reject when at least k of the tries do
        now = said["checks"] | {i: "refuted" if sum(verdict(r) == "refuted" for r in tries[i]) >= k else "entailed"
                                for i in trig if len(tries.get(i, [])) == TRIES}
        print(f"  reject if >= {k} of {TRIES} tries: {100 * np.mean([now[i] == gold[i] for i in ids]):.1f}", end=";")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=["greedy", "tries", "score"])
    parser.add_argument("--model", required=True, choices=["qwen3:8b", "qwen3:14b"])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    setup_logging()
    score(args.model) if args.cmd == "score" else run(args.model, args.cmd, args.limit)


if __name__ == "__main__":
    main()
