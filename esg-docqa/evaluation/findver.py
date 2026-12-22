"""FinDVer (Zhao et al., EMNLP 2024): claim verification over long financial filings, stage by stage.

Data: data/external/findver (github.com/yilunzhao/FinDVer, MIT). 2,400 expert-annotated claims about 10-K/10-Q
filings, each true ("entailed") or false ("refuted"), with the ids of the report paragraphs that decide it.
testmini (700) is our development split; test (1,700) is reported once per setting.

Stages and published baselines (recomputed from the authors' released outputs, not copied from the paper):
  retrieve  recall@k of the gold paragraphs        their BM25 / Contriever / OpenAI text-embedding-3-large
  verify    accuracy, top-10 retrieved paragraphs  their 16 LLMs, chain-of-thought prompt (GPT-4o 76.2 on test)

Our retriever is the default docqa one, applied to paragraphs: RRF of BM25 + Qwen3-Embedding-0.6B + a
bge-reranker-v2-m3 vote over the fused top 40. The verify step uses the authors' prompt and their label
rule ("Therefore, the statement is ..."); their LLM-based label extraction is replaced by a regex, and an
unreadable answer is scored as a coin flip, as in their code.

python -m evaluation.findver rank
python -m evaluation.findver recall
python -m evaluation.findver verify --split testmini --retrieval ours
python -m evaluation.findver score
"""

from __future__ import annotations

import argparse
import logging
import random
import re
import time
from collections import defaultdict

import numpy as np

from docqa.common import chat, load_config, read_json, resolve, setup_logging, write_json
from evaluation.metrics import bootstrap_ci, mean, paired_diff_ci

LOGGER = logging.getLogger("findver")
ROOT = resolve("data/external/findver")
CACHE = resolve("data/cache/findver")
SPLITS = ("testmini", "test")
KS = (3, 5, 10)
THEIRS = {"bm25": "bm25", "contriever": "contriever-msmarco", "openai-3-large": "text-embedding-3-large"}
INSTRUCTION = ("Instruct: Given a statement about a company's financial report, retrieve report paragraphs "
               "that contain the evidence needed to verify it\nQuery: ")

# the authors' chain-of-thought prompt (utils/model_input_utils.py), unchanged
COT_SYSTEM = """
As a financial expert, your task is to assess the truthfulness of the given statement by determining whether it is entailed or refuted based on the provided financial document. Follow these steps:
1. Carefully read the given context and the statement.
2. Analyze the document, focusing on the relevant financial data or facts that related to the statement.
3. Document each step of your reasoning process to ensure your assessment is clear and thorough.
4. Conclude your analysis with a final determination. In your last sentence, clearly state your conclusion in the following format: "Therefore, the statement is {entailment_label}." Replace {entailment_label} with either 'entailed' (if the statement is supported by the document) or 'refuted' (if the statement contradicts the document).
"""
CONTEXTS = (8192, 16384, 32768)   # smallest that fits: at 16k, qwen3:14b spills onto the CPU of a 12 GB GPU


def context_size(prompt_chars: int, max_tokens: int) -> int:
    need = prompt_chars / 3 + max_tokens   # 3 characters a token errs on the large side (tables, figures)
    return next((c for c in CONTEXTS if need <= c), CONTEXTS[-1])


LABEL_RE = re.compile(r"statement is\W{0,3}(entailed|refuted)", re.IGNORECASE)


HOLDOUT = "testmini-b"   # a second development sample, disjoint from the first: confirms what was tuned on it
FIRST_SAMPLE = 150


def base_split(split: str) -> str:
    return "testmini" if split == HOLDOUT else split


def examples(split: str) -> list[dict]:
    return read_json(ROOT / "data" / f"{base_split(split)}.json")


def paragraphs(report: str) -> list[str]:
    return [c["context"] for c in read_json(ROOT / "financial_reports" / report)["context"]]


# ---------------------------------------------------------------- retrieve
def rank(cfg: dict, device: str) -> None:
    """Rank every report paragraph for every claim; caches paragraph ids, best first."""
    import torch
    from rank_bm25 import BM25Okapi
    from sentence_transformers import CrossEncoder, SentenceTransformer

    from docqa.retrieve import bm25_tokens, rrf_scores

    rc = cfg["retrieval"]
    path = CACHE / "rankings.json"
    cache = read_json(path) if path.exists() else {}
    claims = defaultdict(list)
    for split in SPLITS:
        for ex in examples(split):
            if ex["example_id"] not in cache:
                claims[ex["report"]].append(ex)
    if not claims:
        return
    kwargs = {"model_kwargs": {"torch_dtype": torch.float16}} if device == "cuda" else {}
    embedder = SentenceTransformer(rc["dense_models"][0]["model"], device=device, **kwargs)
    embedder.max_seq_length = 512
    reranker = CrossEncoder(rc["reranker"], device=device, max_length=512, **kwargs)
    start = time.time()
    for n, (report, items) in enumerate(sorted(claims.items()), 1):
        texts = paragraphs(report)
        bm25 = BM25Okapi([bm25_tokens(t) for t in texts])
        vectors = embedder.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
        queries = embedder.encode([INSTRUCTION + ex["statement"] for ex in items], normalize_embeddings=True)
        for ex, q in zip(items, queries):
            sparse = bm25.get_scores(bm25_tokens(ex["statement"]))
            sparse_rank = [int(j) for j in np.argsort(-sparse) if sparse[j] > 0]
            dense_rank = [int(j) for j in np.argsort(-(vectors @ q))]
            fused = rrf_scores([sparse_rank[: rc["bm25_k"]], dense_rank[: rc["dense_k"]]], rc["rrf_k"])
            head = sorted(fused, key=fused.get, reverse=True)[: rc["rerank_candidates"]]
            scores = reranker.predict([(ex["statement"], texts[j]) for j in head], batch_size=16,
                                      show_progress_bar=False)
            reranked = [head[j] for j in np.argsort(-np.asarray(scores))]
            final = rrf_scores([sparse_rank, dense_rank, reranked], rc["rrf_k"])
            order = sorted(final, key=final.get, reverse=True)
            cache[ex["example_id"]] = {"ours": order[:50], "bm25": sparse_rank[:50], "dense": dense_rank[:50],
                                       "hybrid": sorted(fused, key=fused.get, reverse=True)[:50]}
        if n % 20 == 0 or n == len(claims):
            write_json(path, cache)
            LOGGER.info("ranked %d/%d reports (%.1fs/report)", n, len(claims), (time.time() - start) / n)


def their_rankings(split: str) -> dict[str, dict[str, list[int]]]:
    out = {}
    for name, file in THEIRS.items():
        rows = read_json(ROOT / "outputs" / f"{base_split(split)}_outputs" / "retriever_output" / "top_10" / f"{file}.json")
        out[name] = {r["example_id"]: r["retrieved_context"] for r in rows}
    return out


def recall(samples: int) -> dict:
    ours = read_json(CACHE / "rankings.json")
    results = {}
    for split in SPLITS:
        exs = examples(split)
        theirs = their_rankings(split)
        systems = {**{n: {e: r[n] for e, r in ours.items()} for n in ("bm25", "dense", "hybrid", "ours")},
                   **{f"their {n}": r for n, r in theirs.items()}}
        per = {}
        for name, ranking in systems.items():
            for k in KS:
                if name.startswith("their") and k != 10:
                    continue   # the released files are the top 10 in arbitrary order: only recall@10 is defined
                per[(name, k)] = [len(set(ranking[e["example_id"]][:k]) & set(e["relevant_context"]))
                                  / len(e["relevant_context"]) for e in exs]
        res = {}
        for (name, k), vals in per.items():
            ci = bootstrap_ci(vals, samples)
            res[f"{name}@{k}"] = {"recall": round(100 * mean(vals), 1), "ci": [round(100 * c, 1) for c in ci]}
        base = per[("their openai-3-large", 10)]
        for name in ("bm25", "dense", "hybrid", "ours"):
            d = paired_diff_ci(base, per[(name, 10)], samples)
            res[f"{name}@10"]["vs_openai"] = [round(100 * x, 1) for x in d]
        results[split] = res
    out = resolve("results/findver")
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "retrieval.json", results)
    for split, res in results.items():
        print(f"\n{split}")
        for name, r in res.items():
            print(f"  {name:28s} {r['recall']:5.1f} {r['ci']}  {('vs OpenAI@10 ' + str(r['vs_openai'])) if 'vs_openai' in r else ''}")
    return results


# ---------------------------------------------------------------- verify
def context_ids(ex: dict, retrieval: str, ours: dict, theirs: dict) -> list[int]:
    if retrieval == "oracle":
        return ex["relevant_context"]
    if retrieval == "ours":
        return ours[ex["example_id"]]["ours"][:10]
    return theirs[retrieval][ex["example_id"]]


def sample_ids(split: str, n: int | None) -> list[str]:
    """A fixed random sample of a split (the same claims for every setting), or all of it."""
    ids = [e["example_id"] for e in examples(split)]
    if split == HOLDOUT:
        first = set(random.Random(0).sample(ids, FIRST_SAMPLE))
        rest = [i for i in ids if i not in first]
        return sorted(random.Random(1).sample(rest, n or FIRST_SAMPLE))
    return sorted(random.Random(0).sample(ids, n)) if n else ids


def verify(cfg: dict, split: str, retrieval: str, think: bool, limit: int | None, sample: int | None) -> None:
    tag = f"{split}_{retrieval}" + ("_think" if think else "")
    path = CACHE / f"verify_{tag}.json"
    done = read_json(path) if path.exists() else {}
    ours = read_json(CACHE / "rankings.json") if retrieval == "ours" else {}
    theirs = their_rankings(split) if retrieval in THEIRS else {}
    keep = set(sample_ids(split, sample))
    todo = [e for e in examples(split) if e["example_id"] in keep and e["example_id"] not in done][:limit]
    max_tokens = 4096 if think else 2048
    prompts = []
    for ex in todo:
        texts = paragraphs(ex["report"])
        ids = context_ids(ex, retrieval, ours, theirs)
        context = "\n".join(f"[paragraph id = {i}] {texts[i]}" for i in ids)
        user = (f"Financial Document:\n{context}\n\nStatement to verify: {ex['statement']}\n\n"
                "Let's think step by step to verify the given statement.")
        prompts.append((context_size(len(COT_SYSTEM) + len(user), max_tokens), ex, ids, user))
    prompts.sort(key=lambda x: x[0])   # grouped by context size: Ollama reloads the model when it changes
    start = time.time()
    for n, (num_ctx, ex, ids, user) in enumerate(prompts, 1):
        raw = chat(cfg["generation"]["model"], [{"role": "system", "content": COT_SYSTEM},
                                                {"role": "user", "content": user}],
                   num_ctx=num_ctx, max_tokens=max_tokens, think=think)
        labels = LABEL_RE.findall(raw)
        done[ex["example_id"]] = {"label": labels[-1].lower() if labels else None, "context": ids, "output": raw}
        if n % 10 == 0 or n == len(prompts):
            write_json(path, done)
            LOGGER.info("verify %s %d/%d (%.1fs/claim, context %d)", tag, n, len(prompts), (time.time() - start) / n, num_ctx)


# ---------------------------------------------------------------- targeted checks (docqa/claim_check.py)
VARIANTS = {"calc": ("calculation",), "parts": ("parts",), "checked": ("calculation", "parts")}


def check(cfg: dict, split: str, retrieval: str, sample: int | None, limit: int | None) -> None:
    """Run the calculation and parts checks over the paragraphs a verify run used; write one labelled run per
    variant (verify_<split>_<retrieval>+calc / +parts / +checked) so `score` compares them with the rest."""
    from docqa.claim_check import Calculation, ClaimChecker, combine, run_checks

    base = read_json(CACHE / f"verify_{split}_{retrieval}.json")
    path = CACHE / f"checks_{split}_{retrieval}.json"
    done = read_json(path) if path.exists() else {}
    checker = ClaimChecker(cfg)
    exs = {e["example_id"]: e for e in examples(split)}
    keep = [i for i in sample_ids(split, sample) if i in base]
    todo = [i for i in keep if i not in done][:limit]
    jobs = []
    for i in todo:
        texts = paragraphs(exs[i]["report"])
        context = "\n".join(f"[paragraph id = {j}] {texts[j]}" for j in base[i]["context"])
        jobs.append((context_size(len(context) + 4000, 2048), i, context, {j: texts[j] for j in base[i]["context"]}))
    jobs.sort(key=lambda x: x[0])
    start = time.time()
    for n, (num_ctx, i, context, paras) in enumerate(jobs, 1):
        claim = exs[i]["statement"]
        calc = checker.calculation(context, claim, num_ctx)
        parts = checker.parts(context, claim, num_ctx)
        done[i] = {"calculation": calc.model_dump() if calc else None,
                   "results": run_checks(calc, paras) if calc else None,
                   "parts": [p.model_dump() for p in parts.parts] if parts else None}
        if n % 10 == 0 or n == len(jobs):
            write_json(path, done)
            LOGGER.info("check %s_%s %d/%d (%.1fs/claim)", split, retrieval, n, len(jobs), (time.time() - start) / n)
    for i in keep:   # the checks are code: rerun them on the cached calculations, so rule changes need no model
        if i in done and done[i]["calculation"]:
            texts = paragraphs(exs[i]["report"])
            done[i]["results"] = run_checks(Calculation(**done[i]["calculation"]), {j: texts[j] for j in base[i]["context"]})
    write_json(path, done)
    for name, use in VARIANTS.items():
        out = {}
        for i in keep:
            if i not in done:
                continue
            d = done[i]
            other = d["calculation"]["other_assertions"] if d["calculation"] else True
            label, by = combine(base[i]["label"], d["results"], other, d["parts"], use)
            out[i] = {"label": label, "decided_by": by, "cot": base[i]["label"]}
        write_json(CACHE / f"verify_{split}_{retrieval}+{name}.json", out)


def their_verify(split: str) -> dict[str, dict[str, str]]:
    """The authors' labels per model. Their testmini outputs say 'ie-testmini-0' where the data says 'ie-val-0':
    rows are matched to claims by statement."""
    folder = ROOT / "outputs" / f"{base_split(split)}_outputs" / "rag" / "processed_cot_outputs"
    ids = {e["statement"]: e["example_id"] for e in examples(split)}
    return {f.stem: {ids[r["statement"]]: r["extracted_label"] for r in read_json(f)} for f in sorted(folder.glob("*.json"))}


def score(samples: int) -> dict:
    rng = random.Random(0)
    results = {}
    for split in (*SPLITS, HOLDOUT):
        exs = examples(split)
        gold = {e["example_id"]: "entailed" if e["entailment_label"] else "refuted" for e in exs}
        subset = {e["example_id"]: e["subset"] for e in exs}
        runs = {f"ours: {p.stem[len('verify_' + split) + 1:]}": {k: v["label"] for k, v in read_json(p).items()}
                for p in sorted(CACHE.glob(f"verify_{split}_*.json"))}
        if not runs:
            continue
        ids = set.intersection(*(set(v) for v in runs.values()))   # claims every run of ours has done
        gold = {i: g for i, g in gold.items() if i in ids}
        runs.update({f"theirs: {m}": labels for m, labels in their_verify(split).items()})
        correct = {}
        for name, labels in runs.items():
            correct[name] = [float((labels.get(i) or rng.choice(["entailed", "refuted"])) == gold[i]) for i in gold]
        res = {}
        for name, vals in correct.items():
            by = defaultdict(list)
            for i, v in zip(gold, vals):
                by[subset[i]].append(v)
            unreadable = sum(runs[name].get(i) is None for i in gold) if name.startswith("ours") else 0
            res[name] = {"accuracy": round(100 * mean(vals), 1),
                         "ci": [round(100 * c, 1) for c in bootstrap_ci(vals, samples)],
                         **{s: round(100 * mean(v), 1) for s, v in sorted(by.items())}, "unreadable": unreadable}
        for name in [n for n in correct if n.startswith("ours")]:
            for ref in ("theirs: gpt-4o", "theirs: Qwen2_5-7B-Instruct", "theirs: Qwen2_5-72B-Instruct-AWQ"):
                if ref in correct:
                    res[name][f"vs {ref[8:]}"] = [round(100 * x, 1) for x in paired_diff_ci(correct[ref], correct[name], samples)]
        results[split] = res
        res["claims"] = len(gold)
        print(f"\n{split} ({len(gold)} of {len(exs)} claims)")
        for name, r in sorted([x for x in res.items() if x[0] != "claims"], key=lambda x: -x[1]["accuracy"]):
            print(f"  {r['accuracy']:5.1f} {str(r['ci']):14s} {name:42s} " +
                  " ".join(f"{k} {v}" for k, v in r.items() if k not in ("accuracy", "ci")))
    out = resolve("results/findver")
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "verify.json", results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cmd", choices=["rank", "recall", "verify", "check", "score"])
    parser.add_argument("--split", choices=(*SPLITS, HOLDOUT), default="testmini")
    parser.add_argument("--retrieval", choices=["ours", "oracle", *THEIRS], default="ours")
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--sample", type=int, help="verify a fixed random sample of this many claims")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--config", default="conf/docqa.yaml")
    args = parser.parse_args()
    setup_logging()
    cfg = load_config(args.config)
    CACHE.mkdir(parents=True, exist_ok=True)
    if args.cmd == "rank":
        rank(cfg, args.device)
    elif args.cmd == "recall":
        recall(args.samples)
    elif args.cmd == "verify":
        verify(cfg, args.split, args.retrieval, args.think, args.limit, args.sample)
    elif args.cmd == "check":
        check(cfg, args.split, args.retrieval, args.sample, args.limit)
    else:
        score(args.samples)


if __name__ == "__main__":
    main()
