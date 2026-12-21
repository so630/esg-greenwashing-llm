"""ClimRetrieve: new dense models and rank-fusion variants, scored with the same protocol.

Every system is a ranking of a report's paragraphs per question, built from cached
"base" rankings:
  bm25, dense (bge-base), rerank (bge-reranker-v2-m3 order of the bge hybrid's top 40)
    -> data/cache/climretrieve_rankings.json  (written by evaluation.climretrieve)
  any extra dense model, e.g. qwen3-0.6b
    -> data/cache/climretrieve_dense_<name>.json  (written by the `embed` command here)
Fusions are reciprocal rank fusion (k = 60) over the top 50 of each list (top 40
for the reranker, which only orders those), completed by the first list's order.
All fusion settings are fixed in advance, not tuned on ClimRetrieve.

python -m evaluation.climretrieve_fusion embed --name qwen3-0.6b --model Qwen/Qwen3-Embedding-0.6B --device cpu
python -m evaluation.climretrieve_fusion rerank --name qwen3-0.6b --candidates "hybrid(bm25+qwen3-0.6b)"
python -m evaluation.climretrieve_fusion score

`rerank` runs bge-reranker-v2-m3 over the top 40 of a system and caches its order as
data/cache/climretrieve_rerank_<name>.json; it then joins fusions as list "rerank-<name>".
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

from docqa.common import load_config, read_json, resolve, setup_logging, write_json
from evaluation.climretrieve import KS, add_predictions, load_frame, paired, score

LOGGER = logging.getLogger("climretrieve_fusion")
CACHE = resolve("data/cache")
# task instruction for instruction-tuned embedders (Qwen3-Embedding format); fixed, not tuned
INSTRUCTION = ("Instruct: Given a question an analyst asks about a company's sustainability report, "
               "retrieve report paragraphs that contain information relevant to answering it\nQuery: ")


def embed(name: str, model_name: str, device: str, batch_size: int) -> None:
    """Dense ranking of every report's paragraphs for each question, cached per report."""
    path = CACHE / f"climretrieve_dense_{name}.json"
    cache = read_json(path) if path.exists() else {}
    kwargs = {"model_kwargs": {"torch_dtype": torch.float16}} if device == "cuda" else {}
    model = SentenceTransformer(model_name, device=device, **kwargs)
    frame = load_frame()
    for report, rows in frame.groupby("report"):
        questions = list(rows["question"].unique())
        if report in cache and set(cache[report]) == set(questions):
            continue
        paragraphs = list(dict.fromkeys(rows["paragraph"]))
        vectors = model.encode(paragraphs, normalize_embeddings=True, batch_size=batch_size,
                               show_progress_bar=False)
        queries = model.encode([INSTRUCTION + q for q in questions], normalize_embeddings=True)
        cache[report] = {q: [paragraphs[j] for j in np.argsort(-(vectors @ qv))] for q, qv in zip(questions, queries)}
        write_json(path, cache)
        LOGGER.info("embedded %s (%d paragraphs)", report, len(paragraphs))


def rrf(lists: list[list[str]], cut: list[int], k: int = 60) -> list[str]:
    fused: dict[str, float] = {}
    for ranking, n in zip(lists, cut):
        for rank, p in enumerate(ranking[:n]):
            fused[p] = fused.get(p, 0.0) + 1.0 / (k + rank + 1)
    head = sorted(fused, key=fused.get, reverse=True)
    seen = set(head)
    return head + [p for p in lists[0] if p not in seen]


def base_lists() -> dict[str, dict[tuple[str, str], list[str]]]:
    lists: dict[str, dict] = {}
    for report, by in read_json(CACHE / "climretrieve_rankings.json").items():
        for system, name in (("bm25", "bm25"), ("dense", "bge"), ("hybrid+rerank", "rerank")):
            for q, ranking in by[system].items():
                lists.setdefault(name, {})[(report, q)] = ranking[:40] if name == "rerank" else ranking
    for path in sorted(CACHE.glob("climretrieve_rerank_*.json")):
        name = "rerank-" + path.stem.removeprefix("climretrieve_rerank_")
        for report, by in read_json(path).items():
            for q, scored in by.items():
                lists.setdefault(name, {})[(report, q)] = [p for p, _ in scored]
    for path in sorted(CACHE.glob("climretrieve_dense_*.json")):
        name = path.stem.removeprefix("climretrieve_dense_")
        for report, by in read_json(path).items():
            for q, ranking in by.items():
                lists.setdefault(name, {})[(report, q)] = ranking
    return lists


def build_systems(lists: dict) -> dict[str, dict]:
    """name -> {(report, question): ranking}. Only systems whose inputs are all cached."""
    recipes = {  # name: [(base list, cut)], first list completes the ranking
        "hybrid(bm25+bge)": [("bm25", 50), ("bge", 50)],
        "rrf(bm25+bge+rerank)": [("bm25", 50), ("bge", 50), ("rerank", 40)],
    }
    extra = [n for n in lists if n not in ("bm25", "bge", "rerank") and not n.startswith("rerank-")]
    for n in extra:
        recipes[f"hybrid(bm25+{n})"] = [("bm25", 50), (n, 50)]
        recipes[f"rrf(bm25+{n}+rerank)"] = [("bm25", 50), (n, 50), ("rerank", 40)]
        recipes[f"rrf(bm25+bge+{n})"] = [("bm25", 50), ("bge", 50), (n, 50)]
        recipes[f"rrf(bm25+bge+{n}+rerank)"] = [("bm25", 50), ("bge", 50), (n, 50), ("rerank", 40)]
        if f"rerank-{n}" in lists:
            recipes[f"rrf(bm25+{n}+rerank-{n})"] = [("bm25", 50), (n, 50), (f"rerank-{n}", 40)]
    systems = {n: dict(lists[n]) for n in ("bm25", "bge", *extra)}
    keys = set(lists["bm25"])
    for name, parts in recipes.items():
        if all(p in lists and keys <= set(lists[p]) for p, _ in parts):
            systems[name] = {key: rrf([lists[p][key] for p, _ in parts], [c for _, c in parts]) for key in keys}
    systems["bge-hybrid+rerank (docqa)"] = {key: lists["rerank"][key] + [p for p in systems["hybrid(bm25+bge)"][key]
                                                                       if p not in set(lists["rerank"][key])]
                                            for key in keys}
    for n in extra:  # reranker replaces the order of the hybrid's top 40 (the docqa way)
        if f"rerank-{n}" in lists and f"hybrid(bm25+{n})" in systems:
            systems[f"{n}-hybrid+rerank"] = {key: lists[f"rerank-{n}"][key] + [
                p for p in systems[f"hybrid(bm25+{n})"][key] if p not in set(lists[f"rerank-{n}"][key])] for key in keys}
    return systems


def rerank(name: str, candidates: str, device: str, top: int = 40) -> None:
    """Cross-encoder scores for the top `top` paragraphs of a system, cached per report as [[paragraph, score]]."""
    path = CACHE / f"climretrieve_rerank_{name}.json"
    cache = read_json(path) if path.exists() else {}
    source = build_systems(base_lists())[candidates]
    cfg = load_config("conf/docqa.yaml")["retrieval"]
    kwargs = {"model_kwargs": {"torch_dtype": torch.float16}} if device == "cuda" else {}
    model = CrossEncoder(cfg["reranker"], device=device, **kwargs)
    by_report: dict[str, list[str]] = {}
    for report, q in source:
        by_report.setdefault(report, []).append(q)
    for report, questions in sorted(by_report.items()):
        if report in cache and set(cache[report]) == set(questions):
            continue
        cache[report] = {}
        for q in questions:
            head = source[(report, q)][:top]
            scores = model.predict([(q, p) for p in head], batch_size=8, show_progress_bar=False)
            order = np.argsort(-np.asarray(scores))
            cache[report][q] = [[head[j], round(float(scores[j]), 4)] for j in order]
        write_json(path, cache)
        LOGGER.info("reranked %s (%d questions)", report, len(questions))


def run_score(samples: int) -> None:
    frame = load_frame()
    systems = build_systems(base_lists())
    add_predictions(frame, systems)
    names = ["text-embedding-3-large", "text-embedding-3-small", *systems]
    scores = score(frame, names, samples)
    pairs = [paired(frame, s, "text-embedding-3-large", samples) for s in systems]
    out = resolve("results/climretrieve")
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "fusion_summary.json", {"scores": scores, "paired": pairs})
    t2 = scores["threshold_2"]
    print(f"\n{'system':34s}" + "".join(f"{'F1@' + str(k):>8s}" for k in KS) + f"{'R@15':>8s}{'mean':>8s}"
          f"{'thr1':>7s}{'thr3':>7s}   paired vs 3-large [95% CI]")
    by_name = {p["a"]: p for p in pairs}
    for s in names:
        row = t2[s]
        line = (f"{s:34s}" + "".join(f"{row[k]['f1']:8.3f}" for k in KS) + f"{row[15]['recall']:8.3f}"
                f"{row['f1_mean_over_k']:8.3f}{scores['threshold_1'][s]['f1_mean_over_k']:7.3f}"
                f"{scores['threshold_3'][s]['f1_mean_over_k']:7.3f}")
        if s in by_name:
            p = by_name[s]
            line += f"   {p['diff_f1_mean_over_k']:+.3f} [{p['ci'][0]:+.3f}, {p['ci'][1]:+.3f}]"
        print(line)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed")
    e.add_argument("--name", required=True)
    e.add_argument("--model", required=True)
    e.add_argument("--device", default="cuda")
    e.add_argument("--batch-size", type=int, default=16)
    r = sub.add_parser("rerank")
    r.add_argument("--name", required=True)
    r.add_argument("--candidates", required=True, help="system whose top 40 are reranked, e.g. 'hybrid(bm25+qwen3-0.6b)'")
    r.add_argument("--device", default="cuda")
    s = sub.add_parser("score")
    s.add_argument("--samples", type=int, default=2000)
    args = parser.parse_args()
    setup_logging()
    if args.cmd == "embed":
        embed(args.name, args.model, args.device, args.batch_size)
    elif args.cmd == "rerank":
        rerank(args.name, args.candidates, args.device)
    else:
        run_score(args.samples)


if __name__ == "__main__":
    main()
