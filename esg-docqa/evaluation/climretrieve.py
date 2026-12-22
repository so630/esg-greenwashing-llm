"""Retrieval on ClimRetrieve (Schimanski et al., EMNLP 2024), scored exactly as the paper scores it.

Protocol (Experiments/analyse_results.py in the ClimRetrieve repo):
  - every report is pre-split into paragraphs; for each (report, question) the
    system marks its top-k paragraphs (k = 5, 10, 15) as predicted-relevant;
  - a paragraph is gold-relevant if its expert relevance >= threshold (2 in the
    paper's main results; 1 and 3 also reported);
  - precision / recall / F1 are binary metrics pooled over all
    (report, question, paragraph) rows of the 16 core questions x 30 reports.
The scoring frame is the paper's own result file, so our rows and theirs are
identical, and relevance is refreshed from the corrected V1 report-level CSV,
as their script does. Their text-embedding-3-large/-small predictions are in
that file and are re-scored here as the published baselines.

Our systems rank the same paragraphs: BM25, bge-base dense, hybrid RRF, and the
docqa pipeline (RRF top-40 -> bge-reranker-v2-m3). Only the question is used
as the query (the paper's "question" setting), with no labelled examples.

python -m evaluation.climretrieve [--device cuda]
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import torch
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from docqa.common import load_config, read_json, resolve, setup_logging, write_json
from docqa.retrieve import bm25_tokens

LOGGER = logging.getLogger("climretrieve")
REPO = resolve("data/external/ClimRetrieve")
KS = (5, 10, 15)
THRESHOLDS = (1, 2, 3)
PUBLISHED_COL = "question__question_with_IR_150len"   # their "question" query setting


def load_frame() -> pd.DataFrame:
    """Paper's scoring rows (from the k=5 result file) with refreshed relevance and their predictions per k."""
    v1 = pd.read_csv(REPO / "Report-Level Dataset/ClimRetrieve_ReportLevel_V1.csv", index_col=0)
    keys = ["paragraph", "report", "question"]
    frame = None
    for emb in ("text-embedding-3-large", "text-embedding-3-small"):
        for k in KS:
            t = pd.read_csv(REPO / f"Experiments/Embedding_Search_Results/{emb}__{k}.csv", index_col=0)
            t["report"] = t["report"].str.replace("./Reports/", "", regex=False).str.replace("./", "", regex=False)
            # their analyse_results.py merge, unchanged (a left merge; duplicate keys expand rows identically per file)
            t = t.merge(v1[keys + ["relevance"]], on=keys, how="left", suffixes=("", "_new"))
            t["relevance"] = t["relevance_new"].fillna(t["relevance"])
            t = t[keys + ["relevance", PUBLISHED_COL]].rename(columns={PUBLISHED_COL: f"{emb}@{k}"})
            t["dup"] = t.groupby(keys).cumcount()        # pairs duplicate rows one-to-one across files
            if frame is None:
                frame = t
            else:
                n = len(frame)
                frame = frame.merge(t.drop(columns="relevance"), on=keys + ["dup"], how="left")
                assert len(frame) == n and frame[f"{emb}@{k}"].notna().all()
    frame["paragraph"] = frame["paragraph"].fillna("").astype(str)   # a few paragraphs are empty (NaN) in the release
    return frame.drop(columns="dup").reset_index(drop=True)


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking):
            fused[i] = fused.get(i, 0.0) + 1.0 / (k + rank + 1)
    return sorted(fused, key=fused.get, reverse=True)


def rank_all(frame: pd.DataFrame, cfg: dict, device: str) -> dict[str, dict[tuple[str, str], list[str]]]:
    """For each system, (report, question) -> paragraphs best first."""
    rc = cfg["retrieval"]
    # load straight into fp16 on GPU: the fp32 copy of the reranker does not fit next to the Ollama reader
    kwargs = {"model_kwargs": {"torch_dtype": torch.float16}} if device == "cuda" else {}
    embedder = SentenceTransformer(rc["embed_model"], device=device, **kwargs)
    reranker = CrossEncoder(rc["reranker"], device=device, **kwargs)
    out: dict[str, dict] = {s: {} for s in ("bm25", "dense", "hybrid", "hybrid+rerank")}
    cache_path = resolve("data/cache/climretrieve_rankings.json")
    cache = read_json(cache_path) if cache_path.exists() else {}   # report -> system -> question -> ranking
    for report, rows in frame.groupby("report"):
        if report in cache and set(cache[report]["dense"]) == set(rows["question"].unique()):
            for name in out:
                for question, ranking in cache[report][name].items():
                    out[name][(report, question)] = ranking
            continue
        paragraphs = list(dict.fromkeys(rows["paragraph"]))
        bm25 = BM25Okapi([bm25_tokens(p) for p in paragraphs])
        vectors = embedder.encode(paragraphs, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
        for question in rows["question"].unique():
            sparse = bm25.get_scores(bm25_tokens(question))
            sparse_rank = [int(j) for j in np.argsort(-sparse) if sparse[j] > 0]
            q = embedder.encode(rc["query_instruction"] + question, normalize_embeddings=True)
            dense_rank = [int(j) for j in np.argsort(-(vectors @ q))]
            fused = rrf([sparse_rank[: rc["bm25_k"]], dense_rank[: rc["dense_k"]]], rc["rrf_k"])
            fused += [j for j in dense_rank if j not in set(fused)]          # complete the ranking
            head = fused[: rc["rerank_candidates"]]
            scores = reranker.predict([(question, paragraphs[j]) for j in head],
                                      batch_size=8, show_progress_bar=False)
            reranked = [head[j] for j in np.argsort(-np.asarray(scores))] + fused[len(head):]
            key = (report, question)
            for name, ranking in (("bm25", sparse_rank + [j for j in dense_rank if j not in set(sparse_rank)]),
                                  ("dense", dense_rank), ("hybrid", fused), ("hybrid+rerank", reranked)):
                out[name][key] = [paragraphs[j] for j in ranking]
        cache[report] = {name: {q: out[name][(report, q)] for q in rows["question"].unique()} for name in out}
        write_json(cache_path, cache)
        LOGGER.info("ranked %s (%d paragraphs, %d questions)", report, len(paragraphs), rows["question"].nunique())
    return out


def add_predictions(frame: pd.DataFrame, rankings: dict) -> list[str]:
    cols = []
    for name, by_key in rankings.items():
        for k in KS:
            col = f"{name}@{k}"
            top = {key: set(r[:k]) for key, r in by_key.items()}
            frame[col] = [int(p in top[(r, q)]) for p, r, q in zip(frame["paragraph"], frame["report"], frame["question"])]
            cols.append(col)
    return cols


def prf(gold: np.ndarray, pred: np.ndarray) -> tuple[float, float, float]:
    tp = float((gold & pred).sum())
    p = tp / pred.sum() if pred.sum() else 0.0
    r = tp / gold.sum() if gold.sum() else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def score(frame: pd.DataFrame, systems: list[str], samples: int, seed: int = 0) -> dict:
    """Pooled P/R/F1 per system, k and threshold, plus a bootstrap CI over (report, question) pairs."""
    keys = list(frame.groupby(["report", "question"]).groups.items())
    rng = np.random.default_rng(seed)
    boot = [rng.integers(0, len(keys), len(keys)) for _ in range(samples)]
    results = {}
    for t in THRESHOLDS:
        gold_all = (frame["relevance"].astype(float) >= t).to_numpy()
        # per-pair counts make the bootstrap cheap: tp, predicted, gold per pair
        for system in systems:
            row = {}
            f1s = []
            for k in KS:
                pred_all = frame[f"{system}@{k}"].fillna(0).astype(int).to_numpy().astype(bool)
                p, r, f = prf(gold_all, pred_all)
                counts = np.array([[(gold_all[idx] & pred_all[idx]).sum(), pred_all[idx].sum(), gold_all[idx].sum()]
                                   for _, idx in ((k_, frame.index.get_indexer(ix)) for k_, ix in keys)], dtype=float)
                bf = []
                for b in boot:
                    tp, npred, ngold = counts[b].sum(axis=0)
                    bp, br = tp / npred if npred else 0.0, tp / ngold if ngold else 0.0
                    bf.append(2 * bp * br / (bp + br) if bp + br else 0.0)
                row[k] = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
                          "f1_ci": [round(float(np.percentile(bf, 2.5)), 4), round(float(np.percentile(bf, 97.5)), 4)]}
                f1s.append(f)
            row["f1_mean_over_k"] = round(float(np.mean(f1s)), 4)
            results.setdefault(f"threshold_{t}", {})[system] = row
    return results


def paired(frame: pd.DataFrame, a: str, b: str, samples: int, threshold: int = 2, seed: int = 0) -> dict:
    """Bootstrap CI of F1(a) - F1(b), mean over k, resampling (report, question) pairs."""
    keys = [frame.index.get_indexer(ix) for ix in frame.groupby(["report", "question"]).groups.values()]
    gold = (frame["relevance"].astype(float) >= threshold).to_numpy()
    def counts(system: str, k: int) -> np.ndarray:
        pred = frame[f"{system}@{k}"].fillna(0).astype(int).to_numpy().astype(bool)
        return np.array([[(gold[i] & pred[i]).sum(), pred[i].sum(), gold[i].sum()] for i in keys], dtype=float)
    ca = {k: counts(a, k) for k in KS}
    cb = {k: counts(b, k) for k in KS}
    def f1(c: np.ndarray) -> float:
        tp, npred, ngold = c.sum(axis=0)
        p, r = (tp / npred if npred else 0.0), (tp / ngold if ngold else 0.0)
        return 2 * p * r / (p + r) if p + r else 0.0
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(samples):
        idx = rng.integers(0, len(keys), len(keys))
        diffs.append(np.mean([f1(ca[k][idx]) - f1(cb[k][idx]) for k in KS]))
    point = float(np.mean([f1(ca[k]) - f1(cb[k]) for k in KS]))
    return {"a": a, "b": b, "threshold": threshold, "diff_f1_mean_over_k": round(point, 4),
            "ci": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="conf/docqa_replace.yaml")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--out", default="results/climretrieve")
    args = parser.parse_args()
    setup_logging()
    cfg = load_config(args.config)
    frame = load_frame()
    LOGGER.info("frame: %d rows, %d reports, %d questions, %d (report, question) pairs, %d relevant (>=2)",
                len(frame), frame.report.nunique(), frame.question.nunique(),
                frame.groupby(["report", "question"]).ngroups, int((frame.relevance >= 2).sum()))
    rankings = rank_all(frame, cfg, args.device)
    add_predictions(frame, rankings)
    systems = ["text-embedding-3-large", "text-embedding-3-small", "bm25", "dense", "hybrid", "hybrid+rerank"]
    results = {"protocol": "ClimRetrieve analyse_results.py: pooled binary P/R/F1 over (report, question, paragraph) "
                           "rows; top-k paragraphs predicted relevant; query = question only",
               "scores": score(frame, systems, args.samples),
               "paired": [paired(frame, s, "text-embedding-3-large", args.samples)
                          for s in ("bm25", "dense", "hybrid", "hybrid+rerank")]}
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "summary.json", results)
    write_json(out / "rankings.json", {s: {f"{r} || {q}": ranks[:15] for (r, q), ranks in by.items()}
                                       for s, by in rankings.items()})

    print(f"\nClimRetrieve, relevance >= 2 (paper's main setting); F1 with 95% bootstrap CI over "
          f"{frame.groupby(['report', 'question']).ngroups} (report, question) pairs")
    print(f"{'system':24s}" + "".join(f"{'P@'+str(k):>8s}{'R@'+str(k):>8s}{'F1@'+str(k):>8s}" for k in KS)
          + f"{'F1 mean':>9s}")
    for s in systems:
        row = results["scores"]["threshold_2"][s]
        print(f"{s:24s}" + "".join(f"{row[k]['precision']:8.3f}{row[k]['recall']:8.3f}{row[k]['f1']:8.3f}" for k in KS)
              + f"{row['f1_mean_over_k']:9.3f}")
    for t in (1, 3):
        print(f"threshold {t}: " + ", ".join(f"{s} {results['scores'][f'threshold_{t}'][s]['f1_mean_over_k']:.3f}"
                                            for s in systems))
    for p in results["paired"]:
        print(f"paired F1 (mean over k) {p['a']} - {p['b']}: {p['diff_f1_mean_over_k']:+.3f} CI {p['ci']}")


if __name__ == "__main__":
    main()
