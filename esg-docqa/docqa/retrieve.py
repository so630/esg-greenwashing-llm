"""Hybrid retrieval of evidence pages from one report.

For a question about a given report:
  1. BM25 (sparse) and bge (dense) each rank the report's passages;
  2. the two rankings are fused with reciprocal rank fusion (RRF);
  3. a cross-encoder (bge-reranker-v2-m3) rescores the top fused passages;
  4. each page is scored by its best passage, the top pages are kept and
     returned in page order (order-preserving context, as in OP-RAG/DOS-RAG),
     as full cleaned page text.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from docqa.common import read_json, resolve
from docqa.index import passage_input

LOGGER = logging.getLogger("retrieve")

STOPWORDS = set("""a an and are as at be been by can could did do does for from had has have how i if in into is it its
of on or our over the their them there these they this to under was we were what when where which while who whom why
will with within would you your company organization organisation report reporting year disclose provide details
describe please any""".split())


def bm25_tokens(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+(?:[.,][0-9]+)*", text.lower())
    return [t for t in tokens if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]


@dataclass
class Retrieval:
    report: str
    pages: list[dict]                            # selected pages, in page order: {page, heading, text, score}
    page_ranking: list[tuple[str, float]]        # every scored page, best first
    passages: list[dict] = field(default_factory=list)  # reranked passages, best first

    def to_json(self) -> dict:
        return {"report": self.report, "pages": self.pages, "page_ranking": self.page_ranking,
                "passages": self.passages}


def dense_models(cfg: dict) -> list[dict]:
    """Dense retrievers from the config: `dense_models` list, or the single legacy `embed_model`."""
    if cfg.get("dense_models"):
        return cfg["dense_models"]
    return [{"name": "bge", "model": cfg["embed_model"], "query_instruction": cfg["query_instruction"],
             "file": "embeddings.npy"}]


def rrf_scores(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking):
            fused[i] = fused.get(i, 0.0) + 1.0 / (k + rank + 1)
    return fused


class Retriever:
    """fusion = "replace": the reranker reorders the fused candidates (original docqa).
    fusion = "rrf": the reranker's order is one more list in reciprocal rank fusion
    (best on ClimRetrieve, docs/climretrieve.md)."""

    def __init__(self, config: dict, device: str = "cuda"):
        self.cfg = config["retrieval"]
        self.fusion = self.cfg.get("fusion", "replace")
        index_dir = resolve(config["paths"]["index_dir"])
        self.pages = read_json(index_dir / "pages.json")
        self.passages = read_json(index_dir / "passages.json")
        self.by_report: dict[str, list[int]] = {}
        for i, p in enumerate(self.passages):
            self.by_report.setdefault(p["report"], []).append(i)
        self._bm25: dict[str, BM25Okapi] = {}
        fp16 = {"model_kwargs": {"torch_dtype": torch.float16}} if device == "cuda" else {}
        self.dense = []
        for spec in dense_models(self.cfg):
            model = SentenceTransformer(spec["model"], device=device)   # fp32: keeps the original path exact
            vectors = np.load(index_dir / spec["file"]).astype(np.float32)
            self.dense.append((spec, model, vectors))
        self.reranker = CrossEncoder(self.cfg["reranker"], device=device, **fp16)

    def _bm25_for(self, report: str) -> BM25Okapi:
        if report not in self._bm25:
            self._bm25[report] = BM25Okapi([bm25_tokens(passage_input(self.passages[i]))
                                            for i in self.by_report[report]])
        return self._bm25[report]

    def retrieve(self, report: str, question: str, top_pages: int | None = None) -> Retrieval:
        top_pages = top_pages or self.cfg["top_pages"]
        ids = self.by_report.get(report, [])
        if not ids or self.pages[report]["empty"]:
            return Retrieval(report, [], [])

        # 1. sparse and dense rankings over this report's passages
        sparse = self._bm25_for(report).get_scores(bm25_tokens(question))
        sparse_rank = [ids[j] for j in np.argsort(-sparse)[: self.cfg["bm25_k"]] if sparse[j] > 0]
        dense_ranks = []
        for spec, model, vectors in self.dense:
            query = model.encode(spec["query_instruction"] + question, normalize_embeddings=True)
            dense = vectors[ids] @ query
            dense_ranks.append([ids[j] for j in np.argsort(-dense)[: self.cfg["dense_k"]]])

        # 2. reciprocal rank fusion
        fused = rrf_scores([sparse_rank, *dense_ranks], self.cfg["rrf_k"])
        candidates = sorted(fused, key=fused.get, reverse=True)[: self.cfg["rerank_candidates"]]

        # 3. cross-encoder rerank of the fused candidates
        scores = self.reranker.predict([(question, passage_input(self.passages[i])) for i in candidates],
                                       batch_size=self.cfg["rerank_batch_size"], show_progress_bar=False)
        reranked = sorted(zip(candidates, map(float, scores)), key=lambda x: x[1], reverse=True)
        if self.fusion == "rrf":  # the reranker votes instead of deciding
            final = rrf_scores([sparse_rank, *dense_ranks, [i for i, _ in reranked]], self.cfg["rrf_k"])
            reranked = sorted(final.items(), key=lambda x: x[1], reverse=True)

        # 4. page score = best passage score; keep top pages in page order
        page_score: dict[str, float] = {}
        for i, score in reranked:
            page = self.passages[i]["page"]
            page_score[page] = max(page_score.get(page, -1e9), score)
        ranking = sorted(page_score.items(), key=lambda x: x[1], reverse=True)
        chosen = sorted((p for p, _ in ranking[:top_pages]), key=int)
        report_pages = self.pages[report]["pages"]
        pages = [{"page": p, "heading": report_pages[p]["heading"], "text": report_pages[p]["text"],
                  "score": round(page_score[p], 6)} for p in chosen]
        passages = [{"page": self.passages[i]["page"], "score": round(s, 6), "text": self.passages[i]["text"]}
                    for i, s in reranked[:10]]
        return Retrieval(report, pages, [(p, round(s, 6)) for p, s in ranking], passages)
