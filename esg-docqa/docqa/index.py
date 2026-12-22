"""Embed every contextual passage for dense retrieval.

Writes one matrix per dense model in the config (float16, L2-normalised, same
order as passages.json), e.g. data/index/embeddings.npy for bge-base. BM25 needs
no build step: it is fitted per report at load time.

python -m docqa.index [--config conf/docqa_rrf.yaml] [--only qwen3-0.6b]
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
from sentence_transformers import SentenceTransformer

from docqa.common import load_config, read_json, resolve, setup_logging

LOGGER = logging.getLogger("index")


def passage_input(passage: dict) -> str:
    """What gets embedded and BM25-indexed: the context prefix plus the passage."""
    return f"{passage['context']}\n{passage['text']}"


def build(config: dict, only: str | None = None) -> None:
    from docqa.retrieve import dense_models   # local import: retrieve imports passage_input from here
    index_dir = resolve(config["paths"]["index_dir"])
    passages = read_json(index_dir / "passages.json")
    for spec in dense_models(config["retrieval"]):
        if only and spec["name"] != only:
            continue
        model = SentenceTransformer(spec["model"], device="cuda")
        model.max_seq_length = min(model.max_seq_length or 512, 512)   # passages are ~1000 characters
        LOGGER.info("Embedding %d passages with %s", len(passages), spec["model"])
        vectors = model.encode([passage_input(p) for p in passages], batch_size=32, normalize_embeddings=True,
                               show_progress_bar=True, convert_to_numpy=True)
        np.save(index_dir / spec["file"], vectors.astype(np.float16))
        LOGGER.info("Saved %s to %s", vectors.shape, spec["file"])
        del model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="conf/docqa.yaml")
    parser.add_argument("--only", help="embed only this dense model (by name)")
    args = parser.parse_args()
    setup_logging()
    build(load_config(args.config), args.only)


if __name__ == "__main__":
    main()
