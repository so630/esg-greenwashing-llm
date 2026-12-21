"""Embed every contextual passage for dense retrieval.

Writes data/index/embeddings.npy (float16, L2-normalised, same order as
passages.json). BM25 needs no build step: it is fitted per report at load time.

python -m docqa.index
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


def build(config: dict) -> None:
    index_dir = resolve(config["paths"]["index_dir"])
    passages = read_json(index_dir / "passages.json")
    model = SentenceTransformer(config["retrieval"]["embed_model"], device="cuda")
    LOGGER.info("Embedding %d passages with %s", len(passages), config["retrieval"]["embed_model"])
    vectors = model.encode([passage_input(p) for p in passages], batch_size=64, normalize_embeddings=True,
                           show_progress_bar=True, convert_to_numpy=True)
    np.save(index_dir / "embeddings.npy", vectors.astype(np.float16))
    LOGGER.info("Saved %s embeddings", vectors.shape)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="conf/docqa.yaml")
    args = parser.parse_args()
    setup_logging()
    build(load_config(args.config))


if __name__ == "__main__":
    main()
