"""
Build Retrieval-Aware SFT dataset directly from ESG-Bench QA corpus.

Input:
reports.json

Output:
retrieval_sft.json
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

from rag.retriever import ReportRetriever
from rag.utils import load_yaml, read_json, write_json, configure_logging

LOGGER = logging.getLogger(__name__)


SYSTEM_PROMPT = (
    "You are an ESG analyst.\n\n"
    "Use ONLY the retrieved evidence below.\n"
    "If the answer is not contained in the evidence, answer exactly:\n"
    "not provided."
)


def build_prompt(question: str, context: str):
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Retrieved Context:\n"
        f"{context}\n\n"
        f"Question:\n"
        f"{question}"
    )


def format_chunk(doc):
    meta = doc.metadata

    header = (
        f"[Company={meta.get('company')} | "
        f"Report={meta.get('report_id')} | "
        f"Page={meta.get('page')} | "
        f"Chunk={meta.get('chunk_id')}]\n"
    )

    return header + doc.page_content


def build_dataset(config_path):

    config = load_yaml(config_path)

    dataset_cfg = config["retrieval_sft_dataset"]

    config_path = Path(config_path).resolve()

    input_path = (
        config_path.parent / dataset_cfg["input_path"]
    ).resolve()

    output_path = (
        config_path.parent / dataset_cfg["output_path"]
    ).resolve()

    retriever = ReportRetriever.from_config(config_path)

    corpus = read_json(input_path)

    output = []

    total = len(corpus)

    for idx, (sample_id, sample) in enumerate(corpus.items(), 1):

        question = sample["Question"]
        answer = sample["Correct Answer"]

        #############################
        # Extract company/year from sample ID
        # Same format used by the evaluation pipeline:
        #   "0_Apple 2021" -> company="Apple", year=2021
        #############################

        match = re.match(
            r"^\d+_(.+?)\s+(\d{4})$",
            str(sample_id),
        )

        company = None
        year = None

        if match:
            company = match.group(1)
            year = int(match.group(2))
        else:
            raise ValueError(
                f"Could not extract company/year from sample ID: {sample_id}"
            )

        #############################
        # retrieve evidence using the
        # known company/year filter
        #############################

        retrieved = retriever.retrieve(
            question,
            company=company,
            year=year,
        )

        docs = retrieved

        context = "\n\n".join(format_chunk(d) for d in docs)

        #############################
        # metadata
        #############################

        if len(docs):
            report_ids = {
                str(d.metadata.get("report_id"))
                for d in docs
                if d.metadata.get("report_id") is not None
            }
            report_id = next(iter(report_ids), "unknown")
        else:
            report_id = "unknown"

        #############################

        record = {

            "prompt": build_prompt(question, context),

            "completion": answer,

            "company": company,

            "report_id": report_id,

            "retrieved_context": context,

            "retrieved_chunk_ids": [

                d.metadata.get("chunk_id")

                for d in docs

            ]

        }

        output.append(record)

        if idx % 50 == 0:

            LOGGER.info("%d / %d complete", idx, total)

    write_json(output_path, output)

    LOGGER.info("Saved %d examples.", len(output))


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="conf/rag.yaml"
    )

    args = parser.parse_args()

    configure_logging("INFO")

    build_dataset(args.config)


if __name__ == "__main__":
    main()