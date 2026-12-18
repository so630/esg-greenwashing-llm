"""
Evaluate the ESG RAG pipeline sequentially across multiple Ollama models.

Usage:
python -m testing.evaluate \
    --dataset data/reports.json \
    --config conf/rag.yaml \
    --sample-ratio 0.05
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import random
import re
import string
import subprocess
import time
from collections import Counter
from pathlib import Path

import ollama
import torch
import yaml
from bert_score import score as bert_score

from rag.qa import ESGQA


# --------------------------------------------------
# Models
# --------------------------------------------------

MODELS = [
    "mistral:7b",
    "llama3.1:8b",
    "qwen3:8b",
    "gemma3:12b",
    "qwen3:14b",
    "deepseek-r1:14b",
]


# --------------------------------------------------
# Answer extraction
# --------------------------------------------------

def extract_answer(text: str) -> str:
    """
    Extract the answer portion.

    If a Reason section exists, return everything before it.
    Otherwise return the full response.
    """

    match = re.search(
        r"^(.*?)\n\s*Reason\s*:",
        text.strip(),
        flags=re.DOTALL | re.IGNORECASE,
    )

    if match:
        return match.group(1).strip()

    return text.strip()


def extract_reason(text: str) -> str:
    """Extract the Reason section if present."""

    match = re.search(
        r"Reason\s*:\s*(.*)",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )

    if match:
        return match.group(1).strip()

    return ""


# --------------------------------------------------
# Normalization
# --------------------------------------------------

def normalize(text: str) -> str:

    text = extract_answer(text)

    text = text.lower()

    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    text = re.sub(r"\s+", " ", text).strip()

    if text.startswith("not provided"):
        return "not provided"

    return text.strip()


# --------------------------------------------------
# Metrics
# --------------------------------------------------

def exact_match(pred: str, gold: str) -> bool:
    return normalize(pred) == normalize(gold)


def token_f1(pred: str, gold: str) -> float:

    pred_tokens = normalize(pred).split()
    gold_tokens = normalize(gold).split()

    common = Counter(pred_tokens) & Counter(gold_tokens)

    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)

    return 2 * precision * recall / (precision + recall)


# --------------------------------------------------
# Ollama management
# --------------------------------------------------

def unload_ollama_model(model: str, logger: logging.Logger) -> None:
    """
    Explicitly unload an Ollama model from memory.

    keep_alive=0 tells Ollama not to keep the runner alive.
    """

    logger.info("Unloading Ollama model: %s", model)

    try:
        ollama.generate(
            model=model,
            prompt="",
            keep_alive=0,
        )

        logger.info("Ollama model unloaded: %s", model)

    except Exception:
        logger.exception(
            "Failed to unload Ollama model: %s",
            model,
        )

    # Give Python a chance to release references.
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    time.sleep(2)


def configure_model(
    config_path: str | Path,
    model_name: str,
    temp_config_path: Path,
) -> None:
    """
    Create a temporary config identical to the original config,
    except for the selected Ollama model.
    """

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    config["llm"]["model"] = model_name

    with open(temp_config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(
            config,
            f,
            sort_keys=False,
        )


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        help="reports.json",
    )

    parser.add_argument(
        "--config",
        default="conf/rag.yaml",
    )

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    parser.add_argument(
        "--sample-ratio",
        type=float,
        default=1.0,
        help="Fraction of dataset to evaluate (0.05 = 5%%).",
    )

    args = parser.parse_args()

    if not 0 < args.sample_ratio <= 1:
        raise ValueError(
            "--sample-ratio must be between 0 and 1."
        )

    # --------------------------------------------------
    # Dataset
    # --------------------------------------------------

    dataset = json.loads(
        Path(args.dataset).read_text(
            encoding="utf-8"
        )
    )

    samples = list(dataset.items())

    if args.sample_ratio < 1.0:

        random.seed(42)

        sample_size = max(
            1,
            int(len(samples) * args.sample_ratio),
        )

        samples = random.sample(
            samples,
            sample_size,
        )

    total = len(samples)

    # --------------------------------------------------
    # Temporary config
    # --------------------------------------------------

    temp_config = Path(args.config).with_suffix(
        ".evaluation.tmp.yaml"
    )

    # --------------------------------------------------
    # Run models sequentially
    # --------------------------------------------------

    for model_index, model_name in enumerate(
        MODELS,
        start=1,
    ):

        safe_model_name = re.sub(
            r"[^A-Za-z0-9_.-]+",
            "_",
            model_name,
        )

        # Each model gets its own directory:
        # results/<model>/
        #   log
        #   results_per_example.json
        #   aggregated_results.json
        model_dir = results_dir / safe_model_name
        model_dir.mkdir(parents=True, exist_ok=True)

        per_example_path = model_dir / "results_per_example.json"
        aggregated_path = model_dir / "aggregated_results.json"
        log_path = model_dir / "log"

        # --------------------------------------------------
        # Logger
        # --------------------------------------------------

        logger = logging.getLogger(
            f"evaluation_{safe_model_name}"
        )

        logger.setLevel(logging.INFO)

        # Remove previous handlers if any.
        logger.handlers.clear()

        formatter = logging.Formatter(
            "%(message)s"
        )

        file_handler = logging.FileHandler(
            log_path,
            mode="w",
        )

        stream_handler = logging.StreamHandler()

        file_handler.setFormatter(formatter)
        stream_handler.setFormatter(formatter)

        logger.addHandler(file_handler)
        logger.addHandler(stream_handler)

        logger.info("")
        logger.info("=" * 80)
        logger.info(
            "MODEL %d/%d: %s",
            model_index,
            len(MODELS),
            model_name,
        )
        logger.info("=" * 80)
        logger.info(
            "Examples: %d",
            total,
        )

        # --------------------------------------------------
        # Configure model
        # --------------------------------------------------

        try:

            configure_model(
                args.config,
                model_name,
                temp_config,
            )

            logger.info(
                "Creating ESGQA with model: %s",
                model_name,
            )

            qa = ESGQA.from_config(
                str(temp_config)
            )

        except Exception as e:

            logger.exception(
                "Failed to initialize model %s",
                model_name,
            )

            continue

        # --------------------------------------------------
        # Evaluation state
        # --------------------------------------------------

        results = []

        all_predictions = []
        all_golds = []

        em_total = 0
        f1_total = 0.0

        successful_examples = 0
        failed_examples = 0

        overall_start = time.perf_counter()

        # --------------------------------------------------
        # Evaluate examples
        # --------------------------------------------------

        for i, (sample_id, sample) in enumerate(
            samples,
            start=1,
        ):

            question = sample["Question"]
            gold = sample["Correct Answer"]

            match = re.match(
                r"^\d+_(.+?)\s+(\d{4})$",
                sample_id,
            )

            company = None
            year = None

            if match:

                company = match.group(1)
                year = int(match.group(2))

            elapsed = (
                time.perf_counter()
                - overall_start
            )

            avg_time = elapsed / i

            remaining = (
                avg_time
                * (total - i)
            )

            logger.info(
                "Progress: %d/%d | %.1f%% | ETA %.1f min",
                i,
                total,
                100 * i / total,
                remaining / 60,
            )

            logger.info(
                "-" * 80
            )

            logger.info(
                "[%d/%d] %s",
                i,
                total,
                sample_id,
            )

            logger.info(
                "Question: %s",
                question,
            )

            start = time.perf_counter()

            skipped = False
            error_message = None

            try:

                raw_prediction = qa.answer(
                    question,
                    company=company,
                    year=year,
                ).answer

                latency = (
                    time.perf_counter()
                    - start
                )

                prediction = extract_answer(
                    raw_prediction
                )

                reason = extract_reason(
                    raw_prediction
                )

                em = exact_match(
                    prediction,
                    gold,
                )

                f1 = token_f1(
                    prediction,
                    gold,
                )

                all_predictions.append(
                    prediction
                )

                all_golds.append(
                    gold
                )

                em_total += int(em)
                f1_total += f1

                successful_examples += 1

            except Exception as e:

                latency = (
                    time.perf_counter()
                    - start
                )

                skipped = True

                error_message = (
                    f"{type(e).__name__}: {e}"
                )

                logger.exception(
                    "Pipeline failed for example %s",
                    sample_id,
                )

                prediction = "not provided"

                reason = (
                    f"MODEL ERROR: "
                    f"{error_message}"
                )

                em = False
                f1 = 0.0

                failed_examples += 1

            # --------------------------------------------------
            # Logging
            # --------------------------------------------------

            logger.info("Gold:")
            logger.info(gold)

            logger.info("Prediction:")
            logger.info(prediction)

            logger.info("Reason:")
            logger.info(reason)

            logger.info(
                "Latency: %.2fs | EM=%s | F1=%.3f | skipped=%s",
                latency,
                em,
                f1,
                skipped,
            )

            # --------------------------------------------------
            # Save result
            # --------------------------------------------------

            results.append(
                {
                    "id": sample_id,
                    "question": question,
                    "gold": gold,
                    "prediction": prediction,
                    "reason": reason,
                    "normalized_gold": normalize(gold),
                    "normalized_prediction": normalize(
                        prediction
                    ),
                    "exact_match": em,
                    "f1": round(f1, 4),
                    "latency_seconds": round(
                        latency,
                        2,
                    ),
                    "skipped": skipped,
                    "error": error_message,
                }
            )

        # --------------------------------------------------
        # Unload Ollama BEFORE BERTScore
        # --------------------------------------------------

        logger.info("")
        logger.info(
            "Finished generation for %s",
            model_name,
        )

        logger.info(
            "Successful examples: %d/%d",
            successful_examples,
            total,
        )

        logger.info(
            "Failed examples: %d/%d",
            failed_examples,
            total,
        )

        # Explicitly remove QA object.
        del qa

        gc.collect()

        unload_ollama_model(
            model_name,
            logger,
        )

        # --------------------------------------------------
        # BERTScore
        # --------------------------------------------------

        average_bertscore = None

        if all_predictions:

            logger.info("")
            logger.info(
                "Computing BERTScore for %s...",
                model_name,
            )

            device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

            logger.info(
                "BERTScore device: %s",
                device,
            )

            try:

                _, _, bert_f1 = bert_score(
                    all_predictions,
                    all_golds,
                    model_type=(
                        "microsoft/"
                        "deberta-xlarge-mnli"
                    ),
                    lang="en",
                    batch_size=8,
                    device=device,
                    verbose=True,
                )

                average_bertscore = (
                    bert_f1.mean().item()
                )

                # Only successful examples were added
                # to these lists, so assign scores to
                # successful result entries.
                score_index = 0

                for result in results:

                    if not result["skipped"]:

                        result[
                            "bertscore_f1"
                        ] = round(
                            bert_f1[
                                score_index
                            ].item(),
                            4,
                        )

                        score_index += 1

                    else:

                        result[
                            "bertscore_f1"
                        ] = None

            except Exception as e:

                logger.exception(
                    "BERTScore failed for %s",
                    model_name,
                )

                for result in results:
                    result[
                        "bertscore_f1"
                    ] = None

        else:

            logger.warning(
                "No successful predictions; "
                "skipping BERTScore."
            )

            for result in results:
                result[
                    "bertscore_f1"
                ] = None

        # --------------------------------------------------
        # Save this model immediately
        # --------------------------------------------------

        # Save per-example results separately.
        per_example_path.write_text(
            json.dumps(
                results,
                indent=2,
            ),
            encoding="utf-8",
        )

        # Save aggregate metrics separately.
        aggregated_results = {
            "model": model_name,
            "examples": total,
            "successful": successful_examples,
            "failed": failed_examples,
            "metrics": {
                "exact_match": round(
                    100 * em_total / total,
                    2,
                ),
                "average_f1": round(
                    100 * f1_total / total,
                    2,
                ),
                "average_bertscore": (
                    round(
                        100 * average_bertscore,
                        2,
                    )
                    if average_bertscore is not None
                    else None
                ),
            },
        }

        aggregated_path.write_text(
            json.dumps(
                aggregated_results,
                indent=2,
            ),
            encoding="utf-8",
        )

        # --------------------------------------------------
        # Final model results
        # --------------------------------------------------

        logger.info("")
        logger.info("=" * 80)
        logger.info(
            "FINAL RESULTS — %s",
            model_name,
        )
        logger.info("=" * 80)

        logger.info(
            "Examples              : %d",
            total,
        )

        logger.info(
            "Successful            : %d",
            successful_examples,
        )

        logger.info(
            "Failed/Skipped        : %d",
            failed_examples,
        )

        logger.info(
            "Exact Match           : %.2f%%",
            100 * em_total / total,
        )

        logger.info(
            "Average F1            : %.2f%%",
            100 * f1_total / total,
        )

        if average_bertscore is not None:

            logger.info(
                "Average BERTScore     : %.2f%%",
                100 * average_bertscore,
            )

        else:

            logger.info(
                "Average BERTScore     : N/A"
            )

        logger.info(
            "Per-example results   : %s",
            per_example_path,
        )

        logger.info(
            "Aggregated results    : %s",
            aggregated_path,
        )

        logger.info(
            "Log saved             : %s",
            log_path,
        )

        # --------------------------------------------------
        # Free BERTScore memory
        # --------------------------------------------------

        logger.info(
            "Cleaning up memory before next model..."
        )

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        time.sleep(3)

    # --------------------------------------------------
    # Cleanup
    # --------------------------------------------------

    if temp_config.exists():

        try:
            temp_config.unlink()
        except Exception:
            pass

    print("")
    print("=" * 80)
    print("ALL MODELS COMPLETE")
    print("=" * 80)

    for model_name in MODELS:

        safe_model_name = re.sub(
            r"[^A-Za-z0-9_.-]+",
            "_",
            model_name,
        )

        print(
            f"{model_name:25s} -> "
            f"results/{safe_model_name}/"
        )


if __name__ == "__main__":
    main()