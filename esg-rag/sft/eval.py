"""Generation-based Exact Match / F1 evaluation for the fine-tuned ESG QA model.

Regenerates the SAME held-out eval split used during training (same seed and
eval_split fraction from sft.yaml, applied to the same underlying dataset
order) so this script never accidentally scores the model on data it was
trained on. For each held-out example, the model generates an answer from
the system+user turns, which is compared against the gold answer (the last
assistant turn) using SQuAD-style normalized Exact Match and token-level F1.

Usage:
    python sft/eval.py --config conf/sft.yaml
    python sft/eval.py --config conf/sft.yaml --limit 10   # quick sanity check
    python sft/eval.py --config conf/sft.yaml --max_new_tokens 256
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import string
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import yaml
from datasets import load_dataset
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer, BitsAndBytesConfig
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
LOGGER = logging.getLogger("SFT-Eval")


# --------------------------------------------------------------------------
# SQuAD-style normalization and scoring
# (same normalization scheme used by SQuAD / most QA benchmarks, including
# the "String F1" metric reported in the ESGBench workshop paper)
# --------------------------------------------------------------------------

def normalize_answer(text: str) -> str:
    def remove_articles(s: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", s)

    def white_space_fix(s: str) -> str:
        return " ".join(s.split())

    def remove_punc(s: str) -> str:
        return "".join(ch for ch in s if ch not in set(string.punctuation))

    def lower(s: str) -> str:
        return s.lower()

    return white_space_fix(remove_articles(remove_punc(lower(text))))


def exact_match_score(pred: str, gold: str) -> int:
    return int(normalize_answer(pred) == normalize_answer(gold))


def f1_score(pred: str, gold: str) -> float:
    pred_tokens = normalize_answer(pred).split()
    gold_tokens = normalize_answer(gold).split()

    if len(pred_tokens) == 0 or len(gold_tokens) == 0:
        # Both empty -> perfect match; one empty, one not -> zero.
        return float(pred_tokens == gold_tokens)

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def parse_dtype(dtype_str: str) -> torch.dtype:
    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    return mapping.get(dtype_str.lower(), torch.bfloat16)


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="EM/F1 eval for the SFT model")
    parser.add_argument("--config", default="sft.yaml", help="Path to sft.yaml")
    parser.add_argument("--adapter_dir", default=None, help="Override path to the trained LoRA adapter (defaults to `new_model` from the yaml)")
    parser.add_argument("--max_new_tokens", type=int, default=512, help="Max tokens to generate per answer")
    parser.add_argument("--limit", type=int, default=None, help="Only evaluate the first N held-out examples (for a quick sanity check)")
    parser.add_argument("--output", default=None, help="Where to write the JSON results (defaults to <adapter_dir>/eval_f1_em_results.json)")
    args = parser.parse_args()

    config_file = Path(args.config).resolve()
    cfg = load_yaml_config(config_file)

    base_model_id = cfg["base_model"]
    adapter_dir = args.adapter_dir or str((config_file.parent / cfg["new_model"]).resolve())
    train_path = str((config_file.parent / cfg["train_path"]).resolve())
    train_cfg = cfg.get("training", {})
    eval_split = float(train_cfg.get("eval_split", 0.1))

    LOGGER.info("Base Model: %s", base_model_id)
    LOGGER.info("Adapter Dir: %s", adapter_dir)
    LOGGER.info("Dataset Path: %s", train_path)

    # 1. Reconstruct the exact same held-out split used during training.
    # HF's train_test_split is deterministic given (dataset length, seed),
    # so applying it here to the raw (unformatted) dataset yields the same
    # row assignment as sft.py did on the chat-template-formatted version -
    # what matters is the row count and the seed, not the column contents.
    dataset = load_dataset("json", data_files=train_path, split="train")
    if eval_split > 0:
        split_dataset = dataset.train_test_split(test_size=eval_split, seed=42)
        eval_dataset = split_dataset["test"]
    else:
        LOGGER.warning(
            "eval_split=0 in your config - no held-out set was created during "
            "training. Evaluating on the full dataset, which OVERLAPS with "
            "training data and will overstate performance."
        )
        eval_dataset = dataset

    if args.limit is not None:
        eval_dataset = eval_dataset.select(range(min(args.limit, len(eval_dataset))))

    LOGGER.info("Evaluating on %d held-out examples", len(eval_dataset))

    # 2. Load tokenizer - prefer the one saved alongside the adapter (it
    # reflects any pad-token changes made during training), falling back to
    # the base model's tokenizer if that's not there.
    tokenizer_source = adapter_dir if (Path(adapter_dir) / "tokenizer_config.json").exists() else base_model_id
    LOGGER.info("Loading tokenizer from %s...", tokenizer_source)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # required for correct batched/greedy generation

    # 3. Load the quantized base model + LoRA adapter together.
    quant_cfg = cfg.get("quant", {})
    compute_dtype = parse_dtype(quant_cfg.get("bnb_4bit_compute_dtype", "bfloat16"))
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=bool(quant_cfg.get("load_in_4bit", True)),
        bnb_4bit_quant_type=str(quant_cfg.get("bnb_4bit_quant_type", "nf4")),
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=bool(quant_cfg.get("bnb_4bit_use_double_quant", True)),
    )

    try:
        import flash_attn  # noqa: F401
        attn_impl = "flash_attention_2"
    except ImportError:
        attn_impl = "sdpa"

    LOGGER.info("Loading base model + adapter (attn_implementation=%s)...", attn_impl)
    model = AutoPeftModelForCausalLM.from_pretrained(
        adapter_dir,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=compute_dtype,
        attn_implementation=attn_impl,
    )
    model.config.use_cache = True  # re-enable KV cache: we're generating now, not training
    model.eval()

    # 4. Generate an answer for each held-out example and score it.
    per_example_results = []
    em_scores = []
    f1_scores = []

    for example in tqdm(eval_dataset, desc="Evaluating"):
        messages = example["messages"]

        # Gold answer = the last assistant turn. Everything before it is the
        # prompt we feed the model (system + user context/question).
        assistant_indices = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
        if not assistant_indices:
            LOGGER.warning("Skipping an example with no assistant turn.")
            continue
        gold_idx = assistant_indices[-1]
        gold_answer = messages[gold_idx]["content"]
        prompt_messages = messages[:gold_idx]

        prompt_text = tokenizer.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt_text, return_tensors="pt", truncation=False).to(model.device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,  # greedy decoding for reproducibility
                pad_token_id=tokenizer.pad_token_id,
            )

        generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        prediction = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        em = exact_match_score(prediction, gold_answer)
        f1 = f1_score(prediction, gold_answer)
        em_scores.append(em)
        f1_scores.append(f1)

        per_example_results.append({
            "question": next((m["content"] for m in reversed(prompt_messages) if m["role"] == "user"), ""),
            "gold_answer": gold_answer,
            "prediction": prediction,
            "exact_match": em,
            "f1": round(f1, 4),
        })

    # 5. Aggregate and save.
    mean_em = 100.0 * sum(em_scores) / len(em_scores) if em_scores else 0.0
    mean_f1 = 100.0 * sum(f1_scores) / len(f1_scores) if f1_scores else 0.0

    summary = {
        "num_examples": len(em_scores),
        "exact_match": round(mean_em, 2),
        "f1": round(mean_f1, 2),
    }
    LOGGER.info("Results: %s", summary)

    output_path = Path(args.output) if args.output else Path(adapter_dir) / "eval_f1_em_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "per_example": per_example_results}, f, indent=2)
    LOGGER.info("Saved detailed results to %s", output_path)


if __name__ == "__main__":
    main()