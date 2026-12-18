"""SFT training script driven directly by an sft.yaml configuration."""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
from pathlib import Path
from typing import Any

# Must be set before torch touches CUDA. Reduces OOMs caused by memory
# fragmentation rather than genuine lack of memory.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
LOGGER = logging.getLogger("SFT-Trainer")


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
    parser = argparse.ArgumentParser(description="Train SFT model from YAML config")
    parser.add_argument("--config", default="sft.yaml", help="Path to sft.yaml")
    args = parser.parse_args()

    config_file = Path(args.config).resolve()
    cfg = load_yaml_config(config_file)

    # 1. Resolve Paths relative to the YAML file location
    base_model_id = cfg["base_model"]
    output_dir = str((config_file.parent / cfg["new_model"]).resolve())
    train_path = str((config_file.parent / cfg["train_path"]).resolve())

    LOGGER.info("Base Model: %s", base_model_id)
    LOGGER.info("Dataset Path: %s", train_path)
    LOGGER.info("Save Directory: %s", output_dir)

    # 2. Tokenizer Setup
    LOGGER.info("Loading tokenizer for %s...", base_model_id)
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    # Your examples are RAG-style: long retrieved context, then question,
    # then answer, in that order. If a sequence must be truncated to fit
    # max_seq_len, we want the context trimmed from the front - not the
    # answer trimmed off the end, which would silently corrupt the training
    # signal for that example.
    tokenizer.truncation_side = "left"

    # 3. Dataset Loading & Manual Chat Formatting
    LOGGER.info("Loading dataset...")
    dataset = load_dataset("json", data_files=train_path, split="train")
    train_cfg = cfg.get("training", {})

    LOGGER.info("Applying chat template to messages to prevent SFTTrainer errors...")
    def format_chat(example):
        return {"text": tokenizer.apply_chat_template(example["messages"], tokenize=False)}
    
    # We remove the original 'messages' column so SFTTrainer only sees the 'text' string
    dataset = dataset.map(format_chat, remove_columns=dataset.column_names, desc="Formatting dataset")

    # Hold out a slice for evaluation. Fixed seed so the split is reproducible
    # across runs (important if you resume/compare checkpoints later).
    eval_split = float(train_cfg.get("eval_split", 0.1))
    if eval_split > 0:
        split_dataset = dataset.train_test_split(test_size=eval_split, seed=42)
        train_dataset, eval_dataset = split_dataset["train"], split_dataset["test"]
        LOGGER.info(
            "Split dataset into %d train / %d eval examples (eval_split=%.2f)",
            len(train_dataset), len(eval_dataset), eval_split,
        )
    else:
        train_dataset, eval_dataset = dataset, None
        LOGGER.info("eval_split=0, training on the full dataset with no held-out eval set.")

    # 4. BitsAndBytes Quantization Setup
    quant_cfg = cfg.get("quant", {})
    compute_dtype = parse_dtype(quant_cfg.get("bnb_4bit_compute_dtype", "bfloat16"))

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=bool(quant_cfg.get("load_in_4bit", True)),
        bnb_4bit_quant_type=str(quant_cfg.get("bnb_4bit_quant_type", "nf4")),
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=bool(quant_cfg.get("bnb_4bit_use_double_quant", True)),
    )

    # 5. Model Loading
    # Prefer flash-attention 2 for much lower activation memory at long
    # sequence lengths; fall back to PyTorch's built-in SDPA (still far
    # cheaper than eager attention) if flash-attn isn't installed.
    try:
        import flash_attn  # noqa: F401
        attn_impl = "flash_attention_2"
    except ImportError:
        attn_impl = "sdpa"
    LOGGER.info("Loading model with 4-bit quantization (attn_implementation=%s)...", attn_impl)
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=compute_dtype,
        attn_implementation=attn_impl,
    )
    # The KV cache is only useful for generation, not training, and costs
    # memory if left on alongside gradient checkpointing.
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    # 6. LoRA Configuration
    lora_cfg = cfg.get("lora", {})
    peft_config = LoraConfig(
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("alpha", 16)),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        target_modules=list(lora_cfg.get("target_modules", [])),
        bias="none",
        task_type="CAUSAL_LM",
    )
    # NOTE: we intentionally do NOT call get_peft_model() here. Newer trl
    # versions raise a ValueError if you pass an already-wrapped PeftModel
    # *and* a peft_config to SFTTrainer at the same time. Instead we hand the
    # quantized base model + peft_config to SFTTrainer and let it apply LoRA
    # internally (this is also the trl-recommended pattern for QLoRA today).

    # 7. Training Arguments
    # NOTE: SFTConfig's accepted keyword arguments have changed across trl
    # releases (e.g. older versions don't fully inherit TrainingArguments and
    # lack fields like `warmup_ratio`; newer versions renamed
    # `max_seq_length` to `max_length`). We build the kwargs dict, then check
    # them against the *installed* SFTConfig signature so the script works
    # across versions instead of hard-failing on a single param name.
    max_seq_len = int(train_cfg.get("max_seq_len", 8192))

    sft_kwargs: dict[str, Any] = dict(
        output_dir=output_dir,
        dataset_text_field="text",  # Explicitly point to our newly formatted string column
        per_device_train_batch_size=int(train_cfg.get("batch_size", 1)),
        gradient_accumulation_steps=int(train_cfg.get("grad_accum", 16)),
        learning_rate=float(train_cfg.get("lr", 2e-5)),
        num_train_epochs=int(train_cfg.get("epochs", 3)),
        warmup_ratio=float(train_cfg.get("warmup_ratio", 0.1)),
        logging_steps=int(train_cfg.get("logging_steps", 10)),
        save_strategy="epoch",
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
    )

    sft_params = set(inspect.signature(SFTConfig.__init__).parameters)

    if eval_dataset is not None:
        sft_kwargs["per_device_eval_batch_size"] = int(
            train_cfg.get("eval_batch_size", train_cfg.get("batch_size", 1))
        )
        # transformers renamed `evaluation_strategy` -> `eval_strategy` at
        # some point; support either depending on what's installed.
        if "eval_strategy" in sft_params:
            sft_kwargs["eval_strategy"] = "epoch"
        elif "evaluation_strategy" in sft_params:
            sft_kwargs["evaluation_strategy"] = "epoch"

    # Handle the max_seq_length -> max_length rename (trl >= 0.16 uses max_length)
    if "max_length" in sft_params:
        sft_kwargs["max_length"] = max_seq_len
    elif "max_seq_length" in sft_params:
        sft_kwargs["max_seq_length"] = max_seq_len
    else:
        LOGGER.warning(
            "Installed trl's SFTConfig has neither 'max_length' nor "
            "'max_seq_length' - sequence length will use the library default."
        )

    # Drop any kwargs the installed SFTConfig doesn't recognize instead of
    # crashing, so the script degrades gracefully across trl versions.
    unsupported = [k for k in sft_kwargs if k not in sft_params]
    for key in unsupported:
        LOGGER.warning(
            "Your installed trl version's SFTConfig does not support '%s' "
            "- dropping it. Consider running `pip install -U trl` to get "
            "full TrainingArguments support (including warmup_ratio, etc.).",
            key,
        )
        sft_kwargs.pop(key)

    training_args = SFTConfig(**sft_kwargs)

    # 8. SFT Trainer Execution
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
        args=training_args,
    )
    trainer.model.print_trainable_parameters()

    LOGGER.info("Starting training...")
    trainer.train()

    LOGGER.info("Saving adapter weights and tokenizer to %s", output_dir)
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    if eval_dataset is not None:
        LOGGER.info("Running final evaluation on held-out set...")
        eval_metrics = trainer.evaluate()
        LOGGER.info("Final eval metrics: %s", eval_metrics)
        metrics_path = Path(output_dir) / "eval_results.json"
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(eval_metrics, f, indent=2)
        LOGGER.info("Saved eval metrics to %s", metrics_path)

    LOGGER.info("SFT training complete!")


if __name__ == "__main__":
    main()