"""
Quick sanity check: how well does the *already fine-tuned*
climatebert/environmental-claims model do on the Environmental Claims
Dataset (Stammbach et al., 2022) test split?

Usage:
    pip install transformers datasets evaluate scikit-learn --break-system-packages
    python eval_pretrained_claim_model.py
"""

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments, DataCollatorWithPadding
import evaluate

MODEL_NAME = "climatebert/environmental-claims"
DATASET_NAME = "climatebert/environmental_claims"

def main():
    raw = load_dataset(DATASET_NAME)
    split = raw["test"] if "test" in raw else raw["validation"]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

    def preprocess(batch):
        return tokenizer(batch["text"], truncation=True, max_length=128)

    print(model.config.id2label)
    print(raw["test"].features["label"])

    tokenized = split.map(preprocess, batched=True, remove_columns=[c for c in split.column_names if c != "label"])
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    accuracy = evaluate.load("accuracy")
    f1 = evaluate.load("f1")
    precision = evaluate.load("precision")
    recall = evaluate.load("recall")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy.compute(predictions=preds, references=labels)["accuracy"],
            "f1": f1.compute(predictions=preds, references=labels, average="binary")["f1"],
            "precision": precision.compute(predictions=preds, references=labels, average="binary")["precision"],
            "recall": recall.compute(predictions=preds, references=labels, average="binary")["recall"],
        }

    trainer = Trainer(
        model=model,
        args=TrainingArguments(output_dir="./tmp_eval", per_device_eval_batch_size=32, report_to="none"),
        eval_dataset=tokenized,
        data_collator=collator,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    metrics = trainer.evaluate()
    print("Results on", DATASET_NAME, "(", len(split), "examples ):")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

if __name__ == "__main__":
    main()