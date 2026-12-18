"""

  1. Class-weighted loss — penalizes missing a real claim more heavily than
     a false alarm, directly targeting the low-recall problem.
  2. Post-hoc threshold sweep — after training (or even on the existing
     pretrained checkpoint), scans decision thresholds and reports the
     precision/recall/F1 trade-off at each, so you pick a cutoff instead
     of blindly using 0.5.

Usage:
    pip install transformers datasets evaluate scikit-learn torch --break-system-packages

    python improve_claim_filter.py --mode threshold_only

    python improve_claim_filter.py --mode train
"""

import argparse
import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
)
from sklearn.metrics import precision_recall_curve, f1_score, precision_score, recall_score

DATASET_NAME = "climatebert/environmental_claims"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["threshold_only", "train"], default="threshold_only")
    p.add_argument("--base_model", default="climatebert/distilroberta-base-climate-f",
                    help="Used only in --mode train. Fresh ClimateBERT to fine-tune.")
    p.add_argument("--pretrained_model", default="climatebert/environmental-claims",
                    help="Used only in --mode threshold_only. Existing checkpoint to sweep.")
    p.add_argument("--output_dir", default="./claim-filter-model-v2")
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--train_batch_size", type=int, default=16)
    p.add_argument("--eval_batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    # Weight applied to the "claim" (positive) class in the loss. >1 pushes
    # the model to care more about not missing claims -> boosts recall.
    p.add_argument("--positive_class_weight", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


class WeightedLossTrainer(Trainer):
    """Trainer that applies class weights to the loss so false negatives
    on the 'claim' class are penalized more than false positives."""
    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fct = nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        loss = loss_fct(logits, labels)
        return (loss, outputs) if return_outputs else loss


def get_probs_and_labels(trainer, dataset):
    """Run inference and return P(claim) for every example plus true labels."""
    preds = trainer.predict(dataset)
    logits = preds.predictions
    probs = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()  # P(class==1, "claim")
    labels = preds.label_ids
    return probs, labels


def sweep_thresholds(probs, labels):
    precisions, recalls, thresholds = precision_recall_curve(labels, probs)
    print(f"\n{'Threshold':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    best_f1, best_thresh = 0, 0.5
    # precision_recall_curve returns one more precision/recall point than thresholds
    for thresh, prec, rec in zip(thresholds, precisions[:-1], recalls[:-1]):
        preds = (probs >= thresh).astype(int)
        f1 = f1_score(labels, preds)
        if f1 > best_f1:
            best_f1, best_thresh = f1, thresh
        # print a sparse grid so it's readable
        if round(thresh, 2) * 100 % 10 == 0:
            print(f"{thresh:>10.2f} {prec:>10.3f} {rec:>10.3f} {f1:>10.3f}")

    print(f"\nBest F1 = {best_f1:.3f} at threshold = {best_thresh:.3f}")
    final_preds = (probs >= best_thresh).astype(int)
    print(f"At best threshold -> precision: {precision_score(labels, final_preds):.3f}, "
          f"recall: {recall_score(labels, final_preds):.3f}")
    return best_thresh


def main():
    args = parse_args()
    raw = load_dataset(DATASET_NAME)
    if "validation" not in raw:
        split = raw["train"].train_test_split(test_size=0.1, seed=args.seed, stratify_by_column="label")
        raw["train"], raw["validation"] = split["train"], split["test"]
    test_split = raw["test"] if "test" in raw else raw["validation"]

    model_name = args.pretrained_model if args.mode == "threshold_only" else args.base_model
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def preprocess(batch):
        return tokenizer(batch["text"], truncation=True, max_length=args.max_length)

    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    if args.mode == "threshold_only":
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        trainer = Trainer(model=model, args=TrainingArguments(output_dir="./tmp_eval", per_device_eval_batch_size=args.eval_batch_size, report_to="none"),
                           data_collator=collator, tokenizer=tokenizer)

        # Step 1: find the threshold on VALIDATION only (never on test)
        tokenized_val = raw["validation"].map(preprocess, batched=True,
                                               remove_columns=[c for c in raw["validation"].column_names if c != "label"])
        val_probs, val_labels = get_probs_and_labels(trainer, tokenized_val)
        print("=== Threshold search on VALIDATION split ===")
        best_thresh = sweep_thresholds(val_probs, val_labels)

        # Step 2: apply that FIXED threshold once to the held-out TEST split
        tokenized_test = test_split.map(preprocess, batched=True,
                                         remove_columns=[c for c in test_split.column_names if c != "label"])
        test_probs, test_labels = get_probs_and_labels(trainer, tokenized_test)
        test_preds = (test_probs >= best_thresh).astype(int)
        print(f"\n=== Held-out TEST performance at threshold={best_thresh:.3f} (chosen on validation) ===")
        print(f"precision: {precision_score(test_labels, test_preds):.3f}")
        print(f"recall:    {recall_score(test_labels, test_preds):.3f}")
        print(f"f1:        {f1_score(test_labels, test_preds):.3f}")

        # Also show default 0.5 threshold on test for comparison
        default_preds = (test_probs >= 0.5).astype(int)
        print(f"\n=== For comparison, TEST performance at default threshold=0.5 ===")
        print(f"precision: {precision_score(test_labels, default_preds):.3f}")
        print(f"recall:    {recall_score(test_labels, default_preds):.3f}")
        print(f"f1:        {f1_score(test_labels, default_preds):.3f}")
        return

    # ---- mode == "train": class-weighted fine-tuning ----
    tokenized = raw.map(preprocess, batched=True,
                         remove_columns=[c for c in raw["train"].column_names if c != "label"])

    n_pos = sum(1 for x in raw["train"]["label"] if x == 1)
    n_neg = len(raw["train"]) - n_pos
    print(f"Train set: {n_neg} no-claim / {n_pos} claim")

    class_weights = torch.tensor([1.0, args.positive_class_weight], dtype=torch.float32)

    model = AutoModelForSequenceClassification.from_pretrained(args.base_model, num_labels=2)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        learning_rate=args.lr,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        num_train_epochs=args.epochs,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_steps=50,
        report_to="none",
        seed=args.seed,
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "f1": f1_score(labels, preds),
            "precision": precision_score(labels, preds),
            "recall": recall_score(labels, preds),
        }

    trainer = WeightedLossTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=collator,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        class_weights=class_weights,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Model saved to {args.output_dir}")

    # Threshold search on VALIDATION only, then apply the fixed threshold once to TEST
    tokenized_val_for_thresh = tokenized["validation"]
    val_probs, val_labels = get_probs_and_labels(trainer, tokenized_val_for_thresh)
    print("\n=== Threshold search on VALIDATION split ===")
    best_thresh = sweep_thresholds(val_probs, val_labels)

    tokenized_test = test_split.map(preprocess, batched=True,
                                     remove_columns=[c for c in test_split.column_names if c != "label"])
    test_probs, test_labels = get_probs_and_labels(trainer, tokenized_test)
    test_preds = (test_probs >= best_thresh).astype(int)
    print(f"\n=== Held-out TEST performance at threshold={best_thresh:.3f} (chosen on validation) ===")
    print(f"precision: {precision_score(test_labels, test_preds):.3f}")
    print(f"recall:    {recall_score(test_labels, test_preds):.3f}")
    print(f"f1:        {f1_score(test_labels, test_preds):.3f}")

    default_preds = (test_probs >= 0.5).astype(int)
    print(f"\n=== For comparison, TEST performance at default threshold=0.5 ===")
    print(f"precision: {precision_score(test_labels, default_preds):.3f}")
    print(f"recall:    {recall_score(test_labels, default_preds):.3f}")
    print(f"f1:        {f1_score(test_labels, default_preds):.3f}")


if __name__ == "__main__":
    main()