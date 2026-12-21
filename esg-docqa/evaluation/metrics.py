"""Metric helpers: retrieval ranks, refusals, nuggets, numbers, token F1, bootstrap."""

from __future__ import annotations

import random
import re
import string
from collections import Counter

NUMBER_RE = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])\d+(?:\.\d+)?")


# ---------------------------------------------------------------- retrieval
def recall_at(ranking: list[str], gold: set[str], k: int) -> float:
    return float(bool(gold & set(ranking[:k])))


def reciprocal_rank(ranking: list[str], gold: set[str]) -> float:
    for i, page in enumerate(ranking, 1):
        if page in gold:
            return 1.0 / i
    return 0.0


# ---------------------------------------------------------------- answers
def numbers_in(text: str) -> set[str]:
    """Figures with at least two digits (single digits are mostly list markers)."""
    text = re.sub(r"(?m)(^|\s)\d+\)", " ", text)  # "1)" list markers
    out = set()
    for n in NUMBER_RE.findall(text):
        n = n.replace(",", "").rstrip(".")
        if len(n.replace(".", "")) >= 2:
            out.add(n)
    return out


def number_recall(prediction: str, gold: str) -> float | None:
    gold_numbers = numbers_in(gold)
    if not gold_numbers:
        return None
    return len(gold_numbers & numbers_in(prediction)) / len(gold_numbers)


def normalize(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def token_f1(prediction: str, gold: str) -> float:
    p, g = normalize(prediction).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


# ---------------------------------------------------------------- statistics
def mean(values: list[float]) -> float | None:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def bootstrap_ci(values: list[float], samples: int = 5000, seed: int = 0) -> tuple[float, float] | None:
    values = [v for v in values if v is not None]
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(samples))
    return means[int(0.025 * samples)], means[int(0.975 * samples) - 1]


def paired_diff_ci(a: list[float], b: list[float], samples: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of (b - a) over paired items, with a bootstrap 95% interval."""
    diffs = [y - x for x, y in zip(a, b) if x is not None and y is not None]
    low, high = bootstrap_ci(diffs, samples, seed) or (float("nan"), float("nan"))
    return sum(diffs) / len(diffs), low, high
