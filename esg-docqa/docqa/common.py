"""Shared helpers: config, JSON I/O, logging, the Ollama call, dataset access."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import ollama
import yaml

ROOT = Path(__file__).resolve().parent.parent  # the esg-docqa folder


def load_config(path: str | Path = "conf/docqa.yaml") -> dict[str, Any]:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)  # never leave a half-written cache


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(level=level, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    for noisy in ("httpx", "sentence_transformers", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def chat(
    model: str,
    messages: list[dict[str, str]],
    *,
    num_ctx: int = 8192,
    max_tokens: int | None = None,
    think: bool | None = None,
    response_format: dict | str | None = None,
) -> str:
    """Deterministic Ollama chat call (temperature 0)."""
    options: dict[str, Any] = {"temperature": 0.0, "num_ctx": num_ctx}
    if max_tokens:
        options["num_predict"] = max_tokens
    kwargs: dict[str, Any] = {}
    if think is not None:
        kwargs["think"] = think
    if response_format is not None:
        kwargs["format"] = response_format
    response = ollama.chat(model=model, messages=messages, options=options, **kwargs)
    return response["message"]["content"].strip()


# ---------------------------------------------------------------- dataset
def report_name(sample_id: str) -> str:
    """'12_Apple 2021' -> 'Apple 2021' (ESG-Bench ids are '<n>_<company> <year>')."""
    return sample_id.split("_", 1)[1]


def company_year(report: str) -> tuple[str, str]:
    match = re.match(r"^(.*)\s+(\d{4})$", report)
    return (match.group(1), match.group(2)) if match else (report, "")


def is_not_provided(text: str) -> bool:
    """ESG-Bench marks unanswerable questions with answers starting 'Not provided'."""
    return bool(re.match(r"^\W*not provided", text.strip(), flags=re.IGNORECASE))


def gold_pages(sample: dict) -> list[str]:
    return re.findall(r"\d+", str(sample.get("Correct Page") or ""))
