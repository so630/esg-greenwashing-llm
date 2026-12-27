"""Shared helpers: config, JSON I/O, logging, the model call (Ollama, OpenRouter or Vercel AI Gateway), dataset access."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import ollama
import requests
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
    """Deterministic chat call (temperature 0). DOCQA_BACKEND=openrouter or vercel sends it to that service instead of Ollama."""
    if hosted():
        return _hosted_chat(model, messages, max_tokens=max_tokens, think=think, response_format=response_format)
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


# ---------------------------------------------------------------- hosted: OpenRouter, Vercel AI Gateway
# The same open model served by a hosted provider, for runs too large for the local GPU. Settings come from the
# environment so that no key or account detail lands in the repo:
#   DOCQA_BACKEND=openrouter       use it, or =vercel (default: ollama)
#   OPENROUTER_API_KEY             the key (AI_GATEWAY_API_KEY for vercel)
#   DOCQA_OPENROUTER_PROVIDER      one provider endpoint, no fallback, so every call runs on the same weights
#                                  (vercel is always held to VERCEL_PROVIDER)
#   DOCQA_MAX_COST                 stop (raise) once this many USD have been spent in this process
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS = {"qwen3:14b": "qwen/qwen3-14b"}
DEFAULT_PROVIDER = "deepinfra/fp8"
VERCEL_URL = "https://ai-gateway.vercel.sh/v1/chat/completions"
VERCEL_MODELS = {"qwen3:14b": "alibaba/qwen-3-14b"}
VERCEL_PROVIDER = "deepinfra"   # its only endpoint for this model, also fp8
VERCEL_PRICES = {"alibaba/qwen-3-14b": (0.12e-6, 0.24e-6)}   # USD per token in / out, when a reply states no cost
KEYS = {"openrouter": "OPENROUTER_API_KEY", "vercel": "AI_GATEWAY_API_KEY"}
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
USAGE: dict[str, float] = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}
_USAGE_LOCK = threading.Lock()
_SESSION = threading.local()


class BudgetExceeded(RuntimeError):
    pass


def backend() -> str:
    return os.environ.get("DOCQA_BACKEND", "ollama").lower()


def hosted() -> bool:
    return backend() in KEYS


def _cost(body: dict[str, Any], use: dict[str, Any]) -> float:
    """What a call cost. A Vercel reply without a cost is priced from its tokens, so DOCQA_MAX_COST still holds."""
    if use.get("cost") is None and backend() == "vercel":
        price_in, price_out = VERCEL_PRICES[body["model"]]
        return use.get("prompt_tokens", 0) * price_in + use.get("completion_tokens", 0) * price_out
    return float(use.get("cost") or 0.0)


def usage_line() -> str:
    with _USAGE_LOCK:
        return (f"{int(USAGE['calls'])} calls, {USAGE['prompt_tokens'] / 1e6:.2f}M in, "
                f"{USAGE['completion_tokens'] / 1e6:.2f}M out, ${USAGE['cost']:.3f}")


def _hosted_chat(model: str, messages: list[dict[str, str]], *, max_tokens: int | None, think: bool | None,
                 response_format: dict | str | None, attempts: int = 6) -> str:
    vercel = backend() == "vercel"
    url, models = (VERCEL_URL, VERCEL_MODELS) if vercel else (OPENROUTER_URL, OPENROUTER_MODELS)
    key = os.environ.get(KEYS[backend()])
    if not key:
        raise RuntimeError(f"DOCQA_BACKEND={backend()} needs {KEYS[backend()]} in the environment")
    limit = float(os.environ.get("DOCQA_MAX_COST", "inf"))
    with _USAGE_LOCK:
        if USAGE["cost"] >= limit:
            raise BudgetExceeded(f"spent ${USAGE['cost']:.3f}, limit ${limit:.2f}")
    body: dict[str, Any] = {
        "model": models.get(model, model),
        "messages": messages,
        "temperature": 0.0,
        "seed": 0,
    }
    if vercel:
        body["providerOptions"] = {"gateway": {"only": [VERCEL_PROVIDER]}}
    else:
        body["provider"] = {"order": [os.environ.get("DOCQA_OPENROUTER_PROVIDER", DEFAULT_PROVIDER)],
                            "allow_fallbacks": False, "require_parameters": True}
        body["usage"] = {"include": True}
    if max_tokens:
        body["max_tokens"] = max_tokens
    if think is not None:
        body["reasoning"] = {"enabled": think, "exclude": True}
    if isinstance(response_format, dict):
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "response", "schema": response_format}}
    elif response_format == "json":
        body["response_format"] = {"type": "json_object"}
    session = getattr(_SESSION, "s", None) or requests.Session()
    _SESSION.s = session   # one connection pool per thread
    for attempt in range(attempts):
        try:
            r = session.post(url, json=body, timeout=300,
                             headers={"Authorization": f"Bearer {key}", "User-Agent": "research-client"})
        except requests.RequestException:
            r = None
        if r is not None and r.status_code == 200:
            data = r.json()
            if "error" not in data and data.get("choices"):
                use = data.get("usage") or {}
                with _USAGE_LOCK:
                    USAGE["calls"] += 1
                    USAGE["prompt_tokens"] += use.get("prompt_tokens", 0)
                    USAGE["completion_tokens"] += use.get("completion_tokens", 0)
                    USAGE["cost"] += _cost(body, use)
                content = data["choices"][0]["message"].get("content") or ""
                return THINK_RE.sub("", content).strip()
        elif r is not None and r.status_code in (400, 401, 402, 403, 404):
            raise RuntimeError(f"{backend()} {r.status_code}: {r.text[:300]}")   # not worth retrying
        time.sleep(min(60, 2 ** attempt))   # 408/429/5xx, a provider error in the body, or a dropped connection
    raise RuntimeError(f"{backend()}: no answer after {attempts} attempts")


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
