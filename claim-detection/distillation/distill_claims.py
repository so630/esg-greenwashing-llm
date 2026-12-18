"""
Stage 2 SFT data generation via Teacher Distillation.

Takes the Stage 1 true positives (Environmental Claims Dataset sentences
labeled as containing a claim) and uses a teacher LLM to generate
structured JSON labels, validated against a Pydantic schema before being
kept as training data for the student model (e.g. Llama-3-8B).

Usage (free, default -- Google Gemini API via Google AI Studio):
    pip install google-genai datasets pydantic --break-system-packages
    # Get a free key (no credit card) at https://aistudio.google.com/apikey
    export GEMINI_API_KEY=...
    python distill_claims.py --output structured_claims_sft.jsonl

Usage (paid alternative -- Anthropic):
    pip install anthropic datasets pydantic --break-system-packages
    export ANTHROPIC_API_KEY=sk-ant-...
    python distill_claims.py --output structured_claims_sft.jsonl --teacher_backend anthropic

Resumable: if interrupted, re-running with the same --output path will
skip sentences already present in the file.
"""

import argparse
import json
import logging
import os
import time
from collections import deque
from typing import Optional, List, Literal

from datasets import load_dataset, concatenate_datasets
from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger("distill_claims")


def setup_logging(log_file, log_level):
    logger.setLevel(getattr(logging, log_level.upper()))
    logger.handlers.clear()
    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)


class RateLimiter:
    """Enforces a rolling max-requests-per-minute cap. Call wait() before
    each request; it blocks just long enough to stay under the limit,
    rather than a fixed sleep that's either too conservative or too risky."""
    def __init__(self, max_per_minute):
        self.max_per_minute = max_per_minute
        self.timestamps = deque()

    def wait(self):
        if not self.max_per_minute:
            return
        now = time.monotonic()
        # drop timestamps older than 60s
        while self.timestamps and now - self.timestamps[0] > 60:
            self.timestamps.popleft()
        if len(self.timestamps) >= self.max_per_minute:
            sleep_for = 60 - (now - self.timestamps[0]) + 0.1
            if sleep_for > 0:
                time.sleep(sleep_for)
        self.timestamps.append(time.monotonic())

# ---------------------------------------------------------------------------
# 1. Schema definition
#
# Adjust these fields to match whatever EmeraldGraph's entity/KPI schema
# expects once you fold that data source in — this is a reasonable default
# for greenwashing-relevant claim extraction in the meantime.
# ---------------------------------------------------------------------------

class EnvironmentalClaim(BaseModel):
    claim_category: Literal[
        "emission_reduction", "renewable_energy", "waste_management",
        "water_conservation", "biodiversity", "certification",
        "supply_chain", "circular_economy", "other",
    ] = Field(..., description="The general type of environmental claim being made")
    entity: Optional[str] = Field(
        None, description="Who/what is making the claim, e.g. 'the company', 'our suppliers'")
    metric_name: Optional[str] = Field(
        None, description="What is being measured, e.g. 'CO2 emissions', 'water usage'")
    quantified: bool = Field(
        ..., description="True if the claim includes a specific number or measurable target")
    target_value: Optional[float] = Field(
        None, description="The numeric target/value stated, if any")
    unit: Optional[str] = Field(
        None, description="Unit for target_value, e.g. '%', 'tonnes', 'MWh'")
    baseline_year: Optional[int] = Field(
        None, description="Year used as the comparison baseline, if stated")
    target_year: Optional[int] = Field(
        None, description="Year the target is meant to be achieved by, if stated")
    scope: Optional[Literal["Scope 1", "Scope 2", "Scope 3"]] = Field(
        None, description="GHG Protocol scope, if applicable and stated")
    vague_qualifiers: List[str] = Field(
        default_factory=list,
        description="Vague marketing terms used without quantification, e.g. 'green', 'eco-friendly', 'sustainable'")
    verifiability: Literal["verifiable", "vague", "aspirational"] = Field(
        ..., description="verifiable = specific/checkable; vague = qualitative claim, no specifics; "
                          "aspirational = future intent/goal with no binding commitment")


SYSTEM_PROMPT = (
    "You are an expert ESG auditor. I will provide a sentence from a corporate "
    "sustainability report. You must extract the underlying claims and map them "
    "exactly to the provided JSON schema. If a field (like target_year) is missing "
    "in the text, output null. Do not hallucinate data."
)

TOOL_DEFINITION = {
    "name": "extract_claim",
    "description": "Extract structured environmental claim data from a sentence, per the ESG audit schema.",
    "input_schema": EnvironmentalClaim.model_json_schema(),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="sft_dataset.jsonl")
    p.add_argument("--teacher_backend", choices=["gemini", "anthropic"], default="gemini",
                    help="gemini = free tier via Google AI Studio (recommended if you have no API credits). "
                         "anthropic = paid, requires ANTHROPIC_API_KEY with credits.")
    p.add_argument("--teacher_model", default=None,
                    help="Defaults to gemini-3.6-flash for gemini backend, claude-sonnet-4-6 for anthropic backend.")
    p.add_argument("--max_retries", type=int, default=3)
    p.add_argument("--max_rpm", type=int, default=None,
                    help="Max requests per minute, self-paced via a rolling window. "
                         "Defaults to 10 for gemini (safe for free tier) and unlimited for anthropic.")
    p.add_argument("--rate_limit_cooldown", type=float, default=30.0,
                    help="Extra seconds to wait specifically after a 429 rate-limit error, "
                         "on top of normal exponential backoff.")
    p.add_argument("--limit", type=int, default=None,
                    help="Optional cap on number of sentences to process (for a quick test run)")
    p.add_argument("--log_file", default="distill_claims.log",
                    help="Path to write a persistent log file. Set to '' to disable file logging.")
    p.add_argument("--log_level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


def load_positive_sentences():
    """Load all splits of the Environmental Claims Dataset and keep only
    sentences labeled as containing a claim (label == 1 / 'yes')."""
    raw = load_dataset("climatebert/environmental_claims")
    all_splits = concatenate_datasets([raw[s] for s in raw.keys()])
    positives = [ex["text"] for ex in all_splits if ex["label"] == 1]
    # de-duplicate while preserving order
    seen = set()
    deduped = []
    for s in positives:
        if s not in seen:
            seen.add(s)
            deduped.append(s)
    return deduped


def load_already_processed(output_path):
    """For resumability: read sentences already written to the output file."""
    done = set()
    if os.path.exists(output_path):
        with open(output_path, "r") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    user_msg = next(m["content"] for m in row["messages"] if m["role"] == "user")
                    done.add(user_msg)
                except (json.JSONDecodeError, StopIteration, KeyError):
                    continue
    return done


def is_rate_limit_error(e):
    msg = str(e)
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg or "rate limit" in msg.lower()


def call_teacher_anthropic(client, sentence, model, max_retries, rate_limit_cooldown):
    for attempt in range(max_retries):
        try:
            resp = client.messages.create(
                model=model,
                max_tokens=500,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": sentence}],
                tools=[TOOL_DEFINITION],
                tool_choice={"type": "tool", "name": "extract_claim"},
            )
            for block in resp.content:
                if block.type == "tool_use":
                    return block.input
            return None  # no tool_use block returned, treat as failure
        except Exception as e:
            if is_rate_limit_error(e):
                wait = rate_limit_cooldown * (attempt + 1)
                logger.warning(f"Rate limited -- cooling down {wait:.0f}s before retry {attempt + 1}/{max_retries}")
            else:
                wait = 2 ** attempt
                logger.warning(f"Retry {attempt + 1}/{max_retries} after {type(e).__name__}: {e} -- waiting {wait}s")
            time.sleep(wait)
    return None


def call_teacher_gemini(client, sentence, model, max_retries, rate_limit_cooldown):
    """Uses Gemini's native structured-output mode: pass the Pydantic model
    directly as response_schema and the SDK enforces it at generation time."""
    for attempt in range(max_retries):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=sentence,
                config={
                    "system_instruction": SYSTEM_PROMPT,
                    "response_mime_type": "application/json",
                    "response_schema": EnvironmentalClaim,
                },
            )
            return json.loads(resp.text)
        except Exception as e:
            if is_rate_limit_error(e):
                wait = rate_limit_cooldown * (attempt + 1)
                logger.warning(f"Rate limited -- cooling down {wait:.0f}s before retry {attempt + 1}/{max_retries}")
            else:
                wait = 2 ** attempt
                logger.warning(f"Retry {attempt + 1}/{max_retries} after {type(e).__name__}: {e} -- waiting {wait}s")
            time.sleep(wait)
    return None


def make_client(backend):
    if backend == "gemini":
        from google import genai
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Set GEMINI_API_KEY. Get a free key at https://aistudio.google.com/apikey "
                "(no credit card required)."
            )
        return genai.Client(api_key=api_key)
    else:
        import anthropic
        return anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env


def call_teacher(backend, client, sentence, model, max_retries, rate_limit_cooldown):
    if backend == "gemini":
        return call_teacher_gemini(client, sentence, model, max_retries, rate_limit_cooldown)
    return call_teacher_anthropic(client, sentence, model, max_retries, rate_limit_cooldown)


def main():
    args = parse_args()
    setup_logging(args.log_file or None, args.log_level)

    if args.teacher_model is None:
        args.teacher_model = "gemini-3.6-flash" if args.teacher_backend == "gemini" else "claude-sonnet-4-6"
    if args.max_rpm is None:
        args.max_rpm = 10 if args.teacher_backend == "gemini" else None
    limiter = RateLimiter(args.max_rpm)
    client = make_client(args.teacher_backend)
    logger.info(f"Teacher backend: {args.teacher_backend} ({args.teacher_model}), "
                f"max_rpm={args.max_rpm}, output={args.output}")

    sentences = load_positive_sentences()
    logger.info(f"Loaded {len(sentences)} unique positive (claim) sentences from the dataset.")

    already_done = load_already_processed(args.output)
    if already_done:
        logger.info(f"Resuming: {len(already_done)} sentences already in {args.output}, skipping those.")
    todo = [s for s in sentences if s not in already_done]

    if args.limit:
        todo = todo[: args.limit]
    logger.info(f"{len(todo)} sentences to process this run.")

    accepted, rejected = 0, 0
    with open(args.output, "a") as f:
        for i, sentence in enumerate(todo):
            limiter.wait()
            raw_json = call_teacher(args.teacher_backend, client, sentence, args.teacher_model,
                                     args.max_retries, args.rate_limit_cooldown)

            if raw_json is None:
                rejected += 1
                logger.debug(f"[dropped: no valid response] {sentence[:80]}...")
                continue

            try:
                claim = EnvironmentalClaim(**raw_json)
            except ValidationError as e:
                logger.warning(f"[dropped: schema validation] {sentence[:80]}... -> {e.errors()[0]['msg']}")
                rejected += 1
                continue

            record = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": sentence},
                    {"role": "assistant", "content": claim.model_dump_json()},
                ]
            }
            f.write(json.dumps(record) + "\n")
            f.flush()
            accepted += 1
            logger.debug(f"[accepted] {sentence[:80]}... -> {claim.claim_category}/{claim.verifiability}")

            if (i + 1) % 25 == 0:
                logger.info(f"progress: {i + 1}/{len(todo)} | accepted {accepted} | rejected {rejected}")

    if todo:
        logger.info(f"Done. Accepted {accepted}, rejected {rejected}, "
                     f"out of {len(todo)} processed this run "
                     f"({accepted / len(todo) * 100:.1f}% yield).")
    else:
        logger.info("Nothing to process.")
    logger.info(f"SFT dataset written to: {args.output}")


if __name__ == "__main__":
    main()