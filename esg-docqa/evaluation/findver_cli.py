"""FinDVer verdicts from a Claude model through `claude -p`, same prompt and paragraphs as a saved verify run.

Each claim is a fresh session in an empty folder with no tools, settings, memory or MCP servers. Stops at the first
error (a usage limit included); finished claims are cached, so running it again continues.

python -m evaluation.findver_cli --split testmini-b --sample 50
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import tempfile
import time

from docqa.common import read_json, write_json
from evaluation.findver import CACHE, COT_SYSTEM, LABEL_RE, examples, paragraphs, run_jobs

OFF = {"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1", "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1"}


def ask(system: str, user: str, model: str, effort: str) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDECODE", "CLAUDE_CODE_"))} | OFF
    with tempfile.TemporaryDirectory(prefix="work_") as folder:
        run = subprocess.run(["claude", "-p", "--model", model, "--effort", effort, "--system-prompt", system,
                              "--tools", "", "--safe-mode", "--strict-mcp-config", "--no-session-persistence",
                              "--output-format", "json"], input=user, capture_output=True, text=True, cwd=folder,
                             env=env, timeout=600)
    try:
        out = json.loads(run.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(f"claude -p: {run.stdout[:300]} {run.stderr[:300]}") from None
    if out.get("is_error") or run.returncode:
        raise RuntimeError(f"claude -p: {str(out.get('result'))[:300]}")
    used = [m for m in out.get("modelUsage", {})]
    if not any(m.startswith(model) for m in used):
        raise RuntimeError(f"asked for {model}, answered by {used}")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--split", default="testmini-b")
    p.add_argument("--retrieval", default="top10+judged")
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--effort", default="medium")
    p.add_argument("--sample", type=int, default=50)
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    source = CACHE / "openrouter" if a.split == "test" else CACHE
    base = read_json(source / f"verify_{a.split}_{a.retrieval}.json")
    path = CACHE / "claude_cli" / f"verify_{a.split}_{a.retrieval}_{a.model}_{a.effort}.json"
    done = read_json(path) if path.exists() else {}
    claims = {e["example_id"]: e for e in examples(a.split)}
    ids = random.Random(0).sample(sorted(base), min(a.sample, len(base)))
    todo = [i for i in ids if i not in done][: a.limit]

    def work(i: str) -> dict:
        texts = paragraphs(claims[i]["report"])
        context = "\n".join(f"[paragraph id = {j}] {texts[j]}" for j in base[i]["context"])
        user = (f"Financial Document:\n{context}\n\nStatement to verify: {claims[i]['statement']}\n\n"
                "Let's think step by step to verify the given statement.")
        return ask(COT_SYSTEM, user, a.model, a.effort)

    def save(n: int, i: str, out: dict) -> None:
        labels = LABEL_RE.findall(out["result"].replace("*", ""))
        done[i] = {"label": labels[-1].lower() if labels else None, "context": base[i]["context"], "output": out["result"],
                   "usage": out["usage"], "models": out["modelUsage"], "cost": out.get("total_cost_usd"),
                   "seconds": out.get("duration_ms", 0) / 1000}
        write_json(path, done)
        print(f"{n}/{len(todo)} {i} {done[i]['label']} ({time.time() - start:.0f}s)", flush=True)

    start = time.time()
    run_jobs(todo, work, a.workers, save)


if __name__ == "__main__":
    main()
