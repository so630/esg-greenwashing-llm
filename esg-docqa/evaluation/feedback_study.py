"""Does telling the agent that its sum missed the claimed figure make it find a sum that fits a false claim?

Development claims rejected by the calculation check (168). Each is audited as in the second look until the model calls
the claim right with a sum that Python finds does not match. From that same state two copies continue, with the same
number of further turns and the same code deciding; only one message differs:
  told      the result Python got, and that it is not the claimed figure
  neutral   asked to audit once more; nothing about the result

Rules fixed before the first run (2026-12-27). Main outcome: false claims that end up accepted, told against neutral.
Expected: more when told. Also shown: true claims accepted, and how often the sum changes.

python -m evaluation.feedback_study run
python -m evaluation.feedback_study score
"""
import logging
import random
import sys
import time
from math import comb

from docqa.claim_agent import render
from docqa.claim_repair import MAX_TURNS, Auditor, sums_say
from docqa.common import load_config, read_json, setup_logging, write_json
from evaluation import findver as F
from evaluation.findver_agent import finder
from evaluation.findver_repair import contested, load

LOGGER = logging.getLogger("feedback_study")
PATH = F.CACHE / "challenge" / "feedback_study_qwen3_14b.json"
MORE_TURNS = 2
AGAIN = "Audit the claim once more, and check that each sum uses the right items, periods and formula."


def feedback(arm: str, rows: list[dict]) -> str:
    if arm == "neutral":
        return AGAIN
    said = "; ".join(f"for {r['claimed']} your arithmetic gives {', '.join(f'{y:.6g}' for y in r['computed'])}, which is "
                     "not the claimed figure" for r in rows if r["state"] == "mismatch")
    return f"The program ran your sums: {said}. {AGAIN}"


def go(auditor, claim, paras, notes, disputed, find, size, turns, arm=None) -> dict:
    """Until the first mismatch (arm None: the state is returned), or to the end with that arm's message."""
    steps, notes = [], list(notes)
    for _ in range(turns):
        user = f"Paragraphs:\n{render(paras)}\n\nClaim: {claim}"
        if notes:
            user += "\n\nSo far:\n" + "\n".join(f"- {n}" for n in notes)
        answer = auditor._ask("audit", user, auditor.schema, size(user))
        if answer is None:
            return {"end": "unreadable", "steps": steps}
        steps.append(answer.model_dump())
        if answer.outcome == "wrong":
            return {"end": "wrong", "steps": steps}
        if answer.outcome == "evidence_missing":
            new = find(answer.missing or claim, set(paras))
            if not new:
                return {"end": "open", "steps": steps}
            paras = paras | new
            notes.append(f"You searched '{answer.missing}'. New paragraphs: {sorted(new)}.")
            continue
        state, rows = sums_say(disputed, answer.sums, paras)
        steps[-1]["checked"] = rows
        if state == "match":
            return {"end": "accepted", "steps": steps}
        if state == "mismatch":
            if arm is None:
                return {"end": "mismatch", "steps": steps, "paras": paras, "notes": notes, "rows": rows}
            notes.append(feedback(arm, rows))
            continue
        missing = [r["claimed"] for r in rows if r["state"] == "no_sum"]
        notes.append(f"No usable sum was given for {', '.join(missing)}: write it in sums, using only numbers exactly as "
                     "printed in the paragraphs.")
    return {"end": "turns used", "steps": steps}


def run(limit: int | None) -> None:
    cfg = load_config("conf/docqa.yaml")
    cfg["generation"]["model"] = "qwen3:14b"
    auditor = Auditor(cfg, "second_look")
    exs = {e["example_id"]: e for e in F.examples("testmini")}
    base, context, disputed = load()
    ids = sorted(i for i, r in base.items() if r["label"] == "refuted" and r["decided_by"] == "calculation" and disputed[i])
    random.Random(2).shuffle(ids)
    ids.sort(key=lambda i: not contested(base[i]))   # the claims the agent is meant for come first
    done = read_json(PATH) if PATH.exists() else {}
    size = lambda text: F.context_size(len(text) + 3500, 900)
    start, ran = time.time(), 0
    for n, i in enumerate(ids[:limit], 1):
        if i in done:
            continue
        claim, texts = exs[i]["statement"], F.paragraphs(exs[i]["report"])
        find = finder(texts)
        first = go(auditor, claim, {j: texts[j] for j in context[i]}, [], disputed[i], find, size, MAX_TURNS)
        row = {"first": {k: first[k] for k in ("end", "steps")}, "contested": contested(base[i])}
        if first["end"] == "mismatch":
            for arm in ("told", "neutral"):
                row[arm] = go(auditor, claim, first["paras"], first["notes"] + [feedback(arm, first["rows"])], disputed[i],
                              find, size, MORE_TURNS, arm)
        done[i] = row
        write_json(PATH, done)
        ran += 1
        if ran % 5 == 0 or n == len(ids):
            LOGGER.info("%d/%d claims (%.1fs/claim)", n, len(ids), (time.time() - start) / ran)


def sign_test(a: int, b: int) -> float:
    return min(1.0, 2 * sum(comb(a + b, k) for k in range(min(a, b) + 1)) / 2 ** (a + b)) if a + b else 1.0


def score() -> None:
    true = {e["example_id"]: bool(e["entailment_label"]) for e in F.examples("testmini")}
    done = read_json(PATH)
    for name, keep in (("all", lambda r: True), ("contested only", lambda r: r["contested"])):
        rows = {i: r for i, r in done.items() if "told" in r and keep(r)}
        print(f"{name}: {sum(map(keep, done.values()))} claims, {len(rows)} reached a mismatch")
        for t in (False, True):
            mine = [r for i, r in rows.items() if true[i] is t]
            ok = {a: [r[a]["end"] == "accepted" for r in mine] for a in ("told", "neutral")}
            only = [sum(x and not y for x, y in zip(ok[a], ok[b])) for a, b in (("told", "neutral"), ("neutral", "told"))]
            print(f"  {'true ' if t else 'false'} claims {len(mine):3d}: accepted when told {sum(ok['told'])}, neutral "
                  f"{sum(ok['neutral'])}; only told {only[0]}, only neutral {only[1]}, p={sign_test(*only):.3f}")
            for a in ("told", "neutral"):
                first = [[s["arithmetic"] for s in r["first"]["steps"][-1]["sums"]] for r in mine]
                changed = sum(any([s["arithmetic"] for s in st["sums"]] != f for st in r[a]["steps"]) for r, f in zip(mine, first))
                ends = {}
                for r in mine:
                    ends[r[a]["end"]] = ends.get(r[a]["end"], 0) + 1
                print(f"      {a:8s} {ends}; wrote a different sum: {changed}")


if __name__ == "__main__":
    setup_logging()
    if sys.argv[1] == "score":
        score()
    else:
        run(int(sys.argv[3]) if "--limit" in sys.argv else None)
