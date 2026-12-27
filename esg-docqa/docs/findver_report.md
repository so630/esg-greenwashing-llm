# Claim verification on FinDVer: what we built, what worked, what did not

December 2026. FinDVer asks whether a claim about a company's financial filing is supported or not. It has 700
development claims (`testmini`) and 1,700 test claims in three types: information extraction (ie), numeric and knowledge.

## Result

One open 14B model (Qwen3-14B), with no training, plus code checks and two small agents, reaches **84.9%** on the test set.

| System, 1,700 test claims | Accuracy | Gain of this step | ie | numeric | knowledge |
|---|---|---|---|---|---|
| Qwen3-14B, one plain verdict | 79.5 | | 87.5 | 71.8 | 79.2 |
| + checks | 83.3 | +3.8 [1.5, 6.0] | 86.7 | 78.2 | 85.4 |
| + second look | 84.2 | +0.9 [0.2, 1.6] | 87.5 | 79.5 | 85.8 |
| **+ challenger (final system)** | **84.9** | +0.8 [0.1, 1.5]* | 88.8 | 79.5 | 86.8 |
| GPT-4o, run by the FinDVer authors on their own evidence | 76.2 | | 80.7 | 71.3 | 76.8 |

*Measured when added to the checks alone. The two agents work on different claims, so their gains add up.

- Final system over the plain verdict: **+5.4 points** [3.4, 7.5].
- Checks over the plain verdict: +3.8 [1.5, 6.0]. Both agents over the checks: +1.6 [0.7, 2.7].
- Final system over GPT-4o: +8.7 [6.4, 11.1]. This compares whole systems, because the evidence differs. **On the same evidence,
  our pipeline without the agents scores 77.6 against 76.2, and that lead is not proven** (+1.4 [-0.9, 3.6]).

Brackets are paired 95% intervals. Reproduce the table from saved verdicts with `python -m evaluation.final_table`.

## What is on `main`

1. **Evidence.** BM25, an embedding model and a reranker vote on paragraphs. The top 10 are kept, plus any at ranks 11-30
   that the 14B rates as useful.
2. **Plain verdict.** The 14B reasons over the evidence and answers.
3. **Checks** (`docqa/claim_check.py`). The model lists the figures and formula, and Python checks the figures are in the
   filing and does the sum. The claim is also split into parts, each checked against the evidence.
4. **Second look** (`docqa/second_look.py`). A fresh conversation re-examines rejections the system is unsure of. It can
   search the filing. The model writes the sum, Python decides whether it matches.
5. **Challenger** (`docqa/claim_challenge.py`). A fresh conversation looks for a contradiction in acceptances the system is
   unsure of. Code checks that its quote is real, and another call rules on it.

The agents run on 422 of the 1,700 claims (25%). They reuse the same model, so they add calls but no parameters.

| Agent | Claims it ran on | Fixed | Broken | Change | Note |
|---|---|---|---|---|---|
| Challenger | 209 | 26 | 13 | +0.8 [0.1, 1.5] | borderline: exact test p = 0.053 |
| Second look | 213 | 25 | 10 | +0.9 [0.2, 1.6] | exact test p = 0.017; beats simply accepting undecided claims by 1.5 [0.4, 2.5] |

Rules and pass marks were written down before each test run (`results/findver/*_test_plan.md`). The second look's plan names
`docqa/claim_repair.py`, the file it shared with the repair agent at the time. It was split out afterwards, and replaying all
309 saved audits through both versions gives identical prompts and outcomes.

## What did not work, or was only a side study

Each has its own branch with the code and results.

| Branch | Question | Outcome |
|---|---|---|
| `side/small-model-agent` | Can an 8B agent with search and recalculation replace the 14B? | No: 78.0-78.7 against 80.0 for the plain 8B (150 claims). Using the 14B only where the 8B's two verdicts disagree scored 82.0 against 80.0 for the 14B pipeline (400 claims, +2.0 [-0.5, 4.5]), but its gain over the plain 8B (79.8) is not proven. |
| `side/challenger-tries` | Is there room to train the challenger with RL? | Little. In 8 tries the 14B caught 11 of 25 false claims at least once, against 7 in a single run, and also rejected 7 of 55 true ones. The 8B run was stopped at the start; there the challenger did not beat a plain verdict (78.0 against 79.7). No RL was run. |
| `side/repair-agent` | Should a rejection need a proven correction? | First version: 82.6 against 82.9. Improved version: 85.0, but the simpler second look got 85.9 (development claims). |
| `side/feedback-study` | Does telling the agent its sum missed make it justify false claims? | No: 0 of 46 false claims accepted either way. When told, it simply gives in. |
| `side/printed-figures` | Do rounded figures in the text cause wrong rejections? | They differ often (about half of filings), but companies mostly use the exact figures, and the likely gain here is about 0.6 points. Dropped. Also holds the error breakdown and paper notes. |
| `side/opus-baseline` | How does Claude Opus 5.5 do? | 82.0 against 85.0 for our pipeline without the agents, on 300 test claims. Not proven (+3.0 [-2.3, 8.3]). |
| `side/altered-numbers` | Can we make training data by altering numbers? | Built 8,000 claims from other companies' filings. The untrained 14B already solves nearly all of a small sample, so it is too easy to train on. |

Ideas dropped after a quick offline check: solving for the missing number, linking paragraphs that share figures, searching
for each part of a claim, and loosening the rounding rule.

## Is this the ceiling?

Not shown. The FinDVer authors report 93.3% for human experts. What we do know:

- **Our later ideas gained little.** The checks added 3.8 points; each agent added less than 1.
- **Some errors cannot be fixed.** Of the 96 errors left on the development claims, about 11 have doubtful labels: the last digit is
  off, or the figures are not in the filing. That is about 1.6 points.
- **More evidence is not the main lever.** Accuracy is 87.7% when all annotated paragraphs were found and 84.7% when some were not.
- **The largest groups left** are false text claims with one changed detail (26) and true text claims rejected (22).

## Limits

- **The test set was used more than once.** The pipeline was scored on it, a grounding bug was fixed using development claims
  and the test set rescored (81.4 to 83.3), and then each agent was run on it. The final combination was planned as a
  secondary result, not a pass mark.
- **Development scores run high,** because those claims shaped the design. Quote test scores only.
- **Mixed model versions.** On test, steps 1-3 used a hosted 8-bit model, and the agents a local 4-bit one.
- **Novelty.** We read parts of about 20 related papers. Re-checking only doubtful claims, and letting code decide sums, are
  both already published. The contribution here is a tested, low-parameter system and the negative results, not a new method.
- **Only FinDVer.** Nothing here has been tested on ESG claims.
