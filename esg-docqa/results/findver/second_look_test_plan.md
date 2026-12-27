# Second look on the test set: plan, written 2026-12-27 before it was run on any test claim

**Question:** does the second look (docqa/claim_repair.py, version `second_look`) improve the best pipeline on claims it was not designed on?
**Claims:** all 1,700 FinDVer test claims. It runs on the 213 rejections where the plain verdict accepts or the checks could not decide;
the rest keep their label. The count was taken without reading labels.
**Base:** qwen3:14b + checks on top10+judged evidence, 83.3 on test (hosted, fp8). The second look is qwen3:14b run locally (4-bit).
On development claims the evidence was the plain top 10, so the evidence differs too.
**Frozen:** code and prompts exactly as run on development. Known gap left in: Python only runs the sums of figures that failed the first check.
**Main score:** "right" accepts; "wrong" and "open" keep the rejection.
**Pass marks (paired 95% intervals):**
1. Improvement: (pipeline + second look) - pipeline is above 0.
2. Worth an agent: second look - accepting the undecided rejections (76, no model call) is above 0.
**Also reported, not pass marks:** "open" accepts; with the challenger's earlier test verdicts added.
**Reported whatever the result.** Scored once, after all 213 are done. Labels used as given.
**Caveat:** the third use of this test set (pipeline, challenger, this). Development gain was +3.0, on claims that shaped the design.
