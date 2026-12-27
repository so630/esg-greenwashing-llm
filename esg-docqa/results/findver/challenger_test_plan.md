# Challenger on the test set: plan, written 2026-12-26 before it was run on any test claim

**Question:** does the challenger (docqa/claim_challenge.py) improve the best pipeline? On 31 development triggers it broke even
(4 false claims caught, 4 true claims lost), which is too few to tell.
**Claims:** all 1,700 FinDVer test claims. It runs on the 209 that the parts check accepted and the plain verdict did not;
the rest keep their label. The count was taken without reading labels.
**Base:** qwen3:14b + checks on top10+judged evidence, 83.3 on test (hosted, fp8). The challenger is qwen3:14b run locally (4-bit).
**Frozen:** challenger code, prompts and scoring, version 1. Known weak spots are left in: it rarely searches, and stops after one objection.
**Pass marks:**
1. Improvement: the paired 95% interval of (pipeline + challenger) - pipeline is above 0. An interval that contains 0 is "not proven".
2. Structure: the interval of challenger - one ordinary extra call (tie-break) is above 0.
**Reported whatever the result:** false claims caught, true claims lost, last steps, number of searches. Labels are used as given;
wrong rejections that look like label errors may be listed but are not rescored.
**Caveats:** this test set has already been scored for the pipeline itself. If a later version is also run on it, that is a second look and will be said.
