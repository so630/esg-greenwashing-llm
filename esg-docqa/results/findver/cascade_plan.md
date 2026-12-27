# Cascade confirmation: plan, written 2026-12-25 before any of these claims were run

Found on testmini sample A (150 development claims): when qwen3:8b's plain verdict and its verdict after the fixed
checks agree, it is right on about 92%; when they differ, neither is better than a coin flip.

**Claims:** the 400 testmini claims in neither development sample (`testmini-c`). Used once.
**Evidence:** our top 10 paragraphs, the same for both models.
**Rule:** plain and checked 8B verdicts agree -> that verdict. They differ, or the plain one is unreadable -> the verdict
of qwen3:14b with the fixed checks. No thresholds; prompts and check code unchanged.
**Pass marks:**
1. Signal: the 8B is right on at least 85% of the claims where its verdicts agree.
2. Accuracy: the cascade "matches" the 14B pipeline if the lower end of the paired 95% interval of the difference is above -3 points.
3. Saving: the 14B is used on at most 40% of claims.

All results are reported whether or not they pass. Search and recalculation are left out: they changed nothing on sample A.
Caveats: the check code was developed on other testmini claims with the 14B; retrieval settings were chosen on ClimRetrieve
and samples A and B. The labels of the numeric testmini claims,
including these, were used once in aggregate to measure how often a strict rounding rule reproduces them (88.7%).
No model had been run on these 400 with these settings, and nothing in the rule was chosen from them.
