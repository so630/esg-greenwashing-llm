# Remaining errors and related papers (2026-12-27)

Development claims (700), 14B pipeline + second look + challenger: 86.3%, 96 errors. Error causes for the 38 numeric
claims were sorted by hand by reading them; one reader, so treat the split as approximate.

| Subproblem | Errors |
|---|---|
| False text claims accepted (one detail changed) | 26 (16 lack an annotated paragraph) |
| True text claims rejected | 22 (15 lack an annotated paragraph) |
| True sums rejected: other figure, period or formula used | 14 |
| True sums rejected: claim used the rounded printed version of the figures | 6 |
| True sums rejected: sum never ran | 7 |
| True sums rejected: doubtful label (last digit off 8, figures not in the filing 3) | 11 |
| False numeric claims accepted | 10 |

All annotated paragraphs retrieved: 366 claims, 87.7% right. Some missing: 334 claims, 84.7%.

Printed-versions check (evaluation/pilots/printed_versions.py; code only, 168 claims rejected on a failed sum, found by
reading these same claims, so NOT a result): retrieved paragraphs 5 of 41 true rescued, 1 of 127 false let in; whole
filing 6 and 1.

Papers (openings read, methods and results searched for specific points, not read cover to cover):
- 2608.13706 CLAIR-Fin: debates contested claims only. 2606.19808 SeVRA: trained gate for when to verify, Qwen3-4B.
- 2608.10213 VeriFin, 2611.20423 FinVerify: grounded operands + solver. VeriFin tolerance is half a unit on the result only.
- 2604.17225 MACE: planner/executor/verifier, tries several readings of ambiguous terms. FinDVer 0.76.
- 2606.32029 (ACL 2026) data referencing errors: 1.7B-20B models misread tables; prompting barely helps; critic up to +12.0%.
- 2612.13402 break-even: extra calls mainly break ties; discussion fixes wrong majorities on at most 1.6% of questions.
- 2607.28576: no self-inspection method reliably beats repeated sampling at equal tokens (1.5B-7B, maths).
- 2604.23783 S2G-RAG: names the missing item, then searches. 2603.28488 PROClaim: debate, retrieval adds 7.5 points.
- 2612.14537: agentic retrieval not always better; more retrieval does not reliably help.
- 2511.19671 FISCAL: 7B, 75.6% on FinDVer's extraction subset only.
- 2605.29586 FinVerBench: rounding lowers error detection from 100% to 79%.
- NeurIPS 2026 "Verify, Rebind, Repair" (abstract only): code-checked repair in small biomedical agents.
