# Altered-number claims

8,000 claims (4,000 true/false pairs) about figures in 10-K filings of 88 companies, none of them in FinDVer.
Built by `sft/altered_numbers.py` (seed 0); rebuild with `download`, `build`, `audit`.

**Source.** [beibeifeng/edgar-verified-tables](https://huggingface.co/datasets/beibeifeng/edgar-verified-tables) (CC0),
fiscal 2025-2026 10-Ks of S&P 100 companies, with XBRL tags per figure. 11 of its 100 companies are in FinDVer and are dropped.

**Pairs.** Both claims of a pair have the same wording, precision and context; the false one has one altered figure
(near miss, swapped digits, wrong base, wrong row, wrong period) or the opposite direction (`flip`).
False figures that are only a truncation of the right one are not used.

| File | Content |
|---|---|
| `train.jsonl`, `val.jsonl` | 7,006 / 994 claims with label, context, operands, formula, alteration type; split by company |
| `*_calculation_messages.jsonl` | chat format, target = operands and formula (`prompts/claim_calculation.txt`) |
| `*_verdict_messages.jsonl` | chat format, target = short reasoning and "Therefore, the statement is ..." |

**Checks (`audit`).** No company shared with FinDVer or between splits; each operand is on its own, uniquely labelled
row of the paragraph it cites; `run_checks` reproduces 7,982 of 8,000 labels (the other 18
are `flip` claims it leaves undecided on direction, mostly negative figures).

**Difficulty.** Untuned qwen3:14b already solves nearly all of a 75-claim sample: use as a regression test, not for training.
A classifier that sees only the claim text guesses the label 51% of the time.

**Limits.** Large companies, annual reports and tables only: no 10-Qs, small filers or figures in running text, all of
which FinDVer has. Claims come from templates. Every claim is answerable from its context, and `other_assertions` is
always false in the calculation target.
