# Evidence extraction: ESG-Bench

This is the **evidence extraction** stage of the pipeline: given a question and the report pages the retriever
returned, collect the passages that hold the evidence for an answer. The answer step, the numeric checker and
MiniCheck work only from this evidence, so a fact missed here is lost for every later stage.

## What the stage is for

The stage is tuned for **recall**: extra evidence is better than missing evidence. Hallucination is controlled
downstream, not by keeping the evidence set small:

- evidence is verbatim report text (indexed passages), so it cannot be invented;
- MiniCheck checks each answer sentence and each stance against the evidence;
- numbers are compared in code, not by the model;
- "not found" is a verdict of the later steps, not an empty evidence set;
- each evidence set carries a coverage label (below) that tells later steps how direct the evidence is.

## Data and protocol

- **Questions:** a fixed development sample of 60 ESG-Bench questions (seed 0): 48 answerable, 12 unanswerable
  (`python -m evaluation.evidence sample`). Every choice below was made on this sample; it has not yet been
  checked on the other 210 questions.
- **Input modes:**
  - `retrieved`: the top 5 pages of the default retriever (RRF of BM25 + Qwen3-Embedding-0.6B + reranker vote,
    see `climretrieve.md`), in page order. This is the real pipeline.
  - `gold5`: the question's gold pages, topped up to 5 pages with the best retrieved non-gold pages. Same input
    size, so the gap between the two modes is the cost of retrieval misses.
- **Gold facts:** each gold answer is split into atomic facts (nuggets, cached in `data/cache/nuggets.json`).

Metrics (no LLM judge; MiniCheck for support, code for numbers):

| Metric | Meaning |
|---|---|
| Fact coverage | share of gold facts that MiniCheck finds supported by the evidence |
| Number recall | share of the gold answer's numbers (≥ 2 digits) found in the evidence; page references in the gold answer are excluded |
| Gold page hit | the evidence includes text from a gold page |
| Precision | share of evidence items that support at least one gold fact |
| Fabrication | share of evidence the model produced that is not verbatim on the page |
| Ceiling | share of gold facts MiniCheck finds supported by the full gold pages (bound set by label quality) |
| Unanswerable said none | share of the 12 unanswerable questions where the extractor reports no relevant evidence |

95% confidence intervals are bootstrap intervals over questions.

## Diagnosis: why the first extractor missed facts

The first extractor (`quotes`, `TwoStepReader.extract`) asks the model to copy verbatim quotes that answer the
question. On `gold5` it captured 135 of 229 confirmable gold facts. `evaluation/evidence_diagnosis.py` sorted
the 94 misses:

| Cause | Facts |
|---|---|
| A1: quote too narrow (the fact sits next to the quoted text) | 44 |
| A2: relevant passage skipped | 39 |
| C: quote rejected by a too-strict verbatim check | 4 |
| D: context missing (units, scope) | 3 |
| B: fact only in a table | 3 |
| A3: fact spread across pages | 1 |

Tables were only about 3% of misses. Most misses came from the extractor behaving like an answerer: it quoted
the sentence that answered the question and stopped, leaving out supporting figures, scope and earlier-year
numbers. Details: `results/evidence/diagnosis_gold5.json`; 20 random cases for hand-checking in
`results/evidence/diagnosis_gold5_handcheck.md`.

## Extractors

All extractors except `quotes` work on the index's own passages (a few sentences each, about 26 per question on
5 pages), so their output is verbatim by construction. Consecutive passages from one page are merged.

- **`select`** (`PassageSelector.select`, `prompts/select_passages.txt`): the model sees up to 30 passages at
  once and lists the useful ones, plus a coverage label. The prompt is skewed to recall. The first version
  allowed the model to select nothing when no passage answered the question; that rule was removed (results of
  the first version: `results/evidence/summary_select_v1.json`).
- **`judge`** (`PassageSelector.judge`, `prompts/judge_passage.txt`): the model rates **each passage on its
  own**, seeing only the question and that passage:
  - 3: answers the question, or part of it;
  - 2: figures, targets, policies, programmes or practices on the question's topic (any year, period or scope),
    or context needed to read them (units, scope, boundaries);
  - 1: same broad topic, no specific information;
  - 0: other topics.

  The prompt tells the model to pick the higher rating when unsure. `judge` keeps passages rated ≥ 1;
  `judge_strict` keeps ≥ 2. One call per passage (qwen3:14b, thinking off, 4k context, ~0.4 s each), so about
  10 s per question.
- **`*_top3`**: adds the retriever's top 3 passages to the selection.
- **`all`**: every passage of the 5 pages; the upper bound for any passage-based extractor.

**Coverage label.** For `judge`, the highest rating any passage received becomes the label of the evidence set:
3 → `full`, 2 → `partial`, 0–1 → `none`. The evidence set is never empty because of this label; later steps read
it to decide how much the evidence supports.

## Results

Development sample: 48 answerable and 12 unanswerable questions. Full numbers: `results/evidence/summary.json`,
per question: `results/evidence/per_example.json`.

**Retrieved pages** (the real pipeline):

| Extractor | Fact coverage [95% CI] | Numbers | Gold page hit | Precision | Unans. said none | Chars / question |
|---|---|---|---|---|---|---|
| quotes | 51.6 [41.9, 62.0] | 54.0 | 81.2 | 46.7 | 41.7 | 1,036 |
| select | 64.1 [53.0, 75.1] | 72.3 | 81.2 | 66.1 | 41.7 | 4,115 |
| select_top3 | 69.6 [58.9, 80.0] | 80.8 | 85.4 | 55.9 | 41.7 | 5,222 |
| judge_strict (≥ 2) | 65.5 [54.3, 76.0] | 78.1 | 83.3 | 68.9 | 33.3 | 3,305 |
| **judge (≥ 1)** | **75.0 [64.9, 84.4]** | **85.0** | **91.7** | 55.6 | 33.3 | 7,274 |
| judge_top3 | 74.6 [64.5, 83.8] | 87.1 | 91.7 | 50.3 | 33.3 | 7,883 |
| all | 77.7 [68.1, 86.3] | 89.6 | 91.7 | 50.4 | 0 | 16,408 |

**Gold pages topped up to 5** (`gold5`):

| Extractor | Fact coverage [95% CI] | Numbers | Gold page hit | Precision | Chars / question |
|---|---|---|---|---|---|
| quotes | 55.9 [47.0, 64.9] | 61.2 | 91.7 | 50.5 | 1,045 |
| select | 72.4 [62.9, 81.4] | 74.5 | 95.8 | 72.6 | 4,136 |
| select_top3 | 79.1 [69.8, 87.6] | 85.2 | 97.9 | 61.9 | 5,236 |
| judge_strict (≥ 2) | 75.2 [66.0, 83.9] | 77.8 | 95.8 | 75.3 | 3,527 |
| **judge (≥ 1)** | **87.8 [80.4, 94.3]** | **93.3** | **100** | 60.4 | 7,343 |
| judge_top3 | 87.4 [80.1, 93.8] | 95.4 | 100 | 56.2 | 7,935 |
| all | 92.2 [85.8, 97.1] | 97.9 | 100 | 58.3 | 16,025 |

The ceiling (gold facts supported by the full gold pages) is 86.7 [79.7, 92.7]. `gold5` can exceed it because
its extra pages sometimes hold the fact too. The model-written `quotes` had a fabrication rate of 13.5%
(retrieved) and 12.8% (gold5) before the verbatim check removed them; the passage-based extractors have 0 by
construction.

**Paired differences in fact coverage** (bootstrap over the 48 answerable questions):

| Comparison | Difference [95% CI] |
|---|---|
| retrieved: judge − quotes | +23.4 [+15.4, +31.7] |
| retrieved: judge − select_top3 | +5.4 [−1.3, +11.6] |
| retrieved: all − judge | +2.7 [−1.6, +8.1] |
| gold5: all − judge | +4.4 [+0.4, +9.5] |

## Findings

1. **Rating passages one at a time beats listing them.** Seeing 30 passages at once, the selector stops once it
   finds the answer and skips the supporting passages. Rated alone, each passage gets its own decision. `judge`
   is 23 points above the original quote extractor on retrieved pages and within noise of keeping every
   passage, at less than half the text.
2. **Rating 1 matters.** Keeping only ratings ≥ 2 loses about 10 points: the model gives some passages with
   needed facts a 1. For a recall-tuned stage the low threshold is the right one.
3. **The retriever's top passages add nothing on top of `judge`** (`judge_top3`).
4. **Removing the "select nothing" rule barely changed the listwise selector** (fact coverage 63.1 → 64.1 on
   retrieved pages, 70.3 → 72.4 on gold5).
5. **On retrieved pages the remaining gap is retrieval.** Even keeping every passage reaches only 77.7, against
   92.2 when the gold pages are in the input.
6. **The coverage label separates the question types.** With `judge`, 29 of 48 answerable questions have a
   passage rated 3 and none of the 12 unanswerable questions do. A max rating ≤ 1 occurs for 4 of 12
   unanswerable and 1 of 48 answerable questions. Twelve unanswerable questions is a small sample, so this
   needs confirming.

**Choice:** `judge` (keep ratings ≥ 1) is the evidence extractor, with the highest rating carried as the
coverage label.

## Caveats

- All choices were made on the 60-question development sample; the held-out 210 questions are the real test.
- Gold facts come from ESG-Bench answers, some of which are hedged or do not match the report text; fact
  coverage is bounded by that (the ceiling row).
- MiniCheck decides whether a fact is supported, so its errors enter every number above.

## Reproduce

The `retrieved` mode reads the retrieval cache `data/cache/retrieval_rrf_qwen.json`, written by the retrieval
stage of `evaluation/run.py`.

```
python -m evaluation.evidence sample
python -m evaluation.evidence extract --mode retrieved --extractor judge --ids data/cache/evidence_sample_ids.json
python -m evaluation.evidence extract --mode gold5 --extractor judge --ids data/cache/evidence_sample_ids.json
python -m evaluation.evidence score --ids data/cache/evidence_sample_ids.json
python -m evaluation.evidence_diagnosis --mode gold5     # miss diagnosis of the quotes extractor
```

`--extractor` takes `quotes`, `select`, `select_top3`, `judge`, `judge_strict`, `judge_top3` or `all`
(`select_top3` needs `select` first). Judge ratings are cached in `data/cache/evidence/judgements.json`, so the
`judge` variants share one set of model calls.
