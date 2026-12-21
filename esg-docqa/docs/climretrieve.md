# Retrieval benchmark: ClimRetrieve

This is the external benchmark for the **evidence retrieval** stage of the pipeline: given a question about a
company report, find the passages an expert would use to answer it. We use ESG-Bench for the same stage
internally (gold-page recall), and ClimRetrieve to compare against published, peer-reviewed numbers.

## Dataset

ClimRetrieve (Schimanski et al., EMNLP 2024; [paper](https://aclanthology.org/2024.emnlp-main.969),
[data](https://github.com/tobischimanski/ClimRetrieve)).

- 30 corporate sustainability reports and 16 core climate-adaptation questions, giving 149 (report, question)
  pairs.
- Each report is pre-split into paragraphs: 43,457 (report, question, paragraph) rows in the scoring frame.
- Experts marked the paragraphs relevant to each question on a 0–3 scale. 495 rows have relevance >= 2 (the
  paper's main setting).
- The questions are qualitative yes/no questions about climate adaptation, so this tests topical retrieval, not
  numbers.

## Protocol

The scoring follows `Experiments/analyse_results.py` in the ClimRetrieve repository:

1. For each (report, question), the system ranks all of that report's paragraphs. Its top k (k = 5, 10, 15) are
   predicted relevant; all others are predicted not relevant.
2. A paragraph is gold-relevant if its expert relevance is >= 2. Thresholds 1 and 3 are also reported.
3. Precision, recall and F1 are binary metrics **pooled over all rows**, not averaged per question. "F1 mean" is
   the mean of F1 at k = 5, 10, 15 (the aggregate in the paper's Table R.1).
4. The query is the question alone (the paper's "question" setting). The paper's best variants also use
   GPT-4-written query explanations built from labelled examples. We don't compare against those.

To keep the comparison exact, the scoring frame is the paper's own result files. They hold the published
predictions of OpenAI `text-embedding-3-large` and `text-embedding-3-small`, which we re-score as baselines on the
same rows. Implementation notes:

- **Corrected labels.** As in their script, relevance is refreshed from the corrected report-level CSV (the
  authors updated the labels in March 2025). With these labels the published `text-embedding-3-large` scores a mean
  F1 of 0.165 (0.177 / 0.166 / 0.151 at k = 5 / 10 / 15). The paper reports 0.167 on the original labels, so the
  scoring reproduces their result. All systems here use the corrected labels.
- **Duplicate rows.** The result files contain 11 duplicated (paragraph, report, question) keys and are not in the
  same row order. Files are joined on the key plus the row's occurrence number within that key, so duplicates pair
  one-to-one.
- **Empty paragraphs.** 16 rows have an empty paragraph in the release. They are kept as blank text and never
  ranked first.
- **Uncertainty.** 95% confidence intervals come from a bootstrap over the 149 (report, question) pairs, with F1
  recomputed from pooled counts in each resample. Each of our systems also gets a paired bootstrap of its F1
  difference against `text-embedding-3-large`.

## Systems compared

All of ours are local, open models from `conf/docqa.yaml`, the same ones as the ESG-Bench pipeline:

| System | What it is |
|---|---|
| `text-embedding-3-large` / `-small` | Published OpenAI baselines (the paper's predictions, re-scored) |
| `bm25` | BM25 over paragraphs (`docqa.retrieve.bm25_tokens` tokenizer and stopwords) |
| `dense` | `BAAI/bge-base-en-v1.5` with its query instruction |
| `hybrid` | BM25 and dense rankings fused with reciprocal rank fusion (k = 60, top 50 of each) |
| `hybrid+rerank` | The docqa pipeline: the top 40 fused paragraphs reranked by `BAAI/bge-reranker-v2-m3` |

## Running it

```bash
cd esg-docqa
git clone --depth 1 https://github.com/tobischimanski/ClimRetrieve data/external/ClimRetrieve   # about 1.4 GB, PDFs included
python -m evaluation.climretrieve --device cuda    # or --device cpu
```

- **GPU memory.** On a GPU, the models load directly in fp16 (about 1.3 GB). If an Ollama model fills the GPU, use
  `--device cpu`. That takes about 2.5 minutes per report.
- **Checkpointing.** Rankings are saved per report to `data/cache/climretrieve_rankings.json`, so an interrupted
  run resumes where it stopped.

Outputs:

- `results/climretrieve/summary.json`: all scores (every system, k and threshold), confidence intervals and the
  paired differences.
- `results/climretrieve/rankings.json`: the top 15 paragraphs per system and pair, for error analysis.

## Results

Pending: the full 30-report run is in progress. This section will get the final table with confidence intervals.
