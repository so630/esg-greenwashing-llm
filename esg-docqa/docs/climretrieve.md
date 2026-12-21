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

## Fusion variants and newer embedders

`evaluation/climretrieve_fusion.py` builds more systems from cached rankings and scores them with the same
protocol:

- **`embed`** ranks paragraphs with another dense model. For Qwen3-Embedding we used a fixed task instruction,
  written once and not tuned.
- **`rerank`** caches the reranker's order of any system's top 40.
- **`score`** evaluates every combination.

A fusion is reciprocal rank fusion (k = 60) of the top 50 of each list (the reranker contributes its top 40). In
the fusions the reranker is **one vote**. In the original docqa setup, it **replaces** the hybrid's order instead.
All fusion settings were fixed in advance; nothing was tuned on ClimRetrieve.

```bash
python -m evaluation.climretrieve_fusion embed --name qwen3-0.6b --model Qwen/Qwen3-Embedding-0.6B
python -m evaluation.climretrieve_fusion rerank --name qwen3-0.6b --candidates "hybrid(bm25+qwen3-0.6b)"
python -m evaluation.climretrieve_fusion score     # writes results/climretrieve/fusion_summary.json
```

## Results

All 30 reports and 149 (report, question) pairs; relevance >= 2; query = question only. The last column is the
paired bootstrap difference in mean F1 against `text-embedding-3-large`, with its 95% CI.

| System | F1@5 | F1@10 | F1@15 | R@15 | Mean F1 | vs 3-large |
|---|---|---|---|---|---|---|
| text-embedding-3-large (published) | 0.177 | 0.166 | 0.151 | 0.416 | 0.165 | – |
| text-embedding-3-small (published) | 0.173 | 0.163 | 0.152 | 0.418 | 0.163 | – |
| BM25 | 0.161 | 0.155 | 0.142 | 0.394 | 0.153 | −0.012 [−0.033, +0.008] |
| bge-base dense | 0.163 | 0.153 | 0.147 | 0.406 | 0.154 | −0.011 [−0.028, +0.005] |
| Qwen3-Embedding-0.6B dense | 0.185 | 0.173 | 0.157 | 0.432 | 0.172 | +0.007 [−0.009, +0.024] |
| Hybrid BM25 + bge | 0.196 | 0.183 | 0.159 | 0.438 | 0.179 | +0.014 [−0.004, +0.032] |
| Hybrid BM25 + bge, reranker replaces order (original docqa) | 0.181 | 0.176 | 0.165 | 0.455 | 0.174 | +0.009 [−0.008, +0.025] |
| RRF of BM25 + bge + reranker | 0.202 | 0.186 | 0.164 | 0.453 | 0.184 | +0.019 [+0.002, +0.036] |
| Hybrid BM25 + Qwen3 | 0.210 | **0.201** | 0.169 | 0.467 | 0.193 | +0.028 [+0.011, +0.045] |
| Hybrid BM25 + Qwen3, reranker replaces order | 0.184 | 0.181 | 0.165 | 0.457 | 0.177 | +0.012 [−0.006, +0.030] |
| **RRF of BM25 + Qwen3 + reranker** | **0.229** | 0.197 | **0.171** | **0.473** | **0.199** | **+0.034 [+0.017, +0.051]** |
| RRF of BM25 + bge + Qwen3 + reranker | 0.219 | 0.196 | 0.169 | 0.467 | 0.195 | +0.030 [+0.013, +0.046] |

The best system has mean F1 0.226 at relevance >= 1 and 0.167 at relevance >= 3. For `text-embedding-3-large`
these are 0.182 and 0.143.

### Findings

- **Single retrievers are on par with OpenAI.** BM25, bge-base and Qwen3-0.6B each land within the CI of
  `text-embedding-3-large`.
- **Combining retrievers is what helps.**
  - In the top 15 of BM25 and bge, only 124 of the 495 relevant paragraphs are found by both. 71 are found by BM25
    only, 77 by bge only, and **223 (45%) by neither**.
  - RRF combines their complementary errors.
- **The reranker helps only as a vote.**
  - When it replaces the hybrid's order, results get worse for both embedders: it pulls relevant paragraphs from
    hybrid ranks 16–40 into the top 15 (50 paragraphs), but pushes more out of the top 5 than it pulls in (42 vs 33).
  - As the third list in RRF, it adds about +0.005 mean F1.
  - Which hybrid supplies its candidates barely matters: reranking the Qwen3 hybrid's top 40 instead of bge's gives
    a mean F1 of 0.198 vs 0.199.
- **Best system: RRF of BM25, Qwen3-Embedding-0.6B and bge-reranker-v2-m3.** It uses only local open models
  (≤ 0.6B parameters each) and the question alone. Its mean F1 is about 21% higher than `text-embedding-3-large`'s
  (29% at k = 5), and the difference is significant.
  - That beats the paper's best variant (0.179), which adds GPT-4 query explanations derived from expert-labelled
    examples. That 0.179 was measured on the original labels.
- **Caveats.**
  - About ten systems were compared. The best system's lower CI bound (+0.017) stays clear of zero, but the smaller
    gains should not be over-read.
  - The 45% of relevant paragraphs that no retriever ranks in its top 15 come from the vocabulary gap the paper
    describes: abstract questions, concrete answers. That gap remains the main headroom.
