# Retrieval-aware ESG SFT dataset

268 conversational SFT examples built from ESG-Bench. Each prompt contains the
evidence that the RAG pipeline in this repo **actually retrieved** for the
question, so training conditions match inference conditions. Plain QA pairs
would not.

## Construction

For each ESG-Bench question:

1. Company and reporting year are parsed from the sample id
   (e.g. `0_Apple 2021`) and used to restrict retrieval to that report.
2. The full pipeline runs: routing → 100-candidate retrieval →
   cross-encoder rerank → neighbour expansion.
3. The retrieved chunks are formatted with provenance headers and paired with
   the question and the answer.

## Files

| File | Answers |
|---|---|
| `sft/esg_retrieval_sft_grounded.json` | **Recommended.** Gold answers are relabelled to `not provided.` whenever the retrieved evidence does not support them (83 of 268 relabelled; 125 abstentions in total). This trains the model to answer only from what it was given. |
| `sft/esg_retrieval_sft_gold.json` | The original ESG-Bench gold answers, unchanged, including cases where retrieval missed the evidence. |

## Format

```json
{"messages": [
  {"role": "system", "content": "You are an ESG analyst.\n\nUse ONLY the retrieved evidence below.\nIf the answer is not contained in the evidence, answer exactly:\nnot provided."},
  {"role": "user", "content": "Retrieved Context:\n[Company=Apple | Report=apple-2021-3161ab752ecd | Page=7 | Chunk=apple-2021-3161ab752ecd:7:38]\n... To date, Apple has issued about $4.7 billion in green bonds. ...\n\nQuestion:\nHow much did Apple invest in renewable energy projects in 2021?"},
  {"role": "assistant", "content": "Apple invested funds from a previously issued Green Bond ... approximately $4.7 billion in Green Bonds."}
]}
```

Prompts are long: retrieved context alone is often several thousand tokens.

## Provenance and licence

> **Disclaimer:** ESG-Bench has no published licence. This repository is a
> non-commercial research and portfolio project, not a commercial product, and
> is not affiliated with the ESG-Bench authors. All rights to the ESG-Bench
> questions, answers and report content stay with their owners. The derived
> data will be taken down on request.

Questions, gold answers and report excerpts come from
[ESG-Bench](https://github.com/GateNLP/ESG_Bench) and the public sustainability
reports it is built on. Cite ESG-Bench if you use this data.

`reports.json` (the raw ESG-Bench corpus, needed for indexing) is not
included. See `../README.md` for how to obtain it.
