# ESG-Bench RAG pipeline

Retrieval-augmented QA over long corporate sustainability reports from
[ESG-Bench](https://github.com/GateNLP/ESG_Bench).

## Pipeline

1. **Indexing** (`rag/loader.py`, `rag/build_index.py`): reports are
   chunked (512 / 128 overlap) and embedded with `BAAI/bge-base-en-v1.5`
   into one FAISS store per report. Each chunk keeps company, report, page
   and chunk-id metadata. A small "router" index of report previews is built
   alongside.
2. **Routing** (`rag/retriever.py`): pick the right report(s). Known
   company and year filter the reports first, so semantically similar text
   from *another* company's report is never returned.
3. **Retrieval**: a wide candidate pool (`candidate_k: 100`) is drawn
   because ESG questions often need several independent facts, and anything
   missed at this stage cannot be recovered later. Results from multiple
   stores are merged round-robin so that no store crowds out the others.
4. **Reranking** (`rag/reranker.py`): `BAAI/bge-reranker-base`
   cross-encoder, keep the top `k`.
5. **Neighbour expansion**: chunk ids are used to pull in adjacent chunks,
   recovering facts that were split across chunk boundaries without
   re-indexing.
6. **Generation** (`rag/llm.py`, `prompts/qa.txt`): an Ollama model answers
   **only** from the evidence, using a 4-step reasoning prompt adapted from
   ESG-Bench's CoT templates (understand → analyse → check answerability →
   answer). If the evidence is insufficient, it answers `Not provided.`

## Setup

```bash
pip install -r requirements.txt ollama
# Get the ESG-Bench corpus:
#   https://github.com/GateNLP/ESG_Bench -> conf/data/ESG-Bench(report).json
cp "/path/to/ESG_Bench/conf/data/ESG-Bench(report).json" data/reports.json
```

Run everything from this directory:

```bash
python -m rag.build_index --config conf/rag.yaml                 # build FAISS stores
python -m rag.qa "What were Apple's Scope 1 emissions?" --company Apple --year 2021
python -m testing.evaluate --dataset data/reports.json --config conf/rag.yaml  # multi-model eval
python -m rag.build_rag_sft_dataset --config conf/rag.yaml       # rebuild the SFT data
```

## Supervised fine-tuning

```bash
python sft/sft.py  --config conf/sft.yaml     # QLoRA (4-bit NF4, r=16) on Llama-3.2-3B-Instruct
python sft/eval.py --config conf/sft.yaml     # EM / F1 on the same held-out split
```

**Status:** these runs were not completed. With little context, the evidence
needed to answer was often missing. With enough context (`max_seq_len` well
above 3.5k tokens), training did not fit in consumer-GPU memory. Contributions
with more compute are welcome.

## Results

`results/<model>/aggregated_results.json` holds EM, token F1 and BERTScore over
the 270 ESG-Bench questions. `results_per_example.json` holds each prediction
next to its gold answer. See the top-level README for the table.

The retrieval changes (round-robin merge, larger candidate pool, neighbour
expansion) came from analysing failure cases, not from controlled ablations,
so no per-change numbers are reported.
