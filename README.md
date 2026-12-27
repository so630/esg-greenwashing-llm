# Evidence-Grounded LLMs for ESG Analysis and Greenwashing Detection

Code, datasets and results from a research internship on using LLMs to analyse
corporate ESG (Environmental, Social, Governance) reports. The long-term goal is
evidence-grounded greenwashing detection. This repository covers the building
blocks:

1. **Environmental claim detection**: a recall-oriented ClimateBERT filter
   (F1 0.703 → 0.849), available on the Hugging Face Hub as
   [`so630/environmental-claim-filter`](https://huggingface.co/so630/environmental-claim-filter).
2. **A RAG pipeline over ESG-Bench**: company- and year-aware retrieval
   over long sustainability reports, with cross-encoder reranking and
   neighbour-chunk expansion.
3. **A retrieval-aware SFT dataset**: 268 ESG-Bench questions paired with
   the evidence the pipeline actually retrieves, for training models to
   answer from that evidence or abstain.
4. **Claim verification with small agents**: one untrained 14B model, checks
   run in code and two agents that re-examine doubtful verdicts. It reaches
   84.9% on the FinDVer test set.
5. **A Transformer written from scratch** in PyTorch, used to learn the
   architecture.

## Repository layout

```
transformer-from-scratch/   Encoder-decoder Transformer in plain PyTorch + notebooks
claim-detection/            ClimateBERT claim filter (threshold tuning, class-weighted fine-tuning)
  distillation/             Teacher-distilled structured-claim dataset (663 examples) + generator
esg-rag/                    RAG pipeline, LLM evaluation harness, SFT scripts
  data/sft/                 The retrieval-aware SFT dataset (see esg-rag/data/README.md)
  results/                  Per-model evaluation results on ESG-Bench
esg-docqa/                  Evidence retrieval and claim verification
  docs/findver_report.md    What was built, what worked and what did not
```

Each folder has its own README or report.

## Headline results

**Claim detection** (Environmental Claims dataset, held-out test split)

| Configuration                            | Precision | Recall | F1        |
|------------------------------------------|-----------|--------|-----------|
| `climatebert/environmental-claims`, t=0.5 | 0.886     | 0.582  | 0.703     |
| same, threshold tuned on validation      | 0.797     | 0.701  | 0.746     |
| class-weighted retrain (pos ×2), t=0.5   | 0.785     | **0.925** | **0.849** |
| class-weighted retrain, tuned threshold  | 0.792     | 0.910  | 0.847     |

**Claim verification on FinDVer** (1,700 test claims about financial filings)

| System                                   | Accuracy | Gain |
|------------------------------------------|----------|------|
| Qwen3-14B, one plain verdict             | 79.5     |      |
| + calculation and parts checks           | 83.3     | +3.8 |
| + second look at doubtful rejections     | 84.2     | +0.9 |
| + challenger for doubtful acceptances    | **84.9** | +0.8 |

Nothing is trained, and the agents reuse the same model. The test set was used
more than once; see `esg-docqa/docs/findver_report.md` for intervals and limits.
Studies that did not improve the result are on the `side/*` branches.

**Instruction-only RAG on ESG-Bench** (270 questions; all models run locally through Ollama)

| Model           | Exact Match | Token F1 | BERTScore |
|-----------------|-------------|----------|-----------|
| Mistral 7B      | 3.70        | 33.22    | 63.21     |
| Llama 3.1 8B    | 11.11       | 32.81    | 57.61     |
| Qwen 3 8B       | 9.26        | 37.59    | 61.05     |
| Gemma 3 12B     | 7.04        | 37.57    | 66.19     |
| Qwen 3 14B      | 10.74       | 38.88    | 62.14     |
| DeepSeek R1 14B | 8.52        | 36.54    | 63.00     |

Retrieval and generation turned out to be separate bottlenecks. Models given
the right evidence still often failed to use it precisely, and scaling from
7B to 14B did not close the gap.

SFT on the retrieval-aware dataset was **not** completed. With too little
context the model lacked the evidence to answer, and with enough context the
runs did not fit in the available GPU memory. The dataset and training scripts
are released so that others with more compute can run it.

## Future direction

The next step is a multi-agent, "Society of Thought"-style auditor. A claim
detector would surface environmental claims, a retrieval/QA agent would gather
evidence, an auditor would debate whether the evidence supports each claim,
and a synthesiser would produce an evidence-backed greenwashing assessment.

## Data and licensing

> **Disclaimer:** ESG-Bench has no published licence. This repository is a
> non-commercial research and portfolio project, not a commercial product, and
> is not affiliated with the ESG-Bench authors. All rights to the ESG-Bench
> questions, answers and report content stay with their owners. The derived
> data will be taken down on request.

- Code: [MITNC-1.0](https://github.com/the-shop/mitnc), "MIT + No Claude" (see
  `LICENSE`): MIT terms for everyone except Anthropic. It covers this
  repository's own work only; the third-party data below keeps its own terms.
- `esg-rag/data/sft/` is derived from
  [ESG-Bench](https://github.com/GateNLP/ESG_Bench) (AAAI 2026). Its questions,
  gold answers and report text belong to ESG-Bench and the reporting companies.
  Cite ESG-Bench if you use it. The raw ESG-Bench corpus is not redistributed
  here.
- `claim-detection/distillation/` contains sentences from the
  [Environmental Claims dataset](https://huggingface.co/datasets/climatebert/environmental_claims)
  (Stammbach et al., 2022), labelled by Gemini 3.6 Flash as the teacher.

## References

- ESG-Bench: Benchmarking Long-Context ESG Reports for Hallucination Mitigation
- Stammbach et al., 2022. *Environmental Claim Detection*
- A3CG: Towards Robust ESG Analysis Against Greenwashing Risks
- EmeraldMind: A Knowledge Graph-Augmented Framework for Greenwashing Detection
- Reasoning Models Generate Society of Thought
- CHATREPORT: Democratizing Sustainability Disclosure Analysis through LLM-based Tools
