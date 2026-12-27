# Environmental claim detection

This is the first stage of the pipeline: a lightweight binary classifier that
flags sentences making an environmental claim, before they reach the more
expensive LLM stages. Because it filters what the later stages see, recall
matters more than precision here. A missed claim never gets audited.

Data: [`climatebert/environmental_claims`](https://huggingface.co/datasets/climatebert/environmental_claims)
(Stammbach et al., 2022): 2,117 train / 265 validation / 265 test sentences,
about 25% positive.

The trained model is on the Hugging Face Hub:

```python
from transformers import pipeline
clf = pipeline("text-classification", model="so630/environmental-claim-filter")
clf("Our packaging is now 100% recyclable.")   # labels: claim / no_claim
```

To reproduce it:

```bash
pip install transformers datasets evaluate scikit-learn torch

# Baseline: the published checkpoint at the default 0.5 threshold
python eval_pretrained_claim_model.py

# Threshold sweep on the published checkpoint (tuned on validation, reported on test)
python improve_claim_filter.py --mode threshold_only

# Class-weighted fine-tune of climatebert/distilroberta-base-climate-f
python improve_claim_filter.py --mode train --positive_class_weight 2.0
```

| Configuration                          | Precision | Recall | F1    |
|----------------------------------------|-----------|--------|-------|
| Pretrained checkpoint, t=0.5           | 0.886     | 0.582  | 0.703 |
| Pretrained checkpoint, tuned threshold | 0.797     | 0.701  | 0.746 |
| Class-weighted retrain, t=0.5          | 0.785     | 0.925  | 0.849 |
| Class-weighted retrain, tuned threshold| 0.792     | 0.910  | 0.847 |

The optimal threshold for the pretrained checkpoint is very low, which shows
it is poorly calibrated. After class-weighted retraining, the tuned threshold
and the default threshold give almost the same result, so the retraining
largely fixed the calibration.

## `distillation/`: structured claim extraction (teacher → student)

`structured_claims_sft.jsonl` holds 663 chat-format SFT examples. Each one maps
a positive claim sentence to a structured JSON record (Pydantic-validated): claim
category, entity, metric, quantified?, target value/unit, baseline and target
year, GHG scope, vague qualifiers, and verifiability
(`verifiable` / `vague` / `aspirational`). The labels came from a teacher LLM
(Gemini 3.6 Flash). The data is meant for training a small student model to
extract auditable claim structure.

Example record:

```json
{"messages": [
  {"role": "system", "content": "You are an expert ESG auditor. ..."},
  {"role": "user", "content": "The project will make a significant contribution to the German and European hydrogen strategy ..."},
  {"role": "assistant", "content": "{\"claim_category\":\"emission_reduction\",\"quantified\":false,\"vague_qualifiers\":[\"significant contribution\"],\"verifiability\":\"vague\", ...}"}
]}
```

To regenerate it:

```bash
export GEMINI_API_KEY=...        # or --teacher_backend anthropic with ANTHROPIC_API_KEY
python distillation/distill_claims.py --output structured_claims_sft.jsonl
```

The labels are a teacher model's output, not human annotations. The sentences come from the
Environmental Claims dataset, so this file is licensed **CC-BY-NC-SA-4.0** (non-commercial,
share-alike), not the repository's MITNC-1.0 licence.
