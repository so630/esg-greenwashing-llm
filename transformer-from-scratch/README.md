# Transformer from scratch

An encoder-decoder Transformer in plain PyTorch (`Transformer.py`), written
while learning the architecture from *Attention Is All You Need*.

- Multi-head scaled dot-product attention implemented with explicit
  reshapes and permutes (no `nn.MultiheadAttention`).
- Learned positional embeddings, post-norm residual blocks, padding and
  causal masks.

## Notebooks

| Notebook | What it does |
|---|---|
| `Transformer.ipynb` | Annotated walkthrough, building each component with notes on Q/K/V, masking and the feed-forward block |
| `reversal_test.ipynb` | Sanity check: learn to reverse random token sequences. Reaches 98% exact-sequence accuracy in 10 epochs |

```python
from Transformer import Transformer
model = Transformer(src_vocab_size=8000, trg_vocab_size=8000,
                    src_pad_idx=0, trg_pad_idx=0, device="cuda")
```
