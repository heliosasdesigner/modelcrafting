# Full GPT Architecture (Stage 5)

> Part of [[00 - Building GPT From Scratch]] — Progressive Model Stages
> Previous: [[11 - The Transformer Block]] | Next: [[13 - Positional Encoding]]
> Source: `nanogpt/gpt.py` — `GPTLanguageModel`

---

## 1. The Complete Model

Stage 5 assembles everything into the full GPT architecture:

- Token + positional embeddings
- N stacked transformer blocks ([[11 - The Transformer Block]])
- Final LayerNorm
- Linear projection to vocabulary (LM head)
- Custom weight initialization

```python
class GPTLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head=n_head) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)          # final layer norm
        self.lm_head = nn.Linear(n_embd, vocab_size)  # output projection

        self.apply(self._init_weights)  # custom initialization
```

---

## 2. Full Architecture Diagram

```
Token IDs (B, T)
    │
    ├──► Token Embedding    nn.Embedding(vocab_size=65, n_embd=384)
    │    "What token is this?"
    │
    ├──► Position Embedding nn.Embedding(block_size=256, n_embd=384)
    │    "Where in the sequence is this?"
    │
    ▼
    x = tok_emb + pos_emb    (B, T, 384)
    │
    ▼
┌──── Block 1 ────────────────────────────────────────────────┐
│  x = x + MultiHeadAttention(LayerNorm(x))                   │
│         [6 heads, head_size=64, dropout=0.2]                 │
│  x = x + FeedForward(LayerNorm(x))                          │
│         [expand 384→1536, ReLU, contract 1536→384, dropout]  │
└──────────────────────────────────────────────────────────────┘
    │
    ▼
┌──── Block 2 ────────────────────────────────────────────────┐
│  (same structure, independently learned weights)             │
└──────────────────────────────────────────────────────────────┘
    │  ... (6 blocks total)
    ▼
┌──── Block 6 ────────────────────────────────────────────────┐
│  (same structure, independently learned weights)             │
└──────────────────────────────────────────────────────────────┘
    │
    ▼
    Final LayerNorm    nn.LayerNorm(384)
    │
    ▼
    LM Head            nn.Linear(384, vocab_size=65)
    │
    ▼
    Logits (B, T, 65)
    │
    ▼
    Cross-Entropy Loss (if training)
```

---

## 3. Forward Pass

```python
def forward(self, idx, targets=None):
    B, T = idx.shape

    # 1. Embeddings
    tok_emb = self.token_embedding_table(idx)                     # (B, T, n_embd)
    pos_emb = self.position_embedding_table(torch.arange(T, device=device))  # (T, n_embd)
    x = tok_emb + pos_emb                                         # (B, T, n_embd)

    # 2. Transformer blocks
    x = self.blocks(x)                                             # (B, T, n_embd)

    # 3. Final normalization
    x = self.ln_f(x)                                               # (B, T, n_embd)

    # 4. Project to vocabulary
    logits = self.lm_head(x)                                       # (B, T, vocab_size)

    # 5. Loss
    if targets is not None:
        B, T, C = logits.shape
        logits = logits.view(B * T, C)
        targets = targets.view(B * T)
        loss = F.cross_entropy(logits, targets)
    else:
        loss = None

    return logits, loss
```

### Shape Trace

```
idx:              (B, T)          integers
tok_emb:          (B, T, 384)     floats
pos_emb:          (T, 384)        floats  → broadcast to (B, T, 384)
x after add:      (B, T, 384)
x after blocks:   (B, T, 384)     same shape, different values
x after ln_f:     (B, T, 384)
logits:           (B, T, 65)      raw scores over vocabulary
```

---

## 4. Weight Initialization

```python
def _init_weights(self, module):
    if isinstance(module, nn.Linear):
        torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            torch.nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
```

Applied recursively via `self.apply(self._init_weights)`.

### Why Custom Initialization Matters

| Initialization | Effect | Problem |
|---------------|--------|---------|
| **PyTorch default** (Kaiming/Xavier) | Designed for single layers | Can be too large for deep transformers |
| **Normal(0, 0.02)** (GPT-2 style) | Small initial weights | Outputs start near zero → residuals pass through cleanly |
| **Too large** (e.g., std=1.0) | Logits are huge from the start | Softmax saturates, gradients explode |
| **Too small** (e.g., std=0.001) | Everything near zero | Gradients vanish, slow start |

### GPT-2's Init Strategy

- `std = 0.02` for all weights
- Zero-initialized biases
- Some implementations additionally scale residual projections by `1/√(2N)` where N = number of layers, to prevent the residual stream's variance from growing with depth

> [!note] `self.apply()`
> `model.apply(fn)` recursively calls `fn` on every submodule. So `_init_weights` is called on every `nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, etc. in the entire model tree. LayerNorm isn't explicitly handled because its default init (γ=1, β=0) is already correct.

---

## 5. Generation

```python
def generate(self, idx, max_new_tokens):
    for _ in range(max_new_tokens):
        # Crop to last block_size tokens (positional embedding limit)
        idx_cond = idx[:, -block_size:]

        # Forward pass
        logits, loss = self(idx_cond)

        # Take last position's prediction
        logits = logits[:, -1, :]           # (B, C)

        # Sample
        probs = F.softmax(logits, dim=-1)   # (B, C)
        idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)

        # Append
        idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)

    return idx
```

The cropping `idx[:, -block_size:]` is essential — the positional embedding table only has `block_size` entries. See [[07 - Self-Attention Mechanism]] for details.

---

## 6. Hyperparameters (Stage 5)

| Parameter | Value | Notes |
|-----------|-------|-------|
| batch_size | 64 | Doubled from earlier stages |
| block_size | 256 | 32× larger context window |
| max_iters | 5,000 | Same as Stages 2-4 |
| eval_interval | 500 | |
| learning_rate | 3e-4 | Standard for transformer training |
| n_embd | 384 | 12× larger embedding dimension |
| n_head | 6 | 6 attention heads |
| n_layer | 6 | 6 transformer blocks |
| dropout | 0.2 | Applied in attention + FFN |

### Comparison Across All Stages

| | Stage 1 | Stage 2 | Stages 3-4 | **Stage 5** |
|---|---------|---------|------------|-------------|
| block_size | 8 | 8 | 8 | **256** |
| n_embd | 32 | 32 | 32 | **384** |
| n_head | - | 1 | 4 | **6** |
| n_layer | - | - | - | **6** |
| learning_rate | 1e-2 | 1e-4 | 1e-4 | **3e-4** |

See [[16 - Hyperparameter Reference]] for detailed tables.

---

## 7. Parameter Count

| Component | Parameters |
|-----------|-----------|
| Token embedding (65 × 384) | 24,960 |
| Position embedding (256 × 384) | 98,304 |
| 6 × Transformer blocks (~1.77M each) | ~10,620,000 |
| Final LayerNorm (384 × 2) | 768 |
| LM Head (384 × 65 + 65) | 25,025 |
| **Total** | **~10.8M** |

For comparison:

| Model | Parameters |
|-------|-----------|
| This project | ~10.8M |
| GPT-2 Small | 117M |
| GPT-2 Large | 774M |
| GPT-3 | 175B |

---

## 8. What Each Component Contributes — Summary

| Component | What It Does | Without It |
|-----------|-------------|------------|
| Token embedding | Maps token IDs to dense vectors | Model can't process text |
| Position embedding | Adds order information | "cat the sat" = "the cat sat" |
| Multi-head attention | Gathers info from relevant context | Each token is isolated |
| Feed-forward network | Non-linear per-token processing | Only linear combinations |
| Residual connections | Gradient highways for deep training | Can't train >3 layers |
| Layer normalization | Stabilizes activation statistics | Training diverges |
| Weight initialization | Proper starting point | Softmax saturates immediately |
| Final LayerNorm | Consistent statistics for LM head | Unstable output distribution |
| LM Head | Projects to vocabulary size | Can't predict tokens |

Each component was introduced in a specific stage to demonstrate its contribution.

---

## 9. The `get_structure` Helper

```python
def get_structure(self):
    return {
        "token_embedding_table": self.token_embedding_table,
        "position_embedding_table": self.position_embedding_table,
        "blocks": self.blocks,
        "ln_f": self.ln_f,
        "lm_head": self.lm_head,
    }
```

Returns a dictionary of all top-level components — used by the Streamlit app to display the model architecture.

---

## Related Notes

- **Previous**: [[11 - The Transformer Block]] — The repeating unit stacked here
- **Building blocks**: [[07 - Self-Attention Mechanism]], [[08 - Multi-Head Attention]], [[09 - Feed-Forward Networks]], [[10 - Residual Connections & Layer Normalization]]
- **Position encoding**: [[13 - Positional Encoding]]
- **Hyperparameters**: [[16 - Hyperparameter Reference]]
- **Training**: [[04 - Training Loop & Optimization]]
