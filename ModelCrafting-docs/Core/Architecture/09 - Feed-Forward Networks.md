# Feed-Forward Networks

> Part of [[00 - Building GPT From Scratch]] — Progressive Model Stages (Stage 4)
> Previous: [[08 - Multi-Head Attention]] | Next: [[10 - Residual Connections & Layer Normalization]]
> Source: `nanogpt/gpt.py` — `SimpleFeedFoward`, `FeedFoward`

---

## 1. Why Do We Need a Feed-Forward Network?

Self-attention ([[07 - Self-Attention Mechanism]]) is powerful but has a fundamental limitation: **it's essentially a weighted average** — a linear operation over value vectors. Even with multiple heads ([[08 - Multi-Head Attention]]), the output is a linear combination of inputs.

The feed-forward network (FFN, also called MLP) adds two critical capabilities:

1. **Non-linearity**: The activation function (ReLU/GELU) enables the model to learn non-linear transformations that attention alone cannot express.

2. **Per-token computation**: While attention mixes information **across positions** (token-to-token), the FFN processes each position **independently**, mixing information **across dimensions** (feature-to-feature).

```
Attention:     Mixes information across POSITIONS  (which tokens to attend to)
Feed-Forward:  Mixes information across DIMENSIONS (what to compute per token)
```

> [!important] Complementary Roles
> Think of it this way:
> - **Attention** answers: "What information from other tokens is relevant here?"
> - **FFN** answers: "Given the gathered information, what do I compute from it?"
>
> Together, they form a complete computational unit.

---

## 2. Simple Feed-Forward (This Project's Learning Version)

```python
class SimpleFeedFoward(nn.Module):
    """A simple linear layer followed by a non-linearity"""

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, n_embd),     # same-dimensional projection
            nn.ReLU(),                       # non-linear activation
        )

    def forward(self, x):
        return self.net(x)
```

### Architecture

```
Input (B, T, n_embd=32)
    │
    ▼
nn.Linear(32, 32)    ← learnable weights W, bias b
    │
    ▼
ReLU                  ← max(0, x) — introduces non-linearity
    │
    ▼
Output (B, T, 32)
```

This is the minimal version — one linear layer + one activation. It demonstrates the concept but doesn't have the full expressiveness of the GPT-style FFN.

---

## 3. Full Feed-Forward (GPT-Style)

```python
class FeedFoward(nn.Module):
    """A simple linear layer followed by a non-linearity"""

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),     # expand: d → 4d
            nn.ReLU(),                           # non-linearity
            nn.Linear(4 * n_embd, n_embd),      # contract: 4d → d
            nn.Dropout(dropout),                 # regularization
        )
```

### Architecture — The "Expand-Contract" Pattern

```
Input (B, T, n_embd=384)
    │
    │  nn.Linear(384, 1536)     ← EXPAND by 4×
    ▼
Hidden (B, T, 1536)
    │
    │  ReLU                      ← non-linearity
    ▼
Hidden (B, T, 1536)
    │
    │  nn.Linear(1536, 384)     ← CONTRACT back to d_model
    ▼
Hidden (B, T, 384)
    │
    │  Dropout(0.2)             ← regularization
    ▼
Output (B, T, 384)
```

### Why 4× Expansion?

The inner dimension is conventionally **4 times** the model dimension. This is called the **MLP ratio**.

$$\text{FFN}(x) = W_2 \cdot \text{ReLU}(W_1 x + b_1) + b_2$$

Where $W_1 \in \mathbb{R}^{4d \times d}$ and $W_2 \in \mathbb{R}^{d \times 4d}$.

| Model | d_model | MLP Hidden | MLP Ratio |
|-------|---------|------------|-----------|
| GPT-2 | 768 | 3,072 | 4× |
| BERT | 768 | 3,072 | 4× |
| Llama-3 | 4,096 | 11,008 | 2.69× (uses SwiGLU) |
| This project | 384 | 1,536 | 4× |

> [!note] Why Not 2× or 8×?
> - **2×** provides less non-linear mixing capacity
> - **4×** is the sweet spot found empirically in the original Transformer paper
> - **8×** increases parameters and compute without proportional quality gain
> - Modern models like Llama use **SwiGLU** activation, which changes the optimal ratio to ~2.7× because the gating mechanism adds its own parameters

---

## 4. Activation Functions

### ReLU (Used in This Project)

$$\text{ReLU}(x) = \max(0, x)$$

```
     ▲ output
     │      /
     │     /
     │    /
─────┼───/──────► input
     │
     │
```

- Simple and fast
- Zero gradient for negative inputs (can cause "dead neurons")
- Used in the original Transformer

### GELU (Used in GPT-2/3)

$$\text{GELU}(x) = x \cdot \Phi(x)$$

Where $\Phi(x)$ is the standard Gaussian CDF.

```
     ▲ output
     │      /
     │    /
     │  /
─────╲/─────────► input
     │
```

- Smooth approximation of ReLU
- Non-zero gradient for small negative values
- Used in GPT-2, GPT-3, BERT

### SwiGLU (Used in Llama, PaLM)

$$\text{SwiGLU}(x) = \text{Swish}(xW_1) \otimes xW_2$$

- Gated activation — multiplies two projections element-wise
- One is "activated" (Swish), the other is a linear gate
- Better quality but requires an extra projection matrix

### Comparison

| Activation | Pros | Cons | Used By |
|-----------|------|------|---------|
| ReLU | Fast, simple | Dead neurons | Original Transformer |
| GELU | Smooth, no dead neurons | Slightly more compute | GPT-2, GPT-3, BERT |
| SwiGLU | Best quality | More parameters (3 matrices instead of 2) | Llama, PaLM, Gemma |

---

## 5. Position-Wise Processing

A critical property of the FFN: it is applied **identically and independently** to every position in the sequence.

```python
# Conceptually equivalent to:
for t in range(T):
    output[:, t, :] = FFN(input[:, t, :])  # each position processed independently
```

But in practice, the matrix multiplication handles all positions simultaneously:
```python
output = self.net(x)  # x: (B, T, C) → all T positions at once
```

### What This Means

- **No cross-position communication** in the FFN — positions don't interact
- Cross-position communication happens **only** in attention
- The FFN is like giving each token its own private neural network to process the information it gathered from attention

> [!tip] Analogy
> If attention is a **meeting** where people share information, the FFN is each person going back to their **desk** and processing the notes they took. They work independently, using the same tools (same weights), but on their own gathered information.

---

## 6. Model Architecture at Stage 4

```python
class BigramLanguageWithSimpleMultiHeadAttentionAndFeedForwardModel(nn.Module):
    def __init__(self, vocab_size, n_embd, block_size, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.sa_head = SimpleMultiHeadAttention(n_embd, n_head, head_size)
        self.ffwd = SimpleFeedFoward(n_embd)       # ← NEW
        self.lm_head = nn.Linear(n_embd, vocab_size)
```

```
Input → Token Emb + Pos Emb → Multi-Head Attention → Feed-Forward → LM Head → Logits
```

### Forward Pass

```python
def forward(self, idx, targets=None):
    B, T = idx.shape
    tok_emb = self.token_embedding_table(idx)              # (B, T, n_embd)
    pos_emb = self.position_embedding_table(torch.arange(T))  # (T, n_embd)
    x = tok_emb + pos_emb                                   # (B, T, n_embd)
    x = self.sa_head(x)    # attention: gather information   # (B, T, n_embd)
    x = self.ffwd(x)       # FFN: process information        # (B, T, n_embd)
    logits = self.lm_head(x)                                 # (B, T, vocab_size)
    ...
```

---

## 7. Parameter Count Impact

The FFN is typically the **largest component** of a transformer block by parameter count:

| Component | Parameters (n_embd=384, n_head=6) |
|-----------|-----------------------------------|
| Multi-Head Attention (Q,K,V,O) | 4 × 384 × 384 = 589,824 |
| FFN (expand + contract) | 384 × 1536 + 1536 × 384 = 1,179,648 |
| LayerNorm (×2) | 2 × 2 × 384 = 1,536 |
| **Total per block** | **~1.77M** |

The FFN accounts for roughly **2/3 of the parameters** in each transformer block!

> [!note] Where Knowledge Is Stored
> Research suggests that factual knowledge (e.g., "Paris is the capital of France") is primarily stored in the FFN weights, while attention heads primarily handle relational and structural patterns. This is why some knowledge editing techniques target FFN layers specifically.

---

## 8. FFN in the Bigger Picture

The FFN occupies a specific role in the transformer block pipeline ([[11 - The Transformer Block]]):

```
Input x
  │
  ├──► LayerNorm ──► Multi-Head Attention  (gather from context)
  │                         │
  │         + ◄─────────────┘  (residual connection)
  │
  ├──► LayerNorm ──► Feed-Forward Network  (process independently)
  │                         │
  │         + ◄─────────────┘  (residual connection)
  │
  ▼
Output
```

Without residual connections ([[10 - Residual Connections & Layer Normalization]]), stacking attention + FFN layers wouldn't work well. The residuals allow the network to be deep while maintaining gradient flow.

---

## Related Notes

- **Previous**: [[08 - Multi-Head Attention]] — The attention mechanism that precedes FFN
- **Next**: [[10 - Residual Connections & Layer Normalization]] — Making deep stacking possible
- **Combined in**: [[11 - The Transformer Block]] — Attention + FFN + residuals + norm
- **Full version in**: [[12 - Full GPT Architecture]]
- **Parameter counts**: [[16 - Hyperparameter Reference]]
