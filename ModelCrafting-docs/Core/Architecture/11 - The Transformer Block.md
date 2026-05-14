# The Transformer Block

> Part of [[00 - Building GPT From Scratch]] — Progressive Model Stages
> Previous: [[10 - Residual Connections & Layer Normalization]] | Next: [[12 - Full GPT Architecture]]
> Source: `nanogpt/gpt.py` — `Block`

---

## 1. What Is a Transformer Block?

A **Transformer block** is the fundamental repeating unit of a Transformer. It combines all the components from the previous notes into a single, self-contained module:

1. **Multi-Head Attention** — gather information from context ([[08 - Multi-Head Attention]])
2. **Feed-Forward Network** — process gathered information ([[09 - Feed-Forward Networks]])
3. **Residual Connections** — enable gradient flow ([[10 - Residual Connections & Layer Normalization]])
4. **Layer Normalization** — stabilize training ([[10 - Residual Connections & Layer Normalization]])

The full model is built by **stacking N identical blocks** sequentially.

---

## 2. Implementation

```python
class Block(nn.Module):
    """Transformer block: communication followed by computation"""

    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)  # communication
        self.ffwd = FeedFoward(n_embd)                   # computation
        self.ln1 = nn.LayerNorm(n_embd)                  # pre-attention norm
        self.ln2 = nn.LayerNorm(n_embd)                  # pre-FFN norm

    def forward(self, x):
        x = x + self.sa(self.ln1(x))    # attention with pre-norm + residual
        x = x + self.ffwd(self.ln2(x))  # FFN with pre-norm + residual
        return x
```

---

## 3. Architecture Diagram

```
Input x (B, T, n_embd)
  │
  ├─────────────────────────────────────── skip ──────┐
  ▼                                                    │
  LayerNorm(n_embd)                                    │
  ▼                                                    │
  MultiHeadAttention(n_head, head_size)                │
  │  n_head parallel attention heads                   │
  │  output projection + dropout                       │
  ▼                                                    │
  + ◄──────────────────────────────────────────────────┘
  │
  │  x = x + Attention(LayerNorm(x))        ← "communication"
  │
  ├─────────────────────────────────────── skip ──────┐
  ▼                                                    │
  LayerNorm(n_embd)                                    │
  ▼                                                    │
  FeedForward(n_embd)                                  │
  │  Linear(n_embd, 4*n_embd)                         │
  │  ReLU                                              │
  │  Linear(4*n_embd, n_embd)                         │
  │  Dropout                                           │
  ▼                                                    │
  + ◄──────────────────────────────────────────────────┘
  │
  │  x = x + FFN(LayerNorm(x))             ← "computation"
  │
  ▼
Output x (B, T, n_embd)
```

---

## 4. Communication Followed by Computation

The block's design philosophy, as Karpathy describes it:

### Phase 1: Communication (Attention)

```python
x = x + self.sa(self.ln1(x))
```

- Tokens **talk to each other** via attention
- Each token gathers information from relevant positions
- The output at each position is a weighted combination of value vectors from all attended positions
- This is where cross-position information flow happens

### Phase 2: Computation (FFN)

```python
x = x + self.ffwd(self.ln2(x))
```

- Each token **processes independently** through the FFN
- Uses the gathered information to compute new features
- No cross-position communication — purely per-token
- This is where non-linear transformations happen

> [!tip] Analogy: Team Meeting
> 1. **Communication phase** (Attention): Everyone shares their updates and listens to relevant colleagues
> 2. **Computation phase** (FFN): Everyone goes back to their desk and works on their own tasks, using the information they gathered

---

## 5. Parameters Per Block

For the full GPT configuration (`n_embd=384, n_head=6, head_size=64`):

| Component | Parameters | Calculation |
|-----------|-----------|-------------|
| **Attention Q projections** | 147,456 | 6 heads × (384 × 64) |
| **Attention K projections** | 147,456 | 6 heads × (384 × 64) |
| **Attention V projections** | 147,456 | 6 heads × (384 × 64) |
| **Attention output proj** | 147,840 | 384 × 384 + 384 bias |
| **FFN expand (W1)** | 590,208 | 384 × 1536 + 1536 bias |
| **FFN contract (W2)** | 590,208 | 1536 × 384 + 384 bias |
| **LayerNorm 1 (γ, β)** | 768 | 2 × 384 |
| **LayerNorm 2 (γ, β)** | 768 | 2 × 384 |
| **Total per block** | **~1.77M** | |

With 6 blocks: **~10.6M parameters** just in the blocks (plus embeddings and LM head).

---

## 6. Stacking Blocks

The full model stacks N identical blocks:

```python
self.blocks = nn.Sequential(
    *[Block(n_embd, n_head=n_head) for _ in range(n_layer)]
)
```

Each block has its **own set of weights** — they are not shared. The `nn.Sequential` container passes the output of each block as the input to the next.

### What Deeper Layers Learn

Research suggests that transformer layers have a natural progression:

| Layer Position | Typical Role | What It Captures |
|----------------|-------------|-----------------|
| **Early layers** (1-2) | Surface patterns | Character/word-level patterns, positional cues |
| **Middle layers** (3-4) | Syntactic structure | Grammar, phrase structure, dependencies |
| **Later layers** (5-6) | Semantic understanding | Meaning, context, task-specific features |
| **Final layer** | Task-specific | Output distribution shaping |

> [!note] This Is a Simplification
> In practice, different heads within the same layer can capture features from any "level." The hierarchy is a tendency, not a strict rule. Some attention heads in early layers can capture surprisingly high-level patterns.

---

## 7. The Block in Context — Full Model Flow

```
Token IDs (B, T)
    │
    ▼
Token Embedding + Position Embedding
    │
    ▼
┌─── Block 1 ───────────────────────────┐
│  LayerNorm → Attention → + (residual) │
│  LayerNorm → FFN → + (residual)       │
└───────────────────────────────────────┘
    │
    ▼
┌─── Block 2 ───────────────────────────┐
│  (same structure, different weights)   │
└───────────────────────────────────────┘
    │
    ▼
    ...
    │
    ▼
┌─── Block N ───────────────────────────┐
│  (same structure, different weights)   │
└───────────────────────────────────────┘
    │
    ▼
Final LayerNorm
    │
    ▼
LM Head (Linear → vocab_size)
    │
    ▼
Logits
```

See [[12 - Full GPT Architecture]] for the complete model implementation.

---

## 8. Why This Specific Ordering?

The order **LayerNorm → SubLayer → Residual Add** (pre-norm) is deliberate:

1. **LayerNorm first**: Ensures the sub-layer (attention or FFN) receives normalized inputs, making it easier to learn
2. **Sub-layer**: Computes the transformation
3. **Residual add last**: Adds the transformation to the clean skip connection

Alternative orderings exist but are less stable:

```
Pre-norm (this project):   x = x + SubLayer(LayerNorm(x))     ← most stable
Post-norm (original):      x = LayerNorm(x + SubLayer(x))     ← needs warmup
No norm:                   x = x + SubLayer(x)                 ← diverges for deep nets
No residual:               x = SubLayer(LayerNorm(x))          ← vanishing gradients
```

---

## Related Notes

- **Previous**: [[10 - Residual Connections & Layer Normalization]] — The stabilizing techniques used in the block
- **Next**: [[12 - Full GPT Architecture]] — Stacking blocks into the complete model
- **Attention component**: [[08 - Multi-Head Attention]]
- **FFN component**: [[09 - Feed-Forward Networks]]
- **Self-attention fundamentals**: [[07 - Self-Attention Mechanism]]
