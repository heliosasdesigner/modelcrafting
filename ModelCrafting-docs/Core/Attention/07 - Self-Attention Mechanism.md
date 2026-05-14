# Self-Attention Mechanism

> Part of [[00 - Building GPT From Scratch]] — Progressive Model Stages (Stage 2)
> Previous: [[06 - The Math Behind Self-Attention]] | Next: [[08 - Multi-Head Attention]]
> Source: `nanogpt/gpt.py` — `Head`, `BigramLanguageWithSingleHeadAttentionModel`

---

## 1. From Uniform Averaging to Learned Attention

In [[06 - The Math Behind Self-Attention]], we showed that uniform averaging of past tokens can be done via matrix multiplication. Self-attention replaces **uniform weights** with **learned, data-dependent weights**.

```
Uniform:         weights = softmax(mask(zeros))         → equal attention
Self-Attention:  weights = softmax(mask(Q·K^T / √d_k))  → selective attention
```

The model learns **which tokens are relevant** to each other through the Query-Key-Value (QKV) mechanism.

---

## 2. Query, Key, Value — The Core Abstraction

Think of attention as an **information retrieval system**:

| Component | Symbol | Question It Answers | Shape |
|-----------|--------|-------------------|-------|
| **Query** | Q | "What am I looking for?" | (B, T, head_size) |
| **Key** | K | "What do I contain?" (for matching) | (B, T, head_size) |
| **Value** | V | "What information do I actually provide?" | (B, T, head_size) |

### Analogy: Library Search

Imagine each token is a person in a library:

1. **Query**: The person writes down what they're looking for on a card
2. **Key**: Every book has a label describing its contents
3. **Matching**: Compare the search card (Q) against every book label (K) — similar descriptions get high scores
4. **Value**: The actual content of the book — once you know which books are relevant, you read their content (V) and combine it

### Analogy: Database Lookup

```sql
-- Conceptually, attention is like:
SELECT weighted_sum(V)
FROM all_positions
WHERE similarity(Q_current, K_position) is high
```

---

## 3. The Projection Layers

Each token's embedding is projected into three separate subspaces:

```python
self.key   = nn.Linear(n_embd, head_size, bias=False)
self.query = nn.Linear(n_embd, head_size, bias=False)
self.value = nn.Linear(n_embd, head_size, bias=False)
```

### Why Three Separate Projections?

All three take the **same input** `x` but produce **different outputs** because they have **different learned weight matrices**:

```
x (B, T, n_embd=32)
    │
    ├── × W_Q → Q (B, T, head_size=32)   "what I want"
    ├── × W_K → K (B, T, head_size=32)   "what I offer"
    └── × W_V → V (B, T, head_size=32)   "my actual content"
```

- `W_Q` and `W_K` define the **query-key subspace** — determines *who attends to whom*
- `W_V` defines the **value subspace** — determines *what information gets communicated*
- These are **not shared** with the embedding table — they are independent learned parameters

### Why `bias=False`?

- Removes the additive bias vector from the linear projection
- Slightly simplifies the math
- Matches reference implementations (GPT-2, original Transformer)
- Empirically, including bias doesn't significantly change quality

---

## 4. The Attention Forward Pass

```python
class Head(nn.Module):
    def __init__(self, n_embd, head_size):
        super().__init__()
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape

        k = self.key(x)    # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size)

        # Step 1: Compute attention scores
        wei = q @ k.transpose(-2, -1)        # (B,T,hs) @ (B,hs,T) → (B,T,T)

        # Step 2: Scale by √d_k
        wei = wei * k.shape[-1] ** -0.5       # prevents softmax saturation

        # Step 3: Apply causal mask
        wei = wei.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )                                      # future tokens → -inf

        # Step 4: Softmax → probability distribution
        wei = F.softmax(wei, dim=-1)           # each row sums to 1

        # Step 5: Dropout
        wei = self.dropout(wei)

        # Step 6: Weighted aggregation of values
        v = self.value(x)    # (B, T, head_size)
        out = wei @ v         # (B,T,T) @ (B,T,hs) → (B,T,hs)

        return out
```

### Step-by-Step Shape Analysis

```
Input x:               (B, T, C=n_embd)

1. Project Q, K, V:    Q = (B, T, hs)
                        K = (B, T, hs)
                        V = (B, T, hs)

2. Compute scores:     Q @ K^T = (B, T, hs) @ (B, hs, T) = (B, T, T)
                        ↑ Each (T,T) matrix: score[i,j] = "how much should
                          position i attend to position j"

3. Scale:              (B, T, T) * scalar

4. Mask:               (B, T, T) — future positions become -inf

5. Softmax:            (B, T, T) — each row is a probability distribution

6. Aggregate:          (B, T, T) @ (B, T, hs) = (B, T, hs)
                        ↑ Weighted sum of value vectors
```

---

## 5. Scaling by √d_k — Why It Matters

### The Problem Without Scaling

If Q and K entries are i.i.d. ~ N(0, 1):
- The dot product of two vectors of dimension `d_k` has variance ≈ `d_k`
- With `d_k = 64`: dot products have std ≈ 8
- Large spread in logits → softmax produces **near-one-hot** distributions
- Near-one-hot → gradients vanish for non-selected tokens → training breaks

### The Fix

$$\text{scores} = \frac{Q \cdot K^T}{\sqrt{d_k}}$$

```python
wei = wei * k.shape[-1] ** -0.5  # equivalent to / sqrt(head_size)
```

Dividing by √d_k normalizes the variance back to ~1, keeping softmax outputs **diffuse**:

```
Without scaling (d_k=64):
  dot products: [-15.2, 23.7, 8.1, -11.4, ...]  (high variance)
  softmax:      [0.00,  1.00, 0.00,  0.00, ...]  (one-hot → dead gradients)

With scaling:
  dot products: [-1.9,   2.96, 1.01, -1.43, ...]  (unit variance)
  softmax:      [0.01,  0.64, 0.18,  0.02, ...]  (diffuse → healthy gradients)
```

> [!important] This is a special case of a broader principle
> Every attention scoring function benefits from a "temperature knob" that keeps logits in a safe numeric range. For dot-product, it happens to be √d_k. For other scoring functions, see [[14 - Attention Score Functions]].

---

## 6. Causal Masking — Preventing Future Leakage

### The Mask

```python
self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
```

The lower-triangular matrix enforces **autoregressive** behavior:

```
Position:  0  1  2  3  4  5  6  7

Token 0:  [1  0  0  0  0  0  0  0]   sees: only itself
Token 1:  [1  1  0  0  0  0  0  0]   sees: 0, 1
Token 2:  [1  1  1  0  0  0  0  0]   sees: 0, 1, 2
Token 3:  [1  1  1  1  0  0  0  0]   sees: 0, 1, 2, 3
   ...
Token 7:  [1  1  1  1  1  1  1  1]   sees: all positions
```

### Application

```python
wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
```

- Zeros in the mask → `-inf` in the scores
- After softmax: `exp(-inf) = 0` → zero attention weight
- Token at position `t` can **only attend to positions 0, 1, ..., t**

### Why Causal Masking?

This upholds the **autoregressive factorization**:

$$P(x_1, x_2, \ldots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_1, \ldots, x_{t-1})$$

During training, the model predicts every position simultaneously, but each prediction can only use **past context**. Without masking, the model could "cheat" by looking at the token it's supposed to predict.

> [!note] `register_buffer`
> The mask is stored as a **buffer** (not a parameter):
> - Not learned (no gradients)
> - Moves to the correct device with `model.to(device)`
> - Saved/loaded with `model.state_dict()`
>
> See [[17 - PyTorch Essentials for Transformers]] for more on buffers.

---

## 7. The Full Model — Stage 2

### Architecture

```python
class BigramLanguageWithSingleHeadAttentionModel(nn.Module):
    def __init__(self, vocab_size, n_embd, block_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.sa_head = Head(n_embd, n_embd)      # single attention head
        self.lm_head = nn.Linear(n_embd, vocab_size)
```

```
Input (B, T)
    │
    ├──► Token Embedding:    nn.Embedding(65, 32)    → (B, T, 32)
    │
    ├──► Position Embedding: nn.Embedding(8, 32)     → (T, 32)
    │
    ▼
    x = tok_emb + pos_emb    (broadcasting)           → (B, T, 32)
    │
    ▼
    Self-Attention Head       Head(32, 32)             → (B, T, 32)
    │
    ▼
    Language Model Head       nn.Linear(32, 65)        → (B, T, 65)
    │
    ▼
    Logits (B, T, vocab_size=65)
```

### Forward Pass

```python
def forward(self, idx, targets=None):
    B, T = idx.shape

    # Crop if sequence exceeds block_size (during generation)
    if T > self.position_embedding_table.num_embeddings:
        idx = idx[:, -self.position_embedding_table.num_embeddings:]
        T = idx.shape[1]

    # Embed tokens and positions
    tok_emb = self.token_embedding_table(idx)                  # (B, T, n_embd)
    pos_emb = self.position_embedding_table(torch.arange(T))   # (T, n_embd)
    x = tok_emb + pos_emb  # broadcasting: (B,T,C) + (T,C) → (B,T,C)

    # Apply self-attention
    x = self.sa_head(x)     # (B, T, n_embd)

    # Project to vocabulary
    logits = self.lm_head(x)  # (B, T, vocab_size)

    # Compute loss if targets provided
    if targets is not None:
        B, T, C = logits.shape
        loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
    else:
        loss = None

    return logits, loss
```

### Key Differences from Stage 1 ([[05 - Stage 1 - Bigram Language Model]])

| Aspect | Stage 1 (Bigram) | Stage 2 (Self-Attention) |
|--------|-----------------|--------------------------|
| Embedding output dim | vocab_size (65) | n_embd (32) — separate representation space |
| Position awareness | None | Position embedding table |
| Context | Current token only | All preceding tokens (via attention) |
| Computation | Single lookup | Lookup → attention → linear projection |
| Parameters | 4,225 | ~9,000+ (embeddings + Q/K/V + LM head) |

---

## 8. Position Embeddings

```python
self.position_embedding_table = nn.Embedding(block_size, n_embd)

# In forward:
pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))
x = tok_emb + pos_emb
```

### Why Positions Are Needed

Self-attention treats its input as an **unordered set of vectors**. Without position information:
- "the cat sat" and "sat the cat" would produce identical representations
- The model has no concept of word order, sentence structure, or distance

### How It Works

- `torch.arange(T)` generates `[0, 1, 2, ..., T-1]`
- Each position index looks up a learned vector from the position embedding table
- This vector is **added** to the token embedding (not concatenated)
- The result carries both "what token this is" and "where it is in the sequence"

> [!tip] Addition vs Concatenation
> Adding position and token embeddings is more parameter-efficient than concatenation. With addition, both embeddings share the same `n_embd` space. With concatenation, you'd need a larger subsequent layer to handle the doubled dimension. See [[13 - Positional Encoding]] for detailed comparison of positional encoding methods.

---

## 9. Context Cropping During Generation

During generation, the sequence grows beyond `block_size`:

```python
def generate(self, idx, max_new_tokens):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]  # ← crop to last block_size tokens
        logits, loss = self(idx_cond)
        # ... rest of generation loop
```

Without cropping, `torch.arange(T)` would exceed the position embedding table size (only `block_size` positions are defined), causing an index out-of-bounds error.

The model also handles this defensively in the forward pass:
```python
if T > self.position_embedding_table.num_embeddings:
    idx = idx[:, -self.position_embedding_table.num_embeddings:]
    T = idx.shape[1]
```

---

## 10. Attention as a Directed Graph

Self-attention can be visualized as a **directed graph** where tokens are nodes and attention weights are edges:

```
Input:  "The" "cat" "sat" "on"

"The":  [1.0,  0.0,  0.0,  0.0]   ← only sees itself
"cat":  [0.3,  0.7,  0.0,  0.0]   ← mostly sees itself, some "The"
"sat":  [0.1,  0.4,  0.5,  0.0]   ← attends to "cat" and itself
"on":   [0.1,  0.2,  0.3,  0.4]   ← distributed attention

Directed edges (weighted):
"The" ──0.3──► "cat"
"The" ──0.1──► "sat"
"cat" ──0.4──► "sat"
"The" ──0.1──► "on"
"cat" ──0.2──► "on"
"sat" ──0.3──► "on"
```

Each node receives a weighted combination of the values from nodes that point to it. The weights are **data-dependent** — they change based on the actual token content, not fixed positions.

> [!note] Notes from Karpathy
> - "Attention is a communication mechanism. Nodes in a directed graph looking at each other and aggregating information with a weighted sum from all nodes that point to them, with data-dependent weights."
> - "There is no notion of space. Attention simply acts over a set of vectors. This is why we need to positionally encode tokens."
> - "Each example across batch dimension is processed completely independently and never 'talk' to each other."

---

## 11. Training Results — Stage 2

With hyperparameters:

| Parameter | Value |
|-----------|-------|
| batch_size | 32 |
| block_size | 8 |
| max_iters | 5,000 |
| learning_rate | 1e-4 |
| n_embd | 32 |

The model trains and its loss curves (train + val) are plotted. Compared to Stage 1:
- Lower final loss (better predictions)
- Generated text shows more word-like patterns
- But still far from coherent text — one attention head with 8 tokens of context has limited capacity

Next improvement: add **multiple heads** ([[08 - Multi-Head Attention]]) to capture diverse patterns.

---

## Related Notes

- **Previous**: [[06 - The Math Behind Self-Attention]] — Mathematical foundation
- **Next**: [[08 - Multi-Head Attention]] — Running multiple attention heads in parallel
- **Scaling details**: [[14 - Attention Score Functions]] — Score functions and temperature
- **Position encoding**: [[13 - Positional Encoding]] — Methods for encoding position
- **Masking patterns**: [[15 - Encoder vs Decoder Architectures]] — Encoder (no mask) vs decoder (causal mask)
- **Buffers and devices**: [[17 - PyTorch Essentials for Transformers]]
