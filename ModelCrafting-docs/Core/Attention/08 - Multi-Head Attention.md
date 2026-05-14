# Multi-Head Attention

> Part of [[00 - Building GPT From Scratch]] — Progressive Model Stages (Stage 3)
> Previous: [[07 - Self-Attention Mechanism]] | Next: [[09 - Feed-Forward Networks]]
> Source: `nanogpt/gpt.py` — `SimpleMultiHeadAttention`, `MultiHeadAttention`

---

## 1. Why Multiple Heads?

A single attention head learns **one set of Q/K/V projections**, which means it can only capture **one type of relationship** between tokens. Language has many simultaneous relationship types:

| Relationship Type | Example | What a Head Might Learn |
|-------------------|---------|------------------------|
| Syntactic adjacency | "the → cat" | Determiner-noun connection |
| Subject-verb agreement | "cats → are" | Long-range grammatical link |
| Semantic similarity | "king → queen" | Meaning-based association |
| Positional/local | "sat → on" | Nearby tokens (bi-gram like) |
| Punctuation patterns | ". → \n" | Formatting structure |
| Dialogue structure | "ROMEO: → ..." | Character name to speech |

**Multi-head attention** runs several attention heads **in parallel**, each with its own Q/K/V projections. The heads independently specialize in different patterns, and their outputs are concatenated.

> [!important] Analogy
> Think of it like a committee: each member (head) reads the same document (input) but focuses on different aspects. One reviews grammar, another checks facts, another looks at style. Their reports are combined for a comprehensive analysis.

---

## 2. The Dimension Constraint

```python
assert n_embd % n_head == 0, "n_embd must be divisible by n_head"
head_size = n_embd // n_head
```

**Rule**: `d_model = n_heads × d_k` (where d_k = head_size)

| n_embd | n_head | head_size | Interpretation |
|--------|--------|-----------|----------------|
| 32 | 4 | 8 | 4 heads, each operating in 8-dimensional subspace |
| 384 | 6 | 64 | 6 heads, each in 64-dimensional subspace |
| 768 | 12 | 64 | GPT-2 Small: 12 heads × 64 dims |
| 4096 | 32 | 128 | Llama-3-8B: 32 heads × 128 dims |

> [!note] Total Computation is the Same
> A single head with `head_size = n_embd` does the same amount of computation as `n_head` heads with `head_size = n_embd // n_head`. The difference is **how the capacity is allocated** — multiple smaller subspaces vs one large subspace. Empirically, multiple heads perform better because they can capture diverse patterns simultaneously.

---

## 3. Simple Multi-Head Attention (This Project)

The "simple" version just runs heads independently and concatenates:

```python
class SimpleMultiHeadAttention(nn.Module):
    """Multiple heads of self-attention in parallel"""

    def __init__(self, n_embd, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList(
            [Head(n_embd, head_size) for _ in range(num_heads)]
        )

    def forward(self, x):
        # Run each head independently
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return out
```

### Shape Flow

```
Input x: (B, T, n_embd=32)
    │
    ├──► Head 0: (B, T, 32) → (B, T, 8)
    ├──► Head 1: (B, T, 32) → (B, T, 8)
    ├──► Head 2: (B, T, 32) → (B, T, 8)
    └──► Head 3: (B, T, 32) → (B, T, 8)
    │
    │  torch.cat(dim=-1)
    ▼
Output: (B, T, 32)   ← 4 × 8 = 32 = n_embd
```

Each head:
1. Takes the full `n_embd`-dimensional input
2. Projects Q, K, V into its own `head_size`-dimensional subspace
3. Computes attention within that subspace
4. Outputs a `head_size`-dimensional result

Concatenating all heads recovers the original `n_embd` dimension.

---

## 4. Full Multi-Head Attention (GPT-Style)

The full version adds an **output projection** and **dropout**:

```python
class MultiHeadAttention(nn.Module):
    """Multiple heads of self-attention in parallel"""

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList(
            [Head(head_size) for _ in range(num_heads)]
        )
        self.proj = nn.Linear(head_size * num_heads, n_embd)  # output projection
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))  # project + regularize
        return out
```

### The Output Projection (`self.proj`)

```python
self.proj = nn.Linear(head_size * num_heads, n_embd)
```

This linear layer serves two purposes:

1. **Mixes information across heads**: Without it, each head's contribution is isolated in its own slice of the output. The projection allows the model to learn how to combine insights from different heads.

2. **Maintains dimensionality**: Maps `head_size * num_heads` back to `n_embd` (often these are equal, making it a square matrix).

> [!tip] In the Original Paper
> This is the $W_O$ matrix from "Attention is All You Need":
> $$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h) W_O$$

---

## 5. Simple vs Full — Comparison

| Feature | SimpleMultiHeadAttention | MultiHeadAttention |
|---------|------------------------|-------------------|
| Head computation | Independent per head | Independent per head |
| Output projection | None | `nn.Linear` (W_O) |
| Cross-head mixing | No | Yes (via projection) |
| Dropout | None | Yes |
| Used in | Stages 3-4 (learning) | Stage 5 (full GPT) |

### Impact on the Model

The `BigramLanguageWithSimpleMultiHeadAttentionModel` uses the simple version:

```python
class BigramLanguageWithSimpleMultiHeadAttentionModel(nn.Module):
    def __init__(self, vocab_size, n_embd, block_size, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.sa_head = SimpleMultiHeadAttention(n_embd, n_head, head_size)
        self.lm_head = nn.Linear(n_embd, vocab_size)
```

Architecture:
```
Input → Token Emb + Pos Emb → Simple Multi-Head Attention → LM Head → Logits
```

---

## 6. Efficient Implementation (Production)

In production, all heads are computed in a **single large matrix multiplication** rather than a loop:

```python
# Instead of:
heads = [Head(n_embd, head_size) for _ in range(n_head)]
out = torch.cat([h(x) for h in heads], dim=-1)

# Production systems do:
# Single projection for all heads simultaneously
W_qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)

# In forward:
QKV = x @ W_qkv.weight.T                           # (B, T, 3*n_embd)
QKV = QKV.view(B, T, n_head, 3 * head_size)        # (B, T, nH, 3*hs)
QKV = QKV.transpose(1, 2)                            # (B, nH, T, 3*hs)
Q, K, V = QKV.split(head_size, dim=-1)              # each (B, nH, T, hs)

# Attention (all heads in parallel via batch dimension)
scores = Q @ K.transpose(-2, -1) * (head_size ** -0.5)  # (B, nH, T, T)
scores = scores.masked_fill(mask, float('-inf'))
attn = F.softmax(scores, dim=-1)
context = attn @ V                                   # (B, nH, T, hs)

# Reassemble
context = context.transpose(1, 2).reshape(B, T, n_embd)  # (B, T, n_embd)
out = self.proj(context)
```

### Why This Is Faster

| Approach | Matrix Operations | GPU Utilization |
|----------|-------------------|-----------------|
| Loop over heads | `n_head` separate small matmuls | Poor — each is too small to saturate GPU |
| Single batched operation | 1 large matmul | Excellent — fully utilizes GPU parallelism |

Modern libraries (FlashAttention, `torch.nn.functional.scaled_dot_product_attention`) fuse even the attention computation (scores, mask, softmax, aggregate) into a single GPU kernel.

---

## 7. What Different Heads Learn

Research on trained transformers reveals that heads specialize:

### GPT-2 Head Specialization (Observed)

| Head | Specialization | Pattern |
|------|---------------|---------|
| Layer 0, Head 6 | Previous token | Always attends to position t-1 |
| Layer 1, Head 10 | Induction head | Copies patterns: if "AB...A" seen, predict "B" |
| Layer 5, Head 1 | Positional | Attends to specific relative positions |
| Layer 7, Head 11 | Syntactic | Attends across matching brackets/quotes |
| Layer 9, Head 6 | Semantic | Attends to semantically related tokens |

> [!note] Emergent Specialization
> Head specialization is **not designed** — it **emerges** through training. The loss function rewards any head that captures useful patterns, and gradient descent naturally pushes different heads toward different roles.

---

## 8. Hyperparameters for This Stage

| Parameter | Value | Notes |
|-----------|-------|-------|
| batch_size | 32 | Same as Stage 2 |
| block_size | 8 | Same as Stage 2 |
| max_iters | 5,000 | Same as Stage 2 |
| learning_rate | 1e-4 | Same as Stage 2 |
| n_embd | 32 | Same as Stage 2 |
| **n_head** | **4** | **New**: 4 heads of 8-dim attention |

See [[16 - Hyperparameter Reference]] for the full comparison across stages.

---

## 9. Training Results

Compared to Stage 2 (single-head):
- Multiple heads generally achieve **lower loss** with the same number of parameters
- The model captures more diverse patterns in the text
- Generated text shows improvement, though still limited by the small context and lack of feed-forward layers

The next improvement is adding a feed-forward network ([[09 - Feed-Forward Networks]]) to introduce non-linearity.

---

## Related Notes

- **Previous**: [[07 - Self-Attention Mechanism]] — Single attention head
- **Next**: [[09 - Feed-Forward Networks]] — Adding MLP for non-linearity
- **Combines with FFN in**: [[11 - The Transformer Block]]
- **Full version used in**: [[12 - Full GPT Architecture]]
- **Head specialization relates to**: [[14 - Attention Score Functions]] — Different heads might use different implicit scoring patterns
