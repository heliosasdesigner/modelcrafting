# Positional Encoding

> Part of [[00 - Building GPT From Scratch]] — Deep-Dive Theory
> Related: [[07 - Self-Attention Mechanism]] | [[12 - Full GPT Architecture]]

---

## 1. Why Positions Need Encoding

Self-attention ([[06 - The Math Behind Self-Attention]]) treats its input as an **unordered set of vectors**. It has no inherent notion of sequence order.

```
"the cat sat on the mat"   →  same attention output as
"mat the on sat cat the"
```

Without position information, the model cannot distinguish word order, sentence structure, or distance between tokens. Positional encoding **injects order** into the representation.

---

## 2. How It Works in This Project — Learned Absolute Positions

```python
self.position_embedding_table = nn.Embedding(block_size, n_embd)

# In forward pass:
pos_emb = self.position_embedding_table(torch.arange(T, device=device))  # (T, n_embd)
x = tok_emb + pos_emb  # (B, T, n_embd)
```

### Mechanism

1. `torch.arange(T)` generates position indices: `[0, 1, 2, ..., T-1]`
2. Each position index looks up a **learned vector** from the embedding table
3. This vector is **added element-wise** to the token embedding
4. The result encodes both "what this token is" and "where it is"

### Addition vs Concatenation

| Method | Formula | Pros | Cons |
|--------|---------|------|------|
| **Addition** (used here) | `x = tok_emb + pos_emb` | No increase in dimension; shared representation space | Token and position info can interfere |
| **Concatenation** | `x = cat(tok_emb, pos_emb)` | Clean separation of token and position | Doubles the dimension; subsequent layers must be larger |

Addition is standard in Transformers because it's more parameter-efficient. The model learns to use different dimensions for token vs position information within the shared space.

---

## 3. Positional Encoding Methods

### 3.1 Learned Absolute (This Project)

```python
nn.Embedding(block_size, n_embd)
```

- Each position (0, 1, 2, ..., block_size-1) has a **separate learned vector**
- Trained jointly with the rest of the model via backpropagation
- Used in: GPT-1, GPT-2

| Pros | Cons |
|------|------|
| Simple to implement | Cannot extrapolate beyond `block_size` |
| Can learn arbitrary position patterns | Number of positions is fixed at initialization |
| Task-specific (optimized for the training data) | Each position is independent (no inductive bias about distance) |

### 3.2 Sinusoidal (Original Transformer)

From "Attention is All You Need" (Vaswani et al., 2017):

$$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$
$$PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$

```python
def sinusoidal_positional_encoding(max_len, d_model):
    pe = torch.zeros(max_len, d_model)
    position = torch.arange(0, max_len).unsqueeze(1).float()
    div_term = torch.exp(
        torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)
    )
    pe[:, 0::2] = torch.sin(position * div_term)  # even dimensions
    pe[:, 1::2] = torch.cos(position * div_term)  # odd dimensions
    return pe
```

**Intuition**: Each dimension oscillates at a different frequency. Low dimensions have long wavelengths (capture coarse position), high dimensions have short wavelengths (capture fine position). Like a binary clock, but with sinusoids.

```
dim 0 (slow):  ~~~~~~~~~~~~~~~~~~~~~~~~~~~
dim 1 (slow):  ~~~~~~~~~~~~~~~~~~~~~~~~~~~
dim 2 (faster): ~~~~~  ~~~~~  ~~~~~  ~~~~~
dim 3 (faster): ~~~~~  ~~~~~  ~~~~~  ~~~~~
dim N (fast):   ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~
```

| Pros | Cons |
|------|------|
| Can extrapolate to longer sequences than seen in training | Fixed (not learned) — may not be optimal for the task |
| Has a mathematical structure that encodes relative distance | Slightly worse than learned positions at training-length sequences |
| No parameters to learn | |

### 3.3 Rotary Position Embedding (RoPE)

Used in: Llama, Llama-2, Llama-3, Mistral, most modern LLMs.

Instead of **adding** position information, RoPE **rotates** the query and key vectors by an angle proportional to their position:

$$\text{RoPE}(x_m, m) = R_m \cdot x_m$$

Where $R_m$ is a rotation matrix parameterized by position $m$.

The key property: the dot product between rotated queries and keys depends on their **relative** position $(m - n)$, not their absolute positions.

```python
# Simplified RoPE application
def apply_rope(x, freqs):
    # x: (B, T, d)   freqs: (T, d/2)
    x_complex = torch.view_as_complex(x.reshape(*x.shape[:-1], -1, 2))
    freqs_complex = torch.polar(torch.ones_like(freqs), freqs)
    return torch.view_as_real(x_complex * freqs_complex).flatten(-2)
```

| Pros | Cons |
|------|------|
| Encodes **relative** position (distance matters, not absolute position) | More complex implementation |
| Excellent extrapolation to longer sequences | Requires modifying the attention computation |
| No extra parameters | |
| Well-understood theoretically | |

### 3.4 ALiBi (Attention with Linear Biases)

Used in: BLOOM, MPT.

Instead of encoding position in the embeddings, ALiBi adds a **linear bias** directly to the attention scores:

$$\text{score}(q_i, k_j) = q_i \cdot k_j - m \cdot |i - j|$$

Where $m$ is a head-specific slope. Tokens further apart get a larger penalty.

| Pros | Cons |
|------|------|
| Extremely simple (just add a bias to scores) | Linear decay may not model all position relationships |
| Excellent extrapolation | Each head uses a fixed decay rate |
| No extra parameters | |

---

## 4. Comparison Summary

| Method | Relative Position? | Extrapolation | Parameters | Complexity | Used By |
|--------|-------------------|---------------|------------|-----------|---------|
| **Learned absolute** | No | No | `block_size × d` | Simplest | GPT-1, GPT-2, this project |
| **Sinusoidal** | Partial | Good | 0 | Simple | Original Transformer |
| **RoPE** | Yes | Excellent | 0 | Moderate | Llama, Mistral, most modern |
| **ALiBi** | Yes | Excellent | 0 | Simple | BLOOM, MPT |
| **Relative position bias** | Yes | Limited | `O(T)` | Moderate | T5, DeBERTa |

> [!tip] Modern Best Practice
> RoPE has become the de facto standard for modern LLMs because:
> 1. It naturally encodes relative position
> 2. It extrapolates well to longer sequences (with NTK-aware scaling or YaRN)
> 3. It adds no extra parameters
> 4. It has a clean mathematical formulation

---

## 5. What Position Embeddings Learn

In a trained model with learned absolute embeddings, you can inspect what the position vectors look like:

### Similarity Structure

Nearby positions tend to have similar embeddings:
```
Position pair   Cosine similarity
(0, 1)          0.92  ← very similar
(0, 2)          0.85
(0, 5)          0.62
(0, 50)         0.31  ← less similar
(0, 200)        0.15  ← quite different
```

### Dimension Specialization

Different embedding dimensions capture different positional aspects:
- Some dimensions encode coarse position (beginning vs end)
- Some dimensions encode fine position (adjacent tokens)
- Some dimensions encode periodic patterns (useful for structured text like poetry)

---

## 6. The Limitation of Learned Absolute Encoding

```python
self.position_embedding_table = nn.Embedding(block_size, n_embd)
# block_size = 256 → can only handle positions 0-255
```

During generation, if the sequence grows beyond `block_size`, we must crop:

```python
idx_cond = idx[:, -block_size:]  # only use last 256 tokens
```

This means:
- The model has a **hard context limit** of 256 tokens
- Earlier tokens are simply **dropped** — no gradual decay, just a hard cutoff
- With character-level tokenization, 256 tokens ≈ 50 words of context

This is the primary motivation for RoPE and ALiBi in production models — they can extrapolate to longer sequences without retraining.

---

## Related Notes

- **Used in**: [[07 - Self-Attention Mechanism]] (Stage 2+), [[12 - Full GPT Architecture]]
- **Why positions are needed**: [[06 - The Math Behind Self-Attention]] — Attention treats input as unordered set
- **Context window**: [[02 - Batching & Data Loading]] — Block size determines max context
- **Architecture comparison**: [[15 - Encoder vs Decoder Architectures]]
