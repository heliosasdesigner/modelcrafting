# Attention Score Functions

> Part of [[00 - Building GPT From Scratch]] — Deep-Dive Theory
> Related: [[07 - Self-Attention Mechanism]] | [[08 - Multi-Head Attention]]

---

## 1. Overview

The attention mechanism follows a universal pipeline:

```
scores → mask → softmax → weighted sum of values
```

The **score function** (also called "compatibility function" or "alignment function") is the part that computes how much two tokens should attend to each other. The rest of the pipeline stays the same regardless of which score function you use.

This note covers five score functions and when to use each.

---

## 2. Scaled Dot-Product (Standard)

$$s(q, k) = \frac{q \cdot k}{\sqrt{d_k}}$$

```python
scores = (q @ k.transpose(-2, -1)) * (d_k ** -0.5)  # (B, T, T)
```

This is the default in virtually all modern transformers.

### Why It Works

- The dot product naturally measures **similarity** between vectors
- High dot product → vectors point in similar directions → high attention
- Division by $\sqrt{d_k}$ normalizes variance (see [[07 - Self-Attention Mechanism]] section on scaling)

### Properties

| Property | Value |
|----------|-------|
| Time complexity | $O(T^2 \cdot d_k)$ per head |
| Parameters | 0 (beyond Q, K projections) |
| Score range | $(-\infty, +\infty)$, but $\sim \mathcal{N}(0, 1)$ after scaling |
| Hardware optimization | Excellent — fused CUDA kernels (FlashAttention, torch SDPA) |

### When to Use

- **Default choice** for all transformer architectures
- Best when you have GPU hardware with optimized attention kernels
- Works well at any scale from tiny to 175B+ parameters

---

## 3. Cosine Similarity

$$s(q, k) = \tau \cdot \frac{q \cdot k}{\|q\| \cdot \|k\|}$$

```python
def cosine_attention(q, k, v, mask=None, eps=1e-8, temperature=1.0):
    q_norm = F.normalize(q, p=2, dim=-1, eps=eps)
    k_norm = F.normalize(k, p=2, dim=-1, eps=eps)
    scores = (q_norm @ k_norm.transpose(-2, -1)) * temperature  # (B, T, T)
    if mask is not None:
        scores = scores.masked_fill(~mask, float('-inf'))
    attn = F.softmax(scores, dim=-1)
    return attn @ v
```

### Key Differences from Dot-Product

- **Bounded range**: Scores are in $[-1, 1]$ (before temperature scaling)
- **Scale-invariant**: The magnitude of Q and K doesn't affect scores — only their direction
- **Temperature**: Multiply by a learnable or fixed $\tau$ (e.g., 10) instead of dividing by $\sqrt{d_k}$

### Properties

| Property | Value |
|----------|-------|
| Score range | $[-1, 1]$ (before temperature) |
| Scale invariance | Yes — normalizes vector magnitudes |
| Extra parameters | Optional: learnable temperature $\tau$ |
| $\sqrt{d_k}$ needed? | No — normalization handles this |

### When to Use

- When you need **scale-invariant** similarity (e.g., comparing embeddings from different modalities with different magnitudes)
- Contrastive learning frameworks (CLIP, image-text matching)
- When the magnitude of embeddings carries no useful information

---

## 4. Additive / Bahdanau Attention

$$s(q, k) = v^T \tanh(W_1 q + W_2 k)$$

```python
class AdditiveAttention(nn.Module):
    def __init__(self, embed_dim, hidden_dim):
        super().__init__()
        self.w_q = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.w_k = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.v   = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, q, k, v_input, mask=None):
        # q: (B, T, E), k: (B, T, E)
        q_proj = self.w_q(q).unsqueeze(2)  # (B, T, 1, H)
        k_proj = self.w_k(k).unsqueeze(1)  # (B, 1, T, H)
        # Broadcasting: (B, T, T, H) — all pairs computed at once
        scores = self.v(torch.tanh(q_proj + k_proj)).squeeze(-1)  # (B, T, T)
        if mask is not None:
            scores = scores.masked_fill(~mask, float('-inf'))
        attn = F.softmax(scores, dim=-1)
        return attn @ v_input
```

### Key Insight

The score is computed by a **small neural network** (two linear projections + tanh + linear to scalar). This can capture **non-linear relationships** between queries and keys that a simple dot product cannot.

### Properties

| Property | Value |
|----------|-------|
| Score range | Bounded by $\tanh$ and $\|v\|$ |
| Parameters | $W_1, W_2 \in \mathbb{R}^{E \times H}$, $v \in \mathbb{R}^{H \times 1}$ |
| Non-linearity | Yes ($\tanh$) — can learn non-linear compatibility |
| $\sqrt{d_k}$ needed? | No — $\tanh$ naturally bounds output |

### When to Use

- **RNN encoder-decoder models** (the original use case by Bahdanau et al., 2014)
- **Cross-modal attention** (text-image, audio-text) where Q and K live in different spaces
- **Small models** where the extra MLP capacity helps (at large scale, dot-product is sufficient)

---

## 5. Bilinear / General (Luong-Style)

$$s(q, k) = q^T W k$$

```python
class BilinearAttention(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.W = nn.Parameter(torch.empty(embed_dim, embed_dim))
        nn.init.xavier_uniform_(self.W)

    def forward(self, q, k, v, mask=None):
        scores = (q @ self.W) @ k.transpose(-2, -1)  # (B, T, T)
        if mask is not None:
            scores = scores.masked_fill(~mask, float('-inf'))
        attn = F.softmax(scores, dim=-1)
        return attn @ v
```

### Key Insight

The matrix $W$ learns **which dimensions of Q should interact with which dimensions of K**. When $W = I$ (identity), this reduces to the plain dot product.

### Properties

| Property | Value |
|----------|-------|
| Score range | $(-\infty, +\infty)$ |
| Parameters | $W \in \mathbb{R}^{d \times d}$ |
| Reduces to dot-product when | $W = I$ |
| Can learn | Cross-dimensional correlations |

### When to Use

- When you suspect different Q and K dimensions should interact in ways the dot product can't capture
- Bilinear attention networks (BAN) for VQA (Visual Question Answering)
- When you have sufficient parameters and want maximum expressiveness in the score function

---

## 6. Negative Squared Distance (RBF / Gaussian Kernel)

$$s(q, k) = -\frac{\|q - k\|^2}{2\sigma^2}$$

```python
def rbf_attention(q, k, v, mask=None, sigma=1.0):
    # (B,T,1,D) - (B,1,T,D) → (B,T,T,D) → sum → (B,T,T)
    scores = -((q.unsqueeze(2) - k.unsqueeze(1)) ** 2).sum(-1) / (2 * sigma ** 2)
    if mask is not None:
        scores = scores.masked_fill(~mask, float('-inf'))
    attn = F.softmax(scores, dim=-1)
    return attn @ v
```

### Key Insight

Attention weight falls off **smoothly with Euclidean distance** — tokens with similar embeddings (close in vector space) get high attention, tokens far apart get low attention. This is equivalent to placing a Gaussian (RBF) kernel in the embedding space.

### Properties

| Property | Value |
|----------|-------|
| Score range | $(-\infty, 0]$ |
| Parameters | $\sigma$ (bandwidth — learnable or fixed) |
| Interpretation | Gaussian kernel in embedding space |
| Memory | High — requires expanding to (B, T, T, D) |

### When to Use

- When you want **proximity-based** attention (similar = attends)
- Kernel methods research
- Rarely used in practice for large Transformers due to memory cost

---

## 7. Comparison Table

| Function | Formula | Range | Extra Params | Speed | Best For |
|----------|---------|-------|-------------|-------|----------|
| **Scaled dot-product** | $qk^T / \sqrt{d_k}$ | $\mathbb{R}$ | 0 | Fastest | Default for everything |
| **Cosine** | $\tau \cdot \frac{qk^T}{\|q\|\|k\|}$ | $[-\tau, \tau]$ | Optional $\tau$ | Fast | Scale-invariant tasks |
| **Additive** | $v^T\tanh(W_1q + W_2k)$ | Bounded | $W_1, W_2, v$ | Slow | Small models, cross-modal |
| **Bilinear** | $q^TWk$ | $\mathbb{R}$ | $W$ | Moderate | Cross-dim interactions |
| **RBF** | $-\|q-k\|^2/2\sigma^2$ | $(-\infty, 0]$ | $\sigma$ | Slow (memory) | Proximity/kernel research |

---

## 8. The Universal Temperature Principle

Every scoring function benefits from keeping logits in a numerically safe range:

| Function | Natural Temperature | Without Temperature |
|----------|-------------------|-------------------|
| Dot-product | $\div \sqrt{d_k}$ | Variance grows with $d_k$ → softmax saturates |
| Cosine | $\times \tau$ | Scores in $[-1, 1]$ → softmax too flat |
| Additive | $\tanh$ bounds it | Usually fine, but $\|v\|$ acts as implicit temperature |
| Bilinear | $\div \sqrt{d_k}$ or LayerNorm | Same growth problem as dot-product |
| RBF | $\sigma$ controls spread | Too small $\sigma$ → one-hot; too large → uniform |

> [!important] General Principle
> Keep your attention logits in a range where softmax neither saturates (→ vanishing gradients) nor becomes too uniform (→ no information routing). The $\sqrt{d_k}$ divider is just the dot-product's specific instance of this universal rule.

---

## 9. Swapping Score Functions

All score functions plug into the same pipeline:

```python
# The pipeline is always:
scores = score_function(Q, K)             # ← swap this part
scores = scores.masked_fill(mask, -inf)   # same
attn = F.softmax(scores, dim=-1)          # same
output = attn @ V                          # same
```

You can swap the score function without changing any other part of your Transformer architecture.

---

## Related Notes

- **Core attention mechanism**: [[07 - Self-Attention Mechanism]]
- **Multiple heads with scores**: [[08 - Multi-Head Attention]]
- **Scaling discussion**: [[07 - Self-Attention Mechanism]] section 5
- **Temperature relates to generation**: [[03 - Logits, Loss & Text Generation]] — temperature in softmax
