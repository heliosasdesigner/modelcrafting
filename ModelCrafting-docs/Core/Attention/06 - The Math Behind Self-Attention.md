# The Math Behind Self-Attention

> Part of [[00 - Building GPT From Scratch]] — Progressive Model Stages
> Previous: [[05 - Stage 1 - Bigram Language Model]] | Next: [[07 - Self-Attention Mechanism]]

---

## 1. The Goal

We want each token's representation to be a **weighted combination of preceding tokens** (including itself). This is the core idea behind attention — tokens "communicate" by aggregating information from their context.

Formally, for a sequence of token vectors $x_0, x_1, \ldots, x_{T-1}$:

$$\text{output}[t] = \sum_{i=0}^{t} w_{t,i} \cdot x_i$$

Where $w_{t,i}$ are the attention weights (summing to 1 for each position $t$).

The simplest case is **uniform averaging** — every preceding token contributes equally:

$$\text{output}[b, t] = \text{mean}(x[b, 0], x[b, 1], \ldots, x[b, t])$$

This note shows three equivalent ways to compute this, building intuition for how self-attention works.

---

## 2. Setup

```python
torch.manual_seed(42)
B, T, C = 4, 8, 2  # batch=4, time=8, channels=2
x = torch.randn(B, T, C)
```

We'll compute `xbow` (x "bag of words") — each position is the average of all preceding positions plus itself.

---

## 3. Method 1 — Naive Loop

```python
xbow = torch.zeros((B, T, C))
for b in range(B):
    for t in range(T):
        xprev = x[b, :t+1]              # shape: (t+1, C)
        xbow[b, t] = torch.mean(xprev, 0)  # average across time: (C,)
```

### What This Does

For each batch `b` and position `t`:
1. Grab all token vectors from position 0 to position t
2. Average them
3. Store the result

### Example (first batch, positions 0-3)

```
Position 0: mean(x[0,0])                     = x[0,0]
Position 1: mean(x[0,0], x[0,1])             = (x[0,0] + x[0,1]) / 2
Position 2: mean(x[0,0], x[0,1], x[0,2])     = (x[0,0] + x[0,1] + x[0,2]) / 3
Position 3: mean(x[0,0], ..., x[0,3])        = (x[0,0] + ... + x[0,3]) / 4
```

### Problem

This is **correct but slow** — Python loops over every batch and time step. We need a vectorized solution.

---

## 4. Method 2 — Lower-Triangular Matrix Multiplication

The key insight: **matrix multiplication can express weighted averages**. A lower-triangular matrix naturally implements "attend only to the past."

### Step 1: Create the Weight Matrix

```python
weights = torch.tril(torch.ones(T, T))
```

```
weights (before normalization):
[[1, 0, 0, 0, 0, 0, 0, 0],
 [1, 1, 0, 0, 0, 0, 0, 0],
 [1, 1, 1, 0, 0, 0, 0, 0],
 [1, 1, 1, 1, 0, 0, 0, 0],
 [1, 1, 1, 1, 1, 0, 0, 0],
 [1, 1, 1, 1, 1, 1, 0, 0],
 [1, 1, 1, 1, 1, 1, 1, 0],
 [1, 1, 1, 1, 1, 1, 1, 1]]
```

### Step 2: Normalize Rows

```python
weights = weights / torch.sum(weights, 1, keepdim=True)
```

```
weights (after normalization):
[[1.000, 0.000, 0.000, 0.000, ...],
 [0.500, 0.500, 0.000, 0.000, ...],
 [0.333, 0.333, 0.333, 0.000, ...],
 [0.250, 0.250, 0.250, 0.250, ...],
 [0.200, 0.200, 0.200, 0.200, ...],
 ...]
```

Each row sums to 1. Row `t` has equal weights `1/(t+1)` for positions `0..t` and zero for positions `t+1..T-1`.

### Step 3: Matrix Multiply

```python
xbow2 = weights @ x  # (T, T) @ (B, T, C) → (B, T, C)
```

> [!important] How Broadcasting Works Here
> `weights` has shape `(T, T)` and `x` has shape `(B, T, C)`.
> PyTorch broadcasts `weights` across the batch dimension:
> - For each batch `b`: `xbow2[b] = weights @ x[b]`
> - This is a `(T, T) @ (T, C) → (T, C)` matmul for each batch element

### Verification

```python
torch.allclose(xbow, xbow2)  # True!
```

Both methods produce identical results.

### Why This Works — Visual

Row 2 of the weight matrix: `[0.333, 0.333, 0.333, 0, 0, 0, 0, 0]`

Multiplying this row by `x`:
```
0.333 × x[0] + 0.333 × x[1] + 0.333 × x[2] + 0 × x[3] + ... + 0 × x[7]
= mean(x[0], x[1], x[2])
```

Exactly what Method 1 computes for position 2!

---

## 5. Method 3 — Softmax of Masked Values

This method mirrors how self-attention actually works:

### Step 1: Start with Ones (Uniform Scores)

```python
source_weights = torch.ones((T, T))
```

### Step 2: Mask Upper Triangle

```python
pre_weights1 = torch.tril(source_weights)
```

```
[[1, 0, 0, 0, 0, 0, 0, 0],
 [1, 1, 0, 0, 0, 0, 0, 0],
 [1, 1, 1, 0, 0, 0, 0, 0],
 ...]
```

### Step 3: Replace Zeros with -inf

```python
pre_weights2 = pre_weights1.masked_fill(pre_weights1 == 0, float("-inf"))
```

```
[[ 1,   -inf, -inf, -inf, ...],
 [ 1,    1,   -inf, -inf, ...],
 [ 1,    1,    1,   -inf, ...],
 ...]
```

### Step 4: Apply Softmax

```python
weights3 = F.softmax(pre_weights2, dim=-1)
```

```
[[1.000, 0.000, 0.000, 0.000, ...],
 [0.500, 0.500, 0.000, 0.000, ...],
 [0.333, 0.333, 0.333, 0.000, ...],
 ...]
```

> [!note] Why -inf Works
> `softmax(-inf) = exp(-inf) / sum = 0 / sum = 0`
>
> Setting future positions to `-inf` guarantees they get **exactly zero** weight after softmax. This is more numerically stable than manually zeroing and renormalizing.

### Step 5: Weighted Aggregation

```python
xbow3 = weights3 @ x  # (T, T) @ (B, T, C) → (B, T, C)
```

### Verification

```python
torch.allclose(xbow, xbow2)    # True
torch.allclose(xbow2, xbow3)   # True
```

All three methods are **mathematically equivalent**.

---

## 6. The Bridge to Self-Attention

Here's the critical insight — compare Method 3 with actual self-attention:

### Method 3 (Uniform Attention)

```python
weights = torch.zeros((T, T))                        # ← uniform scores (all zeros)
weights = weights.masked_fill(tril == 0, float('-inf'))
weights = F.softmax(weights, dim=-1)
output = weights @ x
```

### Actual Self-Attention

```python
weights = q @ k.transpose(-2, -1) * (d_k ** -0.5)   # ← DATA-DEPENDENT scores
weights = weights.masked_fill(tril == 0, float('-inf'))
weights = F.softmax(weights, dim=-1)
output = weights @ v                                   # ← separate value vectors
```

| Aspect | Method 3 (Uniform) | Self-Attention |
|--------|-------------------|----------------|
| **Scores** | All zeros (uniform) | `Q @ K^T / √d_k` (data-dependent) |
| **Aggregated values** | Original vectors `x` | Projected value vectors `v = V(x)` |
| **Masking** | Same `tril` mask | Same `tril` mask |
| **Softmax** | Same | Same |
| **Result** | Equal average of past tokens | **Selective** attention to relevant past tokens |

> [!important] The Key Difference
> In uniform averaging, every past token contributes equally. In self-attention, the model **learns** which past tokens are relevant by computing compatibility scores between queries and keys. A token asking "what noun did I follow?" (query) will strongly attend to a nearby noun (matching key) and ignore irrelevant tokens.

---

## 7. Visualizing the Progression

```
Method 1 (Loop):
  for each position, manually average past tokens
  ↓ equivalent but slow

Method 2 (Matrix Multiply):
  Precompute uniform weight matrix → single matmul
  ↓ equivalent but fixed weights

Method 3 (Mask + Softmax):
  Zeros → mask future → softmax → matmul
  ↓ same pipeline, but replace zeros with...

Self-Attention:
  Q·K^T → mask future → softmax → matmul with V
  ↓ data-dependent, learnable weights!
```

---

## 8. Matrix Multiplication as Information Routing

A weight matrix in attention can be thought of as a **routing table**:

```
weights[t, i] = "how much should position t listen to position i"
```

```
Token:    "The"   "cat"   "sat"   "on"    "the"   "mat"
            0       1       2       3       4       5

Position 5 ("mat") attention weights:
   [0.05,  0.10,  0.15,  0.05,  0.15,  0.50]
    "The"  "cat"  "sat"  "on"   "the"  "mat"
```

- "mat" attends most strongly to itself (0.50)
- Also attends to "sat" and "the" (0.15 each) — syntactically related
- Barely attends to "The" and "on" (0.05 each) — less relevant

> [!tip] Different Heads Learn Different Routing Patterns
> In [[08 - Multi-Head Attention]], different heads can specialize:
> - Head 1: attend to syntactically adjacent tokens
> - Head 2: attend to semantically related tokens
> - Head 3: always attend to the first token (global context)
> - Head 4: attend to the most recent few tokens (local context)

---

## 9. Efficiency — Why Matrix Multiplication Matters

| Method | Time Complexity | Parallelizable? | Hardware Optimized? |
|--------|----------------|-----------------|---------------------|
| Naive loop (Method 1) | O(B × T² × C) | No (Python loops) | No |
| Matrix multiply (Methods 2-3) | O(B × T² × C) | Yes (batched matmul) | Yes (GPU BLAS, CUDA cores) |
| FlashAttention | O(B × T² × C) but memory O(T) | Yes | Yes (tiling, fused kernels) |

The asymptotic complexity is the same, but matrix multiplication is **orders of magnitude faster** because:
- GPUs have thousands of cores optimized for parallel matmul
- Memory access patterns are coalesced (sequential reads)
- Libraries like cuBLAS are hand-tuned for maximum throughput

---

## Related Notes

- **Previous**: [[05 - Stage 1 - Bigram Language Model]] — The model we're improving
- **Next**: [[07 - Self-Attention Mechanism]] — Building on this math to create real self-attention
- **Masking details**: [[15 - Encoder vs Decoder Architectures]] — Different mask types for different architectures
- **Scaling**: [[14 - Attention Score Functions]] — The `√d_k` scaling and alternatives
