# Batching & Data Loading

> Part of [[00 - Building GPT From Scratch]] — Foundations
> Previous: [[01 - Data Preparation & Tokenization]] | Next: [[03 - Logits, Loss & Text Generation]]

---

## 1. Core Concepts

### 1.1 Block Size (Context Length)

**Block size** is the maximum number of tokens the model "sees" at once during training or inference.

```python
block_size = 8  # maximum context length for predictions
```

| Term | Meaning | Typical Variable Name |
|------|---------|----------------------|
| **Block size** | Length of token sequences in one forward pass | `block_size` |
| **Context window** | Maximum tokens the model attends to | `context_window`, `ctx_len` |
| **Sequence length** | Actual length of a given input (may be ≤ block_size) | `seq_len`, `T` |

> [!important] Block Size vs Context Window
> In GPT-style models, `block_size` usually equals the context window. In this codebase, they're the same value. In some architectures (e.g., sliding window attention), the context window can be smaller than the total sequence length.

### 1.2 How Training Samples Are Created

A training sample is a slice of the data, with the **target** being the input shifted by one position:

```python
x = train_data[i : i + block_size]          # input:  positions i   to i+7
y = train_data[i + 1 : i + block_size + 1]  # target: positions i+1 to i+8
```

**Concrete example** with `block_size = 8`:
```
Position:    0    1    2    3    4    5    6    7    8
Data:       [18,  47,  56,  57,  58,   1,  15,  47,  58, ...]
Input  x:   [18,  47,  56,  57,  58,   1,  15,  47]
Target y:   [47,  56,  57,  58,   1,  15,  47,  58]
```

### 1.3 Multiple Training Examples Per Sample

One `(x, y)` pair with `block_size = 8` actually contains **8 implicit training examples**, because the model learns to predict at every position:

```
Context: [18]                                    → predict 47
Context: [18, 47]                                → predict 56
Context: [18, 47, 56]                            → predict 57
Context: [18, 47, 56, 57]                        → predict 58
Context: [18, 47, 56, 57, 58]                    → predict 1
Context: [18, 47, 56, 57, 58, 1]                 → predict 15
Context: [18, 47, 56, 57, 58, 1, 15]             → predict 47
Context: [18, 47, 56, 57, 58, 1, 15, 47]         → predict 58
```

This is efficient — a single forward pass produces predictions at all 8 positions, and the loss is computed across all of them simultaneously.

> [!tip] Why This Works
> The **causal mask** (explained in [[07 - Self-Attention Mechanism]]) ensures that the prediction at position `t` can only use information from positions `0..t`. So the model genuinely learns to predict with contexts of length 1, 2, 3, ... up to `block_size`. This also means the model is robust at inference time regardless of how much context is available.

---

## 2. The `get_batch` Function

### 2.1 Implementation

```python
def get_batch(split):
    # Select the appropriate data split
    data = train_data if split == "train" else val_data

    # Generate random starting positions for each sequence in the batch
    ix = torch.randint(len(data) - block_size, (batch_size,))

    # Stack input sequences into a (batch_size, block_size) tensor
    x = torch.stack([data[i : i + block_size] for i in ix])

    # Stack target sequences (shifted by 1) into a (batch_size, block_size) tensor
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])

    return x, y
```

### 2.2 Step-by-Step Breakdown

**Step 1: Random starting positions**
```python
ix = torch.randint(len(data) - block_size, (batch_size,))
# Example with batch_size=4: ix = tensor([76432, 192845, 58123, 401293])
```
- Generates `batch_size` random integers in `[0, len(data) - block_size)`
- The upper bound ensures we don't read past the end of the data
- Each integer is a starting position for one sequence in the batch

**Step 2: Build input tensor**
```python
x = torch.stack([data[i : i + block_size] for i in ix])
# Shape: (batch_size, block_size) = (4, 8)
```
- For each starting position, slice out `block_size` consecutive tokens
- `torch.stack` combines them into a 2D tensor

**Step 3: Build target tensor**
```python
y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
# Shape: (batch_size, block_size) = (4, 8)
```
- Same positions, but shifted by 1 — each target is the "next token"

### 2.3 Visual Example

With `batch_size=4`, `block_size=8`:

```
Batch 0: x=[18, 47, 56, 57, 58,  1, 15, 47]   y=[47, 56, 57, 58,  1, 15, 47, 58]
Batch 1: [52, 58, 40, 53,  1, 58, 46, 43]      [58, 40, 53,  1, 58, 46, 43,  1]
Batch 2: [ 1, 39, 52, 43, 52, 42,  1, 58]      [39, 52, 43, 52, 42,  1, 58, 46]
Batch 3: [47, 41, 43,  1, 53, 44,  1, 39]      [41, 43,  1, 53, 44,  1, 39,  1]
```

Each row is an independent sequence from a random position in the training data.

---

## 3. Tensor Shape Notation

Throughout this codebase, three dimension variables appear everywhere:

| Symbol | Meaning | Typical Values |
|--------|---------|----------------|
| **B** | Batch size — number of independent sequences | 4, 32, 64 |
| **T** | Time steps — sequence length (≤ block_size) | 8, 256 |
| **C** | Channels — embedding dimension or vocab size | 32, 65, 384 |

### Shape Through the Model

```
get_batch output:     x = (B, T)        integers
                      y = (B, T)        integers

After embedding:      x = (B, T, C)     floats  (C = n_embd)
After attention:      x = (B, T, C)     floats
After LM head:        x = (B, T, V)     floats  (V = vocab_size)

For loss computation:
  logits reshaped:    (B*T, V)          floats
  targets reshaped:   (B*T,)            integers
```

> [!note] Why C Changes Meaning
> In the bigram model (Stage 1), `C = vocab_size` because the embedding maps directly to logit scores. In later stages, `C = n_embd` (a separate embedding dimension), and a final `nn.Linear` maps from `n_embd` → `vocab_size`.

---

## 4. Batch Size — Intuition & Trade-offs

**Batch size** controls how many independent sequences are processed in parallel per training step.

```python
batch_size = 32  # process 32 sequences simultaneously
```

### Trade-offs

| Batch Size | Pros | Cons |
|-----------|------|------|
| **Small** (4-16) | Lower memory usage; noisier gradients can help escape local minima | Slower training (fewer parallel computations); unstable loss curves |
| **Medium** (32-128) | Good balance of speed and stability | Moderate memory usage |
| **Large** (256-4096) | Stable gradient estimates; efficient GPU utilization | Higher memory; can converge to sharp (less generalizable) minima; may need learning rate warmup |

### What Happens in One Training Step

With `batch_size=32` and `block_size=8`:
- **32 random positions** are sampled from the training data
- Each position yields **8 context-target pairs**
- Total: **32 × 8 = 256 predictions** per step
- Loss is averaged over all 256 predictions
- One backward pass updates all model parameters

---

## 5. The `get_batch` Variants in This Codebase

The codebase has two versions of `get_batch`:

### Version 1 — `bigram.py` (Stage 1)

```python
def get_batch(data, block_size, batch_size, split, train_data, val_data):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x, y
```
- Takes all parameters explicitly
- Does NOT move data to device (stays on CPU)

### Version 2 — `gpt.py` (Stages 2-5)

```python
def get_batch(block_size, batch_size, split, train_data, val_data):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    x, y = x.to(device), y.to(device)  # ← moves to GPU if available
    return x, y
```
- Slightly different signature (no redundant `data` param)
- **Moves tensors to device** — important for GPU training

> [!warning] Device Mismatch
> All tensors in a computation must be on the **same device**. If the model is on CUDA but the batch is on CPU, PyTorch will throw a `RuntimeError`. The `gpt.py` version handles this with `.to(device)`. See [[17 - PyTorch Essentials for Transformers]] for more on device management.

---

## 6. Why Random Sampling (Not Sequential)?

The `get_batch` function samples **random** starting positions, not sequential chunks.

**Why not iterate through the data sequentially?**

1. **Stochastic gradient descent** works best with independent, identically distributed (i.i.d.) samples. Sequential chunks are highly correlated — adjacent batches share almost all their tokens.

2. **Prevents overfitting to ordering** — the model doesn't memorize the specific sequence order of the training data.

3. **Better gradient estimates** — random samples from across the dataset give a more representative gradient signal than a localized sequential window.

4. **Simplicity** — no need to track position in the dataset or handle epoch boundaries.

> [!tip] Epochs vs Iterations
> This codebase uses a **fixed number of iterations** (`max_iters`) rather than epochs. Since each batch samples randomly, some data may be seen multiple times while other data may never be seen. For small datasets like Tiny Shakespeare, this is fine. For large-scale training, epoch-based sampling with proper shuffling ensures complete data coverage.

---

## 7. Data Loading in Production

For comparison, here's how production models handle data loading differently:

| Aspect | This Project | Production (e.g., GPT-3) |
|--------|-------------|--------------------------|
| Sampling | Random positions | Shuffled documents, packed sequences |
| Batching | Simple stack | Dynamic batching, sequence packing |
| Data format | Single text file in memory | Tokenized binary files (memory-mapped) |
| Workers | Single-threaded | `DataLoader` with multiple workers |
| Prefetching | None | GPU prefetch pipeline |
| Sequence packing | No (fixed block_size) | Yes (fill blocks with multiple documents, separated by `<EOS>`) |

---

## Related Notes

- **Previous**: [[01 - Data Preparation & Tokenization]] — How the raw text becomes tokens
- **Next**: [[03 - Logits, Loss & Text Generation]] — What the model outputs and how loss is computed
- **Used by**: [[04 - Training Loop & Optimization]] — The training loop calls `get_batch` every step
- **Context window relates to**: [[07 - Self-Attention Mechanism]] — The causal mask operates within the block_size window
