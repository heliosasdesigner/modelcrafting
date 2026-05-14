# Logits, Loss & Text Generation

> Part of [[00 - Building GPT From Scratch]] — Foundations
> Previous: [[02 - Batching & Data Loading]] | Next: [[04 - Training Loop & Optimization]]

---

## 1. What Are Logits?

**Logits** are the raw, unnormalized scores output by the model before any activation function is applied. The name comes from "log-odds" in statistics.

```python
logits = model(input_tokens)
# Example for one position: logits = [2.1, -1.3, 0.5, 0.0, -0.8, ...]
#                                      ↑A    ↑B    ↑C    ↑D    ↑E
```

### Key Properties

| Property | Description |
|----------|-------------|
| Range | Any real number: $(-\infty, +\infty)$ |
| Sum | Do NOT sum to 1 (not probabilities) |
| Interpretation | Higher value = model thinks this token is more likely |
| Shape in our model | `(B, T, C)` where C = vocab_size |

### Logits in the Bigram Model

In Stage 1 ([[05 - Stage 1 - Bigram Language Model]]), logits come directly from the embedding table:

```python
logits = self.token_embedding_table(idx)  # (B, T, vocab_size)
```

Row `i` of the embedding table = "the model's raw prediction for what follows token `i`".

In later stages ([[12 - Full GPT Architecture]]), logits come from a final linear projection:

```python
logits = self.lm_head(x)  # nn.Linear(n_embd, vocab_size) → (B, T, vocab_size)
```

---

## 2. From Logits to Probabilities — Softmax

**Softmax** converts a vector of logits into a proper probability distribution:

$$\text{softmax}(x_i) = \frac{e^{x_i}}{\sum_{j} e^{x_j}}$$

```python
probs = F.softmax(logits, dim=-1)  # (B, T, C) or (B, C)
```

### Properties After Softmax

| Property | Guaranteed |
|----------|-----------|
| All values in [0, 1] | Yes |
| Sum to exactly 1 | Yes (per position) |
| Preserves ordering | Yes — if logit_A > logit_B, then prob_A > prob_B |
| Differentiable | Yes — enables gradient-based learning |

### Worked Example

```
Logits:       [2.0,  1.0,  0.1]
Exponentials: [7.39, 2.72, 1.11]    (e^2.0, e^1.0, e^0.1)
Sum:          11.22
Probabilities:[0.66, 0.24, 0.10]    (7.39/11.22, 2.72/11.22, 1.11/11.22)
```

> [!warning] Numerical Stability
> Computing `exp(x)` for large `x` overflows. PyTorch's `F.softmax` handles this internally by subtracting `max(x)` before exponentiating — this doesn't change the result (the subtracted constant cancels in the ratio) but prevents overflow. You generally don't need to worry about this, but it's why you should always use `F.softmax` rather than implementing it manually.

### Temperature Scaling

In generation, you can control the "creativity" by dividing logits by a temperature before softmax:

```python
probs = F.softmax(logits / temperature, dim=-1)
```

| Temperature | Effect | Use Case |
|------------|--------|----------|
| `T < 1` (e.g., 0.3) | Sharper distribution → picks high-probability tokens | Factual, conservative text |
| `T = 1` | Standard softmax | Balanced generation |
| `T > 1` (e.g., 1.5) | Flatter distribution → more random choices | Creative, diverse text |
| `T → 0` | Approaches argmax (greedy) | Deterministic output |
| `T → ∞` | Approaches uniform distribution | Pure randomness |

---

## 3. Cross-Entropy Loss

### 3.1 What It Measures

**Cross-entropy loss** quantifies how far the model's predicted distribution is from the true (one-hot) distribution:

$$\text{CE}(p, q) = -\sum_{i} p_i \log(q_i)$$

Where:
- $p$ = true distribution (one-hot: 1 for the correct token, 0 elsewhere)
- $q$ = predicted distribution (softmax of logits)

Since $p$ is one-hot, this simplifies to:

$$\text{CE} = -\log(q_{\text{correct}})$$

Just the **negative log probability of the correct token**.

### 3.2 Intuition

| Model's probability for correct token | Loss | Interpretation |
|---------------------------------------|------|----------------|
| 0.99 | 0.01 | Excellent — very confident and correct |
| 0.50 | 0.69 | Mediocre — coin flip |
| 0.10 | 2.30 | Poor — correct token ranked low |
| 0.01 | 4.61 | Terrible — almost zero probability assigned |
| 1/65 ≈ 0.015 | 4.17 | Random guessing (uniform over vocab) |

### 3.3 PyTorch's `F.cross_entropy`

```python
loss = F.cross_entropy(logits, targets)
```

> [!important] PyTorch's `cross_entropy` expects specific shapes:
> - **Input (logits)**: `(N, C)` — N samples, C classes
> - **Target**: `(N,)` — integer class indices (NOT one-hot vectors)
>
> It internally computes `log_softmax` + `nll_loss` in a numerically stable way. You do NOT need to apply softmax yourself before calling it.

### 3.4 The Reshape Step

Our model outputs logits as `(B, T, C)`, but `cross_entropy` needs `(N, C)`:

```python
B, T, C = logits.shape

# Reshape: (B, T, C) → (B*T, C)
logits = logits.view(B * T, C)

# Reshape: (B, T) → (B*T)
targets = targets.view(B * T)

# Now cross_entropy can work
loss = F.cross_entropy(logits, targets)
```

**Why?** PyTorch's cross_entropy treats the first dimension as "samples" and the second as "classes". We flatten the batch and time dimensions together because every position is an independent prediction.

### 3.5 Expected Initial Loss

With untrained (random) weights, the model assigns roughly equal probability to all tokens:

$$\text{Expected loss} = -\log\left(\frac{1}{\text{vocab\_size}}\right) = -\log\left(\frac{1}{65}\right) \approx 4.17$$

> [!tip] Sanity Check
> If your initial loss is significantly different from $-\log(1/\text{vocab\_size})$, something is wrong:
> - **Much higher** (e.g., 10+): Likely a bug in the loss computation or data loading
> - **Much lower** (e.g., 1.0): Possible data leakage (model already has access to targets)
> - **Close to 4.17**: Model is initialized correctly with near-uniform predictions

---

## 4. Loss Landscape Intuition

### What the Loss Surface Looks Like

The loss function defines a high-dimensional surface over the model's parameter space:

```
Loss ▲
     │
 4.2 │ ●  (random init — near -log(1/65))
     │  ╲
 3.0 │   ╲
     │    ╲
 2.5 │     ╲───  (training progress)
     │          ╲
 2.0 │           ●  (final training loss)
     │
     └──────────────────────► Training Steps
```

- The optimizer navigates this surface, trying to find low-loss regions
- **Training loss** decreases as the model memorizes the training data
- **Validation loss** decreases as the model learns generalizable patterns
- When val loss stops decreasing while train loss keeps dropping → **overfitting**

---

## 5. Text Generation — Autoregressive Decoding

### 5.1 The Generation Loop

```python
def generate(self, idx, max_new_tokens):
    # idx: (B, T) — starting context (seed tokens)
    for _ in range(max_new_tokens):
        # 1. Forward pass — get predictions for all positions
        logits, loss = self(idx)

        # 2. Focus only on the LAST time step's prediction
        logits = logits[:, -1, :]          # (B, T, C) → (B, C)

        # 3. Convert logits to probability distribution
        probs = F.softmax(logits, dim=-1)  # (B, C)

        # 4. Sample one token from the distribution
        idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)

        # 5. Append the new token to the running sequence
        idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)

    return idx
```

### 5.2 Why Only the Last Time Step?

```python
logits = logits[:, -1, :]  # take the last position
```

The model outputs predictions at **every** position in the sequence. But during generation:
- Positions 0 to T-2 are predicting tokens we already know (they're in the input)
- Only position T-1 (the last) predicts the **next unknown token**

### 5.3 Multinomial Sampling vs Greedy Decoding

```python
# Multinomial sampling (used here)
idx_next = torch.multinomial(probs, num_samples=1)

# Greedy decoding (alternative)
idx_next = torch.argmax(probs, dim=-1, keepdim=True)
```

| Method | Behavior | Pros | Cons |
|--------|----------|------|------|
| **Multinomial** | Randomly samples proportionally to probabilities | Diverse, creative output; different each run | Can sometimes pick unlikely tokens |
| **Greedy (argmax)** | Always picks the highest-probability token | Deterministic; no "mistakes" | Repetitive, boring output; can get stuck in loops |
| **Top-k sampling** | Sample from only the top k most likely tokens | Avoids very unlikely tokens | Requires choosing k |
| **Top-p (nucleus)** | Sample from smallest set of tokens summing to probability p | Adaptive; handles varying confidence | Requires choosing p |
| **Beam search** | Maintain top-k sequences, expand all, keep best | Finds globally better sequences | Expensive; tends toward generic output |

### 5.4 The Seed Token

Generation starts with an initial context:

```python
idx = torch.zeros((1, 1), dtype=torch.long, device=device)
# Shape: (1, 1) — batch of 1, sequence of 1 token
# Value: 0 — which maps to the newline character '\n'
```

The zero token (newline) is chosen as a neutral starting point. You could also seed with a prompt:

```python
prompt = "ROMEO:"
idx = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
# Shape: (1, 6) — batch of 1, sequence of 6 tokens
```

### 5.5 Generation Shape Evolution

```
Start:    idx = (1, 1)      — just the seed token
Step 1:   idx = (1, 2)      — seed + 1 generated token
Step 2:   idx = (1, 3)      — seed + 2 generated tokens
...
Step 100: idx = (1, 101)    — seed + 100 generated tokens
```

> [!warning] Context Window Overflow
> In later stages (with positional embeddings), the sequence can grow beyond `block_size`. The model must **crop** to the last `block_size` tokens before each forward pass:
> ```python
> idx_cond = idx[:, -block_size:]  # only keep last block_size tokens
> logits, loss = self(idx_cond)
> ```
> Without this cropping, the positional embedding lookup would fail with an index out of bounds error. See [[07 - Self-Attention Mechanism]] for details.

### 5.6 Untrained vs Trained Generation

**Before training** (random weights):
```
SKIcLT;AcELMoTbvZv C?nq-QE33LGgkiSQHkWith3LF3,!orsW
```
Random gibberish — every character is equally likely.

**After training** (e.g., 5000 steps on Tiny Shakespeare):
```
ROMEO:
What say you to her?

JULIET:
I'll not be denied;
The world is not so wide.
```
Recognizable structure — character names, dialogue format, English-like text.

---

## 6. Loss vs Generation Quality

| Loss Range | Text Quality | What the Model Learned |
|-----------|-------------|----------------------|
| ~4.2 | Random characters | Nothing (uniform distribution) |
| ~3.0 | Recognizable character clusters | Common character pairs (e.g., "th", "he") |
| ~2.5 | Word-like structures | Common words and punctuation patterns |
| ~2.0 | Grammatical fragments | Word order, dialogue structure |
| ~1.5 | Coherent sentences | Long-range patterns, character consistency |
| ~1.0 | Near-fluent text | Very difficult at character level with small models |

---

## Related Notes

- **Previous**: [[02 - Batching & Data Loading]] — The data pipeline that feeds the model
- **Next**: [[04 - Training Loop & Optimization]] — How the model learns from the loss
- **Loss is computed in**: [[05 - Stage 1 - Bigram Language Model]], [[12 - Full GPT Architecture]]
- **Temperature scaling relates to**: [[14 - Attention Score Functions]] — Similar principle of controlling distribution sharpness
