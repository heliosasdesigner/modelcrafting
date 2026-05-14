# Stage 1 — Bigram Language Model

> Part of [[00 - Building GPT From Scratch]] — Progressive Model Stages
> Previous: [[04 - Training Loop & Optimization]] | Next: [[06 - The Math Behind Self-Attention]]
> Source: `nanogpt/bigram.py`

---

## 1. What Is a Bigram Model?

A **bigram language model** predicts the next token based **only** on the current token. It has no memory of prior context — the prediction for token at position `t` depends solely on the token at position `t`, ignoring everything before it.

```
P(next_token | current_token)
```

This is the simplest possible language model. The name "bigram" comes from n-gram language modeling:
- **Unigram**: P(token) — frequency-based, ignores all context
- **Bigram**: P(token | previous_token) — one token of context
- **Trigram**: P(token | previous_two_tokens) — two tokens of context
- **n-gram**: P(token | previous_n-1_tokens)

> [!important] Why Start Here?
> The bigram model serves as the **baseline**. It establishes the training pipeline, loss computation, and generation loop. Every subsequent stage improves upon it by adding one architectural concept at a time, making it clear what each component contributes.

---

## 2. Architecture

The entire model is a single embedding lookup table:

```
Input tokens (B, T)
      │
      │  nn.Embedding(vocab_size, vocab_size)
      │  Lookup: token ID → row of the embedding table
      ▼
Logits (B, T, C)    where C = vocab_size = 65
      │
      │  reshape (B*T, C) for loss computation
      ▼
Cross-Entropy Loss
```

### What the Embedding Table Represents

The embedding table is a matrix of shape `(65, 65)`:

```
         Prediction for next token →
         token_0  token_1  token_2  ...  token_64
token_0  [ 0.12,  -0.34,   0.56,  ...,  -0.11 ]
token_1  [ 0.45,   0.23,  -0.67,  ...,   0.89 ]
token_2  [-0.33,   0.11,   0.44,  ...,  -0.22 ]
  ...
token_64 [ 0.78,  -0.56,   0.12,  ...,   0.33 ]
```

- **Row `i`** = the logit scores for "what comes after token `i`"
- Looking up token ID 47 returns row 47 — a vector of 65 scores
- These scores represent the model's raw prediction for every possible next character
- After softmax, they become a probability distribution over the vocabulary

> [!note] No Parameters Other Than the Embedding
> The bigram model has exactly `65 × 65 = 4,225` learnable parameters. All of them are in the single embedding table. There are no linear layers, no attention, no feed-forward networks.

---

## 3. Implementation

### 3.1 Model Class

```python
class BigramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # Each token directly reads off the logits for the next token
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        # idx: (B, T) tensor of integer token IDs
        logits = self.token_embedding_table(idx)  # (B, T, C)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)     # reshape for cross_entropy
            targets = targets.view(B * T)       # flatten targets
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, loss = self(idx)
            logits = logits[:, -1, :]              # last position: (B, C)
            probs = F.softmax(logits, dim=-1)      # probabilities: (B, C)
            idx_next = torch.multinomial(probs, num_samples=1)  # sample: (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)             # append: (B, T+1)
        return idx
```

### 3.2 Forward Pass — Detailed Walk-through

Given input `idx` with shape `(B=4, T=8)`:

**Step 1: Embedding Lookup**
```python
logits = self.token_embedding_table(idx)  # (4, 8, 65)
```
- For each of the 4×8=32 token positions, look up the corresponding row in the 65×65 table
- Result: 32 vectors of 65 logit scores each

**Step 2: Reshape for Loss** (only when training)
```python
B, T, C = logits.shape   # B=4, T=8, C=65
logits = logits.view(B * T, C)    # (32, 65) — treat each position as independent
targets = targets.view(B * T)      # (32,)    — flat list of correct answers
```
See [[03 - Logits, Loss & Text Generation]] for why this reshape is needed.

**Step 3: Compute Loss**
```python
loss = F.cross_entropy(logits, targets)  # scalar
```
Average cross-entropy across all 32 positions.

---

## 4. The `get_structure` Method

```python
def get_structure(self):
    return {
        "First Layer": "Token Embedding",
        "Second Layer": "Linear",
    }
```

This helper returns a dictionary describing the model's architecture — used by the Streamlit app for visualization.

> [!note] "Second Layer: Linear"?
> The embedding lookup can be seen as equivalent to a linear layer: multiplying a one-hot vector by the weight matrix. `one_hot(token_47) @ embedding_table` returns row 47 — the same as `embedding_table[47]`. So conceptually, the bigram model is a single linear layer from one-hot inputs to logit outputs.

---

## 5. Training the Bigram Model

### 5.1 Streamlit Demo Training (Simple Loop)

The Streamlit app first trains with a simple loop (no separate eval function):

```python
m = BigramLanguageModelSimple(vocab_size)
optimizer = torch.optim.AdamW(m.parameters(), lr=1e-3)

for steps in range(1000):
    xb, yb = get_batch("train")
    logits, loss = m(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
```

### 5.2 Full Training (with Evaluation)

The `train_model` function in `bigram.py` adds proper evaluation:

```python
model, training_records = train_model(
    model=model,
    train_data=train_data,
    val_data=val_data,
    max_iters=3000,
    eval_interval=300,
    eval_iters=200,
    block_size=8,
    batch_size=32,
    learning_rate=1e-2,
)
```

See [[04 - Training Loop & Optimization]] for the full training loop details.

### 5.3 Hyperparameters

| Parameter | Value |
|-----------|-------|
| batch_size | 32 |
| block_size | 8 |
| max_iters | 3,000 |
| eval_interval | 300 |
| learning_rate | 1e-2 |
| eval_iters | 200 |
| n_embd | 32 (not used in pure bigram) |
| optimizer | AdamW |

### 5.4 Expected Results

- **Initial loss**: ~4.17 (random, uniform over 65 chars)
- **Final loss**: ~2.5 (has learned common character transitions)
- **Training time**: Seconds on CPU

---

## 6. Generation Output

### Before Training
```
SKIcLT;AcELMoTbvZv C?nq-QE33LGgkiSQHkWith3LF3,!orsW
```
Pure random characters — every token is equally likely.

### After 1,000 Steps
```
hed.
THENE:
Hery.
Me t, ce t ar fous d
```
Some word-like patterns and line breaks, but mostly nonsensical.

### After 3,000 Steps
```
CEThimee,
Whar istelorisenomed.
Be gownd
```
Recognizable character patterns, but no real words or grammar.

> [!tip] Why the Output Is Still Bad
> The bigram model fundamentally cannot produce good text because:
> 1. **No context**: It only knows the current character, not the preceding word or sentence
> 2. **No position**: It doesn't know where in a word or sentence it is
> 3. **Tiny capacity**: Only 4,225 parameters — can only memorize 65 conditional distributions
>
> This is exactly why we need self-attention (Stage 2+) — to give the model the ability to look at multiple previous tokens when making predictions.

---

## 7. Limitations of the Bigram Approach

| Limitation | Consequence | Solved By |
|-----------|-------------|-----------|
| No context beyond current token | Can't form words or phrases | [[07 - Self-Attention Mechanism]] |
| No positional information | Same prediction regardless of position | [[13 - Positional Encoding]] |
| Embedding dim = vocab_size | Can't learn rich internal representations | Separate `n_embd` dimension (Stage 2+) |
| Single lookup table | No computation between input and output | [[09 - Feed-Forward Networks]], [[08 - Multi-Head Attention]] |
| No depth | Can't compose features | [[11 - The Transformer Block]] (stacking) |

---

## 8. The Bigram Model as a Probability Table

You can think of the trained bigram model as learning a **transition probability matrix**:

```
P(next | current):

        next →
         \n    ' '   'a'   'b'  ...  'z'
curr \n  0.01  0.05  0.03  0.02 ...  0.01
     ' ' 0.02  0.01  0.12  0.05 ...  0.03
     'a' 0.03  0.08  0.01  0.04 ...  0.02
     'b' 0.01  0.03  0.15  0.01 ...  0.01
     ...
     'z' 0.04  0.06  0.08  0.01 ...  0.01
```

Each row sums to 1 (after softmax). The model learns entries like:
- After 'q', 'u' is very likely
- After '.', newline or space is likely
- After '\n', uppercase letters are likely (start of a new line/character name)

This is essentially **smoothed character bigram statistics** of the training corpus.

---

## Related Notes

- **Previous**: [[04 - Training Loop & Optimization]] — How the training works
- **Next**: [[06 - The Math Behind Self-Attention]] — The mathematical foundation for improving this model
- **Improved by**: [[07 - Self-Attention Mechanism]] — Adds context awareness
- **Loss explained in**: [[03 - Logits, Loss & Text Generation]]
- **Data loading**: [[02 - Batching & Data Loading]]
- **Hyperparameters**: [[16 - Hyperparameter Reference]]
