# Training Loop & Optimization

> Part of [[00 - Building GPT From Scratch]] — Foundations
> Previous: [[03 - Logits, Loss & Text Generation]] | Next: [[05 - Stage 1 - Bigram Language Model]]

---

## 1. The Training Loop

The training loop is the core algorithm that teaches the model. Every step follows the same pattern: **forward → loss → backward → update**.

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in range(max_iters):
    # ── Periodically evaluate ──────────────────────────────────
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss(model, eval_iters, ...)
        print(f"step {iter}: train loss {losses['train']:.4f}, "
              f"val loss {losses['val']:.4f}")

    # ── 1. Sample a random batch ───────────────────────────────
    xb, yb = get_batch("train", ...)

    # ── 2. Forward pass ────────────────────────────────────────
    logits, loss = model(xb, yb)

    # ── 3. Zero old gradients ──────────────────────────────────
    optimizer.zero_grad(set_to_none=True)

    # ── 4. Backward pass (compute gradients) ───────────────────
    loss.backward()

    # ── 5. Update parameters ───────────────────────────────────
    optimizer.step()
```

### Step-by-Step Breakdown

| Step | Code | What Happens |
|------|------|-------------|
| **1. Sample batch** | `get_batch("train")` | Random `(x, y)` pairs from training data. See [[02 - Batching & Data Loading]] |
| **2. Forward pass** | `model(xb, yb)` | Data flows through the model; logits and loss are computed |
| **3. Zero gradients** | `optimizer.zero_grad(set_to_none=True)` | Clears gradients from the previous step (PyTorch accumulates by default) |
| **4. Backward pass** | `loss.backward()` | Computes gradients of loss w.r.t. every parameter via backpropagation |
| **5. Update** | `optimizer.step()` | Adjusts parameters using the computed gradients and the optimizer's update rule |

> [!important] Why `zero_grad` Before `backward`?
> PyTorch **accumulates** gradients by default (adds new gradients to existing ones). This is useful for gradient accumulation across micro-batches, but for standard training you must clear them before each step. Forgetting `zero_grad` causes gradients to grow across steps, leading to exploding updates and NaN losses.

---

## 2. The AdamW Optimizer

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
```

### 2.1 What Is AdamW?

**AdamW** = **Adam** with **decoupled weight decay**. It's the standard optimizer for training transformers.

### 2.2 How Adam Works (Simplified)

Adam maintains two moving averages per parameter:

1. **First moment (momentum)** $m_t$: Exponential moving average of the gradient
   $$m_t = \beta_1 \cdot m_{t-1} + (1 - \beta_1) \cdot g_t$$

2. **Second moment (adaptive LR)** $v_t$: Exponential moving average of the squared gradient
   $$v_t = \beta_2 \cdot v_{t-1} + (1 - \beta_2) \cdot g_t^2$$

3. **Update rule**:
   $$\theta_t = \theta_{t-1} - \text{lr} \cdot \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

Where $\hat{m}_t$ and $\hat{v}_t$ are bias-corrected estimates.

### 2.3 Why AdamW Over Plain Adam?

| Feature | Adam | AdamW |
|---------|------|-------|
| Weight decay | Applied through gradient (L2 regularization) | Applied directly to weights (decoupled) |
| Behavior with large adaptive LR | Weight decay is effectively reduced | Weight decay is consistent regardless of adaptive LR |
| Result | Suboptimal regularization | Better generalization, matches true weight decay |

> [!tip] Default Hyperparameters
> PyTorch's AdamW defaults: `lr=1e-3`, `betas=(0.9, 0.999)`, `eps=1e-8`, `weight_decay=0.01`
> For transformers, common overrides: `lr=3e-4`, `weight_decay=0.1`

### 2.4 Optimizer Comparison

| Optimizer | Speed | Memory | Best For |
|-----------|-------|--------|----------|
| **SGD** | Slow convergence | Low (no state) | ConvNets with lr scheduling |
| **SGD + Momentum** | Faster | Low | Image classification |
| **Adam** | Fast convergence | 2x params (m, v) | General deep learning |
| **AdamW** | Fast + better generalization | 2x params | Transformers (standard choice) |
| **Adafactor** | Similar to Adam | ~0.5x Adam | Memory-constrained LLM training |
| **LAMB/LARS** | Good at large batch | 2x params | Distributed training with huge batches |

---

## 3. `zero_grad(set_to_none=True)`

```python
optimizer.zero_grad(set_to_none=True)
```

| Mode | What It Does | Memory | Speed |
|------|-------------|--------|-------|
| `zero_grad()` | Fills gradient tensors with zeros | Keeps allocated gradient tensors | Slightly slower |
| `zero_grad(set_to_none=True)` | Sets `.grad` to `None` | Frees gradient memory temporarily | Slightly faster |

The `set_to_none=True` variant is **more memory efficient** because it doesn't maintain zero-filled gradient tensors between steps. The next `backward()` call will allocate fresh gradients as needed.

> [!note] When NOT to use `set_to_none=True`
> If you're doing **gradient accumulation** (summing gradients across multiple micro-batches before one `step()`), you need gradients to persist. In that case, use `zero_grad()` (default) only at the start of each accumulation cycle.

---

## 4. Loss Estimation

### 4.1 Why Estimate Loss?

The loss on a single batch is noisy — it depends on which random samples were drawn. To get a stable loss measurement, we average over many batches:

```python
@torch.no_grad()
def estimate_loss(model, eval_iters, block_size, batch_size, train_data, val_data):
    out = {}
    model.eval()  # switch to evaluation mode

    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(block_size, batch_size, split, train_data, val_data)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()

    model.train()  # switch back to training mode
    return out
```

### 4.2 Key Details

**`@torch.no_grad()`**
- Disables gradient computation for the entire function
- Saves memory (no computational graph is built)
- Makes forward passes faster
- Essential for evaluation — we never want to update weights during evaluation

**`model.eval()` / `model.train()`**
- `model.eval()`: Switches behaviors that differ between training and inference:
  - **Dropout**: Disabled (all neurons active)
  - **BatchNorm**: Uses running statistics instead of batch statistics
- `model.train()`: Re-enables training-time behavior
- **Important**: `model.eval()` does NOT disable gradient computation — use `torch.no_grad()` for that

**`.item()`**
- Extracts a Python float from a single-element tensor
- `loss.item()` → `2.4531` (Python float)
- Without `.item()`, you'd store the full tensor with its computational graph, causing memory leaks

### 4.3 Interpreting the Losses

```
step 0:    train loss 4.1743, val loss 4.1798    ← random init
step 500:  train loss 2.5124, val loss 2.5891    ← learning patterns
step 1000: train loss 2.3045, val loss 2.4132    ← good progress
step 2000: train loss 2.1234, val loss 2.3567    ← starting to overfit (gap growing)
step 5000: train loss 1.8234, val loss 2.4890    ← overfitting (val loss plateaued)
```

| Signal | Meaning | Action |
|--------|---------|--------|
| Both losses decreasing | Model is learning | Continue training |
| Train ↓, Val flat | Beginning to overfit | Consider stopping, adding regularization |
| Train ↓↓, Val ↑ | Overfitting | Stop training, use best checkpoint |
| Both losses flat | Learning rate too low or model capacity maxed | Increase LR or model size |
| Loss is NaN | Numerical instability | Reduce learning rate, check for bugs |

---

## 5. Learning Rate

The learning rate controls how big each parameter update step is:

```python
learning_rate = 1e-3  # 0.001
```

### Learning Rates Used in This Project

| Stage | Learning Rate | Why |
|-------|--------------|-----|
| Stage 1 (Bigram, simple loop) | `1e-3` | Small model, simple optimization surface |
| Stage 1 (Bigram, with eval) | `1e-2` | Can be more aggressive with AdamW |
| Stages 2-4 (Self-attention) | `1e-4` | Attention is more sensitive to learning rate |
| Stage 5 (Full GPT) | `3e-4` | Standard for transformer training |

### Learning Rate Intuition

```
Too high (1e-1):   Loss oscillates wildly or diverges to NaN
                    ~~~~/\~~~~
                              ↑ overshooting the minimum

Just right (3e-4):  Smooth decrease, converges well
                    ╲__________

Too low (1e-6):     Loss decreases extremely slowly
                    ─────────── (barely moves)
```

> [!tip] In Production — Learning Rate Scheduling
> Real transformer training uses **warmup + decay**:
> 1. **Warmup** (first ~2000 steps): Linearly increase LR from 0 to peak
> 2. **Cosine decay**: Gradually decrease LR following a cosine curve
>
> This prevents early instability (warmup) and enables fine-grained convergence (decay).
> ```
> LR ▲
>    │    ╱─╲
>    │   ╱    ╲
>    │  ╱      ╲___________
>    │ ╱        cosine decay
>    │╱
>    └──────────────────────► Steps
>      warmup
> ```

---

## 6. Training Records & Visualization

The training loop stores loss values for visualization:

```python
training_records = []

# Inside the loop, at each eval_interval:
training_records.append({
    "step": iter,
    "train_loss": train_loss,
    "val_loss": val_loss,
})
```

In the Streamlit app, these records are plotted using Altair:

```python
import altair as alt

chart = alt.Chart(pd.DataFrame(training_records)).mark_line().encode(
    x=alt.X("step", title="Step"),
    y=alt.Y("train_loss", title="Loss"),
)

# Validation loss overlaid in red
val_line = alt.Chart(df).mark_line(color="red").encode(x="step", y="val_loss")

st.altair_chart(chart + val_line, use_container_width=True)
```

This produces a dual-line chart showing train (blue) and validation (red) loss curves — the key diagnostic tool for monitoring training progress.

---

## 7. Gradient Flow — How Backpropagation Works

When `loss.backward()` is called, PyTorch traces backward through the **computational graph**:

```
Loss
 │  ∂L/∂logits
 ▼
LM Head (Linear)
 │  ∂L/∂x_block
 ▼
Transformer Blocks
 ├── MLP        ← ∂L/∂W_mlp (gradients for MLP weights)
 ├── Attention   ← ∂L/∂W_Q, ∂L/∂W_K, ∂L/∂W_V
 └── LayerNorm   ← ∂L/∂γ, ∂L/∂β
 │
 ▼
Embeddings
 ├── Token Embedding  ← ∂L/∂E_tok (updates specific rows)
 └── Position Embedding ← ∂L/∂E_pos
```

After `backward()`, every parameter has a `.grad` attribute containing its gradient. Then `optimizer.step()` uses these gradients to update the parameters.

> [!note] Gradient Accumulation in Embeddings
> Embedding layers are special — only the rows corresponding to tokens in the current batch receive gradient updates. Tokens not in the batch have zero gradients. Over many batches, all rows get updated, but infrequent tokens update more slowly.

---

## 8. Putting It All Together — The Complete Training Pipeline

```
┌─────────────────────────────────────────────────────┐
│                  TRAINING PIPELINE                    │
├─────────────────────────────────────────────────────┤
│                                                       │
│  for iter in range(max_iters):                       │
│                                                       │
│    ┌─── Evaluation (every eval_interval) ──────────┐ │
│    │ @torch.no_grad() + model.eval()               │ │
│    │ Average loss over eval_iters random batches   │ │
│    │ Log train_loss and val_loss                   │ │
│    │ model.train()                                 │ │
│    └───────────────────────────────────────────────┘ │
│                                                       │
│    ┌─── Training Step ─────────────────────────────┐ │
│    │ 1. xb, yb = get_batch("train")               │ │
│    │ 2. logits, loss = model(xb, yb)     FORWARD   │ │
│    │ 3. optimizer.zero_grad(set_to_none=True)      │ │
│    │ 4. loss.backward()                  BACKWARD  │ │
│    │ 5. optimizer.step()                 UPDATE    │ │
│    └───────────────────────────────────────────────┘ │
│                                                       │
│  return model, training_records                       │
└─────────────────────────────────────────────────────┘
```

---

## Related Notes

- **Previous**: [[03 - Logits, Loss & Text Generation]] — What the model outputs
- **Next**: [[05 - Stage 1 - Bigram Language Model]] — First model to train
- **Optimizer interacts with**: [[17 - PyTorch Essentials for Transformers]] — Device management, gradient details
- **Learning rate varies by stage**: [[16 - Hyperparameter Reference]]
- **Loss estimation uses**: [[02 - Batching & Data Loading]] — `get_batch` function
