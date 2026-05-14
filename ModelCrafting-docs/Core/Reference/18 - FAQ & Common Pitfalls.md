# FAQ & Common Pitfalls

> Part of [[00 - Building GPT From Scratch]] — Reference
> Related: All notes in this vault

---

## 1. Conceptual FAQ

### Embeddings & Representations

| Question | Answer | See Also |
|----------|--------|----------|
| Do embeddings carry context? | **No** — not before the first attention layer. Token embeddings are static lookup vectors. The same token always maps to the same vector, regardless of surrounding tokens. Context is added by attention layers. | [[07 - Self-Attention Mechanism]] |
| Why are token and position embeddings added, not concatenated? | Addition is more parameter-efficient — both embeddings share the same `n_embd` space. The model learns to partition dimensions between token and position information. Concatenation would double the input dimension for subsequent layers. | [[13 - Positional Encoding]] |
| What does the embedding table actually store? | In Stage 1: logit scores for the next token (65×65 matrix). In Stages 2+: learned dense representations (vocab_size × n_embd). These vectors don't have human-interpretable dimensions — they're learned feature spaces. | [[05 - Stage 1 - Bigram Language Model]] |

### Attention Mechanism

| Question | Answer | See Also |
|----------|--------|----------|
| Is `Q · K` the only similarity function? | **No.** Cosine, additive (Bahdanau), bilinear, and RBF are alternatives. Scaled dot-product is the fastest due to hardware optimization. | [[14 - Attention Score Functions]] |
| Do `W_Q`, `W_K`, `W_V` share weights with the embedding? | **No.** They are independent `nn.Linear` layers with their own learned parameters. Each projects into a different subspace. | [[07 - Self-Attention Mechanism]] |
| Why does each head have its own Q, K, V? | Different heads specialize in different patterns (syntax, semantics, local, long-range). Shared weights would force all heads to look at the same thing. | [[08 - Multi-Head Attention]] |
| What is `bias=False` in attention projections? | Removes the additive bias vector. Simplifies math and matches reference implementations. The quality impact is minimal. | [[07 - Self-Attention Mechanism]] |
| Can attention learn multi-token concepts like "Eiffel Tower"? | Yes, but only indirectly — only if doing so reduces the loss. There's no direct supervision on what attention patterns should form. The model discovers useful patterns through gradient descent. | — |

### Architecture

| Question | Answer | See Also |
|----------|--------|----------|
| Does the MLP (FFN) memorize distances? | **No.** It is a position-wise (per-token) non-linear mixer. It processes each position independently and has no access to positional or distance information. | [[09 - Feed-Forward Networks]] |
| Why pre-norm over post-norm? | More stable training, especially for deep models. The residual path stays clean (no normalization in the skip connection). Used by GPT-2/3 and most modern LLMs. | [[10 - Residual Connections & Layer Normalization]] |
| What happens if residuals are removed? | Deep networks (>3 layers) become very hard to train. Gradients vanish through the depth, early layers barely update. Performance drops sharply. | [[10 - Residual Connections & Layer Normalization]] |
| Why 4× expansion in FFN? | Empirical finding from the original Transformer paper. Provides enough non-linear mixing capacity without excessive parameters. Modern SwiGLU activations use ~2.7× instead. | [[09 - Feed-Forward Networks]] |

---

## 2. Training & Loss FAQ

| Question | Answer | See Also |
|----------|--------|----------|
| Why is the initial loss ~4.17? | $-\log(1/65) \approx 4.17$. With random weights, the model assigns ~uniform probability across all 65 characters. | [[03 - Logits, Loss & Text Generation]] |
| Why reshape logits for `cross_entropy`? | PyTorch's `F.cross_entropy` expects `(N, C)` input and `(N,)` target, not `(B, T, C)`. We flatten batch and time into one dimension. | [[03 - Logits, Loss & Text Generation]] |
| Why `set_to_none=True` in `zero_grad`? | More memory efficient — sets gradients to `None` instead of allocating zero-filled tensors. The next `backward()` creates fresh gradients. | [[04 - Training Loop & Optimization]] |
| What does `model.eval()` do? | Switches off dropout and changes batchnorm behavior. Does **NOT** disable gradient computation. Use `torch.no_grad()` for that. | [[17 - PyTorch Essentials for Transformers]] |
| Why AdamW over plain Adam? | AdamW decouples weight decay from the gradient update, leading to better regularization and generalization. It's the standard optimizer for transformers. | [[04 - Training Loop & Optimization]] |
| Why does training diverge without `√d_k` scaling? | Softmax saturates → near-one-hot attention weights → vanishing gradients for non-selected tokens → parameters stop updating → loss stalls or diverges. | [[07 - Self-Attention Mechanism]] |

---

## 3. Common Pitfalls

### Pitfall 1: Device Mismatch

```
RuntimeError: Expected all tensors to be on the same device
```

**Cause**: Model on CUDA, data on CPU (or vice versa).
**Fix**: Ensure all tensors are on the same device:
```python
x, y = x.to(device), y.to(device)
```

### Pitfall 2: Forgetting to Crop During Generation

```
IndexError: index out of range in position embedding
```

**Cause**: Generated sequence exceeds `block_size`, but positional embedding only has `block_size` entries.
**Fix**: Crop input before each forward pass:
```python
idx_cond = idx[:, -block_size:]
```

### Pitfall 3: Not Calling `model.eval()` for Evaluation

**Cause**: Dropout remains active during evaluation, introducing noise.
**Fix**:
```python
model.eval()
with torch.no_grad():
    # evaluation code
model.train()
```

### Pitfall 4: Forgetting `zero_grad()`

**Cause**: Gradients accumulate across steps (PyTorch default behavior).
**Effect**: Parameter updates become increasingly large → loss diverges.
**Fix**: Call `optimizer.zero_grad()` before `loss.backward()` every step.

### Pitfall 5: Using `.item()` in Loss Computation

```python
# BAD — breaks computational graph
loss_value = loss.item()
loss_value.backward()  # Error: float has no backward()

# GOOD — preserve the tensor for backward
loss.backward()
print(loss.item())  # extract number AFTER backward
```

### Pitfall 6: N_embd Not Divisible by N_head

```
AssertionError: n_embd (33) must be divisible by n_head (4)
```

**Fix**: Choose `n_embd` and `n_head` such that `n_embd % n_head == 0`.

### Pitfall 7: Learning Rate Too High for Attention Models

**Symptom**: Loss oscillates wildly or immediately goes to NaN.
**Cause**: Attention layers are sensitive to large learning rates. The dot-product scores can become very large, causing softmax saturation and gradient explosion.
**Fix**: Use a smaller learning rate (1e-4 for small models, 3e-4 with warmup for larger ones).

### Pitfall 8: Storing Tensors Instead of Numbers

```python
# BAD — stores tensors with full computational graph → memory leak
all_losses = []
for batch in data:
    loss = model(batch)
    all_losses.append(loss)  # retains entire graph!

# GOOD — store just the number
all_losses.append(loss.item())
```

---

## 4. Debugging Checklist

When something goes wrong during training:

### Loss Is NaN

- [ ] Check learning rate — reduce by 10×
- [ ] Check for division by zero in attention scaling
- [ ] Check that data contains valid token IDs (0 to vocab_size-1)
- [ ] Check that softmax `dim` argument is correct
- [ ] Check for inf values in attention scores before softmax

### Loss Doesn't Decrease

- [ ] Learning rate too low? Try increasing by 10×
- [ ] Model capacity too small? Try increasing `n_embd` or `n_layer`
- [ ] Data pipeline correct? Verify `get_batch` returns valid (x, y) pairs
- [ ] Targets correctly shifted by 1? `y[t]` should be `x[t+1]`
- [ ] Loss function correct? Expected initial loss should be ~4.17

### Loss Decreases But Generation Is Bad

- [ ] Have you trained long enough? Character-level needs many iterations
- [ ] Is `block_size` large enough? 8 tokens ≈ 1-2 words of context
- [ ] Is `model.eval()` called during generation?
- [ ] Is the generation loop correctly using the **last** time step's logits?
- [ ] Check that decode function maps back to correct characters

### Model Overfits (Train Loss ↓↓, Val Loss ↑)

- [ ] Add or increase dropout
- [ ] Reduce model size (fewer layers, smaller `n_embd`)
- [ ] Get more training data
- [ ] Reduce `max_iters` / use early stopping
- [ ] Add weight decay to optimizer

---

## 5. Quick Reference — Key Shapes

| Tensor | Shape | When |
|--------|-------|------|
| Input token IDs | `(B, T)` | Always |
| After embedding | `(B, T, n_embd)` | After tok_emb + pos_emb |
| Q, K, V (per head) | `(B, T, head_size)` | Inside attention |
| Attention scores | `(B, T, T)` | Q @ K^T (per head) |
| Attention output | `(B, T, n_embd)` | After concatenating heads |
| FFN hidden | `(B, T, 4×n_embd)` | Inside FFN |
| FFN output | `(B, T, n_embd)` | After FFN |
| Logits | `(B, T, vocab_size)` | After LM head |
| Logits (for loss) | `(B*T, vocab_size)` | Reshaped |
| Targets (for loss) | `(B*T,)` | Reshaped |
| Loss | `scalar` | Single number |

---

## Related Notes

- Every note in this vault — this FAQ serves as a cross-reference hub
- Start from: [[00 - Building GPT From Scratch]]
