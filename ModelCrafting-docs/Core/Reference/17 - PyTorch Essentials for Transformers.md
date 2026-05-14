# PyTorch Essentials for Transformers

> Part of [[00 - Building GPT From Scratch]] — Reference
> Related: [[04 - Training Loop & Optimization]] | [[12 - Full GPT Architecture]]

---

## 1. Dropout

### What It Does

During **training**, randomly sets a fraction of elements to zero:

```python
self.dropout = nn.Dropout(p=0.2)
# 20% of values randomly zeroed each forward pass
# Remaining values scaled by 1/(1-p) = 1.25 to maintain expected sum
```

During **evaluation** (`model.eval()`), dropout is **disabled** — all values pass through unchanged.

### Where Dropout Is Applied in Transformers

```python
# 1. After attention weights (before multiplying with V)
wei = self.dropout(F.softmax(wei, dim=-1))

# 2. After the output projection in multi-head attention
out = self.dropout(self.proj(out))

# 3. After the second linear layer in FFN
self.net = nn.Sequential(
    nn.Linear(n_embd, 4 * n_embd),
    nn.ReLU(),
    nn.Linear(4 * n_embd, n_embd),
    nn.Dropout(dropout),  # ← here
)
```

### Why Dropout Works

- Forces the model to not rely on any single feature too heavily
- Acts as an implicit ensemble — each forward pass trains a different "sub-network"
- Improves generalization (reduces overfitting)
- Particularly important for small datasets like Tiny Shakespeare

### The Scaling Factor

When dropout with probability `p` is applied:
- A fraction `p` of values become 0
- Remaining values are multiplied by `1/(1-p)`
- This ensures the **expected value** of each element stays the same during training and inference

```
Training:  x = [1.0, 0.0, 1.25, 1.25, 0.0]  (p=0.2, some zeroed, rest scaled)
Inference: x = [1.0, 1.0, 1.0,  1.0,  1.0]  (no dropout, original values)
Both have expected sum = 5.0
```

---

## 2. `register_buffer`

### What It Does

```python
self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
```

Stores a tensor as part of the module's state that is **NOT a learnable parameter**.

### Buffer vs Parameter vs Regular Attribute

| Storage | `nn.Parameter` | `register_buffer` | Regular attribute (`self.x = tensor`) |
|---------|----------------|-------------------|--------------------------------------|
| In `model.parameters()` | Yes | No | No |
| In `model.state_dict()` | Yes | Yes | No |
| Moved by `model.to(device)` | Yes | Yes | No |
| Receives gradients | Yes | No | No |
| Saved/loaded with model | Yes | Yes | No |

### When to Use Each

- **`nn.Parameter`**: Learnable weights (Q/K/V projections, embedding tables, etc.)
- **`register_buffer`**: Constants needed during computation (causal mask, positional encodings if fixed)
- **Regular attribute**: Scalar config values (dropout rate, head_size) — things that don't need to move to GPU

### Why the Causal Mask Is a Buffer

```python
self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
```

The triangular mask:
- Is **constant** — never changes during training (no gradients needed)
- Must be on the **same device** as the model tensors (needs `.to(device)`)
- Should be **saved** with the model checkpoint
- → Perfect use case for `register_buffer`

---

## 3. Device Management

### The Core Rule

All tensors participating in a computation **must be on the same device**.

```python
# Check device
device = "cuda" if torch.cuda.is_available() else "cpu"

# Move model to device
model = model.to(device)

# Move data to device
x, y = x.to(device), y.to(device)
```

### The `ensure_device` Helper

```python
def ensure_device(data, device):
    """Ensure data is on the specified device."""
    if data.device != device:
        return data.to(device)
    return data
```

Avoids redundant `.to()` calls when data is already on the correct device.

### Common Device Errors

| Error | Cause | Fix |
|-------|-------|-----|
| `RuntimeError: Expected all tensors to be on the same device` | Model on CUDA, data on CPU (or vice versa) | `.to(device)` on both |
| `RuntimeError: CUDA out of memory` | Tensor too large for GPU | Reduce batch_size, use gradient checkpointing |
| Model gives wrong device after loading | Loaded with `map_location` mismatch | `torch.load(path, map_location=device)` |

### Getting Device from Model

```python
device = next(model.parameters()).device
```

Grabs the device of the first parameter — reliable way to match new tensors to the model's device.

---

## 4. Reproducibility

```python
def set_seed(seed=1337):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)       # for multi-GPU
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
```

### What Each Line Controls

| Line | Controls |
|------|----------|
| `PYTHONHASHSEED` | Python dict/set ordering |
| `random.seed` | Python's `random` module |
| `np.random.seed` | NumPy's random number generator |
| `torch.manual_seed` | PyTorch CPU random ops |
| `torch.cuda.manual_seed` | PyTorch CUDA random ops (current GPU) |
| `torch.cuda.manual_seed_all` | PyTorch CUDA random ops (all GPUs) |
| `cudnn.deterministic = True` | Forces deterministic CUDA algorithms |
| `cudnn.benchmark = False` | Disables auto-tuning (which can be non-deterministic) |

> [!warning] Performance Trade-off
> `deterministic = True` and `benchmark = False` can **reduce training speed** by 10-20% because:
> - Deterministic algorithms are often slower than their non-deterministic counterparts
> - Benchmark mode auto-selects the fastest algorithm for each operation
>
> Use these settings for debugging and verification only. Disable in production training.

---

## 5. `model.eval()` vs `torch.no_grad()`

These serve **different purposes** and are often used together:

### `model.eval()`

```python
model.eval()
```

Changes the **behavior** of certain layers:
- **Dropout**: Disabled (all neurons active)
- **BatchNorm**: Uses running statistics instead of batch statistics
- Does **NOT** disable gradient computation

### `torch.no_grad()`

```python
with torch.no_grad():
    logits, loss = model(x, y)
```

Disables **gradient tracking**:
- No computational graph is built
- Saves memory (no need to store intermediate values for backprop)
- Faster forward passes
- Does **NOT** change layer behavior (dropout still active if model is in train mode)

### Using Them Together (Evaluation)

```python
model.eval()                  # disable dropout, use running stats
with torch.no_grad():         # disable gradient tracking
    logits, loss = model(x, y)
model.train()                 # re-enable training behavior
```

| Scenario | `model.eval()` | `torch.no_grad()` |
|----------|----------------|-------------------|
| Training | No | No |
| Validation/evaluation | Yes | Yes |
| Generation/inference | Yes | Yes |
| Debugging forward pass | Maybe | Optional |

---

## 6. `.item()` — Extracting Python Numbers

```python
loss_value = loss.item()  # tensor(2.4531) → 2.4531 (Python float)
```

### Why Use `.item()`?

Without `.item()`, you store the full tensor with its computational graph:

```python
# BAD — stores tensor + computational graph → memory leak
losses.append(loss)

# GOOD — stores just the number
losses.append(loss.item())
```

Only works on **single-element tensors**. For multi-element tensors, use `.tolist()`.

---

## 7. `nn.Sequential` vs `nn.ModuleList`

### `nn.Sequential`

```python
self.blocks = nn.Sequential(
    *[Block(n_embd, n_head=n_head) for _ in range(n_layer)]
)

# Usage: automatic chaining
x = self.blocks(x)  # passes through all blocks sequentially
```

- Automatically chains modules: output of one is input to next
- Simple and clean for linear pipelines

### `nn.ModuleList`

```python
self.heads = nn.ModuleList(
    [Head(n_embd, head_size) for _ in range(num_heads)]
)

# Usage: manual iteration
out = torch.cat([h(x) for h in self.heads], dim=-1)
```

- Stores modules in a list but does **not** chain them automatically
- Use when you need custom forward logic (parallel execution, skipping, etc.)

### Why Not a Plain Python List?

```python
# BAD — parameters won't be found by model.parameters()
self.heads = [Head() for _ in range(4)]

# GOOD — properly registered as submodules
self.heads = nn.ModuleList([Head() for _ in range(4)])
```

Plain lists don't register contained modules with PyTorch's parameter tracking system. Use `nn.ModuleList` or `nn.Sequential`.

---

## 8. Tensor Operations Cheat Sheet

| Operation | Code | Output Shape |
|-----------|------|-------------|
| Matrix multiply | `A @ B` or `torch.matmul(A, B)` | Standard matmul rules |
| Transpose last two dims | `A.transpose(-2, -1)` | Swaps T and C in (B, T, C) |
| Reshape (no copy) | `A.view(B*T, C)` | Same data, different shape |
| Concatenate | `torch.cat([a, b], dim=-1)` | Joins along specified dim |
| Stack | `torch.stack([a, b])` | Creates new dimension |
| Broadcast add | `(B,T,C) + (T,C)` | Broadcasts across batch |
| Lower triangular | `torch.tril(A)` | Zeros above diagonal |
| Random integers | `torch.randint(high, (size,))` | Uniform random ints |
| Range | `torch.arange(n)` | `[0, 1, ..., n-1]` |

---

## 9. Common Debugging Patterns

### Check Tensor Shapes

```python
print(f"x shape: {x.shape}, device: {x.device}, dtype: {x.dtype}")
```

### Check for NaN/Inf

```python
assert not torch.isnan(loss), "Loss is NaN!"
assert not torch.isinf(loss), "Loss is Inf!"
```

### Check Gradient Flow

```python
for name, param in model.named_parameters():
    if param.grad is not None:
        print(f"{name}: grad mean={param.grad.mean():.6f}, "
              f"grad std={param.grad.std():.6f}")
```

### Check Parameter Devices

```python
for name, param in model.named_parameters():
    print(f"{name} is on device: {param.device}")
```

---

## Related Notes

- **Training loop**: [[04 - Training Loop & Optimization]]
- **Dropout in context**: [[10 - Residual Connections & Layer Normalization]]
- **Buffers for mask**: [[07 - Self-Attention Mechanism]]
- **Model architecture**: [[12 - Full GPT Architecture]]
