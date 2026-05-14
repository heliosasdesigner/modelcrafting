# Residual Connections & Layer Normalization

> Part of [[00 - Building GPT From Scratch]] — Progressive Model Stages
> Previous: [[09 - Feed-Forward Networks]] | Next: [[11 - The Transformer Block]]

---

## 1. The Problem: Training Deep Networks

Stages 1-4 build a single-layer model: one attention pass, one FFN pass. But the full GPT ([[12 - Full GPT Architecture]]) stacks **6, 12, or even 96 layers**.

Deep networks suffer from two problems:

1. **Vanishing gradients**: As gradients flow backward through many layers, they shrink multiplicatively. By the time gradients reach early layers, they're nearly zero — those layers stop learning.

2. **Degradation**: Counterintuitively, adding more layers can make a network **worse** even on training data. The deeper network can't learn the identity function (doing nothing) easily, so the extra layers hurt rather than help.

**Residual connections** and **layer normalization** solve both problems.

---

## 2. Residual (Skip) Connections

### 2.1 The Idea

Instead of computing `output = f(x)`, compute:

$$\text{output} = x + f(x)$$

The original input `x` passes through unchanged (the "skip" path), and the layer `f` only needs to learn the **residual** — the difference between the desired output and the input.

```
x ─────────────────────────────────┐
│                                   │  (skip connection)
▼                                   │
┌──────────────┐                   │
│   f(x)       │  (attention or FFN) │
└──────┬───────┘                   │
       │                           │
       ▼                           ▼
    f(x)        +                  x
       │                           │
       └────────── + ──────────────┘
                   │
                   ▼
              x + f(x)
```

### 2.2 In Code

```python
def forward(self, x):
    x = x + self.sa(self.ln1(x))     # attention + residual
    x = x + self.ffwd(self.ln2(x))   # FFN + residual
    return x
```

### 2.3 Why Residuals Work

**Gradient highway**: During backpropagation, the gradient of the skip connection is always **1** (the derivative of the identity function). This means gradients can flow directly from the output to early layers without any attenuation:

```
Without residuals:
  ∂L/∂x₀ = ∂L/∂x_N × ∂x_N/∂x_{N-1} × ... × ∂x_1/∂x_0
  Each factor < 1 → product vanishes exponentially

With residuals:
  ∂L/∂x₀ = ∂L/∂x_N × (1 + ∂f_N/∂x_{N-1}) × ... × (1 + ∂f_1/∂x_0)
  The "1 +" terms ensure the gradient never vanishes completely
```

**Easy to learn identity**: If a layer should "do nothing" (pass information through unchanged), the residual connection makes this trivial — the layer just needs to output zeros. Without residuals, learning the identity function requires carefully setting weights to form an identity matrix.

> [!important] Historical Impact
> Residual connections (from the 2015 ResNet paper by He et al.) enabled training networks with **152+ layers** when previous architectures struggled beyond 20 layers. Every modern deep network — CNNs, Transformers, diffusion models — uses residual connections.

### 2.4 What If We Remove Residuals?

| Depth | Without Residuals | With Residuals |
|-------|------------------|----------------|
| 1-3 layers | Works fine | Works fine |
| 6 layers | Difficult to train, loss plateaus | Trains well |
| 12 layers | Often fails to converge | Trains well |
| 96 layers | Nearly impossible | Trains well (with proper init) |

---

## 3. Layer Normalization

### 3.1 The Idea

Normalize each token's feature vector to have zero mean and unit variance, then apply learnable scale ($\gamma$) and shift ($\beta$):

$$\text{LayerNorm}(x) = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$$

Where:
- $\mu$ = mean across the feature dimension (per token)
- $\sigma^2$ = variance across the feature dimension (per token)
- $\gamma$, $\beta$ = learned parameters (vectors of size `n_embd`)
- $\epsilon$ = small constant (e.g., 1e-5) for numerical stability

### 3.2 In Code

```python
self.ln1 = nn.LayerNorm(n_embd)
self.ln2 = nn.LayerNorm(n_embd)
```

### 3.3 What LayerNorm Does

For a single token vector `x = [2.0, -1.0, 3.0, 0.5]`:

```
μ = (2.0 + (-1.0) + 3.0 + 0.5) / 4 = 1.125
σ² = mean((2.0-1.125)², (-1.0-1.125)², (3.0-1.125)², (0.5-1.125)²) = 2.17
σ = √2.17 = 1.47

Normalized: [(2.0-1.125)/1.47, (-1.0-1.125)/1.47, (3.0-1.125)/1.47, (0.5-1.125)/1.47]
          = [0.595, -1.445, 1.276, -0.425]

Final:     γ * normalized + β  (element-wise, with learned γ and β)
```

### 3.4 Why Normalize?

| Problem | How LayerNorm Helps |
|---------|-------------------|
| **Internal covariate shift** | Each layer receives inputs with consistent statistics, regardless of what earlier layers did |
| **Gradient scale** | Normalized activations keep gradients in a healthy range |
| **Training stability** | Prevents activations from drifting to very large or very small values |
| **Faster convergence** | The optimizer doesn't need to learn to compensate for shifting input distributions |

### 3.5 LayerNorm vs BatchNorm

| Aspect | LayerNorm | BatchNorm |
|--------|-----------|-----------|
| Normalizes across | Features (per token) | Batch (per feature) |
| Depends on batch size | No | Yes |
| Works with variable-length sequences | Yes | Poorly |
| Running statistics needed | No | Yes (for inference) |
| Used in | Transformers, RNNs | CNNs primarily |

> [!note] Why Not BatchNorm for Transformers?
> BatchNorm normalizes across the batch dimension, which means:
> 1. It behaves differently with different batch sizes
> 2. It requires maintaining running mean/variance for inference
> 3. For sequences of different lengths, it's unclear what "the batch" means at each position
>
> LayerNorm normalizes each token independently, avoiding all these issues.

---

## 4. Pre-Norm vs Post-Norm

### Post-Norm (Original Transformer, 2017)

```python
x = LayerNorm(x + Attention(x))
x = LayerNorm(x + FFN(x))
```

```
x ─► Attention ─► + ─► LayerNorm ─► FFN ─► + ─► LayerNorm ─► output
│                 ▲                  │       ▲
└─────────────────┘                  └───────┘
```

### Pre-Norm (This Project, GPT-2/3, Most Modern Models)

```python
x = x + Attention(LayerNorm(x))
x = x + FFN(LayerNorm(x))
```

```
x ─► LayerNorm ─► Attention ─► + ─► LayerNorm ─► FFN ─► + ─► output
│                              ▲│                        ▲
└──────────────────────────────┘└────────────────────────┘
```

### Why Pre-Norm Is Better

| Aspect | Post-Norm | Pre-Norm |
|--------|-----------|----------|
| Training stability | Sensitive to LR; needs warmup | More forgiving; stable across LR ranges |
| Deep networks | Can diverge without careful init | Trains stably even at 96+ layers |
| Gradient flow | Residual goes through normalization | Residual is a clean skip (no normalization in the path) |
| Used by | Original Transformer, BERT | GPT-2, GPT-3, Llama, most modern LLMs |

> [!tip] Key Insight
> In pre-norm, the residual connection creates a **clean gradient highway** — the skip path bypasses both the sub-layer AND the normalization. In post-norm, the gradient must pass through LayerNorm, which can attenuate it.

---

## 5. The Final LayerNorm

The full GPT adds one more LayerNorm **after all blocks**, before the output projection:

```python
self.ln_f = nn.LayerNorm(n_embd)  # final layer norm

# In forward:
x = self.blocks(x)    # pass through all transformer blocks
x = self.ln_f(x)      # ← final normalization
logits = self.lm_head(x)
```

This ensures the input to the LM head has consistent statistics regardless of what the blocks produced.

---

## 6. Dropout in the Context of Residuals

Dropout is applied **inside** the residual branch (before the addition):

```python
# In MultiHeadAttention:
out = self.dropout(self.proj(out))   # dropout before residual add

# In FeedForward:
self.net = nn.Sequential(
    nn.Linear(n_embd, 4 * n_embd),
    nn.ReLU(),
    nn.Linear(4 * n_embd, n_embd),
    nn.Dropout(dropout),              # dropout before residual add
)
```

This is important: dropout is on the **branch**, not the **skip connection**. The skip connection must remain clean for gradient flow.

```
x ──────────────────────────── + ──► output
│                               ▲
▼                               │
LayerNorm → Attention → Dropout─┘   ← dropout only here
```

See [[17 - PyTorch Essentials for Transformers]] for more on dropout behavior.

---

## 7. Visualizing the Complete Residual + Norm Pattern

```
Input x₀
  │
  ├───────────────────────────────────────── (skip) ─────┐
  ▼                                                       │
  LayerNorm                                               │
  ▼                                                       │
  Multi-Head Attention                                    │
  ▼                                                       │
  Dropout                                                 │
  ▼                                                       │
  + ◄─────────────────────────────────────────────────────┘
  │
  │  x₁ = x₀ + Dropout(Attention(LayerNorm(x₀)))
  │
  ├───────────────────────────────────────── (skip) ─────┐
  ▼                                                       │
  LayerNorm                                               │
  ▼                                                       │
  Feed-Forward (MLP)                                      │
  ▼                                                       │
  Dropout                                                 │
  ▼                                                       │
  + ◄─────────────────────────────────────────────────────┘
  │
  │  x₂ = x₁ + Dropout(FFN(LayerNorm(x₁)))
  │
  ▼
Output x₂
```

---

## Related Notes

- **Previous**: [[09 - Feed-Forward Networks]] — The FFN that benefits from residuals
- **Next**: [[11 - The Transformer Block]] — Combining all components into one unit
- **Used throughout**: [[12 - Full GPT Architecture]] — Stacking blocks relies on residuals
- **Dropout details**: [[17 - PyTorch Essentials for Transformers]]
- **Weight initialization**: [[12 - Full GPT Architecture]] — Proper init is crucial for deep residual networks
