# Hyperparameter Reference

> Part of [[00 - Building GPT From Scratch]] — Reference
> Related: [[04 - Training Loop & Optimization]] | [[12 - Full GPT Architecture]]

---

## 1. Project Hyperparameters by Stage

### Overview

| Parameter | Stage 1 (Bigram) | Stage 2 (Single Attn) | Stages 3-4 (Multi-Head) | Stage 5 (Full GPT) |
|-----------|------------------|-----------------------|-------------------------|---------------------|
| `batch_size` | 32 | 32 | 32 | **64** |
| `block_size` | 8 | 8 | 8 | **256** |
| `max_iters` | 3,000 | 5,000 | 5,000 | 5,000 |
| `eval_interval` | 300 | 500 | 500 | 500 |
| `eval_iters` | 200 | 200 | 200 | 200 |
| `learning_rate` | 1e-2 | 1e-4 | 1e-4 | **3e-4** |
| `n_embd` | 32 | 32 | 32 | **384** |
| `n_head` | — | 1 | 4 | **6** |
| `n_layer` | — | — | — | **6** |
| `dropout` | — | 0.2 | 0.2 | 0.2 |
| `optimizer` | AdamW | AdamW | AdamW | AdamW |

### What Changes and Why

| Stage Transition | What Changed | Why |
|-----------------|--------------|-----|
| 1 → 2 | LR decreased 1e-2 → 1e-4 | Self-attention is more sensitive to learning rate |
| 1 → 2 | max_iters increased 3000 → 5000 | More complex model needs more training |
| 3 → 5 | batch_size doubled to 64 | Larger model benefits from larger batches for stable gradients |
| 3 → 5 | block_size jumped 8 → 256 | Full GPT needs real context to demonstrate capability |
| 3 → 5 | n_embd jumped 32 → 384 | Need capacity to represent complex features |
| 3 → 5 | LR changed 1e-4 → 3e-4 | Standard transformer LR; larger model can handle it |

---

## 2. Hyperparameter Definitions

### Model Architecture

| Parameter | Definition | Impact |
|-----------|-----------|--------|
| `n_embd` | Embedding dimension (d_model) | Capacity of token representations. Larger = more expressive but more parameters |
| `n_head` | Number of attention heads | More heads = more diverse attention patterns. Must divide n_embd evenly |
| `n_layer` | Number of transformer blocks | Depth of the network. More layers = can learn more abstract features |
| `block_size` | Maximum context length | How many tokens the model can attend to. Larger = more context but quadratic memory cost |
| `vocab_size` | Number of unique tokens | Fixed by the tokenizer (65 for character-level) |
| `dropout` | Dropout probability | Regularization — randomly zeros activations during training. 0.1-0.3 typical |

### Derived Values

| Derived | Formula | Example (Stage 5) |
|---------|---------|-------------------|
| `head_size` (d_k) | n_embd / n_head | 384 / 6 = 64 |
| FFN hidden dim | 4 × n_embd | 4 × 384 = 1,536 |
| Params per block | ~(12 × n_embd² + 13 × n_embd) | ~1.77M |
| Total block params | n_layer × params_per_block | 6 × 1.77M ≈ 10.6M |

### Training

| Parameter | Definition | Impact |
|-----------|-----------|--------|
| `batch_size` | Sequences per training step | Larger = more stable gradients, more memory |
| `max_iters` | Total training steps | More steps = more training (may overfit) |
| `learning_rate` | Step size for optimizer | Too high = diverge; too low = slow convergence |
| `eval_interval` | Steps between evaluations | How often to check train/val loss |
| `eval_iters` | Batches averaged per evaluation | More = smoother loss estimate, slower eval |

---

## 3. Industry Model Sizes

### Standard References

| Model | d_model | n_heads | d_k | Layers | FFN Hidden | Context | Params |
|-------|---------|---------|-----|--------|------------|---------|--------|
| **GPT-2 Small** | 768 | 12 | 64 | 12 | 3,072 | 1,024 | 117M |
| **GPT-2 Medium** | 1,024 | 16 | 64 | 24 | 4,096 | 1,024 | 345M |
| **GPT-2 Large** | 1,280 | 20 | 64 | 36 | 5,120 | 1,024 | 774M |
| **GPT-2 XL** | 1,600 | 25 | 64 | 48 | 6,400 | 1,024 | 1.5B |
| **GPT-3** | 12,288 | 96 | 128 | 96 | 49,152 | 2,048 | 175B |
| **BERT-Base** | 768 | 12 | 64 | 12 | 3,072 | 512 | 110M |
| **BERT-Large** | 1,024 | 16 | 64 | 24 | 4,096 | 512 | 340M |
| **ViT-B/16** | 768 | 12 | 64 | 12 | 3,072 | 197 | 86M |
| **Llama-3-8B** | 4,096 | 32 | 128 | 32 | 11,008 | 8,192 | 8B |
| **Llama-3-70B** | 8,192 | 64 | 128 | 80 | 28,672 | 8,192 | 70B |
| **This project** | 384 | 6 | 64 | 6 | 1,536 | 256 | ~10.8M |

### Patterns to Notice

| Pattern | Observation |
|---------|------------|
| FFN hidden ≈ 4 × d_model | Universal convention from original Transformer |
| d_k usually 64 or 128 | Rarely varies across architectures |
| n_heads = d_model / d_k | Follows the rule: d_model = n_heads × d_k |
| Context grows over time | 512 → 1024 → 2048 → 8192 → 128k+ |
| Deeper > wider (roughly) | Adding layers is often more effective than widening |

---

## 4. Scaling Laws

Kaplan et al. (2020) discovered that model performance follows predictable power laws:

$$L(N) = \left(\frac{N_c}{N}\right)^{\alpha_N}$$

Where:
- $L$ = loss
- $N$ = number of parameters
- $N_c$, $\alpha_N$ = constants

### Key Findings

| Resource | Scaling Exponent | Meaning |
|----------|-----------------|---------|
| Parameters (N) | ~0.076 | 10× more params → loss decreases by ~0.17 |
| Data (D) | ~0.095 | 10× more data → loss decreases by ~0.22 |
| Compute (C) | ~0.050 | 10× more compute → loss decreases by ~0.12 |

### Chinchilla Optimal

Hoffmann et al. (2022) found the **compute-optimal** ratio:

$$\text{Tokens} \approx 20 \times \text{Parameters}$$

| Model Size | Optimal Training Tokens |
|-----------|------------------------|
| 1B params | ~20B tokens |
| 7B params | ~140B tokens |
| 70B params | ~1.4T tokens |
| 175B params | ~3.5T tokens |

> [!note] This Project vs Chinchilla
> Our model has ~10.8M parameters, trained on ~1M tokens. Chinchilla-optimal would be ~216M tokens. We're undertrained by ~200×, which is expected for an educational project.

---

## 5. Hyperparameter Tuning Tips

### Learning Rate

| Scenario | Typical LR Range |
|----------|-----------------|
| Small model (< 100M) | 1e-3 to 3e-4 |
| Medium model (100M - 1B) | 3e-4 to 1e-4 |
| Large model (1B+) | 1e-4 to 3e-5 |
| Fine-tuning | 1e-5 to 5e-6 |

### Batch Size

The relationship between batch size and learning rate:
- **Linear scaling rule**: If you double batch_size, double the learning rate
- In practice, this works up to ~4k batch size, then diminishing returns

### Dropout

| Model Size | Typical Dropout |
|-----------|----------------|
| Small (< 100M, limited data) | 0.1 - 0.3 |
| Medium (100M - 1B) | 0.1 |
| Large (1B+, lots of data) | 0.0 - 0.1 |

Larger models with more data need less dropout — the data itself provides regularization.

---

## Related Notes

- **Training loop uses these**: [[04 - Training Loop & Optimization]]
- **Architecture that defines them**: [[12 - Full GPT Architecture]]
- **Stage-by-stage progression**: [[05 - Stage 1 - Bigram Language Model]] through [[12 - Full GPT Architecture]]
