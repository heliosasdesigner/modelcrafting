# ModelCrafting — Map of Content

> Based on Andrej Karpathy's *"Let's build GPT: from scratch, in code, spelled out"*
> Source: [YouTube](https://www.youtube.com/watch?v=kCc8FmEb1nY) | [nanoGPT repo](https://github.com/karpathy/nanoGPT)
> References: [Attention is All You Need](https://arxiv.org/abs/1706.03762) | [GPT-3 Paper](https://arxiv.org/abs/2005.14165)
> Structure: [[_Vault Guide]]

---

## Core — What I Built

Knowledge verified by implementation. Each note is tied to code I wrote and ran.

### Data

| Note | What I Learned |
|------|----------------|
| [[01 - Data Preparation & Tokenization]] | Dataset, character-level tokenizer, encoding/decoding, train/val split |
| [[02 - Batching & Data Loading]] | Block size, context window, `get_batch`, tensor shapes (B, T, C) |

### Training

| Note | What I Learned |
|------|----------------|
| [[03 - Logits, Loss & Text Generation]] | What logits are, cross-entropy loss, softmax, autoregressive generation loop |
| [[04 - Training Loop & Optimization]] | AdamW optimizer, training loop, loss estimation, `zero_grad`, `model.eval()` |
| [[05 - Stage 1 - Bigram Language Model]] | Embedding lookup table — the simplest language model (4,225 params) |

### Attention

| Note | What I Learned |
|------|----------------|
| [[06 - The Math Behind Self-Attention]] | Three equivalent ways to compute weighted averages |
| [[07 - Self-Attention Mechanism]] | Q/K/V projections, causal masking, scaling, the `Head` class |
| [[08 - Multi-Head Attention]] | Parallel attention heads, output projection, specialization |
| [[14 - Attention Score Functions]] | Scaled dot-product, cosine, Bahdanau, bilinear, RBF |

### Architecture

| Note | What I Learned |
|------|----------------|
| [[09 - Feed-Forward Networks]] | Position-wise MLP, 4x expansion, ReLU vs GELU vs SwiGLU |
| [[10 - Residual Connections & Layer Normalization]] | Skip connections, pre-norm vs post-norm, gradient flow |
| [[11 - The Transformer Block]] | Combining attention + FFN + residuals + norm into one unit |
| [[12 - Full GPT Architecture]] | Stacked blocks, weight init, final LayerNorm, ~10.8M params |
| [[13 - Positional Encoding]] | Learned, sinusoidal, RoPE, ALiBi — why attention needs position |
| [[15 - Encoder vs Decoder Architectures]] | Encoder, decoder, encoder-decoder, masking types |

### Reference

| Note | What I Learned |
|------|----------------|
| [[16 - Hyperparameter Reference]] | Per-stage hyperparameters, GPT-2/3/BERT/Llama sizes, scaling laws |
| [[17 - PyTorch Essentials for Transformers]] | Dropout, `register_buffer`, device management, reproducibility |
| [[18 - FAQ & Common Pitfalls]] | Debugging checklists, common mistakes, tensor shape reference |

---

## Explore — What I'm Studying

Concepts I'm learning but haven't implemented. Each note tracks understanding depth.

> Depth: 🔴 name-only → 🟡 concept → 🟢 deep → ✅ implemented (graduates to Core)

### Design Choices — What are the fundamental architecture decisions?

| Topic | Deepest |
|-------|---------|
| [[Transformer Families]] | 🟡 |
| [[Pretraining Objectives]] | 🔴 |
| [[Modern LLM Recipe]] | 🔴 |

### Stable Training — How do we stop training from blowing up?

| Topic | Deepest |
|-------|---------|
| [[Pre-LN & RMSNorm]] | 🟡 |
| [[SwiGLU & GLU Variants]] | 🔴 |
| [[DeepNorm & DeepNet]] | 🔴 |

### Long & Cheap Context — How do we handle more tokens affordably?

| Topic | Deepest |
|-------|---------|
| [[RoPE & ALiBi]] | 🟡 |
| [[Transformer-XL]] | 🔴 |
| [[Longformer & Sparse Attention]] | 🔴 |
| [[FlashAttention]] | 🔴 |

### Scale Capacity — How do models get bigger without linear cost?

| Topic | Deepest |
|-------|---------|
| [[Scaling Laws & Chinchilla]] | 🔴 |
| [[Mixture of Experts (MoE)]] | 🔴 |

### Better Generation — How do we make output quality better?

| Topic | Deepest |
|-------|---------|
| [[Instruction Tuning & RLHF]] | 🔴 |
| [[DPO]] | 🔴 |
| [[Multi-token Prediction]] | 🔴 |

### Fast Inference — How do we make generation faster?

| Topic | Deepest |
|-------|---------|
| [[KV Cache]] | 🔴 |
| [[Multi-Query & Grouped-Query Attention]] | 🔴 |
| [[Multi-head Latent Attention (MLA)]] | 🔴 |

### Adapt to Tasks — How do we specialize a model cheaply?

| Topic | Deepest |
|-------|---------|
| [[LoRA & QLoRA]] | 🔴 |
| [[RAG]] | 🔴 |

### Beyond Attention — Can we move past quadratic attention?

| Topic | Deepest |
|-------|---------|
| [[Mamba & State-Space Models]] | 🔴 |
| [[Titans & Memory Modules]] | 🔴 |

### Beyond Text — How do transformers handle other modalities?

| Topic | Deepest |
|-------|---------|
| [[ViT (Vision Transformer)]] | 🔴 |
| [[CLIP]] | 🔴 |
| [[Flamingo & LLaVA]] | 🔴 |

---

## Recommended Learning Order

From your current Core knowledge, the suggested progression:

1. **[[Transformer Families]]** — understand the three families (BERT, GPT, T5)
2. **[[Scaling Laws & Chinchilla]]** — changes how you think about all later choices
3. **[[RoPE & ALiBi]]** — positional encoding is not a solved trivial detail
4. **[[Pre-LN & RMSNorm]]** + **[[SwiGLU & GLU Variants]]** + **[[DeepNorm & DeepNet]]** — how modern blocks differ from the original
5. **[[FlashAttention]]** + **[[KV Cache]]** + **[[Multi-Query & Grouped-Query Attention]]** — crucial for real systems
6. **[[Mixture of Experts (MoE)]]** — sparse scaling
7. **[[RAG]]** — systems stop being closed parametric boxes
8. **[[Instruction Tuning & RLHF]]** + **[[DPO]]** — alignment is separate from pretraining
9. **[[LoRA & QLoRA]]** — essential practical fine-tuning
10. **[[Mamba & State-Space Models]]** — the frontier beyond attention

---

## Architecture at a Glance

```
token ids (B, T)
     │
     ├──► Token Embedding    (vocab_size, n_embd)
     ├──► Position Embedding (block_size, n_embd)
     │
     ▼
     x = tok_emb + pos_emb
     │
     ▼
┌──── Transformer Block (×N) ─────────────────────────────────┐
│  x = x + MultiHeadAttention(LayerNorm(x))                   │
│  x = x + FeedForward(LayerNorm(x))                          │
└──────────────────────────────────────────────────────────────┘
     │
     ▼
     Final LayerNorm → Linear Head → Logits → Softmax → Loss
```

---

## Milestone Timeline

| Year | Milestone | What Changed |
|------|-----------|-------------|
| 2016 | LayerNorm | Normalization idea that became central to transformer training |
| 2017 | Transformer | Attention replaces recurrence for sequence modeling |
| 2018 | GPT-1, BERT | Generative pretraining vs bidirectional understanding |
| 2019 | Transformer-XL, T5 | Longer context, unified text-to-text framing |
| 2020 | GPT-3, Scaling Laws, RAG | Scale + in-context learning + retrieval |
| 2021 | Switch Transformer, RoPE, ALiBi | Sparse scaling, better positions |
| 2022 | InstructGPT, Chinchilla, FlashAttention, DeepNet | Alignment, compute-optimal, fast kernels, deep stability |
| 2023 | LLaMA, GQA, QLoRA, LLaVA, Mamba | Open LLM recipe, efficient adaptation, multimodal, attention alternatives |
| 2024–25 | DeepSeekMoE/V2/V3, Mamba-2, Titans | Sparse specialization, KV-cache compression, memory modules |

---

## Quick Links

- **Source code**: `nanogpt/bigram.py` (Stage 1), `nanogpt/gpt.py` (Stages 2-5), `nanogpt/main.py` (Streamlit app)
- **Dataset**: `data/tiny_shakespeare.txt`
- **Original video**: [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY)
- **Papers**: [Attention is All You Need](https://arxiv.org/abs/1706.03762) | [GPT-2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) | [GPT-3](https://arxiv.org/abs/2005.14165)
