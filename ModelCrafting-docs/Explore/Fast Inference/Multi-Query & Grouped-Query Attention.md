---
topic: Multi-Query & Grouped-Query Attention (MQA & GQA)
depth: 🔴 name-only
prereqs:
  - "[[08 - Multi-Head Attention]]"
  - "[[07 - Self-Attention Mechanism]]"
---

# Multi-Query & Grouped-Query Attention (MQA & GQA)

## One sentence
MQA shares one set of key/value heads across all query heads; GQA is the middle ground with fewer KV groups than query heads — both dramatically reduce KV cache size and memory bandwidth at inference.

## Why I care
My multi-head attention has separate K, V for each head. This is the most direct architectural change for making inference faster, and it's what LLaMA 2, Mistral, and most modern LLMs use.

## My current understanding
- builds-on [[08 - Multi-Head Attention]] — I implemented separate Q/K/V projections per head
- builds-on [[07 - Self-Attention Mechanism]] — the Q·K^T scoring is what gets optimized
- Standard MHA: H query heads, H key heads, H value heads. KV cache = 2 × H × d_k per layer per token.
- MQA: H query heads, 1 key head, 1 value head. All queries share the same K and V. KV cache shrinks by factor of H.
- GQA: H query heads, G key/value groups (where 1 < G < H). Groups of queries share K/V heads.
- GQA is used in LLaMA 2 (8 KV groups for 32 query heads) — it's the practical sweet spot
- contrast [[08 - Multi-Head Attention]] — standard MHA has independent KV per head, MQA/GQA share them
- Not sure how much quality loss there is with fewer KV heads
- Not sure how the grouping is implemented (reshape? separate projections?)

## Open questions
- [ ] How much quality loss does MQA cause? Why is GQA the preferred compromise?
- [ ] How is GQA implemented? Reshape + broadcast, or separate smaller projections?
- [ ] Can you convert an existing MHA model to GQA without retraining from scratch?
- [ ] How much faster is inference with GQA vs MHA in practice?
- [ ] What's the typical ratio of KV groups to query heads in modern models?
- [ ] How would I modify my MultiHeadAttention class to support GQA?

## Notes

## Resources
- Shazeer 2019 — [Fast Transformer Decoding: One Write-Head is All You Need (MQA)](https://arxiv.org/abs/1911.02150)
- Ainslie et al. 2023 — [GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245)
