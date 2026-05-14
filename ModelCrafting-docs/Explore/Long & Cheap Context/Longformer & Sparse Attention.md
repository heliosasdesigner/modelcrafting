---
topic: Longformer & Sparse Attention
depth: 🔴 name-only
prereqs:
  - "[[07 - Self-Attention Mechanism]]"
  - "[[08 - Multi-Head Attention]]"
---

# Longformer & Sparse Attention

## One sentence
Longformer replaces full quadratic attention with local window attention plus selected global attention tokens, making long-document processing affordable.

## Why I care
Full self-attention in my GPT is O(n²) — that's the central pain point for long sequences. Sparse attention patterns are one of two main approaches to solving this (the other being replacing attention entirely).

## My current understanding
- builds-on [[07 - Self-Attention Mechanism]] — I know full attention computes all pairwise scores
- builds-on [[08 - Multi-Head Attention]] — different heads could specialize in local vs global patterns
- My attention: every token attends to every previous token. Cost grows quadratically with sequence length.
- Longformer: each token only attends to a local window of neighbors, plus some "global" tokens that attend everywhere
- This reduces cost from O(n²) to O(n) for most tokens
- The key insight: most attention is local anyway — you don't need full pairwise attention
- Not sure how global tokens are selected
- Not sure how much quality you lose with sparse attention

## Open questions
- [ ] How are global attention tokens selected in Longformer?
- [ ] How much quality loss is there compared to full attention?
- [ ] What other sparse attention patterns exist? (BigBird, etc.)
- [ ] How does sliding window attention (used in Mistral) relate to Longformer?
- [ ] Is sparse attention still relevant given FlashAttention's speed improvements?
- [ ] Could I implement a simple local attention window in my Head class?

## Notes

## Resources
- Beltagy et al. 2020 — [Longformer: The Long-Document Transformer](https://arxiv.org/abs/2004.05150)
