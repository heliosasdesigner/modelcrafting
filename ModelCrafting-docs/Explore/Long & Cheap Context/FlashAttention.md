---
topic: FlashAttention
depth: 🔴 name-only
prereqs:
  - "[[07 - Self-Attention Mechanism]]"
  - "[[06 - The Math Behind Self-Attention]]"
---

# FlashAttention

## One sentence
FlashAttention computes exactly the same attention result but rearranges the computation to be IO-aware — minimizing expensive memory transfers between GPU HBM and SRAM.

## Why I care
This is not a new attention mechanism — it's a hardware-aware implementation of the same math. It's one of the most impactful practical advances because it makes real training and inference faster without changing the model.

## My current understanding
- builds-on [[06 - The Math Behind Self-Attention]] — same mathematical attention, different computation order
- builds-on [[07 - Self-Attention Mechanism]] — FlashAttention implements exactly this but faster
- contrast [[Longformer & Sparse Attention]] — Longformer changes WHAT is computed, FlashAttention changes HOW
- Standard attention: compute full attention matrix, store it in memory, then multiply by V. The bottleneck is memory bandwidth, not compute.
- FlashAttention: tiles the computation so that Q, K, V blocks fit in fast GPU SRAM, avoiding expensive HBM round-trips
- This is IO-aware: it's optimized for the actual memory hierarchy of GPUs
- The result is mathematically identical to standard attention
- Used universally in modern LLM training and inference
- Not sure how the tiling algorithm works
- Not sure how it handles the softmax (which normally needs the full row)

## Open questions
- [ ] How does the tiling/blocking algorithm work? How do you compute softmax in tiles?
- [ ] What is HBM vs SRAM on a GPU and why does the transfer matter?
- [ ] How much faster is FlashAttention in practice?
- [ ] Does FlashAttention change backpropagation too?
- [ ] Is FlashAttention 2 vs 1 a major difference?
- [ ] Is this something I'd ever implement myself or always use a library?

## Notes

## Resources
- Dao et al. 2022 — [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)
