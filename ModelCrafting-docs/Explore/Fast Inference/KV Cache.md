---
topic: KV Cache
depth: 🔴 name-only
prereqs:
  - "[[07 - Self-Attention Mechanism]]"
  - "[[08 - Multi-Head Attention]]"
---

# KV Cache

## One sentence
During autoregressive generation, KV cache stores previously computed key and value tensors so they don't need to be recomputed for every new token — the fundamental optimization that makes generation viable.

## Why I care
My generate() function recomputes everything from scratch for each new token. Understanding KV cache explains why inference is memory-bandwidth bound and why MQA/GQA/MLA exist.

## My current understanding
- builds-on [[07 - Self-Attention Mechanism]] — Q/K/V are computed for every position; caching K and V avoids recomputation
- builds-on [[08 - Multi-Head Attention]] — each head has its own K and V to cache, so cache size scales with head count
- During generation, each new token only needs its own Q. The K and V for all previous tokens don't change.
- Without cache: recompute K, V for all positions at every step. Cost grows quadratically with generated length.
- With cache: store K, V from previous steps. Each new step only computes K, V for the new token. Cost is linear.
- The cache grows linearly with sequence length × number of layers × number of heads × head dimension
- For long sequences, the KV cache can be larger than the model weights themselves
- enables [[Multi-Query & Grouped-Query Attention]] — MQA/GQA reduce KV cache size
- enables [[Multi-head Latent Attention (MLA)]] — MLA compresses the KV cache
- Not sure how KV cache is implemented in practice (pre-allocate? dynamic?)
- Not sure about the memory math for real models

## Open questions
- [ ] How is KV cache implemented? Pre-allocated tensor or growing?
- [ ] How much memory does the KV cache take for a 7B model at 4K context?
- [ ] Why is generation memory-bandwidth bound rather than compute bound?
- [ ] How does KV cache interact with batched generation (multiple sequences)?
- [ ] What happens to the cache when you hit memory limits? Eviction strategies?
- [ ] How would I add KV caching to my generate() function?

## Notes

## Resources
- Pope et al. 2022 — Efficiently Scaling Transformer Inference
- Shazeer 2019 — [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)
