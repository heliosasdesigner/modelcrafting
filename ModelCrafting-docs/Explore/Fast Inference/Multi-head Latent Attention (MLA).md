---
topic: Multi-head Latent Attention (MLA)
depth: 🔴 name-only
prereqs:
  - "[[08 - Multi-Head Attention]]"
---

# Multi-head Latent Attention (MLA)

## One sentence
MLA (from DeepSeek-V2) compresses the KV cache into a low-dimensional latent representation, achieving massive KV-cache savings while maintaining multi-head attention quality.

## Why I care
MLA is a different approach to KV-cache reduction than MQA/GQA — instead of sharing heads, it compresses the representation. It's what makes DeepSeek-V2/V3 efficient.

## My current understanding
- builds-on [[08 - Multi-Head Attention]] — MLA modifies how K and V are stored, not how attention is computed
- contrast [[Multi-Query & Grouped-Query Attention]] — MQA/GQA share heads; MLA compresses into a latent space
- Instead of caching full K and V tensors, MLA projects them into a low-dimensional latent and caches that
- At attention time, the latent is projected back to full K and V dimensions
- This reportedly gives very large KV-cache savings
- Used in DeepSeek-V2 and V3
- Not sure how the compression/decompression works
- Not sure how this affects attention quality compared to MQA/GQA

## Open questions
- [ ] How does the latent compression work? What are the projection matrices?
- [ ] How much compression is achieved? What's the cache size vs standard MHA?
- [ ] How does MLA quality compare to GQA?
- [ ] Is MLA compatible with RoPE? (RoPE modifies K, which is now latent)
- [ ] Why isn't MLA used more widely if it's so effective?
- [ ] Could this be applied to my multi-head attention code?

## Notes

## Resources
- DeepSeek-AI 2024 — [DeepSeek-V2: A Strong, Economical, and Efficient MoE Language Model](https://arxiv.org/abs/2405.04434)
