---
topic: "Modern LLM Recipe"
depth: 🔴 name-only
prereqs:
  - "[[12 - Full GPT Architecture]]"
  - "[[09 - Feed-Forward Networks]]"
  - "[[07 - Self-Attention Mechanism]]"
---

# Modern LLM Recipe

## One sentence
The modern "default strong open LLM" is a decoder-only transformer with pre-norm RMSNorm, RoPE, SwiGLU FFN, FlashAttention kernels, GQA/MQA for KV-cache savings, instruction tuning, preference alignment, and sometimes MoE.

## Why I care
This is the gap between what I built (vanilla GPT) and what LLaMA/Mistral/DeepSeek actually look like. Understanding this recipe tells me exactly what each Explore topic contributes to the whole.

## My current understanding
- builds-on [[12 - Full GPT Architecture]] — I built the vanilla version, this is the modern version
- The original transformer block I built: LayerNorm + Multi-Head Attention + FFN + residuals
- The modern version swaps nearly every component for a better variant
- enables [[RoPE & ALiBi]] — replaces my learned positional embeddings
- enables [[Pre-LN & RMSNorm]] — replaces my LayerNorm
- enables [[SwiGLU & GLU Variants]] — replaces my ReLU FFN
- enables [[Multi-Query & Grouped-Query Attention]] — optimizes my multi-head attention for inference
- enables [[FlashAttention]] — same math, faster hardware execution
- The real insight: learning only the original block now leaves a big gap. The milestone story is the stack of pragmatic fixes around the block.

## Open questions
- [ ] If I took my gpt.py and swapped in all the modern components one by one, what would the diff look like?
- [ ] Which substitution gives the biggest quality improvement?
- [ ] Which substitution gives the biggest speed improvement?
- [ ] Is there a "minimum viable modern LLM" I could build from my current code?
- [ ] What does the LLaMA architecture look like compared to my GPT?

## Notes


## Resources
- Touvron et al. 2023 — [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971)
- Brown et al. 2020 — [GPT-3: Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
