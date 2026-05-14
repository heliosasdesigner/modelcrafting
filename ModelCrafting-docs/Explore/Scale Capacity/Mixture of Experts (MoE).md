---
topic: Mixture of Experts (MoE)
depth: 🔴 name-only
prereqs:
  - "[[09 - Feed-Forward Networks]]"
  - "[[11 - The Transformer Block]]"
---

# Mixture of Experts (MoE)

## One sentence

Replace one big feed-forward network with multiple smaller "expert" networks and a router that picks which ones to use per token.

## Why I care

It's how models scale to massive parameter counts without proportionally scaling compute — used in GPT-4, Mixtral, DeepSeek. Directly extends the FFN layer I already built.

## My current understanding

- builds-on [[09 - Feed-Forward Networks]] — MoE replaces the single FFN with N parallel expert FFNs
- builds-on [[11 - The Transformer Block]] — MoE lives inside the block, swapping the FFN step
- builds-on [[Scaling Laws & Chinchilla]] — MoE is one answer to "how do we scale affordably"
- Something about a "gate" or "router" that decides which expert handles each token
- Only some experts activate per token, so total compute stays manageable even with huge parameter counts
- Switch Transformer (Fedus et al.): showed you can activate only part of a very large model per token, giving enormous parameter counts while keeping compute manageable
- DeepSeekMoE: pushed specialization more aggressively with fine-grained expert segmentation and shared experts
- DeepSeek-V2/V3: combine MoE with [[Multi-head Latent Attention (MLA)]], load-balancing refinements, and [[Multi-token Prediction]]
- The catch: MoE introduces routing, load balancing, communication cost, and training instability — papers like Switch and DeepSeekMoE are not just "more parameters" but attempts to make sparse scaling actually work
- Not sure how routing actually works mechanically
- No idea how gradients flow when most experts are inactive for a given token

## Open questions

- [ ] How does the router/gate decide which expert to use?
- [ ] What stops all tokens from routing to the same expert (load balancing)?
- [ ] How do gradients work when most experts are inactive?
- [ ] What's the difference between top-1 and top-2 routing?
- [ ] Could I add MoE to my current GPT code? What in `gpt.py` would change?
- [ ] What's the minimum scale where MoE actually makes sense vs dense?
- [ ] How does Mixtral's MoE differ from the original Switch Transformer?

## Notes



## Resources

- Shazeer et al. 2017 — *"Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer"*
- Fedus et al. 2021 — [Switch Transformers: Scaling to Trillion Parameter Models](https://arxiv.org/abs/2101.03961)
- Jiang et al. 2024 — *"Mixtral of Experts"*
- Dai et al. 2024 — [DeepSeekMoE: Towards Ultimate Expert Specialization](https://arxiv.org/abs/2401.06066)
- DeepSeek-AI 2024 — [DeepSeek-V2: A Strong, Economical, and Efficient MoE Language Model](https://arxiv.org/abs/2405.04434)
