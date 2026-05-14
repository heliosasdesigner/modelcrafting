---
topic: RoPE & ALiBi
depth: 🟡 concept
prereqs:
  - "[[13 - Positional Encoding]]"
  - "[[07 - Self-Attention Mechanism]]"
---

# RoPE & ALiBi

## One sentence
RoPE rotates query/key vectors to encode relative position; ALiBi adds linear attention biases — both solve the extrapolation problem that learned absolute embeddings (which I implemented) cannot.

## Why I care
My GPT uses learned absolute positional embeddings with a hard context limit. RoPE is what LLaMA/Mistral use and is arguably the single most important post-Karpathy positional concept.

## My current understanding
- builds-on [[13 - Positional Encoding]] — I know learned absolute, sinusoidal, and have read about RoPE/ALiBi conceptually
- builds-on [[07 - Self-Attention Mechanism]] — RoPE modifies the Q/K vectors before attention scoring
- My learned embeddings: position info added to token embeddings. Hard limit at block_size. Cannot extrapolate.
- RoPE: rotates Q and K representations so that the dot product naturally encodes relative distance. Used in LLaMA, Mistral, most modern LLMs.
- ALiBi: no positional embeddings at all — adds a linear bias to attention scores based on distance. Designed for "train short, test long."
- contrast [[13 - Positional Encoding#Learned Absolute]] — RoPE and ALiBi both handle relative position, unlike my absolute approach
- Not sure how the rotation in RoPE actually works mathematically
- Not sure how ALiBi's linear bias is sufficient to encode position

## Open questions
- [ ] How does the rotation in RoPE work mathematically? What are the rotation matrices?
- [ ] Why does rotating Q and K encode *relative* position rather than absolute?
- [ ] How does RoPE extrapolate to longer sequences than seen in training?
- [ ] How does ALiBi's simple linear bias capture complex positional relationships?
- [ ] Which is better — RoPE or ALiBi? Why did RoPE win in practice?
- [ ] Could I swap RoPE into my GPT code? What changes in the Head class?
- [ ] What is "NTK-aware scaling" for extending RoPE to longer contexts?

## Notes

## Resources
- Su et al. 2021 — [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
- Press et al. 2021 — [Train Short, Test Long: Attention with Linear Biases (ALiBi)](https://arxiv.org/abs/2108.12409)
