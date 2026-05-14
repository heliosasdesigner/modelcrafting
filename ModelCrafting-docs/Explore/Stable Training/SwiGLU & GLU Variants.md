---
topic: "SwiGLU & GLU Variants"
depth: 🔴 name-only
prereqs:
  - "[[09 - Feed-Forward Networks]]"
---

# SwiGLU & GLU Variants

## One sentence
Replacing the plain ReLU/GELU activation in the FFN with a gated linear unit (GLU) variant — especially SwiGLU — consistently improves transformer quality.

## Why I care
My FFN uses a simple ReLU or GELU activation. The FFN holds ~2/3 of each block's parameters, so improving it has outsized impact. SwiGLU is what LLaMA and most modern LLMs use.

## My current understanding
- builds-on [[09 - Feed-Forward Networks]] — I understand the expand-contract FFN pattern and ReLU vs GELU
- contrast [[09 - Feed-Forward Networks]] — SwiGLU changes the FFN from `Linear → ReLU → Linear` to a gated structure
- GLU = Gated Linear Unit. The idea is to add a multiplicative gate inside the FFN.
- SwiGLU specifically uses the Swish activation function in the gate.
- The FFN goes from two weight matrices to three (gate, up-project, down-project).
- This reportedly gives better quality than plain ReLU or GELU.
- Not sure how the gating mechanism works mathematically.
- Not sure why gating helps — what does it let the network do that ReLU doesn't?

## Open questions
- [ ] What is the GLU mechanism mathematically? How does gating work?
- [ ] Why does gating improve quality? What can it express that ReLU can't?
- [ ] SwiGLU adds a third weight matrix — does that change parameter count?
- [ ] How would I modify my FFN class to use SwiGLU?
- [ ] What's the difference between GLU, GEGLU, and SwiGLU?

## Notes


## Resources
- Shazeer 2020 — [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)
