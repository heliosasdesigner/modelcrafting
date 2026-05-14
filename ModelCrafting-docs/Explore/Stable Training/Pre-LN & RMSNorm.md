---
topic: "Pre-LN & RMSNorm"
depth: 🟡 concept
prereqs:
  - "[[10 - Residual Connections & Layer Normalization]]"
---

# Pre-LN & RMSNorm

## One sentence
Where you place LayerNorm matters (pre-norm trains easier than post-norm), and RMSNorm simplifies LayerNorm by removing mean-centering while keeping rescaling.

## Why I care
I already use pre-norm LayerNorm in my GPT. Understanding RMSNorm tells me what modern LLMs like LLaMA actually use and why they switched.

## My current understanding
- builds-on [[10 - Residual Connections & Layer Normalization]] — I implemented pre-LN and understand gradient flow
- Pre-LN (what I use): normalize before attention/FFN. Trains more easily, reduces warm-up sensitivity.
- Post-LN (original paper): normalize after. Harder to train but some argue better performance.
- RMSNorm: removes mean-centering from LayerNorm, keeps only rescaling. Computationally simpler.
- RMSNorm is what LLaMA and most modern open LLMs use
- Not sure why removing mean-centering is OK — doesn't that lose information?
- Not sure how much faster RMSNorm actually is

## Open questions
- [ ] Why is removing mean-centering acceptable? What does mean-centering actually contribute?
- [ ] How much faster is RMSNorm vs LayerNorm in practice?
- [ ] Could I swap RMSNorm into my GPT code? What would change?
- [ ] What are the stability differences at scale between pre-LN and post-LN?
- [ ] Is there empirical evidence that RMSNorm matches LayerNorm quality?

## Notes


## Resources
- Ba et al. 2016 — [Layer Normalization](https://arxiv.org/abs/1607.06450)
- Zhang & Sennrich 2019 — [Root Mean Square Layer Normalization](https://proceedings.neurips.cc/paper/2019/hash/1e8a19426224ca89e83cef47f1e7f53b-Abstract.html)
- Xiong et al. 2020 — [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)
