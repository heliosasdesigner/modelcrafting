---
topic: "DeepNorm & DeepNet"
depth: 🔴 name-only
prereqs:
  - "[[10 - Residual Connections & Layer Normalization]]"
  - "[[12 - Full GPT Architecture]]"
---

# DeepNorm & DeepNet

## One sentence
DeepNet introduced residual-scaling strategies that stabilize transformers up to 1,000 layers, far beyond what standard pre-LN can handle.

## Why I care
My GPT uses ~6 layers. Understanding what breaks at 100+ layers and how DeepNorm fixes it tells me about the limits of the architecture I built.

## My current understanding
- builds-on [[10 - Residual Connections & Layer Normalization]] — I know pre-LN and residual connections
- builds-on [[12 - Full GPT Architecture]] — I know how blocks stack
- Standard residual connections work fine for moderate depth
- At extreme depth (100+ layers), even pre-LN can have optimization issues
- DeepNet scales the residual connections differently to maintain gradient flow at extreme depth
- This enabled scaling to 1,000 layers
- Not sure what specifically breaks at extreme depth
- Not sure how the residual scaling works mechanically

## Open questions
- [ ] What specifically goes wrong when you naively stack 100+ transformer blocks?
- [ ] How does DeepNorm modify the residual connection? What's the scaling formula?
- [ ] Is this relevant for typical LLMs (which use ~32-80 layers) or only extreme cases?
- [ ] How does this relate to weight initialization strategies?
- [ ] Does DeepNorm interact with pre-LN vs post-LN choice?

## Notes


## Resources
- Wang et al. 2022 — [DeepNet: Scaling Transformers to 1,000 Layers](https://arxiv.org/abs/2203.00555)
- Xiong et al. 2020 — [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)
