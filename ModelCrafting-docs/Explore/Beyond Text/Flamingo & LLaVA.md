---
topic: Flamingo & LLaVA
depth: 🔴 name-only
prereqs:
  - "[[12 - Full GPT Architecture]]"
---

# Flamingo & LLaVA

## One sentence

Flamingo and LLaVA connect pretrained vision encoders to language models for multimodal chat — Flamingo via cross-attention, LLaVA via simpler projection + instruction tuning.

## Why I care

This is how ChatGPT/Claude can "see" images. Understanding these architectures shows how vision and language models are connected without training everything from scratch.

## My current understanding

- builds-on [[12 - Full GPT Architecture]] — both use a frozen or partially frozen LLM as the language backbone
- builds-on [[CLIP]] — both use CLIP-style vision encoders to process images
- builds-on [[ViT (Vision Transformer)]] — the vision encoder is typically a ViT
- Flamingo: bridges pretrained vision and language with cross-attention layers, enabling few-shot multimodal learning with interleaved image/text
- LLaVA: simpler approach — project vision encoder output into the LLM's embedding space via a linear/MLP projection, then instruction-tune
- LLaVA popularized visual instruction tuning: train on (image, question, answer) data
- Both keep the vision encoder and LLM mostly frozen — only train the connection layers
- Not sure how cross-attention bridges vision and language in Flamingo
- Not sure how much multimodal training data is needed

## Open questions

- [ ] How does Flamingo's cross-attention bridge between vision and language?
- [ ] How does LLaVA's projection layer work? Just a linear layer?
- [ ] How much multimodal training data is needed? What format?
- [ ] Why did LLaVA's simpler approach become more popular than Flamingo's?
- [ ] How do modern multimodal models (GPT-4V, Claude) differ from LLaVA?
- [ ] Could I connect a ViT to my GPT model to make it multimodal?

## Notes

## Resources

- Alayrac et al. 2022 — [Flamingo: a Visual Language Model for Few-Shot Learning](https://arxiv.org/abs/2204.14198)
- Liu et al. 2023 — [Visual Instruction Tuning (LLaVA)](https://arxiv.org/abs/2304.08485)
