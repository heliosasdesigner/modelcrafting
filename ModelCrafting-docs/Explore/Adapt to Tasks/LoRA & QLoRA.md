---
topic: LoRA & QLoRA
depth: 🔴 name-only
prereqs:
  - "[[12 - Full GPT Architecture]]"
  - "[[04 - Training Loop & Optimization]]"
---

# LoRA & QLoRA

## One sentence
LoRA freezes all base model weights and inserts small low-rank trainable matrices into layers; QLoRA goes further by quantizing the frozen model to 4-bit, making fine-tuning of large models feasible on consumer hardware.

## Why I care
This is what makes "train your own model adaptation" accessible. Before LoRA, fine-tuning meant duplicating the entire model. Now you can adapt a 65B model on a single GPU.

## My current understanding
- builds-on [[12 - Full GPT Architecture]] — LoRA adds small matrices alongside the existing weight matrices
- builds-on [[04 - Training Loop & Optimization]] — only the LoRA matrices get gradients; base model is frozen
- LoRA: for a weight matrix W, add a parallel path A·B where A and B are low-rank (r << d). Train only A and B.
- Trainable parameters drop dramatically (e.g., from billions to millions)
- The low-rank assumption: fine-tuning updates are low-rank, so you don't need full-rank gradient updates
- QLoRA: quantize the frozen model to 4-bit (NF4 quantization), then apply LoRA on top
- This reduces memory so much that a 65B model fits on one 48GB GPU
- Not sure which layers get LoRA adapters (all of them? just attention?)
- Not sure what "rank" means here practically

## Open questions
- [ ] What rank (r) is typically used? How does rank affect quality?
- [ ] Which layers get LoRA adapters? Only attention? FFN too?
- [ ] How does the A·B decomposition work? What's the initialization?
- [ ] What is NF4 quantization in QLoRA?
- [ ] How do you merge LoRA weights back into the base model for deployment?
- [ ] Can I add LoRA to my GPT model for fine-tuning experiments?
- [ ] How does LoRA compare to full fine-tuning in quality?

## Notes

## Resources
- Hu et al. 2021 — [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- Dettmers et al. 2023 — [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
