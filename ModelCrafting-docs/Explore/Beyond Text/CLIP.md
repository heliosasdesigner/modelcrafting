---
topic: CLIP (Contrastive Language-Image Pretraining)
depth: 🔴 name-only
prereqs:
  - "[[12 - Full GPT Architecture]]"
---

# CLIP (Contrastive Language-Image Pretraining)

## One sentence

CLIP learns shared vision-language representations by training an image encoder and a text encoder to match image-text pairs using contrastive loss, enabling powerful zero-shot visual classification.

## Why I care

CLIP is the bridge between language models and vision. It's the foundation for most modern multimodal AI and uses contrastive learning — a training objective I haven't encountered in my GPT work.

## My current understanding

- builds-on [[12 - Full GPT Architecture]] — CLIP's text encoder is a transformer
- builds-on [[ViT (Vision Transformer)]] — CLIP's image encoder can be a ViT
- Two encoders: one for images, one for text. Both produce embeddings in the same space.
- Contrastive loss: matching image-text pairs should have similar embeddings; non-matching pairs should be far apart
- Zero-shot transfer: describe any class in text, embed it, compare to image embeddings — no task-specific training needed
- This is how "open vocabulary" classification works
- enables [[Flamingo & LLaVA]] — these build on CLIP's vision encoder
- Not sure how contrastive loss works mathematically
- Not sure how the shared embedding space is structured

## Open questions

- [ ] How does contrastive loss (InfoNCE) work mathematically?
- [ ] How large is the training dataset? (400M image-text pairs?)
- [ ] Why does shared embedding space enable zero-shot transfer?
- [ ] How is CLIP used as a building block in larger multimodal systems?
- [ ] What are CLIP's limitations? (spatial reasoning, counting, etc.)
- [ ] How does SigLIP improve on CLIP?

## Notes

## Resources

- Radford et al. 2021 — [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)
