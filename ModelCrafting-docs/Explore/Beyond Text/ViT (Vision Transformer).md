---
topic: ViT (Vision Transformer)
depth: 🔴 name-only
prereqs:
  - "[[11 - The Transformer Block]]"
  - "[[01 - Data Preparation & Tokenization]]"
---

# ViT (Vision Transformer)

## One sentence

ViT treats image patches as tokens and feeds them into a standard transformer, showing that the same architecture used for language works for vision with minimal modification.

## Why I care

This proved transformers aren't text-specific — they're a general sequence processing architecture. Understanding ViT connects my GPT knowledge directly to computer vision.

## My current understanding

- builds-on [[11 - The Transformer Block]] — ViT uses the same transformer blocks I built, applied to images
- builds-on [[01 - Data Preparation & Tokenization]] — instead of character tokens, ViT creates "patch tokens" from image regions
- An image is split into fixed-size patches (e.g., 16x16 pixels)
- Each patch is flattened and linearly projected to an embedding (like token embedding)
- Positional embeddings are added (patches have spatial position)
- Fed through standard transformer encoder blocks
- A classification token [CLS] is used for the final prediction
- enables [[CLIP]] — CLIP uses ViT as its vision encoder
- Not sure how patch size affects performance
- Not sure why this works better than CNNs at scale

## Open questions

- [ ] How does patch embedding work? What's the projection?
- [ ] Why do transformers beat CNNs at scale but not at small scale?
- [ ] How does the [CLS] token work for classification?
- [ ] How much of my GPT code could I reuse to build a ViT?
- [ ] What positional encoding works best for 2D spatial positions?
- [ ] How does ViT handle different image resolutions?

## Notes

## Resources

- Dosovitskiy et al. 2020 — [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929)
