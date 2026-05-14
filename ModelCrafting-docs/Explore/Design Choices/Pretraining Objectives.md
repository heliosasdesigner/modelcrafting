---
topic: "Pretraining Objectives"
depth: 🔴 name-only
prereqs:
  - "[[03 - Logits, Loss & Text Generation]]"
  - "[[04 - Training Loop & Optimization]]"
---

# Pretraining Objectives

## One sentence
A model is defined by architecture + objective — changing what you ask it to learn (next-token, masked LM, span corruption, contrastive, multi-token) dramatically changes what intelligence you get.

## Why I care
I only know next-token prediction from my GPT implementation. Understanding other objectives explains why different model families exist and how modern training evolves.

## My current understanding
- builds-on [[03 - Logits, Loss & Text Generation]] — I understand cross-entropy loss for next-token
- builds-on [[04 - Training Loop & Optimization]] — I know the training loop mechanics
- Next-token prediction: what GPT uses. Simple, universal, enables in-context learning. All knowledge compressed into parameters.
- Masked language modeling: what BERT uses. See both sides of a token. Better understanding but less natural for generation.
- Span corruption: what T5 uses. Corrupt text, reconstruct it. Transfers well to seq2seq tasks.
- Multi-token prediction: newer (DeepSeek-V3). Predict multiple future tokens at once. More sample-efficient.
- Contrastive loss: used in CLIP. Learn by comparing positive/negative pairs. Not sure how this works for text.
- Don't understand how changing objective changes "intelligence type"
- Don't understand how multi-token prediction actually works mechanically

## Open questions
- [ ] How exactly does masked LM training work? What percentage of tokens get masked?
- [ ] How does span corruption differ from simple masking?
- [ ] How does multi-token prediction work mechanically? Multiple output heads?
- [ ] What is contrastive loss and how does CLIP use it?
- [ ] Why is next-token prediction "enough" for in-context learning to emerge?
- [ ] Could I modify my GPT training loop to try multi-token prediction?

## Notes


## Resources
- Devlin et al. 2018 — [BERT](https://arxiv.org/abs/1810.04805)
- Raffel et al. 2019 — [T5](https://arxiv.org/abs/1910.10683)
- Gloeckle et al. 2024 — [Better & Faster LLMs via Multi-token Prediction](https://arxiv.org/abs/2404.19737)
