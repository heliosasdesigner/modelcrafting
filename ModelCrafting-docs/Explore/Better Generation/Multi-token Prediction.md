---
topic: Multi-token Prediction
depth: 🔴 name-only
prereqs:
  - "[[03 - Logits, Loss & Text Generation]]"
  - "[[12 - Full GPT Architecture]]"
---

# Multi-token Prediction

## One sentence
Instead of training a model to predict only the next token, multi-token prediction trains it to predict multiple future tokens simultaneously, improving sample efficiency and sometimes inference speed.

## Why I care
Next-token prediction is all I know from my GPT. This is a newer training objective (used in DeepSeek-V3) that challenges the assumption that predicting one token at a time is optimal.

## My current understanding
- builds-on [[03 - Logits, Loss & Text Generation]] — my model predicts exactly one next token per position
- builds-on [[12 - Full GPT Architecture]] — the lm_head outputs logits for one token; multi-token needs more
- Standard: one output head predicts next token. Loss on that one prediction.
- Multi-token: multiple output heads, each predicting a different future token (next, next+1, next+2, etc.)
- This makes training more sample-efficient — each position contributes more gradient signal
- May also enable faster inference via speculative decoding
- Used in DeepSeek-V3 and Meta's research
- Not sure how multiple prediction heads are structured
- Not sure how losses from different heads are combined

## Open questions
- [ ] How are the multiple prediction heads structured? Separate linear layers?
- [ ] How are losses from different future positions weighted and combined?
- [ ] Why does predicting more tokens make training more efficient?
- [ ] How does this connect to speculative decoding for faster inference?
- [ ] Does multi-token prediction change the model architecture or just the training loss?
- [ ] Could I add multi-token prediction to my GPT training loop?

## Notes

## Resources
- Gloeckle et al. 2024 — [Better & Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737)
