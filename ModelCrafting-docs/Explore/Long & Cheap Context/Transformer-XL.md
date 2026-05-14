---
topic: Transformer-XL
depth: 🔴 name-only
prereqs:
  - "[[02 - Batching & Data Loading]]"
  - "[[13 - Positional Encoding]]"
---

# Transformer-XL

## One sentence
Transformer-XL adds segment-level recurrence so the model can reuse hidden states from previous segments, breaking the fixed-length context limitation.

## Why I care
My GPT processes independent chunks with no memory between them — context fragmentation. Transformer-XL was the first major approach to extending effective context beyond fixed segments.

## My current understanding
- builds-on [[02 - Batching & Data Loading]] — I understand block_size as the context window and how chunks are independent
- builds-on [[13 - Positional Encoding]] — XL needed a new positional scheme for cross-segment attention
- My model: each batch is independent. The model sees block_size tokens and nothing before that.
- Transformer-XL: caches hidden states from the previous segment and allows attention over them
- This means the effective context is longer than block_size without recomputing everything
- Combined recurrence with a relative positional scheme
- Not sure how the caching mechanism works
- Not sure how gradients flow through cached states (or if they do)

## Open questions
- [ ] How does the segment-level recurrence cache work? What's stored between segments?
- [ ] Do gradients flow through the cached states or are they detached?
- [ ] How does the relative positional encoding in XL work?
- [ ] Why didn't Transformer-XL become the standard approach? What replaced it?
- [ ] How does this compare to just making block_size bigger?
- [ ] Could I add segment recurrence to my GPT code?

## Notes

## Resources
- Dai et al. 2019 — [Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context](https://arxiv.org/abs/1901.02860)
