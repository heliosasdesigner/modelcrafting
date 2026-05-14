---
topic: Titans & Memory Modules
depth: 🔴 name-only
prereqs:
  - "[[07 - Self-Attention Mechanism]]"
  - "[[12 - Full GPT Architecture]]"
---

# Titans & Memory Modules

## One sentence

Titans proposes a learned long-term memory module that works alongside attention, addressing the limitation that attention is excellent short-term exact memory but expensive and bounded.

## Why I care

The fixed context window may not be the right long-term memory mechanism. This is an active frontier — asking whether models need persistent memory beyond what attention provides.

## My current understanding

- builds-on [[07 - Self-Attention Mechanism]] — attention is "short-term exact memory" over the current window
- builds-on [[12 - Full GPT Architecture]] — Titans adds a memory module alongside the standard transformer
- contrast [[Mamba & State-Space Models]] — Mamba replaces attention; Titans augments it with memory
- Attention is bounded by the context window. Even with long-context tricks, it's expensive.
- Titans proposes a separate learned memory mechanism for long-term dependencies
- The idea: attention handles nearby precise recall, memory handles distant pattern retention
- This is early/frontier research
- Not sure what the memory module looks like architecturally
- Not sure how the model decides what to store in memory vs rely on attention

## Open questions

- [ ] What does the memory module architecture look like?
- [ ] How does the model learn what to store vs what to attend to?
- [ ] How does memory scale compared to extending the attention window?
- [ ] How does this compare to retrieval-based approaches (RAG)?
- [ ] Is this a practical technique yet or still research-stage?
- [ ] What other memory-augmented transformer approaches exist?

## Notes

## Resources

- Behrouz et al. 2025 — [Titans: Learning to Memorize at Test Time](https://arxiv.org/abs/2501.00663)
