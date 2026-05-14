---
topic: Mamba & State-Space Models
depth: 🔴 name-only
prereqs:
  - "[[07 - Self-Attention Mechanism]]"
  - "[[06 - The Math Behind Self-Attention]]"
---

# Mamba & State-Space Models

## One sentence

Mamba replaces attention with selective state-space layers that process sequences in linear time, achieving strong long-sequence performance without the quadratic cost of attention.

## Why I care

"Transformer vs RNN" is NOT over. The field is actively revisiting memory-like and state-space ideas. Mamba challenges the assumption that attention is the only viable sequence mechanism.

## My current understanding

- contrast [[07 - Self-Attention Mechanism]] — attention looks at all pairs; Mamba processes sequentially like an RNN but with better memory
- contrast [[06 - The Math Behind Self-Attention]] — attention is O(n²); Mamba is O(n)
- Earlier subquadratic models struggled because they lacked content-based reasoning
- Mamba introduces "selective" state spaces — the state transition depends on the input content
- It has a hardware-aware recurrent algorithm for efficient GPU execution
- Linear scaling with sequence length
- Mamba-2/SSD builds a theoretical bridge: "Transformers are SSMs" — attention and structured state-space models are more related than people thought
- Not sure what a state-space model actually is mathematically
- Not sure what "selective" means concretely
- Not sure how Mamba compares to attention on actual tasks

## Open questions

- [ ] What is a state-space model (SSM)? What's the mathematical formulation?
- [ ] What makes Mamba "selective" vs previous SSMs (S4)?
- [ ] How does Mamba's hardware-aware algorithm work?
- [ ] How does Mamba quality compare to transformers of similar size?
- [ ] What is the "Transformers are SSMs" connection in Mamba-2?
- [ ] Are hybrid models (some attention + some Mamba layers) the future?
- [ ] Could I implement a simple SSM layer to compare with my attention implementation?

## Notes

## Resources

- Gu & Dao 2023 — [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752)
- Dao & Gu 2024 — [Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality](https://arxiv.org/abs/2405.21060)
