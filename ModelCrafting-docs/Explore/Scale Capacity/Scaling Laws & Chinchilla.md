---
topic: Scaling Laws & Chinchilla
depth: 🔴 name-only
prereqs:
  - "[[04 - Training Loop & Optimization]]"
  - "[[16 - Hyperparameter Reference]]"
---

# Scaling Laws & Chinchilla

## One sentence
Loss follows predictable power-law relationships with model size, dataset size, and compute — and Chinchilla showed most large models were undertrained on data relative to their parameter count.

## Why I care
This changed the field from "just make the network bigger" to "how many parameters? how many tokens? what's the optimal balance?" — it's the bridge between model design and training economics.

## My current understanding
- builds-on [[04 - Training Loop & Optimization]] — scaling laws predict how loss changes with more training
- builds-on [[16 - Hyperparameter Reference]] — the hyperparameter tables hint at scaling patterns (GPT-2 to GPT-3)
- Kaplan et al.: loss = power law of model size, data size, compute. Predictable.
- Chinchilla (Hoffmann et al.): for fixed compute, train a smaller model on more tokens. Many models were undertrained.
- This explains why LLaMA (smaller, more tokens) competed with GPT-3 (bigger, fewer tokens per parameter)
- Don't understand the actual power-law formulas
- Don't know how to use scaling laws for my own experiments

## Open questions
- [ ] What are the actual power-law formulas? What do the exponents mean?
- [ ] How do you calculate the "compute-optimal" model/data ratio?
- [ ] Does Chinchilla-optimal mean always smaller? Are there exceptions?
- [ ] How do scaling laws change for MoE models vs dense?
- [ ] Can I observe scaling law behavior even at my tiny nanoGPT scale?
- [ ] What broke the Chinchilla consensus (if anything)?

## Notes

## Resources
- Kaplan et al. 2020 — [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
- Hoffmann et al. 2022 — [Training Compute-Optimal Large Language Models (Chinchilla)](https://arxiv.org/abs/2203.15556)
