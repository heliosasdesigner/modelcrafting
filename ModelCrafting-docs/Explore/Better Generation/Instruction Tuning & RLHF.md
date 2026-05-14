---
topic: Instruction Tuning & RLHF
depth: 🔴 name-only
prereqs:
  - "[[04 - Training Loop & Optimization]]"
  - "[[03 - Logits, Loss & Text Generation]]"
---

# Instruction Tuning & RLHF

## One sentence
A pretrained LM is not automatically a good assistant — instruction tuning teaches it to follow instructions, and RLHF (Reinforcement Learning from Human Feedback) aligns it with human preferences via a reward model.

## Why I care
This is the gap between a base model (what I built) and a chat model (what people actually use). InstructGPT showed a smaller aligned model can be preferred over a much larger base model.

## My current understanding
- builds-on [[03 - Logits, Loss & Text Generation]] — generation is what gets aligned
- builds-on [[04 - Training Loop & Optimization]] — RLHF adds new training stages beyond basic pretraining
- The pipeline: pretrain → instruction tune (supervised on demonstrations) → RLHF (optimize for human preferences)
- Instruction tuning: fine-tune on (instruction, response) pairs. Model learns to follow directions.
- RLHF: train a reward model on human preference comparisons, then use RL (PPO) to optimize the LM against that reward
- InstructGPT: showed this pipeline makes models dramatically more helpful
- Not sure how the reward model works
- Not sure how PPO actually updates the language model
- Don't understand why RL is needed — why not just fine-tune on good examples?

## Open questions
- [ ] How is the reward model trained? What data does it need?
- [ ] How does PPO update the language model? What's the RL loop?
- [ ] Why can't you just fine-tune on the best examples instead of using RL?
- [ ] What is the KL penalty and why is it needed to prevent reward hacking?
- [ ] How much data does RLHF need compared to pretraining?
- [ ] Is RLHF being replaced by DPO and other simpler methods?
- [ ] contrast [[DPO]] — DPO is supposed to be simpler, how?

## Notes

## Resources
- Ouyang et al. 2022 — [Training language models to follow instructions with human feedback (InstructGPT)](https://arxiv.org/abs/2203.02155)
