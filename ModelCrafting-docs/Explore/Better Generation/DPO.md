---
topic: DPO (Direct Preference Optimization)
depth: 🔴 name-only
prereqs:
  - "[[04 - Training Loop & Optimization]]"
---

# DPO (Direct Preference Optimization)

## One sentence
DPO aligns language models with human preferences by directly optimizing a preference-based loss function, eliminating the need for a separate reward model and RL training loop.

## Why I care
DPO simplified the RLHF pipeline dramatically. Understanding why RL isn't needed tells me something deep about what preference optimization actually does.

## My current understanding
- builds-on [[04 - Training Loop & Optimization]] — DPO is a training objective, not an architecture change
- contrast [[Instruction Tuning & RLHF]] — DPO removes the reward model and RL loop that RLHF requires
- RLHF: train reward model → use RL to optimize → complex, unstable
- DPO: directly optimize the model on preference pairs (chosen vs rejected responses)
- The key insight is that the optimal policy under RLHF can be expressed as a closed-form function of the preference data
- This means you can skip the reward model entirely
- Much simpler to implement than full RLHF
- Not sure what the actual DPO loss function looks like
- Not sure how DPO quality compares to full RLHF

## Open questions
- [ ] What does the DPO loss function look like mathematically?
- [ ] How does DPO derive the closed-form optimal policy from RLHF?
- [ ] How does DPO quality compare to RLHF in practice?
- [ ] What data format does DPO need? Just (chosen, rejected) pairs?
- [ ] What are DPO's failure modes or limitations?
- [ ] Are there newer variants (IPO, KTO, ORPO) that improve on DPO?

## Notes

## Resources
- Rafailov et al. 2023 — [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290)
