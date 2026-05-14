# Vault Guide — Structure & Principles

This document defines how the ModelCrafting knowledge base is organized and how to use it effectively. It serves as the operating manual for both you (the learner) and Claude (your study partner).

---

## The Two-Tier System

All knowledge lives in one of two tiers based on a single test: **did I build it and prove I understand it?**

### Core — What I Built

Knowledge verified by implementation. Every Core note is backed by code I wrote, ran, and debugged. If I can't point to a function in my codebase that demonstrates the concept, it doesn't belong in Core.

**Subgrouped by component** — what the thing IS:

| Folder | Contains | Maps to |
|--------|----------|---------|
| `Core/Data/` | Data loading, tokenization, batching | The pipeline before the model |
| `Core/Attention/` | Self-attention math, heads, scoring | The "communication" step |
| `Core/Architecture/` | FFN, residuals, norms, blocks, full model | The structural components |
| `Core/Training/` | Loss, optimization, training loop, model stages | How the model learns |
| `Core/Reference/` | Hyperparameters, PyTorch patterns, FAQ | Lookup tables and checklists |

This mirrors how the code is structured. When you think "how does data flow in?", open `Data/`. When you think "what happens inside a block?", open `Architecture/`. Modular thinking about modular components.

### Explore — What I'm Studying

Concepts I've heard of, read about, or partially understand but haven't implemented. These notes track learning progress and give Claude context to explain at the right level.

**Subgrouped by problem** — what question I'm trying to answer:

| Folder | Question | Example Topics |
|--------|----------|----------------|
| `Explore/Scale Capacity/` | How do models get bigger without linear cost? | MoE, distillation, pruning, quantization |
| `Explore/Stable Training/` | How do we stop training from blowing up? | Gradient clipping, warmup, loss spikes, pre-norm vs post-norm |
| `Explore/Long & Cheap Context/` | How do we handle more tokens affordably? | RoPE, ALiBi, Flash Attention, sparse attention, ring attention |
| `Explore/Better Generation/` | How do we make output quality better? | RLHF, DPO, sampling strategies, beam search |
| `Explore/Fast Inference/` | How do we make generation faster? | KV cache, speculative decoding, grouped-query attention |
| `Explore/Adapt to Tasks/` | How do we specialize a model cheaply? | LoRA, QLoRA, fine-tuning, in-context learning |

The problem framing is intentional. You don't come to MoE thinking "I want to learn routing algorithms." You come thinking "how do models get bigger?" — and MoE is one answer. When you encounter a new term, the question it answers tells you which folder it belongs in.

### Graduation

When you implement an Explore topic in code:
1. All open questions in the Explore note are checked off
2. A new Core note is created, tied to actual code, placed in the appropriate Core subfolder
3. The Explore note can be deleted or kept as a learning artifact
4. The index note (`00`) is updated: the topic moves from the Explore table to the Core table

---

## Depth Markers

Every Explore note has a depth marker in its frontmatter. This tells both you and Claude where your understanding is.

| Depth | Meaning | What you can do | How Claude explains |
|-------|---------|-----------------|---------------------|
| 🔴 name-only | "I've heard of it" | State the name and vague purpose | Intuition, analogies, no math. Connect to things you built. |
| 🟡 concept | "I get the idea, not the mechanism" | Explain what it does, not how | Mechanism-level. Diagrams. Walk through the algorithm step by step. |
| 🟢 deep | "I understand how it works, haven't built it" | Explain the mechanism, reason about tradeoffs | Implementation-focused. Pseudocode. Edge cases. "Here's what your code would look like." |
| ✅ implemented | Graduate to Core | Build it, test it, debug it | You're teaching now. |

Update the marker honestly as your understanding grows. The depth marker on the index note (`00`) shows the highest depth across all notes in each Explore group — a quick progress dashboard.

---

## Linking Principles

Links are how you build a mental model, not just navigation. Every link must carry meaning.

### Three Link Types

Always prefix a link with its type and follow it with a reason:

**`builds-on`** — "I need this to understand that"
```markdown
- builds-on [[09 - Feed-Forward Networks]] — MoE replaces the single FFN with N expert FFNs
```
This is the most important link type. It creates a dependency graph — your actual learning path. If you don't understand the target, you're not ready for this note.

**`enables`** — "Understanding this unlocks that"
```markdown
- enables [[Mixture of Experts (MoE)]] — MoE routes between multiple FFNs
```
Forward pointers to what becomes accessible next. Only add these when you actually know the connection — don't speculate.

**`contrast`** — "These look similar but differ in X"
```markdown
- contrast [[13 - Positional Encoding]] — RoPE rotates embeddings rather than adding them
```
This is where real understanding sharpens. Confusion usually lives between two concepts that look alike. Contrast links force you to articulate the difference.

### Link Direction Rules

```
Core  ←──  Explore       ✅  Anchor new ideas in what you built
Core  ──→  Explore       ❌  Don't pollute stable notes with unstable refs
Core  ←→   Core          ✅  These are all solid — link freely
Explore ←→ Explore       ⚠️  Sparingly, only genuine relationships
```

Explore notes link to Core notes (prereqs). Core notes do NOT link forward to Explore topics. Your proven knowledge shouldn't depend on things you're still figuring out.

### Link Hygiene

- **Every link needs a reason after it.** Never write a bare `[[link]]`. If you can't write the reason in one clause, the link doesn't exist yet in your mental model.
- **Max 3–5 `builds-on` links per note.** More than that means you're either missing an intermediate concept (create it) or the note covers too much (split it).
- **Use heading links for precision.** `[[07 - Self-Attention Mechanism#Scaled Dot-Product]]` is better than `[[07 - Self-Attention Mechanism]]` when you mean a specific part.

### Reading the Graph

When you open Obsidian's graph view, the structure tells you something:

- **Highly connected Core notes** = foundational concepts (FFN, attention, transformer block). These are your strongest mental anchors.
- **Isolated Explore notes** (no `builds-on` links) = you haven't connected them to what you know. That's your highest-priority study task.
- **Chains of Explore notes** = a learning path you can follow forward.

---

## The Explore Note Format

Every Explore note follows a standard template (see `_templates/explore-template.md`):

```markdown
---
topic: {{title}}
depth: 🔴 name-only
prereqs:
  - "[[Core note this builds on]]"
---

# {{title}}

## One sentence         ← Forces you to state what you think this is
## Why I care           ← Connects it to your learning goals
## My current understanding  ← THE KEY SECTION — what you think you know (even if wrong)
## Open questions       ← Drives conversations and tracks progress
## Notes                ← Filled in over time
## Resources            ← Papers, videos, posts
```

**"My current understanding" is the most important section.** Writing what you think forces you to confront what you actually know vs what you assume. Wrong entries are fine — correcting them later is the learning. Claude reads this section to calibrate: no over-explaining what you already get, no under-explaining what you're missing.

**"Open questions" are your curriculum.** Each unchecked question is a conversation waiting to happen. When all questions are checked off and you can answer them from memory, you're ready to implement.

---

## How Claude Uses This Vault

When you ask Claude about a topic:

1. **Claude reads your Explore note** (if one exists) to understand your current depth
2. **Claude checks the depth marker** to calibrate explanation complexity
3. **Claude reads "My current understanding"** to see what's correct, what's wrong, and what's missing
4. **Claude addresses your open questions** rather than dumping everything about the topic
5. **Claude links explanations back to Core notes** you've already built — connecting new ideas to proven understanding

This means: the better you maintain your notes, the better Claude can teach you. A note that says "I think MoE uses some kind of gate" gives Claude more to work with than an empty note.

---

## Adding New Topics

1. Decide which problem folder it belongs in (which question does it answer?)
2. Copy `_templates/explore-template.md` into the folder
3. Fill in at least: one sentence, why you care, and 2–3 open questions
4. Add `builds-on` links to the Core notes it depends on
5. Add a row to the Explore table in `00 - Building GPT From Scratch.md`

If a topic doesn't fit any existing problem folder, that's a signal you've found a new question worth asking. Create the folder, name it as a question, and add it to the index.

---

## Maintenance

- **After each study session**: Update depth markers if your understanding has shifted. Check off answered open questions. Add new questions that surfaced.
- **When notes pile up in a folder**: Consider whether you need an intermediate concept note to bridge the gap between Core and advanced Explore topics.
- **When an Explore note feels complete**: All questions checked, you can explain it from memory — it's ready to graduate. Implement it, write the Core note, update the index.
