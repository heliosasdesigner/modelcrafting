---
topic: RAG (Retrieval-Augmented Generation)
depth: 🔴 name-only
prereqs:
  - "[[03 - Logits, Loss & Text Generation]]"
  - "[[12 - Full GPT Architecture]]"
---

# RAG (Retrieval-Augmented Generation)

## One sentence
RAG combines a parametric language model with a non-parametric retriever/index so the model can fetch relevant passages at generation time instead of relying solely on what's encoded in its weights.

## Why I care
This is one of the most important non-architecture concepts. A modern AI system is often "Transformer + retrieval + tools," not "Transformer alone." It solves the stale knowledge and citation problems.

## My current understanding
- builds-on [[03 - Logits, Loss & Text Generation]] — the LM generates conditioned on retrieved context
- builds-on [[12 - Full GPT Architecture]] — RAG wraps around a standard LM, doesn't change its architecture
- Vanilla LLMs store knowledge parametrically — all facts must be learned during training
- Problems: knowledge gets stale, model can't cite sources, facts that should live in a database waste parameters
- RAG: at generation time, retrieve relevant documents from an index and prepend them to the context
- The LM then generates based on both the query and retrieved passages
- This is how modern chatbots handle current information
- Not sure how the retriever works (embeddings? keyword search?)
- Not sure if retrieval is differentiable or a separate system

## Open questions
- [ ] How does the retriever work? Dense embeddings, sparse search, or hybrid?
- [ ] Is retrieval differentiable (trained end-to-end) or a separate pipeline?
- [ ] How do you build the document index? What embedding model?
- [ ] What happens when retrieved passages contradict the model's parametric knowledge?
- [ ] How does RAG compare to just having a very long context window?
- [ ] What are the failure modes of RAG? (bad retrieval, hallucinating despite context)
- [ ] Could I build a simple RAG system around my GPT model?

## Notes

## Resources
- Lewis et al. 2020 — [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)
