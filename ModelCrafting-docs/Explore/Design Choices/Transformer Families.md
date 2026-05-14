---
topic: "Transformer Families (Encoder, Decoder, Encoder-Decoder)"
depth: 🟡 concept
prereqs:
  - "[[15 - Encoder vs Decoder Architectures]]"
  - "[[07 - Self-Attention Mechanism]]"
---

# Transformer Families (Encoder, Decoder, Encoder-Decoder)

## One sentence
"Transformer" is not one architecture — it's three families (encoder-only like BERT, decoder-only like GPT, encoder-decoder like T5), each defined by its masking pattern and training objective.

## Why I care
Understanding which family to choose for which task is the first major design decision. I already implemented the decoder-only path but need to understand why BERT and T5 exist and what they're better at.

## My current understanding
- builds-on [[15 - Encoder vs Decoder Architectures]] — I know the three patterns and their masking
- builds-on [[07 - Self-Attention Mechanism]] — causal mask is what makes decoder-only work
- Encoder-only (BERT): bidirectional, mask some tokens, reconstruct. Great for understanding tasks.
- Decoder-only (GPT): causal mask, predict next token. Won because it scales to chat, code, reasoning via prompting.
- Encoder-decoder (T5): encode full source, decode target. Unified many NLP tasks as text-to-text.
- GPT-3 made "scale + prompting" undeniable — one architecture does many tasks
- Not sure why encoder-only fell out of favor for most modern LLMs
- Not sure when encoder-decoder is strictly better than decoder-only

## Open questions
- [ ] Why did decoder-only win over encoder-decoder for modern LLMs?
- [ ] What tasks still favor BERT-style encoders?
- [ ] How does in-context learning work in decoder-only but not naturally in encoder-only?
- [ ] Could my GPT code be adapted to do encoder-only training by just changing the mask?
- [ ] What is the "text-to-text" framing of T5 and why was it influential?

## Notes


## Resources
- Devlin et al. 2018 — [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805)
- Radford et al. 2018 — [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)
- Raffel et al. 2019 — [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer (T5)](https://arxiv.org/abs/1910.10683)
