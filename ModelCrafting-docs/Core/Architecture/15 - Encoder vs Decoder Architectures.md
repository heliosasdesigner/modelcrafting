# Encoder vs Decoder Architectures

> Part of [[00 - Building GPT From Scratch]] — Deep-Dive Theory
> Related: [[07 - Self-Attention Mechanism]] | [[11 - The Transformer Block]]

---

## 1. The Three Transformer Architectures

The original "Attention is All You Need" paper introduced an **encoder-decoder** architecture. Since then, the community has found that using only the encoder or only the decoder works better for specific task families.

```
┌─────────────────────────────────────────────────────────────────┐
│                    The Transformer Family                        │
├───────────────────┬───────────────────┬─────────────────────────┤
│     Encoder       │     Decoder       │    Encoder-Decoder      │
│   (Bidirectional) │   (Autoregressive)│    (Seq-to-Seq)        │
├───────────────────┼───────────────────┼─────────────────────────┤
│ BERT              │ GPT-1/2/3/4       │ Original Transformer    │
│ RoBERTa           │ Llama             │ T5                      │
│ DeBERTa           │ Claude            │ BART                    │
│ ViT               │ Mistral           │ Whisper (ASR)           │
│ CLIP (text enc)   │ Gemma             │ Flan-T5                 │
└───────────────────┴───────────────────┴─────────────────────────┘
```

---

## 2. Encoder (Bidirectional)

### Masking: None — Every Token Sees Every Other Token

```
Attention matrix (no mask):

       t0   t1   t2   t3   t4
t0   [ ✓    ✓    ✓    ✓    ✓ ]   ← sees everything
t1   [ ✓    ✓    ✓    ✓    ✓ ]
t2   [ ✓    ✓    ✓    ✓    ✓ ]
t3   [ ✓    ✓    ✓    ✓    ✓ ]
t4   [ ✓    ✓    ✓    ✓    ✓ ]   ← sees everything
```

### Key Property

Every token can attend to every other token — **full bidirectional context**. There's no masking at all.

### Code Change

To convert our decoder to an encoder, simply **delete one line**:

```python
# Decoder (causal) — this project:
wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))  # ← delete this

# Encoder (bidirectional):
# (no masking line)
```

### Best For: Understanding Tasks

| Task | Why Encoder Works |
|------|------------------|
| Text classification | Needs full sentence context to classify |
| Sentiment analysis | "not bad" requires seeing both words |
| Named entity recognition | Entity type depends on surrounding context |
| Question answering | Answer depends on full passage |
| Image classification (ViT) | All patches should see all other patches |
| Protein structure prediction | All residues interact |

### Limitation

**Cannot generate text autoregressively.** Since all tokens see all tokens, there's no notion of "predict the next token" — the model would need the complete output to predict any part of it (chicken-and-egg problem).

---

## 3. Decoder (Causal/Autoregressive)

### Masking: Lower-Triangular — Each Token Sees Only Past + Self

```
Attention matrix (causal mask):

       t0   t1   t2   t3   t4
t0   [ ✓    ✗    ✗    ✗    ✗ ]   ← sees only itself
t1   [ ✓    ✓    ✗    ✗    ✗ ]
t2   [ ✓    ✓    ✓    ✗    ✗ ]
t3   [ ✓    ✓    ✓    ✓    ✗ ]
t4   [ ✓    ✓    ✓    ✓    ✓ ]   ← sees all previous
```

### Key Property

Token at position `t` can only attend to positions `0, 1, ..., t`. This enforces the **autoregressive factorization**:

$$P(x_1, x_2, \ldots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_1, \ldots, x_{t-1})$$

This is the architecture used in this project — see [[07 - Self-Attention Mechanism]] for the implementation.

### Best For: Generation Tasks

| Task | Why Decoder Works |
|------|------------------|
| Text generation | Naturally produces one token at a time |
| Code completion | Generates code left-to-right |
| Language modeling | Models P(next | past) |
| Dialogue | Generates responses token by token |
| Music generation | Sequential generation of notes |

### Limitation

**Cannot look at future context.** For tasks like translation where seeing the full input is important, a pure decoder must use the input as a prefix, which is less parameter-efficient than a dedicated encoder.

---

## 4. Encoder-Decoder (Sequence-to-Sequence)

### Architecture: Two Stacks with Cross-Attention

```
Source: "Je suis étudiant"
    │
    ▼
┌──── ENCODER ──────────────────────────────────────┐
│  Self-Attention (NO mask — sees full source)       │
│  Feed-Forward                                      │
│  (× N layers)                                     │
└──────────────────────────┬────────────────────────┘
                           │  "memory" (encoder output)
                           │
Target: "<start> I am a student"
    │
    ▼
┌──── DECODER ──────────────────────────────────────┐
│  Masked Self-Attention (causal — target tokens)    │
│      ↓                                             │
│  Cross-Attention (queries from decoder,            │
│                   keys/values from encoder memory) │
│      ↓                                             │
│  Feed-Forward                                      │
│  (× N layers)                                     │
└───────────────────────────────────────────────────┘
    │
    ▼
Output: "I am a student <end>"
```

### Cross-Attention — The Bridge

```python
# In self-attention (encoder or decoder):
Q = decoder_hidden @ W_Q   # queries from same sequence
K = decoder_hidden @ W_K   # keys from same sequence
V = decoder_hidden @ W_V   # values from same sequence

# In cross-attention (decoder attending to encoder):
Q = decoder_hidden @ W_Q   # queries from DECODER
K = encoder_output @ W_K   # keys from ENCODER
V = encoder_output @ W_V   # values from ENCODER
```

Cross-attention lets each decoder position **dynamically look at the entire source sequence** to decide what information to use for the current prediction.

### Attention Patterns in Each Component

| Component | Q Source | K,V Source | Masking |
|-----------|---------|------------|---------|
| Encoder self-attention | Encoder | Encoder | None (full) |
| Decoder self-attention | Decoder | Decoder | Causal (lower-tri) |
| Cross-attention | Decoder | Encoder | None (decoder can see all of encoder) |

### Best For: Transformation Tasks

| Task | Why Enc-Dec Works |
|------|------------------|
| Translation | Full source context (encoder) + sequential generation (decoder) |
| Summarization | Read full document (encoder) + generate summary (decoder) |
| Speech recognition | Process full audio (encoder) + generate text (decoder) |
| Image captioning | Process image (encoder) + generate caption (decoder) |

---

## 5. Self-Attention vs Cross-Attention

| Aspect | Self-Attention | Cross-Attention |
|--------|---------------|-----------------|
| Q comes from | Same sequence | Decoder |
| K, V come from | Same sequence | Encoder (different sequence) |
| Use case | Within a single sequence | Between two sequences |
| Masking | Causal (decoder) or none (encoder) | Usually none (decoder sees all encoder) |
| Present in | All transformer variants | Only encoder-decoder models |

### Analogy

- **Self-attention**: A group discussing among themselves — everyone talks and listens within the same meeting
- **Cross-attention**: A Q&A session — the audience (decoder) asks questions, the panel (encoder) provides answers

---

## 6. Mask Types

| Mask Type | Shape | Use Case | Effect |
|-----------|-------|----------|--------|
| **No mask** | — | Encoder | All tokens attend to all |
| **Causal (lower-tri)** | (T, T) | Decoder | Token t sees only 0..t |
| **Padding mask** | (B, T) | Any | Prevents attention to `<PAD>` tokens |
| **Sliding window** | (T, T) | Efficient attention | Token t sees only (t-w)..t |
| **Block sparse** | Custom | Long sequences | Attention only within/across predefined blocks |
| **Dilated** | Custom | Multiscale | Skip-pattern attention (every k-th token) |

### Padding Mask Example

```
Batch:
  "hello world <PAD> <PAD>"    mask: [1, 1, 0, 0]
  "I am a student"             mask: [1, 1, 1, 1]
```

Padding tokens should receive **zero attention** — they contain no information and would pollute the weighted average.

---

## 7. Choosing an Architecture

```
                     ┌─── Understanding? ──► ENCODER (BERT, ViT)
                     │
Start ──► Task? ─────┤
                     │
                     ├─── Generation? ──► DECODER (GPT, Llama)
                     │
                     └─── Transformation? ──► ENCODER-DECODER (T5, BART)
```

### Modern Trend

The trend has shifted toward **decoder-only** models for most tasks:
- GPT-4, Claude, Llama, Gemini all use decoder-only architectures
- They handle understanding tasks by framing them as generation (e.g., "Is this sentiment positive? Answer: yes")
- Simpler architecture, easier to scale, single training objective (next-token prediction)

> [!note] Why Decoder-Only Won
> - **Simplicity**: One architecture, one training objective
> - **Scaling**: Decoder-only scales more predictably
> - **Versatility**: Any task can be framed as text generation
> - **In-context learning**: Decoder-only models naturally support few-shot prompting
> - **The cost**: Slightly less efficient for pure understanding tasks compared to encoders

---

## Related Notes

- **Causal masking implementation**: [[07 - Self-Attention Mechanism]]
- **The block used in all variants**: [[11 - The Transformer Block]]
- **Full decoder model**: [[12 - Full GPT Architecture]]
- **Score functions used in attention**: [[14 - Attention Score Functions]]
- **Position encoding for all variants**: [[13 - Positional Encoding]]
