# Data Preparation & Tokenization

> Part of [[00 - Building GPT From Scratch]] — Foundations
> Next: [[02 - Batching & Data Loading]]

---

## 1. The Dataset — Tiny Shakespeare

The project uses **Tiny Shakespeare**, a concatenation of all of Shakespeare's works into a single text file.

| Property | Value |
|----------|-------|
| File | `data/tiny_shakespeare.txt` |
| Size | ~1.1 MB |
| Total characters | ~1,115,394 |
| Unique characters | 65 |
| Content | All of Shakespeare's plays and poems |

**Sample:**
```
First Citizen:
Before we proceed any further, hear me speak.

All:
Speak, speak.

First Citizen:
You are all resolved rather to die than to famish?
```

> [!tip] Why Tiny Shakespeare?
> It's small enough to train on a single CPU/GPU in minutes, yet complex enough to demonstrate real language patterns — character dialogue, verse structure, varied vocabulary. The model learns Shakespeare's style including character names, stage directions, and iambic meter.

---

## 2. What is Tokenization?

**Tokenization** is the process of converting raw text into a sequence of integers (tokens) that a neural network can process.

```
"Hello" → [46, 43, 50, 50, 53]    (character-level)
"Hello" → [15496]                   (subword-level, GPT-2 BPE)
```

Every language model needs a tokenizer. The choice of tokenizer fundamentally affects:
- **Vocabulary size** → model's embedding table size
- **Sequence length** → how many "steps" the model needs for a given text
- **Granularity** → whether the model reasons about characters, subwords, or whole words

### Tokenizer Comparison

| Method | Vocab Size | Granularity | Example for "unhappiness" | Used By |
|--------|-----------|-------------|---------------------------|---------|
| **Character-level** | ~100 | Individual characters | `['u','n','h','a','p','p','i','n','e','s','s']` (11 tokens) | This project |
| **BPE (Byte-Pair Encoding)** | 30k-100k | Subwords | `['un', 'happiness']` (2 tokens) | GPT-2, GPT-3, GPT-4 |
| **WordPiece** | 30k | Subwords | `['un', '##happ', '##iness']` (3 tokens) | BERT |
| **SentencePiece** | 32k-256k | Subwords (BPE or Unigram) | `['▁un', 'happi', 'ness']` (3 tokens) | Llama, T5, PaLM |
| **Word-level** | 100k+ | Whole words | `['unhappiness']` (1 token) | Older models (Word2Vec) |
| **Byte-level** | 256 | Raw bytes (UTF-8) | 11 byte tokens | ByT5, some multimodal models |

> [!info] Why Character-Level for Learning?
> Character-level tokenization is the simplest approach — it requires no external tokenizer library, no training of the tokenizer itself, and makes every step transparent. In production, subword tokenizers are vastly more efficient because they compress common patterns (e.g., "the" is one token instead of three characters).

---

## 3. Building the Character-Level Tokenizer

### 3.1 Extract Vocabulary

```python
# Get all unique characters and sort them
chars = sorted(list(set(text)))
vocab_size = len(chars)  # 65
```

The 65 characters include:
- `\n` (newline)
- Space ` `
- Punctuation: `!`, `'`, `,`, `.`, `:`, `;`, `?`
- Uppercase letters: `A-Z`
- Lowercase letters: `a-z`

### 3.2 Create Mappings

```python
# Character → Integer (encoding)
s_to_i = {ch: i for i, ch in enumerate(chars)}

# Integer → Character (decoding)
i_to_s = {i: ch for i, ch in enumerate(chars)}
```

This creates a **bijective mapping** — every character has exactly one integer, and vice versa.

**Example mapping (partial):**
```
'\n' → 0      'A' → 13     'a' → 39
' '  → 1      'B' → 14     'b' → 40
'!'  → 2      'C' → 15     'c' → 41
...            ...           ...
```

### 3.3 Encode & Decode Functions

```python
# Encoder: string → list of integers
encode = lambda string: [s_to_i[character] for character in string]

# Decoder: list of integers → string
decode = lambda indices: "".join([i_to_s[ind] for ind in indices])
```

**Example round-trip:**
```python
encode("hello")               # → [46, 43, 50, 50, 53]
decode([46, 43, 50, 50, 53])  # → "hello"
decode(encode("hello"))       # → "hello" (identity)
```

> [!warning] Limitation
> This tokenizer can only handle characters present in the training text. If you pass a character it hasn't seen (e.g., emoji, Chinese characters), it will crash with a `KeyError`. Production tokenizers handle unknown characters via byte fallbacks or special `<UNK>` tokens.

---

## 4. Converting Text to Tensors

After encoding, we convert the entire text into a **single PyTorch tensor**:

```python
data = torch.tensor(encode(text), dtype=torch.long)
# data.shape → torch.Size([1115394])
# data.dtype → torch.int64
```

| Property | Value |
|----------|-------|
| Shape | `(1115394,)` — a 1D vector |
| Dtype | `torch.long` (int64) |
| First 10 values | `[18, 47, 56, 57, 58, 1, 15, 47, 58, ...]` |

> [!note] Why `torch.long`?
> `torch.long` is an alias for `torch.int64` (64-bit integer). It's required because `nn.Embedding` uses integer indices to look up rows in the embedding table. Floating-point indices don't work for table lookups.

**Verify the encoding:**
```python
data[:10]                        # tensor([18, 47, 56, 57, 58,  1, 15, 47, 58, ...])
decode(data[:10].tolist())       # "First Citi"
```

---

## 5. Train/Validation Split

```python
n = int(0.9 * len(data))   # 90% for training
train_data = data[:n]       # first 90% → ~1,003,854 tokens
val_data = data[n:]          # last 10% → ~111,540 tokens
```

| Split | Size | Percentage | Purpose |
|-------|------|-----------|---------|
| Training | ~1,003,854 tokens | 90% | Model learns from this data |
| Validation | ~111,540 tokens | 10% | Measures generalization (unseen data) |

### Why Split the Data?

- **Training loss** tells you how well the model memorizes the training data
- **Validation loss** tells you how well the model **generalizes** to new data
- If training loss keeps dropping but validation loss starts rising → **overfitting**
- The gap between training and validation loss is a key diagnostic signal

### Why a Sequential Split?

For language modeling, a sequential split (first 90% vs last 10%) is standard because:
- The model needs to learn from **continuous text** (not shuffled fragments)
- Shakespeare's works have different styles across plays — the val set tests whether the model learned general patterns, not just the specific plays in training
- Unlike classification tasks, there's no "class imbalance" to worry about

> [!tip] In Production
> Large-scale models use more sophisticated splits:
> - Stratified sampling across documents
> - Held-out test sets from entirely different sources
> - Deduplication to prevent data leakage
> - Contamination analysis against benchmark datasets

---

## 6. The Data Pipeline — End to End

```
Raw Text File
    │
    ▼
"First Citizen:\nBefore we proceed..."
    │  extract unique chars → sorted vocabulary (65 chars)
    │  build s_to_i and i_to_s mappings
    ▼
encode("First Citizen:...") → [18, 47, 56, 57, 58, 1, 15, ...]
    │
    │  torch.tensor(..., dtype=torch.long)
    ▼
data = tensor([18, 47, 56, 57, 58, 1, 15, ...])   # shape: (1115394,)
    │
    │  split at 90%
    ▼
train_data = data[:1003854]     val_data = data[1003854:]
    │                                │
    ▼                                ▼
  get_batch("train")           get_batch("val")
    │                                │
    ▼                                ▼
  (xb, yb) → model             (xb, yb) → loss estimation
```

---

## 7. Comparing to Production Tokenizers

### BPE (Byte-Pair Encoding) — How GPT-2/3/4 Tokenize

BPE starts with individual bytes/characters and iteratively merges the most frequent pair:

```
Step 0: ['l', 'o', 'w', 'e', 'r']         ← character-level
Step 1: ['lo', 'w', 'e', 'r']              ← merge most common pair ('l','o')
Step 2: ['low', 'e', 'r']                  ← merge ('lo','w')
Step 3: ['low', 'er']                      ← merge ('e','r')
Step 4: ['lower']                           ← merge ('low','er')
```

The number of merges determines the vocabulary size. GPT-2 uses ~50,257 tokens.

### Trade-offs

| Aspect | Character-Level (this project) | BPE (production) |
|--------|-------------------------------|-------------------|
| Vocabulary size | 65 | 50,000+ |
| Tokens per word | 4-8 | 1-3 |
| Sequence length for same text | Very long | Much shorter |
| Can handle any input? | Only seen characters | Yes (byte fallback) |
| Tokenizer training needed? | No | Yes (on large corpus) |
| Embedding table size | Tiny (65 × d_model) | Large (50k × d_model) |

> [!note] Impact on Model Design
> Character-level tokenization means our `block_size=256` only covers ~50 words of context. GPT-2 with the same block size covers entire paragraphs because each token encodes a whole subword. This is why production models can have context windows of 4k, 8k, or 128k tokens — each token represents much more text.

---

## Related Notes

- **Next**: [[02 - Batching & Data Loading]] — How we slice this data into training batches
- **Uses tensors from**: [[17 - PyTorch Essentials for Transformers]]
- **Feeds into**: [[05 - Stage 1 - Bigram Language Model]] — The first model that consumes this data
