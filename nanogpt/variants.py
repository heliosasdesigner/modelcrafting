"""Model variants for the comparison section of the Streamlit app: the parts of gpt.py, arranged differently.

    token + position embedding -> n_attn layers of multi-head attention -> n_ffwd feed-forward layers -> lm_head

With n_head=4, n_attn=1, n_ffwd=1 this is exactly gpt.py's BigramLanguageWithSimpleMultiHeadAttentionAndFeedForwardModel:
`python nanogpt/variants.py` builds both from the same seed and checks that every weight and the loss are equal.

Training is kept out of the Streamlit app (owner, 2026-11-26): the results live in variant_results.json next to this file.
    python nanogpt/variants.py train      (from the repository root; several minutes) trains every variant and writes the file
The app calls load_or_train(): it reads the file when it was written for the same settings and the same list of variants,
and trains (and writes the file) only when it was not.
The parts are gpt.py's own SimpleMultiHeadAttention and SimpleFeedFoward, so a variant differs from that model only in
how many heads, attention layers and feed-forward layers it has, and in whether each layer's result is added to its
input (a skip connection, also called a residual connection: x = x + layer(x)) or replaces it (x = layer(x), as in
gpt.py's simple models), and in whether a LayerNorm stands in front of every layer and in front of lm_head
(x = x + layer(norm(x)), as in the lecture's Block). There is no projection layer and no dropout beyond gpt.py's own.
"""

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F

from gpt import (
    SimpleFeedFoward,
    SimpleMultiHeadAttention,
    device,
    train_self_attention_model,
)

# name, what changes compared with the baseline (English, Chinese), and the three counts
VARIANTS = [
    ("4 heads · 1 attention · 1 feed-forward", "baseline: the model of the section above", "基線：上一節的模型", dict(n_head=4, n_attn=1, n_ffwd=1)),
    ("8 heads · 1 attention · 1 feed-forward", "more heads, each half as wide", "head 多一倍，每個窄一半", dict(n_head=8, n_attn=1, n_ffwd=1)),
    ("4 heads · 2 attention · 1 feed-forward", "a second attention layer reads the first one's result", "多一層 attention，讀第一層的結果", dict(n_head=4, n_attn=2, n_ffwd=1)),
    ("4 heads · 1 attention · 4 feed-forward", "the same attention, four feed-forward layers", "attention 不變，feed-forward 加到四層", dict(n_head=4, n_attn=1, n_ffwd=4)),
    ("4 heads · 1 attention · 1 feed-forward · skip", "the baseline with skip connections", "基線加上 skip connection", dict(n_head=4, n_attn=1, n_ffwd=1, residual=True)),
    ("4 heads · 2 attention · 1 feed-forward · skip", "two attention layers with skip connections", "兩層 attention 加上 skip connection", dict(n_head=4, n_attn=2, n_ffwd=1, residual=True)),
    ("4 heads · 1 attention · 4 feed-forward · skip", "four feed-forward layers with skip connections", "四層 feed-forward 加上 skip connection", dict(n_head=4, n_attn=1, n_ffwd=4, residual=True)),
    ("4 heads · 1 attention · 1 feed-forward · skip · LayerNorm", "the baseline with skip connections and LayerNorm", "基線加上 skip connection 和 LayerNorm", dict(n_head=4, n_attn=1, n_ffwd=1, residual=True, norm=True)),
    ("4 heads · 2 attention · 1 feed-forward · skip · LayerNorm", "two attention layers with skip connections and LayerNorm", "兩層 attention 加上 skip connection 和 LayerNorm", dict(n_head=4, n_attn=2, n_ffwd=1, residual=True, norm=True)),
    ("4 heads · 1 attention · 4 feed-forward · skip · LayerNorm", "four feed-forward layers with skip connections and LayerNorm", "四層 feed-forward 加上 skip connection 和 LayerNorm", dict(n_head=4, n_attn=1, n_ffwd=4, residual=True, norm=True)),
]

# How much of a difference is only chance: every variant trained three times, from seeds 1337, 1338 and 1339, with the
# settings below (measured 2026-11-26, torch 2.1.2, CPU). Final validation loss of each run, in the order of VARIANTS.
# The app shows this next to its own single run only while its settings equal SEED_CHECK_SETTINGS.
SEED_CHECK_SETTINGS = dict(n_embd=32, block_size=8, batch_size=32, max_iters=5000, eval_interval=500, eval_iters=200, learning_rate=1e-4)
SEED_CHECK_VAL = [
    [2.6743, 2.6941, 2.6564],
    [2.6766, 2.6581, 2.6504],
    [2.8430, 2.8418, 2.8335],
    [2.7597, 2.7491, 2.6931],
    [2.6243, 2.5981, 2.5588],
    [2.5532, 2.5679, 2.5734],
    [2.5373, 2.5201, 2.5089],
    [2.6189, 2.5892, 2.5715],
    [2.5367, 2.5769, 2.5693],
    [2.5308, 2.5212, 2.5051],
]
SEED_CHECK_GAP = (-0.0081, 0.0372)  # smallest and largest (val - train) over these runs


class AttentionVariantModel(nn.Module):

    def __init__(self, vocab_size, n_embd, block_size, n_head, n_attn=1, n_ffwd=1, residual=False, norm=False):
        super().__init__()
        self.residual = residual  # True: every layer adds its result to its input (skip connection)
        self.norm = norm  # True: a LayerNorm in front of every layer and in front of lm_head
        assert n_embd % n_head == 0, f"n_embd ({n_embd}) must be divisible by n_head ({n_head})"
        self.block_size = block_size
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.sa_layers = nn.ModuleList(SimpleMultiHeadAttention(n_embd, n_head, n_embd // n_head) for _ in range(n_attn))
        self.ffwd_layers = nn.ModuleList(SimpleFeedFoward(n_embd) for _ in range(n_ffwd))
        self.lm_head = nn.Linear(n_embd, vocab_size)
        if norm:  # created last: LayerNorm starts as gain 1, bias 0 and draws no random numbers
            self.norms = nn.ModuleList(nn.LayerNorm(n_embd) for _ in range(n_attn + n_ffwd))
            self.ln_f = nn.LayerNorm(n_embd)

    def forward(self, idx, targets=None):
        idx = idx[:, -self.block_size:]  # the position table has block_size rows
        B, T = idx.shape
        x = self.token_embedding_table(idx) + self.position_embedding_table(torch.arange(T, device=idx.device))  # (B,T,C)
        for i, layer in enumerate([*self.sa_layers, *self.ffwd_layers]):  # every layer reads the result of the layer before it, (B,T,C)
            h = self.norms[i](x) if self.norm else x  # each position's vector brought to mean 0, spread 1, then a learned gain and bias
            x = x + layer(h) if self.residual else layer(h)
        if self.norm:
            x = self.ln_f(x)
        logits = self.lm_head(x)  # (B,T,vocab_size)
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            idx = torch.cat((idx, torch.multinomial(F.softmax(logits[:, -1, :], dim=-1), num_samples=1)), dim=1)
        return idx


def train_variants(train_data, val_data, vocab_size, decode, n_embd, block_size, batch_size, max_iters, eval_interval, eval_iters, learning_rate, seed=1337):
    """Train every variant from the same seed with the same settings. Returns plain data: one dict per variant.
    The random state of the caller is put back afterwards, so calling this does not change what runs after it."""
    state, results = torch.get_rng_state(), []
    try:
        for name, en, zh, counts in VARIANTS:
            torch.manual_seed(seed)
            model = AttentionVariantModel(vocab_size, n_embd, block_size, **counts).to(device)
            t0 = time.time()
            model, records = train_self_attention_model(model, train_data, val_data, max_iters, eval_interval, eval_iters, block_size, batch_size, learning_rate)
            seconds = time.time() - t0
            model.eval()
            sample = decode(model.generate(torch.zeros((1, 1), dtype=torch.long, device=device), 200)[0].tolist())
            results.append(dict(name=name, change_en=en, change_zh=zh, **counts, head_size=n_embd // counts["n_head"],
                                params=sum(p.numel() for p in model.parameters()), records=records, seconds=seconds, sample=sample))
    finally:
        torch.set_rng_state(state)
    return results


RESULTS = Path(__file__).with_name("variant_results.json")


def load_or_train(data_path, **settings):
    """The results of every variant for these settings: {"key", "trained_on", "torch", "device", "results"}.
    Read from RESULTS when that file was written for the same settings and the same variants; otherwise trained and written."""
    key = dict(settings=settings, variants=[[name, counts] for name, _, _, counts in VARIANTS])
    key = json.loads(json.dumps(key))  # the form it has after a round trip through the file
    if RESULTS.exists():
        saved = json.loads(RESULTS.read_text(encoding="utf-8"))
        if saved.get("key") == key:
            return saved
    from gpt import load_data

    train_data, val_data, vocab_size, _, decode = load_data(data_path)
    saved = dict(key=key, trained_on=time.strftime("%Y-%m-%d %H:%M"), torch=torch.__version__, device=str(device),
                 results=train_variants(train_data, val_data, vocab_size, decode, **settings))
    RESULTS.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
    return saved


# The settings of the app's section "Bigram with Simple Multi-Head Attention and Feed Forward", which the comparison follows.
APP_SETTINGS = dict(n_embd=32, block_size=8, batch_size=32, max_iters=5000, eval_interval=500, eval_iters=200, learning_rate=1e-4)

if __name__ == "__main__" and sys.argv[1:2] == ["train"]:
    saved = load_or_train("data/tiny_shakespeare.txt", **APP_SETTINGS)
    for r in saved["results"]:
        print(f"{r['name']:60s} params {r['params']:6d}  train {r['records'][-1]['train_loss']:.4f}  val {r['records'][-1]['val_loss']:.4f}  {r['seconds']:.0f}s")
    print(f"written {RESULTS} (trained on {saved['trained_on']}, torch {saved['torch']}, {saved['device']})")
elif __name__ == "__main__":
    # The baseline variant must be gpt.py's third model, weight for weight: same seed -> same weights -> same loss.
    from gpt import BigramLanguageWithSimpleMultiHeadAttentionAndFeedForwardModel as Theirs

    torch.manual_seed(0)
    theirs = Theirs(65, 32, 8, 4)
    torch.manual_seed(0)
    ours = AttentionVariantModel(65, 32, 8, n_head=4, n_attn=1, n_ffwd=1)
    a, b = list(theirs.state_dict().values()), list(ours.state_dict().values())
    assert len(a) == len(b) and all(torch.equal(u, v) for u, v in zip(a, b)), "the weights differ"
    theirs.eval(), ours.eval()
    x, y = torch.randint(65, (32, 8)), torch.randint(65, (32, 8))
    assert torch.equal(theirs(x, y)[1], ours(x, y)[1]), "the loss differs"
    torch.manual_seed(0)
    other = AttentionVariantModel(65, 32, 8, n_head=8, n_attn=1, n_ffwd=1).eval()
    assert not torch.equal(other(x, y)[1], ours(x, y)[1]), "a different variant gave the same loss: this check proves nothing"
    # With skip connections the forward pass must be: x = x + attention(x), then x = x + feed-forward(x).
    torch.manual_seed(0)
    skip = AttentionVariantModel(65, 32, 8, n_head=4, n_attn=1, n_ffwd=1, residual=True).eval()
    h = skip.token_embedding_table(x) + skip.position_embedding_table(torch.arange(8))
    h = h + skip.sa_layers[0](h)
    h = h + skip.ffwd_layers[0](h)
    assert torch.equal(skip.lm_head(h), skip(x)[0]) and not torch.equal(skip(x)[0], ours(x)[0]), "the skip-connection forward pass is wrong"
    # With LayerNorm too: x = x + attention(norm(x)), x = x + feed-forward(norm(x)), then a last norm before lm_head.
    torch.manual_seed(0)
    full = AttentionVariantModel(65, 32, 8, n_head=4, n_attn=1, n_ffwd=1, residual=True, norm=True).eval()
    h = full.token_embedding_table(x) + full.position_embedding_table(torch.arange(8))
    h = h + full.sa_layers[0](full.norms[0](h))
    h = h + full.ffwd_layers[0](full.norms[1](h))
    assert torch.equal(full.lm_head(full.ln_f(h)), full(x)[0]) and not torch.equal(full(x)[0], skip(x)[0]), "the LayerNorm forward pass is wrong"
    print(f"OK: with 4 heads, 1 attention layer and 1 feed-forward layer the variant equals gpt.py's model ({len(a)} tensors, loss {ours(x, y)[1].item():.4f})")
