# A from-scratch attention example, small enough to follow number by number.
# Two sentences form one batch of two sequences ("pools"). Each word is one token, so a pool has only 4 positions.
# One attention head sits between the embeddings and the output layer, exactly where the lecture first inserts it
# (x = tok_emb + pos_emb; x = sa_head(x); logits = lm_head(x)).
# Four training steps on the same batch; every table and every intermediate result of each step is written to trace.json.
# Usage: python3 tiny_attention.py   → writes trace.json next to this file and prints a short summary.
import hashlib, json, math
from pathlib import Path
import torch
import torch.nn as nn
from torch.nn import functional as F

DT = torch.float64      # set on each layer, not as torch's global default, so importing this file changes nothing else
SENTENCES = ["this is a cat", "i go to school by bus"]
END = "<end>"
block_size = 4          # T: positions per sequence
n_embd = 2              # C: numbers per vector (2, so each vector can be written and drawn)
head_size = 2

words = [s.split() + [END] for s in SENTENCES]
vocab = sorted({w for ws in words for w in ws})
stoi = {w: i for i, w in enumerate(vocab)}
vocab_size = len(vocab)
# One batch, used at every step: the first 4 words of each sentence, and the word that follows each of them.
xb = torch.tensor([[stoi[w] for w in ws[:block_size]] for ws in words])
yb = torch.tensor([[stoi[w] for w in ws[1:block_size + 1]] for ws in words])


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False, dtype=DT)
        self.query = nn.Linear(n_embd, head_size, bias=False, dtype=DT)
        self.value = nn.Linear(n_embd, head_size, bias=False, dtype=DT)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x, keep):
        B, T, C = x.shape
        k, q, v = self.key(x), self.query(x), self.value(x)
        dots = q @ k.transpose(-2, -1)                      # (B, T, T): one table per pool, nothing crosses pools
        scores = dots * head_size ** -0.5
        wei = F.softmax(scores.masked_fill(self.tril[:T, :T] == 0, float("-inf")), dim=-1)
        out = wei @ v
        keep.update(k=k, q=q, v=v, dots=dots, scores=scores, wei=wei, out=out)
        return out


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd, dtype=DT)
        self.position_embedding_table = nn.Embedding(block_size, n_embd, dtype=DT)
        self.sa_head = Head()
        self.lm_head = nn.Linear(n_embd, vocab_size, dtype=DT)

    def forward(self, idx, targets, keep):
        B, T = idx.shape
        tok = self.token_embedding_table(idx)
        pos = self.position_embedding_table(torch.arange(T))
        x = tok + pos
        out = self.sa_head(x, keep)
        logits = self.lm_head(out)
        loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        keep.update(tok=tok, pos=pos, x=x, logits=logits, probs=F.softmax(logits, dim=-1))
        return loss


NAMES = dict(E="token_embedding_table.weight", P="position_embedding_table.weight", WK="sa_head.key.weight", WQ="sa_head.query.weight",
             WV="sa_head.value.weight", W_out="lm_head.weight", b_out="lm_head.bias")


def r(t, d=4):
    return round(float(t), d) + 0.0 if t.dim() == 0 else [r(row, d) for row in t]      # + 0.0 turns -0.0 into 0.0


def train(steps=4, lr=1.0, seed=1337, later=None):
    torch.manual_seed(seed)
    model = Model()
    with torch.no_grad():                  # random start, rounded to one decimal so step 0 can be worked by hand
        for p in model.parameters():
            p.copy_(p.round(decimals=1))
    params = dict(model.named_parameters())
    # ponytail: plain SGD (new = old - lr * gradient) so every update is checkable by hand; the lecture uses AdamW
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    trace = dict(sentences=SENTENCES, vocab=vocab, block_size=block_size, n_embd=n_embd, head_size=head_size, lr=lr, seed=seed,
                 uniform_loss=round(math.log(vocab_size), 4), xb=xb.tolist(), yb=yb.tolist(),
                 inputs=[ws[:block_size] for ws in words], targets=[ws[1:block_size + 1] for ws in words], steps=[])
    for step in range(max(steps, later or 0) + 1):   # pass number `steps` only measures the result of the final recorded update
        keep = {}
        loss = model(xb, yb, keep)
        keep = {k: v.detach() for k, v in keep.items()}
        p_correct = keep["probs"].gather(-1, yb.unsqueeze(-1)).squeeze(-1)
        rec = dict(step=step, loss=r(loss.detach()), params={k: r(params[n].detach()) for k, n in NAMES.items()},
                   **{k: r(v) for k, v in keep.items()}, p_correct=r(p_correct), nll=r(-p_correct.log()))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if step < steps:
            rec["grads"] = {k: r(params[n].grad) for k, n in NAMES.items()}
        if step <= steps:
            trace["steps"].append(rec)
        elif step == later:                # one look far ahead: where the same updates lead
            trace["later"] = rec
        optimizer.step()
    return trace


if __name__ == "__main__":
    trace = train(later=500)
    trace["source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()   # build.py refuses a trace written by another version of this file
    Path(__file__).with_name("trace.json").write_text(json.dumps(trace, ensure_ascii=False))
    print("vocab", dict(enumerate(vocab)), "| uniform loss ln", vocab_size, "=", trace["uniform_loss"])
    print("inputs", trace["inputs"], "targets", trace["targets"]); print("xb", xb.tolist(), "yb", yb.tolist())
    print("loss per step:", [s["loss"] for s in trace["steps"]], "| after 500 updates:", trace["later"]["loss"])
