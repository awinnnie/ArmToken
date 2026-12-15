"""TokAlign (Li, Zhang & Zong, ACL 2025) adapted to vocabulary EXTENSION.

Original method (github.com/ZNLP/TokAlign): tokenize one corpus with the source and the
target tokenizer, train GloVe token vectors on each separately, make the two spaces
comparable with "relative representations" (cosine to 300 anchor tokens shared by both
vocabularies, Moschella et al. 2023), and give every target token the embedding and
LM-head row of its most similar source token (a row copy, no averaging).

Here source = original Gemma tokenizer, target = Gemma + 8k. All original tokens are
shared, so only the 8,000 new tokens need aligning; each gets a copy of the row of the
original token most similar to it. Following the official code: anchors are 300 shared
tokens drawn at random (seed 0); argmax per new token (several new tokens may pick the same
source token); similarity is cosine, as the paper describes (the official code uses an
un-normalized dot product, see tokalign_average); a new token absent from the GloVe vocabulary gets a random source token.

GloVe (Pennington et al. 2014) is reimplemented in PyTorch because the reference C tool
does not build on Windows: co-occurrence counts with 1/distance weighting in a symmetric
window, weighting f(x) = min(1, (x/x_max)^0.75), AdaGrad, vectors = W + W_context.
"""
import random
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from torch.nn.functional import normalize

GLOVE = dict(dim=300, window=15, epochs=15, x_max=100.0, alpha=0.75, lr=0.05,
             min_count=5, batch=200_000, seed=0)


def tokenize_corpus(tokenizer, corpus, n_lines):
    """Token-id arrays (one per paragraph) for the first n_lines paragraphs."""
    lines = []
    with open(corpus, encoding="utf-8") as f:
        for line in f:
            lines.append(line.rstrip("\n"))
            if len(lines) == n_lines:
                break
    out = []
    for i in range(0, len(lines), 2000):
        out.extend(np.asarray(ids, dtype=np.int64) for ids in
                   tokenizer(lines[i:i + 2000], add_special_tokens=False)["input_ids"])
    return out


def cooccurrence(docs, min_count, window):
    """Sparse symmetric co-occurrence matrix over tokens seen >= min_count times.
    Returns (matrix in compact ids, array compact id -> real token id)."""
    counts = np.bincount(np.concatenate(docs))
    keep = np.flatnonzero(counts >= min_count)
    remap = np.full(counts.shape[0], -1, dtype=np.int64)
    remap[keep] = np.arange(len(keep))
    n = len(keep)
    stream = np.concatenate([np.append(remap[d], -1) for d in docs])  # -1 separates paragraphs
    total = sp.csr_matrix((n, n), dtype=np.float32)
    sep = np.cumsum(stream == -1)  # paragraph index of every position
    for d in range(1, window + 1):
        a, b = stream[:-d], stream[d:]
        # pairs must lie inside one paragraph (and skip rare tokens, -1)
        ok = (a >= 0) & (b >= 0) & (sep[d:] == sep[:-d])
        a, b = a[ok], b[ok]
        w = np.full(len(a), 1.0 / d, dtype=np.float32)
        m = sp.coo_matrix((w, (a, b)), shape=(n, n)).tocsr()
        total = total + m + m.T
    return total.tocoo(), keep


@torch.enable_grad()  # callers (initialize_embeddings) run under torch.no_grad()
def train_glove(cooc, cfg=GLOVE, log=print):
    torch.manual_seed(cfg["seed"])
    n, dim = cooc.shape[0], cfg["dim"]
    i = torch.from_numpy(cooc.row.astype(np.int64))
    j = torch.from_numpy(cooc.col.astype(np.int64))
    x = torch.from_numpy(cooc.data.astype(np.float32))
    logx = x.log()
    fx = (x / cfg["x_max"]).clamp(max=1.0) ** cfg["alpha"]
    W = ((torch.rand(n, dim) - 0.5) / dim).requires_grad_()
    C = ((torch.rand(n, dim) - 0.5) / dim).requires_grad_()
    bw = torch.zeros(n, requires_grad=True)
    bc = torch.zeros(n, requires_grad=True)
    opt = torch.optim.Adagrad([W, C, bw, bc], lr=cfg["lr"])
    g = torch.Generator().manual_seed(cfg["seed"])
    for epoch in range(cfg["epochs"]):
        perm = torch.randperm(len(x), generator=g)
        total = 0.0
        for s in range(0, len(x), cfg["batch"]):
            k = perm[s:s + cfg["batch"]]
            pred = (W[i[k]] * C[j[k]]).sum(1) + bw[i[k]] + bc[j[k]]
            loss = (fx[k] * (pred - logx[k]) ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        log(f"  GloVe epoch {epoch + 1}/{cfg['epochs']}: loss {total / len(x):.4f}")
    return (W + C).detach()


def glove_space(tokenizer, corpus, n_lines, cfg=GLOVE, log=print, cache=None):
    """GloVe vectors for one tokenizer; cached on disk (training takes ~20 min on CPU)."""
    if cache is not None and Path(cache).exists():
        log(f"  loading cached GloVe vectors from {cache}")
        d = torch.load(cache)
        return d["vectors"], d["rows"]
    docs = tokenize_corpus(tokenizer, corpus, n_lines)
    log(f"  {sum(map(len, docs)):,} tokens")
    cooc, ids = cooccurrence(docs, cfg["min_count"], cfg["window"])
    log(f"  {len(ids):,} tokens in GloVe vocab, {cooc.nnz:,} co-occurrence pairs")
    vectors = train_glove(cooc, cfg, log)
    rows = {int(t): r for r, t in enumerate(ids)}
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"vectors": vectors, "rows": rows, "n_lines": n_lines, "cfg": cfg}, cache)
    return vectors, rows


def tokalign_average(original, base_tokenizer, tokenizer, added_tokens, corpus,
                     n_lines=150_000, n_anchors=300, cfg=GLOVE, log=print,
                     cosine=True, cache_dir="checkpoints/.tokalign_cache"):
    """Rows for the new tokens (same order as added_tokens) + metadata."""
    log("TokAlign: GloVe on the corpus tokenized by original Gemma (source)")
    src_vec, src_row = glove_space(base_tokenizer, corpus, n_lines, cfg, log,
                                   cache=f"{cache_dir}/source_{n_lines}.pt")
    log("TokAlign: GloVe on the same corpus tokenized by Gemma + new tokens (target)")
    tgt_vec, tgt_row = glove_space(tokenizer, corpus, n_lines, cfg, log,
                                   cache=f"{cache_dir}/target_{len(added_tokens)}_{n_lines}.pt")

    first_id = original.shape[0]
    shared = sorted(t for t in src_row if t in tgt_row and t < first_id)
    random.seed(0)
    random.shuffle(shared)
    anchors = shared[:n_anchors]
    src_rel = normalize(src_vec, dim=1) @ normalize(src_vec[[src_row[t] for t in anchors]], dim=1).T
    tgt_rel = normalize(tgt_vec, dim=1) @ normalize(tgt_vec[[tgt_row[t] for t in anchors]], dim=1).T

    if cosine:
        # The paper aligns by cosine similarity. The official code takes a plain dot product
        # of un-normalized relative representations, which in our setting lets a few
        # large-norm source tokens win for most new tokens (hubness: 22% of new tokens copied
        # one source token, only 666 distinct rows). Normalizing gives true cosine.
        src_rel, tgt_rel = normalize(src_rel, dim=1), normalize(tgt_rel, dim=1)
    src_ids = torch.tensor(sorted(src_row))  # candidate source tokens
    src_rel = src_rel[[src_row[int(t)] for t in src_ids]]
    unk = base_tokenizer.unk_token_id
    vocab = tokenizer.get_vocab()
    rng = random.Random(0)
    rows, chosen, missing = [], {}, 0
    for tok in added_tokens:
        tid = vocab[tok]
        if tid not in tgt_row:
            sid = rng.randrange(first_id)
            missing += 1
        else:
            sim = src_rel @ tgt_rel[tgt_row[tid]]
            top = sim.topk(2).indices
            sid = int(src_ids[top[0]])
            if sid == unk:
                sid = int(src_ids[top[1]])
        chosen[tok] = base_tokenizer.convert_ids_to_tokens(sid)
        rows.append(original[sid])
    meta = {"tokalign_similarity": "cosine" if cosine else "dot (official code)",
            "tokalign_corpus_lines": n_lines, "tokalign_anchors": len(anchors),
            "tokalign_glove": cfg, "tokalign_aligned_tokens": len(added_tokens) - missing,
            "tokalign_random_fallback_tokens": missing,
            "tokalign_distinct_source_tokens": len(set(chosen.values())),
            "tokalign_examples": dict(list(chosen.items())[:20])}
    return torch.stack(rows).float(), meta
