"""Step 1c: plot tokenizer metrics from results/fertility.csv (+ results/fertility_ayb.csv).

Writes:
  results/vocab_stats.csv          per tokenizer: total vocab size, # tokens containing Armenian letters
  results/fertility.png            bar panels: tokens/word (95% CI), bytes/token, split-word rate,
                                   Armenian tokens in vocab. Tick labels show total vocab size.
  results/fertility_vs_vocab.png   scatter: Armenian tokens in vocab (x) vs tokens/word (y)

"Armenian token" = a vocab entry whose decoded text contains an Armenian letter (U+0531-U+058F)
and is a complete character sequence (no partial UTF-8 bytes, which decode to U+FFFD).
Decoding (not the raw vocab string) is needed because byte-level BPE (Qwen, Llama, gpt-oss)
stores tokens as byte-mapped symbols.

Usage:
  python scripts/plot_fertility.py [--csv results/fertility.csv results/fertility_ayb.csv]
"""
import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

METRICS = [
    ("tokens_per_word", "Tokens per word (lower = better)"),
    ("bytes_per_token", "Bytes per token (higher = better)"),
    ("continued_rate", "Words split into >1 token (lower = better)"),
]
ARMENIAN = re.compile(r"[Ա-֏]")
VOCAB_CSV = Path("results/vocab_stats.csv")
# Powerpuff palette, one colour per dataset: Bubbles blue, Blossom pink, Buttercup green, purple
plt.rcParams["axes.prop_cycle"] = plt.cycler(color=["#4FB3E8", "#F06EAA", "#6CC24A", "#9B6FD1"])  # + purple for Western Armenian


def load_tokenizer(name):
    """Load a tokenizer; "repo:subfolder" loads from a subfolder of the repo
    (Qwen4 keeps a plain, no-remote-code tokenizer in tokenizer-compat/)."""
    repo, _, sub = name.partition(":")
    return AutoTokenizer.from_pretrained(repo, subfolder=sub) if sub else AutoTokenizer.from_pretrained(repo)

def vocab_stats(names):
    """Count Armenian tokens per tokenizer; cached in results/vocab_stats.csv."""
    cached = pd.read_csv(VOCAB_CSV) if VOCAB_CSV.exists() else pd.DataFrame(columns=["tokenizer"])
    rows = cached.to_dict("records")
    for name in names:
        if name in set(cached["tokenizer"]):
            continue
        tok = load_tokenizer(name)
        n_arm = 0
        for i in range(len(tok)):
            t = tok.decode([i])
            if ARMENIAN.search(t) and "�" not in t:
                n_arm += 1
        rows.append({"tokenizer": name, "vocab_size": len(tok), "armenian_tokens": n_arm})
        print(f"{name}: vocab {len(tok):,}, Armenian tokens {n_arm:,}")
    out = pd.DataFrame(rows)
    out.to_csv(VOCAB_CSV, index=False)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", nargs="+", default=["results/fertility.csv", "results/fertility_ayb.csv"])
    args = p.parse_args()

    df = pd.concat([pd.read_csv(f) for f in args.csv if Path(f).exists()], ignore_index=True)
    vs = vocab_stats(df["tokenizer"].unique())
    df = df.drop(columns=["vocab_size"], errors="ignore").merge(vs, on="tokenizer")
    df["short"] = df["tokenizer"].str.split(":").str[0].str.split("/").str[-1]
    df["label"] = df["short"] + "\n(" + (df["vocab_size"] / 1000).round().astype(int).astype(str) + "k vocab)"

    # order tokenizers best -> worst by fertility on Armenian data
    arm = df[~df["dataset"].str.contains("eng")]
    order = arm.groupby("label")["tokens_per_word"].mean().sort_values().index.tolist()
    datasets = df["dataset"].unique().tolist()
    x = np.arange(len(order))
    w = 0.8 / len(datasets)

    # --- figure 1: bar panels ---
    # metric panels wide (11 tokenizers x 4 datasets each), vocabulary panel narrower
    fig, axes = plt.subplots(1, len(METRICS) + 1, figsize=(44, 6),
                             gridspec_kw={"width_ratios": [3] * len(METRICS) + [1.4]})
    for ax, (col, title) in zip(axes, METRICS):
        for i, ds in enumerate(datasets):
            d = df[df["dataset"] == ds].set_index("label").reindex(order)
            yerr = None
            if col == "tokens_per_word":
                yerr = [d[col] - d["tpw_ci_low"], d["tpw_ci_high"] - d[col]]
            bars = ax.bar(x + (i - (len(datasets) - 1) / 2) * w, d[col], w, yerr=yerr,
                          capsize=2, label=ds)
            ax.bar_label(bars, fmt="%.2f", fontsize=6, padding=2)
        ax.set_title(title, fontsize=10)
    v = df.drop_duplicates("tokenizer").set_index("label").reindex(order)
    bars = axes[-1].bar(x, v["armenian_tokens"], 0.6, color="gray")
    axes[-1].bar_label(bars, fmt="{:,.0f}", fontsize=7, padding=2)
    axes[-1].set_title("Armenian tokens in vocabulary (higher = more coverage)", fontsize=10)
    for ax in axes:
        ax.set_xticks(x, order, rotation=40, ha="right", fontsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=8, frameon=False)
    unk = df[df["unk_rate"] > 0]["short"].unique()
    if len(unk):
        fig.text(0.01, 0.01, f"<unk> emitted by: {', '.join(unk)} (fertility looks better than it is)",
                 fontsize=8, color="crimson")
    fig.tight_layout()
    fig.savefig("results/fertility.png", dpi=150)

    # --- figure 2: does Armenian vocab coverage explain fertility? ---
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for ds in [d for d in datasets if "eng" not in d]:
        d = df[df["dataset"] == ds]
        ax.scatter(d["armenian_tokens"], d["tokens_per_word"], label=ds, s=40, alpha=0.8)
    # one label per model (not per dataset); models with an identical vocab
    # (same Armenian count, e.g. Gemma-3/Gemma-4) share one label
    m = (arm.groupby(["armenian_tokens"])
            .agg(names=("short", lambda s: " / ".join(sorted(set(s)))),
                 y=("tokens_per_word", "max"))
            .reset_index().sort_values("armenian_tokens"))
    for k, r in enumerate(m.itertuples()):
        dy = 8 if k % 2 == 0 else -14  # alternate above/below so neighbours don't collide
        ax.annotate(r.names, (r.armenian_tokens, r.y), fontsize=7,
                    xytext=(6, dy), textcoords="offset points")
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlabel("Armenian tokens in vocabulary (log scale)")
    ax.set_ylabel("Tokens per Armenian word")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig("results/fertility_vs_vocab.png", dpi=150)
    print("saved results/fertility.png, results/fertility_vs_vocab.png, results/vocab_stats.csv")


if __name__ == "__main__":
    main()
