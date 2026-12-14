"""Tokenizer metrics on Armenian text.

Metrics per (tokenizer, dataset):
  tokens_per_word   total tokens / total words                      (lower = better)
  bytes_per_token   total UTF-8 bytes / total tokens                (higher = better)
  continued_rate    share of words split into >1 token              (lower = better)
  unk_rate          share of tokens that are <unk>                  (should be 0; >0 = fake-good fertility)
  tpw_ci_low/high   95% bootstrap CI of tokens_per_word, resampling lines

Words = regex \\w+ (letters/digits), so Armenian punctuation (։ ՝ , ...) is not a word.
Special tokens (BOS/EOS) are not counted.

Usage:
  python scripts/fertility.py --data data/fineweb2_hye/heldout.txt data/flores/hye_Armn.devtest.txt
  python scripts/fertility.py --tokenizers path/to/our_tokenizer ...  
"""
import argparse
import json
import re
import time
from bisect import bisect_left
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

DEFAULT_TOKENIZERS = [
    # current general-purpose LLMs
    "google/gemma-4-e4b",         # 262k SentencePiece, byte fallback; paper reports 4.15 tok/word
    "Qwen/Qwen4-35B-A3B:tokenizer-compat",  # 248k byte-level BPE (newest Qwen, Dec 2026)
    "meta-llama/Llama-3.1-8B",    # 128k byte-level BPE; paper reports 12.2 tok/word
    "meta-llama/Llama-4-Scout-17B-16E",  # Llama 4: new, larger vocabulary
    "openai/gpt-oss-20b",         # ~200k o200k (GPT-4o family)
    "deepseek-ai/DeepSeek-V4.1-Flash-1017",  # 129k byte-level BPE; same regular vocab as V3/V4
    # older multilingual model trained with Armenian explicitly (reference point)
    "facebook/nllb-200-distilled-600M",  # 256k SentencePiece, hye_Armn is an NLLB language
]
WORD_RE = re.compile(r"\w+")


def load_tokenizer(name):
    """Load a tokenizer; "repo:subfolder" loads from a subfolder of the repo
    (Qwen4 keeps a plain, no-remote-code tokenizer in tokenizer-compat/)."""
    repo, _, sub = name.partition(":")
    return AutoTokenizer.from_pretrained(repo, subfolder=sub) if sub else AutoTokenizer.from_pretrained(repo)

def line_stats(tok, line: str):
    """Return (n_tokens, n_words, n_bytes, n_continued_words, n_unk) for one line."""
    enc = tok(line, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    n_unk = sum(1 for i in ids if tok.unk_token_id is not None and i == tok.unk_token_id)

    # token end positions (sorted) -> count tokens overlapping each word span
    ends = [e for (s, e) in offsets]
    starts = [s for (s, e) in offsets]
    words = [m.span() for m in WORD_RE.finditer(line)]
    continued = 0
    for ws, we in words:
        first = bisect_left(ends, ws + 1)  # first token ending after word start
        k = 0
        j = first
        while j < len(starts) and starts[j] < we:
            k += 1
            j += 1
        if k > 1:
            continued += 1
    return len(ids), len(words), len(line.encode("utf-8")), continued, n_unk


def bootstrap_ci(tokens, words, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(tokens), size=(n, len(tokens)))
    ratios = tokens[idx].sum(1) / words[idx].sum(1)
    return np.percentile(ratios, [2.5, 97.5])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--tokenizers", nargs="+", default=DEFAULT_TOKENIZERS)
    p.add_argument("--add", nargs="+", default=[], help="extra tokenizers (e.g. our own) on top of --tokenizers")
    p.add_argument("--max-lines", type=int, default=5000)
    p.add_argument("--out", default="results/fertility")
    args = p.parse_args()

    rows = []
    args.tokenizers = args.tokenizers + args.add
    for name in args.tokenizers:
        try:
            tok = load_tokenizer(name)
        except Exception as e:  # gated / missing repo: skip, don't lose the other results
            print(f"SKIP {name}: {type(e).__name__}: {e}")
            continue
        assert tok.is_fast, f"{name}: need a fast tokenizer for offsets"
        for path in args.data:
            lines = [l.strip() for l in open(path, encoding="utf-8") if l.strip()][: args.max_lines]
            t0 = time.time()
            s = np.array([line_stats(tok, l) for l in lines])
            T, W, B, C, U = s.sum(0)
            lo, hi = bootstrap_ci(s[:, 0], s[:, 1])
            row = {
                "tokenizer": name,
                "dataset": Path(path).name,
                "lines": len(lines),
                "words": int(W),
                "tokens_per_word": T / W,
                "tpw_ci_low": lo,
                "tpw_ci_high": hi,
                "bytes_per_token": B / T,
                "continued_rate": C / W,
                "unk_rate": U / T,
                "vocab_size": len(tok),
                "seconds": round(time.time() - t0, 1),
            }
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False))

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out + ".csv", index=False)
    with open(args.out + ".md", "w", encoding="utf-8") as f:
        f.write(df.round(3).to_markdown(index=False))
    with open("results/run_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"step": "01_fertility", "date": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "tokenizers": args.tokenizers, "data": args.data}) + "\n")
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
