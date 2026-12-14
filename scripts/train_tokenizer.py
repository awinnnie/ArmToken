"""Train an Armenian SentencePiece BPE tokenizer and pick the new tokens for Gemma.

1. Trains SentencePiece BPE (byte_fallback=True) on FineWeb-2 hye_Armn, with the same
   text conventions as Gemma-3's tokenizer: no normalization, no dummy prefix space,
   spaces kept as a "▁" prefix on the next word, digits split. 
2. Walks our pieces in BPE merge order (most frequent first) and keeps those that
   contain an Armenian letter and are NOT already in Gemma's vocabulary. The first 8,000
   become the 8k extension (and the first 16,000 the 16k one, if time).
3. Saves a Hugging Face version of our standalone tokenizer, so Step 1's fertility
   script can measure it.

Outputs:
  results/tokenizer/hy_bpe.model, .vocab           SentencePiece model
  results/tokenizer/hy_bpe_hf/                     same tokenizer, HF format
  results/tokenizer/new_tokens_8k.txt (+16k)       one new token per line, merge order

Usage:
  python scripts/train_tokenizer.py                       # vocab 32k, 1M paragraphs
  python scripts/train_tokenizer.py --vocab 32000 --sentences 1000000
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

import sentencepiece as spm
from tokenizers import Tokenizer
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from transformers.tokenization_utils_base import generate_merges

ARMENIAN = re.compile(r"[Ա-֏]")
OUT = Path("results/tokenizer")


def train(args):
    OUT.mkdir(parents=True, exist_ok=True)
    spm.SentencePieceTrainer.train(
        input=args.input,
        model_prefix=str(OUT / "hy_bpe"),
        model_type="bpe",
        vocab_size=args.vocab,
        byte_fallback=True,              # never <unk>: unknown characters become UTF-8 bytes
        character_coverage=0.9995,       # rare characters (emoji, CJK) go to byte fallback
        normalization_rule_name="identity",  # Gemma does no Unicode normalization
        add_dummy_prefix=False,          # Gemma adds no leading space
        remove_extra_whitespaces=False,
        split_digits=True,               # Gemma splits numbers into single digits
        input_sentence_size=args.sentences,
        shuffle_input_sentence=True,
        max_sentence_length=16384,       # bytes; long FineWeb paragraphs (2 bytes per letter)
        num_threads=os.cpu_count(),
        seed_sentencepiece_size=1_000_000,
        unk_id=0, bos_id=1, eos_id=2, pad_id=3,
    )


def select_new_tokens(sizes):
    sp = spm.SentencePieceProcessor(model_file=str(OUT / "hy_bpe.model"))
    gemma = set(AutoTokenizer.from_pretrained("google/gemma-3-270m").get_vocab())
    # BPE pieces are stored in merge order (score = -merge rank), so earlier = more frequent
    pieces = [sp.id_to_piece(i) for i in range(sp.get_piece_size())
              if not (sp.is_control(i) or sp.is_unknown(i) or sp.is_byte(i))]
    armenian = [p for p in pieces if ARMENIAN.search(p)]
    new = [p for p in armenian if p not in gemma]
    stats = {"pieces": len(pieces), "armenian_pieces": len(armenian),
             "already_in_gemma": len(armenian) - len(new), "new_candidates": len(new)}
    for k in sizes:
        if len(new) < k:
            print(f"WARNING: only {len(new)} new tokens, fewer than {k}; train a bigger vocab")
            continue
        path = OUT / f"new_tokens_{k // 1000}k.txt"
        path.write_text("\n".join(new[:k]) + "\n", encoding="utf-8")
        print(f"saved {path} ({k} tokens)")
    return stats


def to_hf():
    """HF fast tokenizer with exactly Gemma's pipeline (normalizer, pre-tokenizer, decoder,
    byte fallback) but our vocabulary and merges. Merges are recovered from the
    SentencePiece model, as transformers does when converting SentencePiece tokenizers."""
    sp = spm.SentencePieceProcessor(model_file=str(OUT / "hy_bpe.model"))
    vocab = {sp.id_to_piece(i): i for i in range(sp.get_piece_size())}
    merges = generate_merges(vocab)
    spec = json.loads(AutoTokenizer.from_pretrained("google/gemma-3-270m").backend_tokenizer.to_str())
    spec["added_tokens"] = []
    spec["post_processor"] = None
    spec["model"]["vocab"] = vocab
    spec["model"]["merges"] = [list(m) for m in merges]
    tok = Tokenizer.from_str(json.dumps(spec))
    return PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", bos_token="<s>",
                                   eos_token="</s>", pad_token="<pad>")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/fineweb2_hye/train.txt")
    p.add_argument("--vocab", type=int, default=32000)
    p.add_argument("--sentences", type=int, default=1_000_000,
                   help="paragraphs sampled for training (memory: ~1M fits in 8 GB)")
    p.add_argument("--sizes", type=int, nargs="+", default=[8000, 16000])
    args = p.parse_args()

    t0 = time.time()
    train(args)
    t_train = time.time() - t0
    stats = select_new_tokens(args.sizes)
    # HF version of the standalone tokenizer, for scripts/fertility.py
    to_hf().save_pretrained(OUT / "hy_bpe_hf")
    print(json.dumps(stats, indent=2))
    with open("results/run_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"step": "03_train_tokenizer", "vocab": args.vocab,
                            "sentences": args.sentences, "train_seconds": round(t_train),
                            **stats, "date": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")


if __name__ == "__main__":
    main()
