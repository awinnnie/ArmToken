"""Step 4: graft the 8k (and 16k) new Armenian tokens onto Gemma-3-270M.

For each size:
  1. adds the tokens + one merge rule each to Gemma's tokenizer -> results/tokenizer/gemma_plus_{k}k/
  2. checks the result: English tokenizes exactly as before; on Armenian, how many tokens
     are new ones and how much shorter the sequences get; every sentence decodes back exactly
  3. resizes the model's embedding/LM-head matrix and runs one forward pass (no weights saved:
     Step 5 creates the initialized models)

Usage:
  python scripts/graft.py                 # 8k and 16k
  python scripts/graft.py --sizes 8000
"""
import argparse
import json
import sys
import time
from pathlib import Path

import sentencepiece as spm
import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from armtok.graft import ARMENIAN, BASE, graft_tokenizer, load_grafted_model  # noqa: E402

TOK_DIR = Path("results/tokenizer")


def read(path, n=None):
    lines = [l.strip() for l in open(path, encoding="utf-8") if l.strip()]
    return lines[:n] if n else lines


def check(base, new, added, hy, en):
    added_ids = {new.convert_tokens_to_ids(t) for t in added}
    en_same = all(base.tokenize(s) == new.tokenize(s) for s in en)
    roundtrip = all(new.decode(new(s, add_special_tokens=False)["input_ids"]) == s for s in hy)
    n_base = n_new = n_added_used = 0
    used = set()
    for s in hy:
        ids = new(s, add_special_tokens=False)["input_ids"]
        n_base += len(base(s, add_special_tokens=False)["input_ids"])
        n_new += len(ids)
        hits = [i for i in ids if i in added_ids]
        n_added_used += len(hits)
        used.update(hits)
    return {
        "english_unchanged": en_same,
        "armenian_roundtrip_exact": roundtrip,
        "hy_tokens_base": n_base,
        "hy_tokens_new": n_new,
        "hy_length_reduction": round(1 - n_new / n_base, 3),
        "share_of_tokens_that_are_new": round(n_added_used / n_new, 3),
        "new_tokens_used_at_least_once": len(used),
        "new_tokens_reachable_standalone": sum(new.tokenize(t.replace("▁", " ")) == [t] for t in added),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", type=int, nargs="+", default=[8000, 16000])
    p.add_argument("--hy", default="data/flores/hye_Armn.devtest.txt")
    p.add_argument("--en", default="data/flores/eng_Latn.devtest.txt")
    args = p.parse_args()

    sp = spm.SentencePieceProcessor(model_file=str(TOK_DIR / "hy_bpe.model"))
    order = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    candidates = [pc for i, pc in enumerate(order)
                  if not (sp.is_control(i) or sp.is_unknown(i) or sp.is_byte(i)) and ARMENIAN.search(pc)]
    base = AutoTokenizer.from_pretrained(BASE)
    hy, en = read(args.hy), read(args.en)

    for k in args.sizes:
        t0 = time.time()
        tok, added, skipped = graft_tokenizer(candidates, k)
        out = TOK_DIR / f"gemma_plus_{k // 1000}k"
        tok.save_pretrained(out)
        (out / "added_tokens.txt").write_text("\n".join(added) + "\n", encoding="utf-8")
        stats = {"size": k, "added": len(added), "skipped_not_one_merge": len(skipped),
                 "vocab_size": len(tok), **check(base, tok, added, hy, en)}

        model = load_grafted_model(tok)
        emb = model.get_input_embeddings().weight
        with torch.no_grad():
            ids = tok(hy[0], return_tensors="pt")
            logits = model(**ids).logits
        stats.update({"embedding_rows": emb.shape[0], "lm_head_tied": model.get_output_embeddings().weight
                      is emb, "forward_ok": logits.shape[-1] == emb.shape[0]})
        stats["seconds"] = round(time.time() - t0, 1)
        print(json.dumps(stats, indent=2, ensure_ascii=False))
        example = hy[0]
        print("base:", base.tokenize(example)[:20])
        print("new: ", tok.tokenize(example)[:20])
        with open("results/run_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"step": "04_graft", **stats,
                                "date": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False) + "\n")
        del model


if __name__ == "__main__":
    main()
