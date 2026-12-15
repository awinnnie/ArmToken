"""Step 5: create a Gemma + 8k (or 16k) checkpoint with initialized Armenian embeddings.

Usage:
  python scripts/init_embeddings.py --method mean
  python scripts/init_embeddings.py --method subword-average
  python scripts/init_embeddings.py --method focus          # ~20-60 min (fastText on 1 GB)
  python scripts/init_embeddings.py --method tokalign       # GloVe on 150k paragraphs, twice
  python scripts/init_embeddings.py --method subword-average --tokenizer results/tokenizer/gemma_plus_16k

Saves checkpoints/<size>-<method>/ (gitignored) and appends a line to results/run_log.jsonl.
"""

import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from armtok.init_embeddings import first_new_id, initialize_embeddings  # noqa: E402

BASE_MODEL = "google/gemma-3-270m"
GRAFTED_TOKENIZER = Path("results/tokenizer/gemma_plus_8k")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=BASE_MODEL, help="Base Gemma model ID or local path")
    parser.add_argument("--tokenizer", type=Path, default=GRAFTED_TOKENIZER)
    parser.add_argument("--method", choices=("mean", "subword-average", "focus", "tokalign"), default="mean")
    parser.add_argument(
        "--focus-corpus", type=Path, default=Path("data/fineweb2_hye/train.txt"),
        help="Armenian training text used to learn temporary fastText token vectors",
    )
    parser.add_argument("--output", type=Path, help="Defaults to checkpoints/8k-<method>")
    args = parser.parse_args()
    if args.output is None:
        size = args.tokenizer.name.removeprefix("gemma_plus_")  # "8k" / "16k"
        args.output = Path("checkpoints") / f"{size}-{args.method}"

    if args.output.exists():
        parser.error(f"Output already exists: {args.output}. Choose a new --output path.")

    if args.method in ("focus", "tokalign") and not args.focus_corpus.is_file():
        parser.error(f"FOCUS corpus missing: {args.focus_corpus}. Supply it with --focus-corpus.")

    start = time.perf_counter()
    added_tokens = (args.tokenizer / "added_tokens.txt").read_text(encoding="utf-8").splitlines()
    base_tokenizer = AutoTokenizer.from_pretrained(args.base)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    first_id = first_new_id(base_tokenizer, tokenizer, added_tokens)
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float32)
    expected, metadata = initialize_embeddings(
        model, base_tokenizer, added_tokens, first_id, args.method, tokenizer, args.focus_corpus
    )
    if args.method in ("focus", "tokalign"):
        metadata["corpus"] = str(args.focus_corpus)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".init-", dir=args.output.parent) as temp_dir:
        checkpoint = Path(temp_dir) / "checkpoint"
        model.save_pretrained(checkpoint)
        tokenizer.save_pretrained(checkpoint)
        del model

        restored_tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        if restored_tokenizer.get_vocab() != tokenizer.get_vocab():
            raise RuntimeError("The checkpoint tokenizer changed token IDs after reload.")
        restored = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float32)
        restored_weight = restored.get_input_embeddings().weight
        new_rows = restored_weight[first_id:].detach()
        if (
            restored_weight.shape[0] != len(tokenizer)
            or restored.get_output_embeddings().weight is not restored_weight
            or not torch.equal(new_rows, expected)
        ):
            raise RuntimeError("The checkpoint did not reload with the expected new embeddings.")

        summary = {
            "base_model": args.base,
            "initialization": args.method,
            "new_tokens": len(added_tokens),
            "first_new_id": first_id,
            "vocab_size": len(tokenizer),
            "reload_verified": True,
            **metadata,
            "seconds": round(time.perf_counter() - start, 1),
        }
        (checkpoint / "initialization.json").write_text(json.dumps(summary, indent=2) + "\n")
        checkpoint.rename(args.output)

    with open("results/run_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"step": "05_init", "output": str(args.output), **summary,
                            "date": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
    print(f"Saved verified checkpoint to {args.output}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
