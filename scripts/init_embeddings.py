"""Create a Gemma + 8k checkpoint with initialized Armenian embeddings."""

import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from focus_embeddings import focus_average

BASE_MODEL = "google/gemma-3-270m"
GRAFTED_TOKENIZER = Path("results/tokenizer/gemma_plus_8k")


def first_new_id(base_tokenizer, tokenizer, added_tokens):
    base_vocab = base_tokenizer.get_vocab()
    vocab = tokenizer.get_vocab()
    if any(vocab.get(token) != token_id for token, token_id in base_vocab.items()):
        raise ValueError("The grafted tokenizer changed one or more original token IDs.")

    first_id = max(base_vocab.values()) + 1
    new_vocab = {token: token_id for token, token_id in vocab.items() if token not in base_vocab}
    expected = {token: token_id for token_id, token in enumerate(added_tokens, start=first_id)}
    if len(added_tokens) != 8000 or new_vocab != expected or len(tokenizer) != first_id + 8000:
        raise ValueError("Expected the saved 8k graft with 8,000 consecutive new token IDs.")
    return first_id


def subword_average(original, base_tokenizer, added_tokens):
    # Gemma's ▁ represents a space, including at the start of a token.
    texts = [token.replace("▁", " ") for token in added_tokens]
    pieces = base_tokenizer(texts, add_special_tokens=False)["input_ids"]
    averages = []
    for token, ids in zip(added_tokens, pieces, strict=True):
        if not ids or any(
            index < 0 or index >= original.shape[0] or index == base_tokenizer.unk_token_id
            for index in ids
        ):
            raise ValueError(f"Cannot initialize {token!r} from original Gemma token IDs: {ids}")
        averages.append(original[ids].mean(dim=0, dtype=torch.float32))
    return torch.stack(averages)


@torch.no_grad()
def initialize_embeddings(
    model, base_tokenizer, added_tokens, first_id, method, tokenizer=None, corpus=None
):
    original = model.get_input_embeddings().weight
    if model.get_output_embeddings().weight is not original:
        raise ValueError("Expected Gemma to have tied input and output weights.")

    # The tokenizer can include a special ID beyond the original embedding table.
    original = original[:first_id]
    metadata = {}
    if method == "mean":
        mean = original.mean(dim=0, dtype=torch.float32)
        expected = mean.expand(len(added_tokens), -1)
    elif method == "focus":
        expected, metadata = focus_average(original, tokenizer, added_tokens, corpus)
    else:
        expected = subword_average(original, base_tokenizer, added_tokens)

    vocab_size = first_id + len(added_tokens)
    model.resize_token_embeddings(vocab_size, mean_resizing=False)
    weight = model.get_input_embeddings().weight
    if weight.shape[0] != vocab_size or model.get_output_embeddings().weight is not weight:
        raise RuntimeError("Gemma did not resize its tied embedding table correctly.")

    expected = expected.to(weight.dtype)
    weight[first_id:].copy_(expected)
    return expected, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=BASE_MODEL, help="Base Gemma model ID or local path")
    parser.add_argument("--tokenizer", type=Path, default=GRAFTED_TOKENIZER)
    parser.add_argument("--method", choices=("mean", "subword-average", "focus"), default="mean")
    parser.add_argument(
        "--focus-corpus", type=Path, default=Path("data/fineweb2_hye/train.txt"),
        help="Armenian training text used to learn temporary fastText token vectors",
    )
    parser.add_argument("--output", type=Path, help="Defaults to checkpoints/8k-<method>")
    args = parser.parse_args()
    if args.output is None:
        args.output = Path("checkpoints") / f"8k-{args.method}"

    if args.output.exists():
        parser.error(f"Output already exists: {args.output}. Choose a new --output path.")

    if args.method == "focus" and not args.focus_corpus.is_file():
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
    if args.method == "focus":
        metadata["focus_corpus"] = str(args.focus_corpus)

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

    print(f"Saved verified checkpoint to {args.output}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
