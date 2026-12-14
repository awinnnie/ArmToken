"""Check three CPU updates of the new, tied Gemma embedding rows on FineWeb-2."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

STEPS = 3
LENGTH = 32
LR = 1e-4


def tied_weight(model):
    weight = model.get_input_embeddings().weight
    if model.get_output_embeddings().weight is not weight:
        raise RuntimeError("Expected tied Gemma input and output embeddings.")
    return weight


def frozen_digest(model, first_id):
    """Hash the original rows and every transformer parameter without a full copy."""
    table = tied_weight(model)
    digest = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        tensor = parameter[:first_id] if parameter is table else parameter
        digest.update(name.encode())
        digest.update(memoryview(tensor.detach().contiguous().numpy()).cast("B"))
    return digest.hexdigest()


def sample_batches(tokenizer, corpus, first_id):
    batches = []
    with corpus.open(encoding="utf-8") as source:
        for line in source:
            ids = tokenizer.encode(line.strip(), truncation=True, max_length=LENGTH + 1)
            if len(ids) == LENGTH + 1 and any(i >= first_id for i in ids[1:-1]):
                batches.append(ids)
                if len(batches) == STEPS:
                    return torch.tensor(batches)
    raise ValueError("Insufficient full training examples containing new token IDs.")


def train(model, batches, first_id):
    model.train()
    model.requires_grad_(False)
    table = tied_weight(model)
    table.requires_grad_(True)
    # This leaf shares storage with the new rows. AdamW only owns this slice.
    rows = table[first_id:].detach().requires_grad_(True)
    optimizer = torch.optim.AdamW([rows], lr=LR, weight_decay=0.0)
    losses = []
    for batch in batches.split(1):
        loss = model(input_ids=batch, labels=batch, use_cache=False).loss
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss.")
        loss.backward()
        # The tied table accumulates both input and output contributions.
        rows.grad = table.grad[first_id:].clone()
        table.grad = None
        if not torch.isfinite(rows.grad).all() or not rows.grad.any():
            raise RuntimeError("Invalid gradient on the new rows.")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(loss.item())
        print(f"Step {len(losses)}/{STEPS}, loss {losses[-1]:.4f}", flush=True)
    return losses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/8k-mean"))
    parser.add_argument("--corpus", type=Path, default=Path("data/fineweb2_hye/train.txt"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.checkpoint.with_name(args.checkpoint.name + "-smoke")
    if output.exists():
        parser.error(f"{output} exists. Choose a fresh --output directory.")

    start = time.perf_counter()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    info = json.loads((args.checkpoint / "initialization.json").read_text())
    first_id = info["first_new_id"]
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint, dtype=torch.float32)
    if first_id + info["new_tokens"] != len(tokenizer) or len(tokenizer) != len(tied_weight(model)):
        raise ValueError("Checkpoint vocabulary does not match its initialization.json.")
    batches = sample_batches(tokenizer, args.corpus, first_id)
    before = frozen_digest(model, first_id)
    initial = tied_weight(model)[first_id:].detach().clone()
    losses = train(model, batches, first_id)
    updated = tied_weight(model)[first_id:].detach().clone()
    changed = (initial != updated).any(dim=1).sum().item()
    if not changed or not torch.isfinite(updated).all():
        raise RuntimeError("Expected finite updates to the new embeddings.")
    if frozen_digest(model, first_id) != before:
        raise RuntimeError("Frozen weights changed during training.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".smoke-") as temp:
        saved = Path(temp) / "checkpoint"
        model.save_pretrained(saved)
        tokenizer.save_pretrained(saved)
        del model
        restored = AutoModelForCausalLM.from_pretrained(saved, dtype=torch.float32)
        restored_tokenizer = AutoTokenizer.from_pretrained(saved)
        if frozen_digest(restored, first_id) != before:
            raise RuntimeError("Frozen weights changed after reload.")
        if not torch.equal(updated, tied_weight(restored)[first_id:]):
            raise RuntimeError("Updated rows changed after reload.")
        if tokenizer.get_vocab() != restored_tokenizer.get_vocab():
            raise RuntimeError("Tokenizer IDs changed after reload.")

        report = {
            "checkpoint": str(args.checkpoint),
            "corpus": str(args.corpus),
            "steps": STEPS,
            "learning_rate": LR,
            "targets": STEPS * LENGTH,
            "new_input_occurrences": (batches[:, :-1] >= first_id).sum().item(),
            "new_target_occurrences": (batches[:, 1:] >= first_id).sum().item(),
            "distinct_new_targets": batches[:, 1:][batches[:, 1:] >= first_id].unique().numel(),
            "losses": losses,
            "changed_new_rows": changed,
            "frozen_rows": first_id,
            "frozen_weights_sha256": before,
            "reload_verified": True,
            "seconds": round(time.perf_counter() - start, 1),
        }
        (saved / "smoke.json").write_text(json.dumps(report, indent=2) + "\n")
        saved.rename(output)
    print(json.dumps(report, indent=2))
    print(f"Verified smoke checkpoint saved to {output}")


if __name__ == "__main__":
    main()
