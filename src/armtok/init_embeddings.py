"""Initialization methods for the new (grafted) Armenian embedding rows.

mean            every new row = average of all original rows (the paper's failing setup)
subword-average new row = average of the original rows of the pieces original Gemma
                splits the token into
focus           FOCUS (Dobler & de Melo, 2023), see armtok.focus
tokalign        TokAlign (Li et al., 2025), adapted to extension, see armtok.tokalign

Gemma-3-270M ties its input embeddings and output layer, so one matrix is initialized.
"""

import torch

from armtok.focus import focus_average
from armtok.tokalign import tokalign_average


def first_new_id(base_tokenizer, tokenizer, added_tokens):
    base_vocab = base_tokenizer.get_vocab()
    vocab = tokenizer.get_vocab()
    if any(vocab.get(token) != token_id for token, token_id in base_vocab.items()):
        raise ValueError("The grafted tokenizer changed one or more original token IDs.")

    first_id = max(base_vocab.values()) + 1
    new_vocab = {token: token_id for token, token_id in vocab.items() if token not in base_vocab}
    expected = {token: token_id for token_id, token in enumerate(added_tokens, start=first_id)}
    if new_vocab != expected or len(tokenizer) != first_id + len(added_tokens):
        raise ValueError("Expected the saved graft with consecutive new token IDs.")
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
    elif method == "tokalign":
        expected, metadata = tokalign_average(original, base_tokenizer, tokenizer, added_tokens, corpus)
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
