"""FOCUS for an extended tokenizer, following Dobler and de Melo (2023)."""

from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn.functional import normalize


def train_fasttext(tokenizer, corpus):
    try:
        import fasttext
    except ImportError as error:
        raise RuntimeError("Install fastText with: python -m pip install fasttext-wheel") from error

    vocab = {index: token for token, index in tokenizer.get_vocab().items()}
    # fastText expects one line of whitespace-delimited tokens per training example.
    whitespace = " \t\r\n\v\f\0"
    serializable = {
        index: token for index, token in vocab.items()
        if token and not any(character in token for character in whitespace)
    }
    with TemporaryDirectory(prefix="armtoken-focus-") as directory:
        tokenized_path = Path(directory) / "tokenized.txt"
        with corpus.open(encoding="utf-8") as source, tokenized_path.open("w", encoding="utf-8") as out:
            while lines := list(islice(source, 256)):
                batch = tokenizer([line.rstrip("\r\n") for line in lines], add_special_tokens=False)
                for ids in batch["input_ids"]:
                    out.write(" ".join(serializable[index] for index in ids if index in serializable) + "\n")

        return fasttext.train_unsupervised(
            str(tokenized_path), model="cbow", dim=100, epoch=3, neg=10, minCount=10, thread=4
        )


def sparsemax(scores):
    """Project each row of cosine similarities onto the probability simplex."""
    ranked = scores.sort(dim=1, descending=True).values
    ranks = torch.arange(1, scores.shape[1] + 1, device=scores.device)
    cumulative = ranked.cumsum(dim=1) - 1
    support = (ranked * ranks > cumulative).sum(dim=1, keepdim=True)
    threshold = cumulative.gather(1, support - 1) / support
    return (scores - threshold).clamp_min(0)


def focus_average(original, tokenizer, added_tokens, corpus):
    print(f"Training FOCUS fastText vectors from {corpus}", flush=True)
    fasttext_model = train_fasttext(tokenizer, corpus)
    vocab = tokenizer.get_vocab()
    auxiliary = {
        token: torch.from_numpy(fasttext_model.get_word_vector(token))
        for token in fasttext_model.get_words()
        if token in vocab
    }
    auxiliary = {token: vector for token, vector in auxiliary.items() if vector.norm() > 0}
    shared = [(vocab[token], token) for token in auxiliary if vocab[token] < original.shape[0]]
    eligible = [(i, token) for i, token in enumerate(added_tokens) if token in auxiliary]
    if not shared or not eligible:
        raise ValueError("FOCUS needs corpus examples of both original and added tokens.")

    anchor_ids, anchor_tokens = zip(*shared)
    anchor_aux = normalize(torch.stack([auxiliary[token] for token in anchor_tokens]), dim=1)
    target_aux = normalize(torch.stack([auxiliary[token] for _, token in eligible]), dim=1)
    anchors = original[list(anchor_ids)]
    result = original.new_empty((len(added_tokens), original.shape[1]))

    # The paper uses a seeded Gaussian for new tokens without usable fastText vectors.
    missing = [i for i, token in enumerate(added_tokens) if token not in auxiliary]
    if missing:
        mean = original.mean(dim=0)
        std = original.std(dim=0)
        generator = torch.Generator(device=original.device).manual_seed(42)
        result[missing] = torch.normal(
            mean.expand(len(missing), -1), std.expand(len(missing), -1), generator=generator
        )

    print(f"Mixing Gemma embeddings for {len(eligible)} new tokens", flush=True)
    for start in range(0, len(eligible), 32):
        batch = target_aux[start:start + 32]
        weights = sparsemax(batch @ anchor_aux.T)
        for (index, _), row in zip(eligible[start:start + len(batch)], weights, strict=True):
            selected = row > 0
            result[index] = row[selected] @ anchors[selected]

    return result, {"focus_mixed_tokens": len(eligible), "focus_fallback_tokens": len(missing)}
