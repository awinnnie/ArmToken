"""Graft new Armenian tokens onto Gemma's BPE tokenizer and resize the model.

Gemma's tokenizer is a byte-fallback BPE: a token is only produced if a merge rule builds
it from two existing tokens. So adding a token = adding it to the vocabulary AND adding
one merge rule "a + b -> token". Rules are appended after Gemma's own 514,906 rules, so
Gemma's existing behaviour on all other text is unchanged (English stays identical).
"""
import json
import re

from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast

BASE = "google/gemma-3-270m"
ARMENIAN = re.compile(r"[Ա-֏]")


def bpe_segment(word, ranks):
    """Split `word` the way a BPE tokenizer with merge priorities `ranks` would:
    start from characters, repeatedly apply the highest-priority (lowest-rank) merge."""
    parts = list(word)
    while len(parts) > 1:
        pairs = [(ranks.get((parts[i], parts[i + 1])), i) for i in range(len(parts) - 1)]
        pairs = [(r, i) for r, i in pairs if r is not None]
        if not pairs:
            break
        _, i = min(pairs)
        parts[i:i + 2] = [parts[i] + parts[i + 1]]
    return parts


def graft_tokenizer(candidates, k, base=BASE):
    """Add the first k candidates that can be built by a merge rule.

    candidates: new Armenian tokens in our BPE's learned order (most frequent first).
    Returns (HF tokenizer, list of added tokens, list of skipped tokens).
    """
    tok = AutoTokenizer.from_pretrained(base)
    spec = json.loads(tok.backend_tokenizer.to_str())
    vocab, merges = spec["model"]["vocab"], spec["model"]["merges"]
    ranks = {tuple(m): i for i, m in enumerate(merges)}
    # Special tokens Gemma keeps outside its BPE vocab (e.g. <image_soft_token> = 262144):
    # pin them in the vocab at their original ids, or the library renumbers them after
    # our new tokens and two tokens end up sharing an id.
    for a in spec["added_tokens"]:
        if a["content"] not in vocab:
            vocab[a["content"]] = a["id"]
    next_id = max(vocab.values()) + 1
    added, skipped = [], []
    for t in candidates:
        if len(added) == k:
            break
        if t in vocab:
            continue
        # How does the tokenizer (Gemma + tokens added so far) split t right now?
        # A new rule can only fire if it joins exactly those pieces, because Gemma's own
        # rules run first. E.g. "▁այն" becomes "▁այ" + "ն", not "▁" + "այն".
        seg = bpe_segment(t, ranks)
        if len(seg) != 2 or not all(x in vocab for x in seg):  # not one rule away: skip, take the next
            skipped.append(t)
            continue
        vocab[t] = next_id
        next_id += 1
        ranks[tuple(seg)] = len(merges)
        merges.append(seg)
        added.append(t)
    new = Tokenizer.from_str(json.dumps(spec))
    hf = PreTrainedTokenizerFast(tokenizer_object=new, **{
        k_: getattr(tok, k_) for k_ in ["bos_token", "eos_token", "unk_token", "pad_token"]})
    hf.chat_template = tok.chat_template
    return hf, added, skipped


def load_grafted_model(tokenizer, base=BASE, dtype="float32"):
    """Base model with its (tied) embedding / LM-head matrix resized to the new vocabulary.
    New rows are left as the library's default; Step 5 overwrites them with an init method."""
    model = AutoModelForCausalLM.from_pretrained(base, dtype=dtype)
    model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    return model
