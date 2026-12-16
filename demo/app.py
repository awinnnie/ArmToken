"""ArmToken live demo: Gemma vs Gemma + 8k Armenian tokens, side by side (runs on a laptop CPU).

  python demo/app.py            # then open http://127.0.0.1:7860

Tabs:
  1. Tokenizer race   - the same text as Gemma's tokens vs ours, with counts (tokenizers only; instant, offline)
  2. Generate         - base Gemma-3-270M and our adapted model continue the same prompt; time, tokens, tokens/s
  3. Score            - bits per byte of a text under both models (lower = better; comparable across tokenizers)

The adapted model is downloaded once from the Hugging Face repo ArmToken/armtoken-8k-checkpoints. Gemma is gated, so
log in first (`hf auth login`, a read token is enough). Models load on first use (~1 GB each).
"""
import html
import math
import os
import time
from pathlib import Path

import gradio as gr
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
BASE_ID = "google/gemma-3-270m"
REPO = "ArmToken/armtoken-8k-checkpoints"
ADAPTED = os.environ.get("ARMTOK_MODEL", "8k-subword-average-lora")      # best initialization
REVISION = os.environ.get("ARMTOK_REVISION", "1ef3aae07e54d7b10fd3e0664a17d7d13540aaac")
EOS = 1  # <eos>: the adapted model ends a paragraph with it (training used <eos> between paragraphs)

EXAMPLES = [
    "«Մենք հիմա ունենք 4 ամսական մկներ, որոնք նախկինում շաքարային դիաբետ ունեին», - ավելացրեց նա։",
    "Հայաստանի մայրաքաղաքը Երևանն է, որը աշխարհի ամենահին քաղաքներից մեկն է։",
    "Երեկ երեկոյան մենք գնացինք թատրոն և դիտեցինք նոր ներկայացումը։",
    "Artificial intelligence is changing how we work and learn.",
]

base_tok = AutoTokenizer.from_pretrained(BASE_ID)
our_tok = AutoTokenizer.from_pretrained(ROOT / "results" / "tokenizer" / "gemma_plus_8k")
FIRST_NEW = len(base_tok)  # ids >= this are our new Armenian tokens
_models = {}


def model(name):
    if name not in _models:
        if name == "base":
            path = BASE_ID
        else:
            path = Path(snapshot_download(REPO, revision=REVISION, allow_patterns=[f"{ADAPTED}/*"],
                                          ignore_patterns=[f"{ADAPTED}/lora_adapter/*", f"{ADAPTED}/eval/*"])) / ADAPTED
        m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
        m.eval()
        _models[name] = m
    return _models[name]


# ------------------------------------------------------------------ 1. tokenizer race
CSS = """
.chips{line-height:2.4;font-size:20px}
.chip{display:inline-block;padding:2px 7px;margin:2px;border-radius:8px;background:#EEF1F5;color:#222B36}
.chip.new{background:#F28C28;color:white}
.count{font-size:42px;font-weight:700;font-family:Cambria,serif;margin:0}
.lab{color:#5B7083;font-size:15px}
"""


def chips(tok, text, mark_new):
    ids = tok(text, add_special_tokens=False).input_ids
    out = []
    for i in ids:
        piece = tok.convert_ids_to_tokens(i)
        shown = "␣" if piece == "▁" else piece.replace("▁", "")
        cls = "chip new" if (mark_new and i >= FIRST_NEW) else "chip"
        out.append(f'<span class="{cls}">{html.escape(shown) or "␣"}</span>')
    return len(ids), "".join(out)


def race(text):
    if not text.strip():
        return "", ""
    nb, cb = chips(base_tok, text, False)
    no, co = chips(our_tok, text, True)
    words = max(1, len(text.split()))
    saving = 100 * (nb - no) / nb if nb else 0
    left = (f'<p class="count" style="color:#1B2A41">{nb}</p><p class="lab">Gemma tokens · {nb / words:.2f} per word</p>'
            f'<div class="chips">{cb}</div>')
    right = (f'<p class="count" style="color:#F28C28">{no}</p><p class="lab">Gemma + 8k tokens · {no / words:.2f} per '
             f'word · <b>{saving:.0f}% fewer</b> (orange = new Armenian tokens)</p><div class="chips">{co}</div>')
    return left, right


# ------------------------------------------------------------------ 2. generation
@torch.no_grad()
def generate_one(name, tok, prompt, n_new):
    m = model(name)
    ids = tok(prompt, return_tensors="pt").input_ids
    t0 = time.perf_counter()
    out = m.generate(ids, max_new_tokens=n_new, do_sample=False, eos_token_id=EOS, pad_token_id=0,
                     repetition_penalty=1.3)
    secs = time.perf_counter() - t0
    new = out[0, ids.shape[1]:]
    text = tok.decode(new, skip_special_tokens=True)
    words = max(1, len(text.split()))
    stats = (f"{len(new)} tokens · {secs:.1f} s · {len(new) / secs:.1f} tokens/s · "
             f"{len(text)} characters → {len(text) / secs:.0f} characters/s · {len(new) / words:.2f} tokens/word")
    return text, stats


def generate(prompt, n_new):
    if not prompt.strip():
        return "", "", "", ""
    bt, bs = generate_one("base", base_tok, prompt, int(n_new))
    at, as_ = generate_one("adapted", our_tok, prompt, int(n_new))
    return bt, bs, at, as_


# ------------------------------------------------------------------ 3. bits per byte
@torch.no_grad()
def bpb(name, tok, text):
    m = model(name)
    ids = tok(text, return_tensors="pt").input_ids          # starts with <bos>
    logits = m(ids).logits[0, :-1].float()
    nll = torch.nn.functional.cross_entropy(logits, ids[0, 1:], reduction="sum").item()
    return nll / math.log(2) / len(text.encode("utf-8")), ids.shape[1] - 1


def score(text):
    if not text.strip():
        return ""
    b, nb = bpb("base", base_tok, text)
    a, na = bpb("adapted", our_tok, text)
    return (f"| Model | Tokens | Bits per byte ↓ |\n|---|---:|---:|\n| Gemma-3-270M (base) | {nb} | {b:.3f} |\n"
            f"| Gemma + 8k, {ADAPTED} | {na} | **{a:.3f}** |\n\n"
            f"Bits per byte = total −log₂ p(text) / UTF-8 bytes, so the two tokenizers are directly comparable.")


with gr.Blocks(title="ArmToken demo") as demo:
    gr.Markdown("# ArmToken: Armenian tokenizer adaptation on a tiny budget\n"
                "Gemma-3-270M vs the same model with 8,000 grafted Armenian tokens (subword-average init, "
                "embeddings + LoRA recovery on 20M tokens).")
    with gr.Tab("1 · Tokenizer race"):
        inp = gr.Textbox(value=EXAMPLES[0], label="Text", lines=2)
        gr.Examples(EXAMPLES, inp)
        with gr.Row():
            l, r = gr.HTML(), gr.HTML()
        inp.change(race, inp, [l, r])
        demo.load(race, inp, [l, r])
    with gr.Tab("2 · Generate"):
        p = gr.Textbox(value="Հայաստանի մայրաքաղաքը Երևանն է, որը", label="Armenian prompt", lines=2)
        n = gr.Slider(10, 80, value=40, step=5, label="New tokens")
        go = gr.Button("Generate with both models", variant="primary")
        with gr.Row():
            with gr.Column():
                gr.Markdown("**Base Gemma-3-270M**")
                bt, bs = gr.Textbox(label="Output", lines=5), gr.Markdown()
            with gr.Column():
                gr.Markdown(f"**Gemma + 8k ({ADAPTED})**")
                at, as_ = gr.Textbox(label="Output", lines=5), gr.Markdown()
        go.click(generate, [p, n], [bt, bs, at, as_])
    with gr.Tab("3 · Score a sentence"):
        s_in = gr.Textbox(value=EXAMPLES[1], label="Text", lines=2)
        s_go = gr.Button("Score with both models", variant="primary")
        s_out = gr.Markdown()
        s_go.click(score, s_in, s_out)

if __name__ == "__main__":
    demo.launch(css=CSS)
