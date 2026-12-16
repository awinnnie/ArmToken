"""Step 10: how fast does each model write Armenian? (same GPU, same sentences, batch size 1)

Two tests on the first N FLORES+ Armenian devtest sentences. The prompt is the first half of the
words of a sentence.

  same_text  the model writes the real second half, one token at a time (each next token is given,
             so every model produces exactly the same words). Main test: it isolates the tokenizer.
  free       the model continues the prompt greedily for a fixed number of tokens (end-of-text is
             ignored). Words per second depend on what the model chooses to write.

Both use the same decoding loop with a key-value cache. Every round visits all models, so slow
drifts of the GPU clock are spread over the models instead of hitting only one.

    python scripts/speed_benchmark.py --model base=google/gemma-3-270m \
        --model 8k-mean-lora=/path/to/8k-mean-lora --out results/speed
"""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def decode(model, prompt_ids, steps, device, forced=None):
    """Write `steps` tokens after the prompt; return (seconds, token ids)."""
    x = torch.tensor([prompt_ids], device=device)
    given = None if forced is None else torch.tensor(forced, device=device)
    out = []
    sync(device)
    start = time.perf_counter()
    cache = None
    for i in range(steps):
        r = model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = r.past_key_values
        choice = r.logits[0, -1].argmax()          # done in both tests: same work per token
        if given is not None:
            choice = given[i]
        out.append(choice)
        x = choice.view(1, 1)
    ids = torch.stack(out).tolist()
    sync(device)
    return time.perf_counter() - start, ids


def run_round(path, sentences, free_tokens, device, dtype):
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device).eval()
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    prompt = tok(sentences[0]).input_ids
    for _ in range(3):                             # warm-up, not counted
        decode(model, prompt, 16, device)
    rows = []
    for i, sentence in enumerate(sentences):
        words = sentence.split()
        half = len(words) // 2
        prompt = tok(" ".join(words[:half])).input_ids
        rest = tok(" " + " ".join(words[half:]), add_special_tokens=False).input_ids
        seconds, _ = decode(model, prompt, len(rest), device, forced=rest)
        rows.append({"test": "same_text", "sentence": i, "seconds": seconds,
                     "tokens": len(rest), "words": len(words) - half})
        seconds, ids = decode(model, prompt, free_tokens, device)
        text = tok.decode(ids, skip_special_tokens=True)
        rows.append({"test": "free", "sentence": i, "seconds": seconds, "tokens": free_tokens,
                     "words": len(text.split()), "text": text})
    peak = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None
    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return rows, peak


def summarize(rows, names, n_boot=1000, seed=0):
    """Totals over sentences; 95% intervals resample sentences (paired with the first model)."""
    rng = np.random.default_rng(seed)
    table = []
    for test in ("same_text", "free"):
        per = {}
        for name in names:
            mine = [r for r in rows if r["model"] == name and r["test"] == test]
            n = 1 + max(r["sentence"] for r in mine)
            mean = lambda key: np.array([np.mean([r[key] for r in mine if r["sentence"] == i]) for i in range(n)])
            per[name] = {k: mean(k) for k in ("seconds", "tokens", "words")}
        idx = rng.integers(0, n, (n_boot, n))
        wps = lambda p, i: p["words"][i].sum(-1) / p["seconds"][i].sum(-1)
        everything = np.arange(n)
        base = per[names[0]]
        for name in names:
            p = per[name]
            rounds = {}
            for r in rows:
                if r["model"] == name and r["test"] == test:
                    w, s = rounds.get(r["round"], (0, 0))
                    rounds[r["round"]] = (w + r["words"], s + r["seconds"])
            by_round = [w / s for w, s in rounds.values()]
            ratio = wps(p, idx) / wps(base, idx)
            table.append({
                "test": test, "model": name,
                "words_per_s": float(wps(p, everything)),
                "words_per_s_ci": np.percentile(wps(p, idx), [2.5, 97.5]).tolist(),
                "words_per_s_std_over_rounds": float(np.std(by_round, ddof=1)) if len(by_round) > 1 else None,
                "tokens_per_s": float(p["tokens"].sum() / p["seconds"].sum()),
                "tokens_per_word": float(p["tokens"].sum() / p["words"].sum()),
                "ms_per_sentence": float(1000 * p["seconds"].mean()),
                "speedup": float(wps(p, everything) / wps(base, everything)),
                "speedup_ci": np.percentile(ratio, [2.5, 97.5]).tolist(),
            })
    return table


def to_markdown(table, peak):
    titles = {"same_text": "Same text (every model writes the same words)",
              "free": "Free continuation (greedy, fixed number of tokens)"}
    lines = []
    for test, title in titles.items():
        lines += [f"**{title}**", "",
                  "| Model | Words/s [95% CI] | Speed-up vs first model [95% CI] | Tokens/s | Tokens/word | ms per text | Peak GPU memory (MiB) |",
                  "|---|---|---|---|---|---|---|"]
        for r in (r for r in table if r["test"] == test):
            memory = "-" if peak[r["model"]] is None else f"{peak[r['model']]:.0f}"
            lines.append(f"| {r['model']} | {r['words_per_s']:.1f} [{r['words_per_s_ci'][0]:.1f}, {r['words_per_s_ci'][1]:.1f}] "
                         f"| {r['speedup']:.2f}x [{r['speedup_ci'][0]:.2f}, {r['speedup_ci'][1]:.2f}] | {r['tokens_per_s']:.1f} "
                         f"| {r['tokens_per_word']:.2f} | {r['ms_per_sentence']:.0f} | {memory} |")
        lines.append("")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", action="append", required=True, metavar="NAME=PATH", help="the first one is the reference")
    p.add_argument("--data", type=Path, default=Path("data/flores/hye_Armn.devtest.txt"))
    p.add_argument("--sentences", type=int, default=50)
    p.add_argument("--free-tokens", type=int, default=64)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--dtype", default="float32", help="fp32 as in the evaluation (Gemma-3 overflows in fp16)")
    p.add_argument("--out", type=Path, default=Path("results/speed"))
    a = p.parse_args()

    models = dict(m.split("=", 1) for m in a.model)
    sentences = a.data.read_text(encoding="utf-8").splitlines()[:a.sentences]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    start, rows, peak = time.time(), [], dict.fromkeys(models)
    for n in range(a.rounds):
        for name, path in models.items():
            new, mib = run_round(path, sentences, a.free_tokens, device, getattr(torch, a.dtype))
            rows += [{"model": name, "round": n, **r} for r in new]
            peak[name] = mib if peak[name] is None else max(peak[name], mib)
            print(f"[{(time.time() - start) / 60:.1f} min] round {n + 1}/{a.rounds} {name} done", flush=True)

    table = summarize(rows, list(models))
    info = {"step": "10_speed", "models": models, "sentences": len(sentences), "rounds": a.rounds,
            "free_tokens": a.free_tokens, "batch": 1, "dtype": a.dtype,
            "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "torch": torch.__version__, "transformers": transformers.__version__,
            "minutes": round((time.time() - start) / 60, 1), "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "speed.json").write_text(json.dumps({**info, "peak_mib": peak, "summary": table}, indent=2), encoding="utf-8")
    with (a.out / "speed_rows.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    markdown = to_markdown(table, peak)
    (a.out / "speed.md").write_text(f"{info['device']}, {a.dtype}, batch 1, {len(sentences)} sentences, "
                                    f"{a.rounds} rounds, {info['date']}\n\n{markdown}", encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
