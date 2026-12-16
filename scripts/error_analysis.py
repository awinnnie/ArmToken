"""Error analysis from the saved per-sample evaluation outputs (no model runs needed).

  1. Translation (FLORES+ en->hy): share of outputs with each automatically detectable error,
     plus a relevance check: chrF against the right reference vs. against other sentences' references.
  2. MultiBLiMP: accuracy per grammatical phenomenon, and overlap of the failures.
  3. FLORES+ bits per byte: which sentence properties go with a large or small gain over the base.
  4. Paired bootstrap between every two methods (bootstrap_ci.py only compares with the base).
  5. Random example translations.

    python scripts/error_analysis.py            # writes results/error_analysis/
"""
import argparse
import glob
import itertools
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sacrebleu.metrics import CHRF
from transformers import AutoTokenizer

from bootstrap_ci import TASKS, load_items, score

RUNS = {"base": "base", "mean": "8k-mean-lora", "subword-average": "8k-subword-average-lora",
        "FOCUS": "8k-focus-lora", "TokAlign": "8k-tokalign-lora"}
ROOT = Path("results/lm_eval")
ARM, LATIN, CYR = re.compile(r"[Ա-Ֆա-և]"), re.compile(r"[A-Za-z]"), re.compile(r"[А-Яа-яЁё]")
NUMBER = re.compile(r"\d+")
CHRF_METRIC = CHRF()


def samples(run, task):
    path = sorted(glob.glob(str(ROOT / run / "*" / f"samples_{task}_*.jsonl")))[-1]     # newest run
    with open(path, encoding="utf-8") as f:
        return sorted((json.loads(line) for line in f), key=lambda d: d["doc_id"])


def ngrams(text, n):
    words = re.findall(r"\w+", text.lower())
    return Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))


def translation_flags(s):
    out, ref, src = s["filtered_resps"][0].strip(), s["doc"]["hy"], s["doc"]["en"]
    arm, latin, cyr = (len(p.findall(out)) for p in (ARM, LATIN, CYR))
    letters = arm + latin + cyr
    shots = s["arguments"]["gen_args_0"]["arg_0"] if isinstance(s["arguments"], dict) else s["arguments"][0][0]
    wanted = Counter(NUMBER.findall(src)) & Counter(NUMBER.findall(ref))     # numbers kept as digits by the translator
    ratio = len(out) / len(ref)
    trigrams = ngrams(out, 3)
    return {
        "empty": not out,
        "repetition": bool(trigrams) and max(trigrams.values()) >= 3,
        "mostly not Armenian": letters > 0 and arm / letters < 0.5,
        "too short": 0 < ratio < 0.5,
        "too long": ratio > 1.5,
        "copies the English source": bool(set(ngrams(out, 5)) & set(ngrams(src, 5))),
        "copies a prompt example": bool(set(ngrams(out, 5)) & set(ngrams(shots, 5)) - set(ngrams(ref, 5)) - set(ngrams(src, 5))),
        "numbers wrong": bool(wanted - Counter(NUMBER.findall(out))) if wanted else None,
        "length_ratio": ratio,
    }


def translation(data, rng):
    rows, flags = [], {}
    n = len(data["base"])
    shift = [(np.arange(n) + k) % n for k in rng.choice(np.arange(50, n - 50), 5, replace=False)]   # never the right one
    boot = rng.integers(0, n, (1000, n))
    flag = "copies the English source"
    no_copy = np.array([not any(translation_flags(items[i])[flag] for items in data.values()) for i in range(n)])
    for name, items in data.items():
        outs, refs = [s["filtered_resps"][0] for s in items], [s["doc"]["hy"] for s in items]
        f = pd.DataFrame([translation_flags(s) for s in items])
        flags[name] = f
        clean = ~(f["repetition"] | f["mostly not Armenian"] | f["too short"] | f["too long"]
                  | f["copies the English source"] | f["copies a prompt example"] | f["empty"])
        stats = lambda rs: np.array([CHRF_METRIC._extract_corpus_statistics([o], [[x]])[0] for o, x in zip(outs, rs)], float)
        st_right, st_wrong = stats(refs), [stats([refs[j] for j in p]) for p in shift]
        gap = lambda i: score(st_right[i], "chrf") - np.mean([score(w[i], "chrf") for w in st_wrong])
        everything = np.arange(n)
        lo, hi = np.percentile([gap(i) for i in boot], [2.5, 97.5])
        right = score(st_right, "chrf")
        row = {"model": name, "chrF": right, "chrF, wrong reference": right - gap(everything), "gap": gap(everything),
               "gap CI low": lo, "gap CI high": hi, "chrF, no model copies English": score(st_right[no_copy], "chrf"),
               "median length ratio": f["length_ratio"].median()}
        for c in f.columns.drop("length_ratio"):
            row[c + " %"] = 100 * f[c].dropna().astype(float).mean()
        row["none of these (excl. numbers) %"] = 100 * clean.mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index("model"), flags


def grammar(data):
    doc = pd.DataFrame([s["doc"] for s in data["base"]])
    right = pd.DataFrame({m: [float(s["acc"]) for s in items] for m, items in data.items()})
    doc["group"] = doc["phenomenon"] + " " + doc["feature_vals"]
    doc["distance_bin"] = pd.cut(doc["distance"].abs(), [0, 1, 3, 6, 999], labels=["1", "2-3", "4-6", "7+"])
    tables = []
    for key in ("phenomenon", "group", "distance_bin", "wo"):
        t = right.groupby(doc[key].astype(str)).mean().mul(100)
        t.insert(0, "n", doc[key].astype(str).value_counts())
        t.index = [f"{key}: {i}" for i in t.index]
        tables.append(t)
    wrong = 1 - right
    adapted = [m for m in data if m != "base"]
    k = wrong[adapted].sum(axis=1)
    overlap = {"wrong for base": int(wrong["base"].sum()),
               "fixed by all four adapted": int(((wrong["base"] == 1) & (k == 0)).sum()),
               "wrong for all five models": int(((wrong["base"] == 1) & (k == 4)).sum()),
               "wrong for all four adapted": int((k == 4).sum()),
               "wrong for exactly one adapted": int((k == 1).sum()),
               "base right, all four adapted wrong": int(((wrong["base"] == 0) & (k == 4)).sum())}
    hard = doc.loc[k == 4, ["sen", "wrong_sen", "group"]]
    return pd.concat(tables), overlap, hard


def bits(data):
    text = [s["doc"]["text"] for s in data["base"]]
    g, ours = AutoTokenizer.from_pretrained("google/gemma-3-270m"), AutoTokenizer.from_pretrained("results/tokenizer/gemma_plus_8k")
    enc = [ours(t, add_special_tokens=False).input_ids for t in text]
    df = pd.DataFrame({
        "bytes": [len(t.encode()) for t in text],
        "share of new tokens": [np.mean([i >= 262145 for i in e]) for e in enc],
        "token reduction": [1 - len(e) / len(g(t, add_special_tokens=False).input_ids) for t, e in zip(text, enc)],
        "digits or Latin share": [len(re.findall(r"[0-9A-Za-z]", t)) / len(t) for t in text],
        "mean word length": [np.mean([len(w) for w in t.split()]) for t in text]})
    per = {}
    for m, items in data.items():
        st = np.array([s["bits_per_byte"] for s in items], float)
        per[m] = -st[:, 0] / np.log(2) / st[:, 1]
    per = pd.DataFrame(per)
    gain = per["base"] - per.drop(columns="base").mean(axis=1)
    corr = df.corrwith(gain, method="spearman")
    improved = {m: 100 * float((per[m] < per["base"]).mean()) for m in per if m != "base"}
    q = pd.qcut(df["share of new tokens"], 4, labels=["lowest quarter", "2nd", "3rd", "highest quarter"])
    by_q = per.groupby(q, observed=True).mean()
    order = gain.sort_values()
    extremes = [{"gain": float(gain[i]), "text": text[i]} for i in [*order.index[:5], *order.index[-5:]]]
    return corr, improved, by_q, extremes


def pairwise(rng, n_boot=1000):
    rows = []
    names = [m for m in RUNS if m != "base"]
    for task in ("flores_bpb_hye", "western_bpb_hyw", "multiblimp_hye", "flores_chrf_en_hy", "flores_bpb_eng"):
        files, metric, higher = TASKS[task]
        st = {m: load_items(ROOT / RUNS[m], files, metric) for m in names}
        n = len(st["mean"])
        idx = rng.integers(0, n, (n_boot, n))
        boot = {m: np.array([score(st[m][i], metric) for i in idx]) for m in names}
        for a, b in itertools.combinations(names, 2):
            d = score(st[a], metric) - score(st[b], metric)
            # 95% per pair, and 99.17% = Bonferroni over the 6 pairs of a task
            lo, hi = np.percentile(boot[a] - boot[b], [2.5, 97.5])
            lo6, hi6 = np.percentile(boot[a] - boot[b], [100 * 0.025 / 6, 100 * (1 - 0.025 / 6)])
            better = (a if (d > 0) == higher else b)
            rows.append({"task": task, "pair": f"{a} - {b}", "difference": round(d, 4), "ci95": f"[{lo:.4f}, {hi:.4f}]",
                         "better": better if lo * hi > 0 else "no clear difference", "survives Bonferroni": bool(lo6 * hi6 > 0)})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("results/error_analysis"))
    p.add_argument("--examples", type=int, default=8)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    md = ["# Error analysis (scripts/error_analysis.py)\n"]

    tr = {m: samples(r, "flores_chrf_en_hy") for m, r in RUNS.items()}
    table, flags = translation(tr, rng)
    md += ["## Translation errors (FLORES+ en->hy, 1,012 sentences)\n", table.T.round(1).to_markdown(), ""]
    t, overlap, hard = grammar({m: samples(r, "multiblimp_hye") for m, r in RUNS.items()})
    md += ["## MultiBLiMP accuracy (%)\n", t.round(1).to_markdown(), "", pd.Series(overlap, name="sentences").to_markdown(), "",
           "Wrong for all four adapted models (first 10):\n", hard.head(10).to_markdown(index=False), ""]
    corr, improved, by_q, extremes = bits({m: samples(r, "flores_bpb_hye") for m, r in RUNS.items()})
    md += ["## Bits per byte per sentence\n", "Sentences improved over base (%): " + json.dumps(improved), "",
           "Spearman correlation with the mean gain:\n", corr.round(2).rename("rho").to_markdown(), "",
           "Mean bits per byte by share of new tokens in the sentence:\n", by_q.round(3).to_markdown(), "",
           "5 smallest and 5 largest gains:\n", pd.DataFrame(extremes).round(3).to_markdown(index=False), ""]
    md += ["## Differences between methods (paired bootstrap)\n", pairwise(rng).to_markdown(index=False), ""]

    pick = random.Random(0).sample(range(len(tr["base"])), a.examples)
    md.append("## Randomly chosen translations\n")
    for i in pick:
        d = tr["base"][i]["doc"]
        md += [f"**English:** {d['en']}\n", f"- **Reference:** {d['hy']}"]
        md += [f"- **{m}:** {items[i]['filtered_resps'][0].strip()}" for m, items in tr.items()] + [""]
    (a.out / "error_analysis.md").write_text("\n".join(md), encoding="utf-8")

    print("\n".join(md))


if __name__ == "__main__":
    main()
