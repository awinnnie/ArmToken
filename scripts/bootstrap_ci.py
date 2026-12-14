"""95% bootstrap confidence intervals for every lm-eval score (Steps 2 and 9).

lm-eval reports a standard error for accuracy and chrF but none for bits-per-byte, and
its standard errors assume normality. This script recomputes every score from the
per-sample files (--log_samples) and bootstraps over test items.

  * accuracy tasks (Belebele, INCLUDE, MultiBLiMP): mean of per-item 0/1
  * bits-per-byte: -sum(log-likelihood) / (ln 2 * sum(bytes)), resampling sentences
  * chrF: corpus-level chrF (sacrebleu, same as lm-eval), resampling sentences via
    summed per-sentence character n-gram statistics (exactly equals corpus chrF)
  * INCLUDE: the 4 subject files pooled (= lm-eval's size-weighted group score)

Paired comparison: with --baseline, each model is also compared with the baseline on
the SAME resampled items, giving a 95% CI for the difference (model - baseline).
If that CI excludes 0, the difference is significant at the 5% level.

Usage:
  python scripts/bootstrap_ci.py results/lm_eval/base
  python scripts/bootstrap_ci.py results/lm_eval/base results/lm_eval/mean8k ... --baseline base
Writes results/scores.csv and results/scores.md.
"""
import argparse
import glob
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sacrebleu.metrics import CHRF

# task (as reported) -> (sample-file task names to pool, metric, higher_is_better)
TASKS = {
    "belebele_hye_Armn": (["belebele_hye_Armn"], "acc", True),
    "include_armenian": ([f"include_base_44_armenian_{s}" for s in
                          ["arts_humanities", "driving_license", "social_science", "stem"]], "acc", True),
    "multiblimp_hye": (["multiblimp_hye"], "acc", True),
    "flores_bpb_hye": (["flores_bpb_hye"], "bits_per_byte", False),
    "flores_chrf_en_hy": (["flores_chrf_en_hy"], "chrf", True),
    "belebele_eng_Latn": (["belebele_eng_Latn"], "acc", True),
    "flores_bpb_eng": (["flores_bpb_eng"], "bits_per_byte", False),
    "western_bpb_hyw": (["western_bpb_hyw"], "bits_per_byte", False),
}
CHRF_METRIC = CHRF()


def load_items(run_dir: Path, files: list[str], metric: str):
    """Per-item statistics as a 2-D array (one row per item), ordered by (file, doc_id)."""
    rows = []
    for task in files:
        paths = sorted(glob.glob(str(run_dir / "*" / f"samples_{task}_*.jsonl")))
        if not paths:
            return None
        with open(paths[-1], encoding="utf-8") as f:  # latest run if several
            samples = sorted((json.loads(l) for l in f), key=lambda d: d["doc_id"])
        for s in samples:
            if metric == "acc":
                rows.append([float(s["acc"])])
            elif metric == "bits_per_byte":
                ll, n_bytes = s["bits_per_byte"]
                rows.append([float(ll), float(n_bytes)])
            elif metric == "chrf":
                ref, hyp = s["chrf"]
                rows.append(CHRF_METRIC._extract_corpus_statistics([hyp], [[ref]])[0])
    return np.asarray(rows, dtype=float)


def score(stats: np.ndarray, metric: str) -> float:
    """Score of a (resampled) set of items; stats may be summed over axis 0 already."""
    if metric == "acc":
        return stats[:, 0].mean()
    tot = stats.sum(0)
    if metric == "bits_per_byte":
        return -tot[0] / (math.log(2) * tot[1])
    return CHRF_METRIC._compute_score_from_stats(tot.tolist()).score  # chrf


def bootstrap(stats, metric, idx):
    return np.array([score(stats[i], metric) for i in idx])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="results/lm_eval/<name> folders")
    p.add_argument("--baseline", help="run name to compare against (paired bootstrap)")
    p.add_argument("--n", type=int, default=1000, help="bootstrap resamples")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/scores")
    args = p.parse_args()

    runs = {Path(r).name: Path(r) for r in args.runs}
    if args.baseline and args.baseline not in runs:
        p.error(f"--baseline {args.baseline} is not one of the runs: {list(runs)}")

    rows = []
    for task, (files, metric, higher) in TASKS.items():
        stats = {name: load_items(d, files, metric) for name, d in runs.items()}
        stats = {k: v for k, v in stats.items() if v is not None}
        if not stats:
            continue
        n = len(next(iter(stats.values())))
        assert all(len(v) == n for v in stats.values()), f"{task}: runs have different item counts"
        # same resampled items for every model -> paired comparisons are valid
        idx = np.random.default_rng(args.seed).integers(0, n, size=(args.n, n))
        boots = {name: bootstrap(s, metric, idx) for name, s in stats.items()}
        for name, s in stats.items():
            lo, hi = np.percentile(boots[name], [2.5, 97.5])
            row = {"run": name, "task": task, "metric": metric, "higher_is_better": higher,
                   "n": n, "value": score(s, metric), "ci_low": lo, "ci_high": hi}
            if args.baseline and args.baseline in stats and name != args.baseline:
                d = boots[name] - boots[args.baseline]
                row["diff_vs_baseline"] = row["value"] - score(stats[args.baseline], metric)
                row["diff_ci_low"], row["diff_ci_high"] = np.percentile(d, [2.5, 97.5])
                row["significant"] = not (row["diff_ci_low"] <= 0 <= row["diff_ci_high"])
            rows.append(row)
        print(f"{task}: {n} items, {len(stats)} run(s)")

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out + ".csv", index=False)
    view = df.assign(ci=df.apply(lambda r: f"[{r.ci_low:.3f}, {r.ci_high:.3f}]", axis=1))
    cols = ["run", "task", "metric", "n", "value", "ci"]
    if "diff_vs_baseline" in df:
        cols += ["diff_vs_baseline", "diff_ci_low", "diff_ci_high", "significant"]
    md = view[cols].round(4).to_markdown(index=False)
    with open(args.out + ".md", "w", encoding="utf-8") as f:
        f.write(md + "\n")
    print(md)
    with open("results/run_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"step": "bootstrap_ci", "runs": list(runs), "baseline": args.baseline,
                            "n_resamples": args.n, "seed": args.seed,
                            "date": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")


if __name__ == "__main__":
    main()
