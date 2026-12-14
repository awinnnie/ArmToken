"""Step 1a: download Armenian data.

Writes (all under data/, which is gitignored):
  data/fineweb2_hye/train.txt     ~1 GB of FineWeb-2 hye_Armn "train" split, one paragraph per line
                                  (used later for tokenizer training and recovery training)
  data/fineweb2_hye/heldout.txt   paragraphs from FineWeb-2's own "test" split (never trained on)
  data/flores/hye_Armn.devtest.txt, data/flores/eng_Latn.devtest.txt (+ dev)  one sentence per line

Usage:
  python scripts/download_data.py --train-mb 1000 --heldout-mb 5
  python scripts/download_data.py --train-only
"""
import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import urllib.request

from datasets import load_dataset

FINEWEB = "HuggingFaceFW/fineweb-2"
FLORES = "openlanguagedata/flores_plus"


def dump_fineweb(split: str, out: Path, max_mb: float) -> dict:
    out.parent.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(FINEWEB, name="hye_Armn", split=split, streaming=True)
    limit = int(max_mb * 1024 * 1024)
    written = docs = lines = 0
    with TemporaryDirectory(prefix=".download-", dir=out.parent) as directory:
        temporary_file = Path(directory) / out.name
        with temporary_file.open("w", encoding="utf-8") as f:
            for ex in ds:
                docs += 1
                for para in ex["text"].split("\n"):
                    para = para.strip()
                    if len(para) < 20:  # drop menu items, fragments
                        continue
                    f.write(para + "\n")
                    written += len(para.encode("utf-8")) + 1
                    lines += 1
                if written >= limit:
                    break
        if not written:
            raise ValueError(f"FineWeb-2 split {split!r} yielded no usable paragraphs.")
        temporary_file.replace(out)
    return {"split": split, "docs": docs, "lines": lines, "bytes": written}


def dump_flores(lang: str, split: str, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(FLORES, name=lang, split=split)
    path = out_dir / f"{lang}.{split}.txt"
    with path.open("w", encoding="utf-8") as f:
        for ex in ds:
            f.write(ex["text"].replace("\n", " ").strip() + "\n")
    return len(ds)


UD_WESTERN = ("https://raw.githubusercontent.com/UniversalDependencies/"
              "UD_Western_Armenian-ArmTDP/master/hyw_armtdp-ud-{split}.conllu")


def dump_western(out_dir: Path) -> dict:
    """Western Armenian evaluation text: sentence texts of the UD ArmTDP treebank (CC BY-SA 4.0)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in ["test", "dev"]:
        conllu = urllib.request.urlopen(UD_WESTERN.format(split=split)).read().decode("utf-8")
        texts = [l[len("# text = "):] for l in conllu.splitlines() if l.startswith("# text = ")]
        (out_dir / f"hyw.{split}.txt").write_text("\n".join(texts) + "\n", encoding="utf-8", newline="\n")
        counts[split] = len(texts)
    return counts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-mb", type=float, default=1000)
    p.add_argument("--heldout-mb", type=float, default=5)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--skip-train", action="store_true", help="only heldout + FLORES (fast)")
    mode.add_argument("--train-only", action="store_true", help="only FineWeb-2 training text")
    args = p.parse_args()

    log = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "fineweb": FINEWEB, "flores": FLORES}
    t0 = time.time()
    if not args.train_only:
        log["heldout"] = dump_fineweb("test", Path("data/fineweb2_hye/heldout.txt"), args.heldout_mb)
        print("heldout:", log["heldout"])
        for lang in ["hye_Armn", "eng_Latn"]:
            for split in ["dev", "devtest"]:
                n = dump_flores(lang, split, Path("data/flores"))
                print(f"flores {lang} {split}: {n} sentences")
        log["western"] = dump_western(Path("data/western"))
        print("western armenian:", log["western"])
    if not args.skip_train:
        log["train"] = dump_fineweb("train", Path("data/fineweb2_hye/train.txt"), args.train_mb)
        print("train:", log["train"])
    log["seconds"] = round(time.time() - t0)

    Path("results").mkdir(exist_ok=True)
    with open("results/run_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"step": "01_download", **log}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
