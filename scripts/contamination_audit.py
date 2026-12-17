"""Count exact 8-word benchmark overlaps in the local FineWeb-2 training corpus."""

import argparse
from array import array
from collections import Counter
import hashlib
from itertools import islice
import json
from pathlib import Path
import re
import sys
import unicodedata

N = 8
WORD = re.compile(r"[^\W_]+")
TASK_FIELDS = {
    "flores_bpb_hye": ("text",),
    "belebele_hye_Armn": ("flores_passage", "question", "mc_answer1", "mc_answer2", "mc_answer3", "mc_answer4"),
    "western_bpb_hyw": ("text",),
}


def words(text):
    return WORD.findall(unicodedata.normalize("NFC", text).casefold())


def evaluation_ngrams():
    baseline = Path("results/lm_eval/base")
    counts, sources = {}, {}
    for task, fields in TASK_FIELDS.items():
        path, = baseline.rglob(f"samples_{task}_*.jsonl")
        counts[task] = Counter()
        sources[task] = str(path)
        with path.open(encoding="utf-8") as docs:
            for line in docs:
                doc = json.loads(line)["doc"]
                for field in fields:
                    tokens = words(doc[field])
                    counts[task].update(tuple(tokens[i:i + N]) for i in range(len(tokens) - N + 1))
    return counts, sources


def token_sha256(ids):
    # Training reports hashed little-endian int64 token IDs.
    if sys.byteorder != "little":
        ids.byteswap()
    return hashlib.sha256(ids.tobytes()).hexdigest()


def recovery_boundary(corpus, size, method):
    from tokenizers import Tokenizer

    folder = Path("results/tokenizer") / f"gemma_plus_{size}"
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    config = json.loads((folder / "tokenizer_config.json").read_text())
    bos = tokenizer.token_to_id(config["bos_token"])
    eos = tokenizer.token_to_id(config["eos_token"])
    first, second = [
        json.loads(Path(f"results/stage{stage}/{size}-{method}.json").read_text())["settings"]
        for stage in (1, 2)
    ]
    offset = second["offset"]
    stop = offset + second["targets"]
    assert offset == first["targets"]
    ids = array("q", [bos])
    line_number = 0
    with corpus.open(encoding="utf-8") as source:
        while batch := list(islice(source, 256)):
            lines = [line.rstrip("\n") for line in batch]
            encodings = tokenizer.encode_batch(lines, add_special_tokens=False)
            for text, encoding in zip(lines, encodings):
                line_number += 1
                remaining = stop + 1 - len(ids)
                ids.extend(encoding.ids[:remaining])
                if len(ids) <= stop:
                    ids.append(eos)
                if len(ids) == stop + 1:
                    cutoff = len(text) if remaining > len(encoding.ids) else max(
                        end for _, end in encoding.offsets[:remaining]
                    )
                    if cutoff < len(text) and cutoff and text[cutoff - 1].isalnum() and text[cutoff].isalnum():
                        while cutoff and text[cutoff - 1].isalnum():
                            cutoff -= 1
                    break
            else:
                continue
            break
        else:
            raise ValueError(f"Corpus is too short for the {size} recovery stream")

    hashes = [token_sha256(ids[:offset + 1]), token_sha256(ids[offset:])]
    expected = [first["train_hash"], second["train_hash"]]
    return hashes, expected, stop, (line_number, cutoff)


def scan(corpus, candidates, boundaries):
    first_words = {gram[0] for gram in candidates}
    scopes = {"full_corpus": set(), **{name: set() for name in boundaries}}

    def matches(text):
        tokens = words(text)
        return {gram for i in range(len(tokens) - N + 1)
                if tokens[i] in first_words
                and (gram := tuple(tokens[i:i + N])) in candidates}

    digest = hashlib.sha256()
    with corpus.open("rb") as source:
        for line_number, raw in enumerate(source, 1):
            digest.update(raw)
            text = raw.decode("utf-8").rstrip("\n")
            found = matches(text)
            if found:
                scopes["full_corpus"].update(found)
                for name, (limit, cutoff) in boundaries.items():
                    if line_number < limit:
                        scopes[name].update(found)
                    elif line_number == limit:
                        scopes[name].update(matches(text[:cutoff]))
    return scopes, digest.hexdigest()


def summarize(counts, hits):
    total = len(counts)
    matched = set(counts) & hits
    occurrences = counts.total()
    matched_occurrences = sum(counts[gram] for gram in matched)
    return {
        "unique_total": total,
        "unique_overlap": len(matched),
        "unique_overlap_pct": 100 * len(matched) / total,
        "occurrences_total": occurrences,
        "occurrences_overlap": matched_occurrences,
        "occurrences_overlap_pct": 100 * matched_occurrences / occurrences,
    }


def write_report(output, report):
    output.mkdir(parents=True, exist_ok=True)
    (output / "overlap.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Training and evaluation overlap", "",
        "Exact 8-word windows are compared after Unicode NFC normalization and case folding. "
        "Punctuation separates words. Windows stay within a corpus paragraph or benchmark field. "
        "Belebele includes its passages, questions, and all four answer choices as separate fields. "
        "Unique percentages count each distinct evaluation window once. Occurrence percentages count repeats.", "",
        "The full corpus is the local FineWeb-2 training snapshot used for tokenizer development. "
        "Recovery rows appear only when both stages' token hashes match the training reports. "
        "Exact overlap detects verbatim reuse and gives no estimate of paraphrase overlap or Gemma pretraining exposure.", "",
        "| FineWeb-2 scope | Evaluation set | Unique matches | Unique overlap | Occurrence matches | Occurrence overlap |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for scope, tasks in report["results"].items():
        for task, row in tasks.items():
            lines.append(f"| {scope} | {task} | {row['unique_overlap']:,}/{row['unique_total']:,} | "
                         f"{row['unique_overlap_pct']:.4f}% | {row['occurrences_overlap']:,}/{row['occurrences_total']:,} | "
                         f"{row['occurrences_overlap_pct']:.4f}% |")
    for scope, check in report["recovery_checks"].items():
        lines.append(f"\n- {scope} token hashes {'matched' if check['verified'] else 'differed from'} the training reports.")
    (output / "overlap.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/fineweb2_hye/train.txt"))
    parser.add_argument("--out", type=Path, default=Path("results/contamination"))
    args = parser.parse_args()
    counts, sources = evaluation_ngrams()
    boundaries, checks = {}, {}
    for size, method in (("8k", "focus"), ("16k", "subword-average")):
        scope = f"{size} stage 1 + 2"
        actual, expected, targets, boundary = recovery_boundary(args.corpus, size, method)
        checks[scope] = {"verified": actual == expected, "targets": targets,
                         "actual_stage_hashes": actual, "recorded_stage_hashes": expected}
        if actual == expected:
            boundaries[scope] = boundary
        print(f"{scope} recovery stream match: {actual == expected}", flush=True)

    candidates = {gram for counter in counts.values() for gram in counter}
    matches, checksum = scan(args.corpus, candidates, boundaries)
    report = {
        "ngram_words": N, "corpus": str(args.corpus), "corpus_sha256": checksum,
        "corpus_bytes": args.corpus.stat().st_size, "evaluation_logs": sources,
        "recovery_checks": checks,
        "results": {scope: {task: summarize(counter, hits) for task, counter in counts.items()}
                    for scope, hits in matches.items()},
    }
    write_report(args.out, report)
    print(f"Wrote {args.out / 'overlap.md'}")


if __name__ == "__main__":
    main()
