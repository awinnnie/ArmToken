"""Step 2 prep: pair FLORES+ English and Armenian lines into JSONL for the chrF task.

Reads  data/flores/{eng_Latn,hye_Armn}.{dev,devtest}.txt   (from download_data.py)
Writes data/flores/en_hy.{dev,devtest}.jsonl               ({"en": ..., "hy": ...} per line)
"""
import json
from pathlib import Path

D = Path("data/flores")
for split in ["dev", "devtest"]:
    en = (D / f"eng_Latn.{split}.txt").read_text(encoding="utf-8").splitlines()
    hy = (D / f"hye_Armn.{split}.txt").read_text(encoding="utf-8").splitlines()
    assert len(en) == len(hy), f"{split}: {len(en)} English vs {len(hy)} Armenian lines"
    with open(D / f"en_hy.{split}.jsonl", "w", encoding="utf-8") as f:
        for e, h in zip(en, hy):
            f.write(json.dumps({"en": e, "hy": h}, ensure_ascii=False) + "\n")
    print(f"{split}: {len(en)} pairs")
