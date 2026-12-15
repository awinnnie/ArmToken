"""Run one of the Colab training notebooks on a plain GPU server (e.g. the DGX), unchanged
except for the Colab-only parts:

  * %pip cells are skipped (use the server's venv)
  * Google Drive: /content/drive/MyDrive/ArmToken  ->  --drive folder (default ./drive)
  * the hidden token prompt reads HF_TOKEN from the environment
  * the PyArrow version check (a Colab install workaround) is skipped

Progress files are compatible with the Colab runs: copy a notebook's Drive folder
(e.g. ArmToken/16k-subword-average-recovery/ with progress.pt) into --drive and the run resumes.
The notebooks' own checks (data fingerprints, saved settings, reload) still apply.

  HF_TOKEN=... python scripts/run_notebook.py 16k_subword_average_recovery.ipynb --drive ~/armtoken-drive
"""
import argparse
import json
import os
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("notebook")
p.add_argument("--drive", default="drive", help="local folder standing in for Drive's ArmToken/")
args = p.parse_args()
if not os.environ.get("HF_TOKEN"):
    raise SystemExit("Set HF_TOKEN (a write token for the ArmToken repo).")
drive = Path(args.drive).expanduser().resolve()
drive.mkdir(parents=True, exist_ok=True)

PATCHES = [
    ("from google.colab import drive\n", ""),
    ('drive.mount("/content/drive")\n', ""),
    ("/content/drive/MyDrive/ArmToken", str(drive)),
    ("if not 21 <= int(pyarrow.__version__.split(\".\")[0]) < 24:", "if False:"),
]
nb = json.loads(Path(args.notebook).read_text(encoding="utf-8"))
scope = {"__name__": "__main__", "getpass": lambda prompt="": os.environ["HF_TOKEN"]}
for i, cell in enumerate(nb["cells"]):
    src = "".join(cell["source"])
    if cell["cell_type"] != "code" or src.lstrip().startswith("%"):
        continue
    for old, new in PATCHES:
        src = src.replace(old, new)
    src = src.replace("from getpass import getpass\n", "")   # keep the env-based getpass above
    print(f"\n===== cell {i} =====", flush=True)
    exec(compile(src, f"{args.notebook}[cell {i}]", "exec"), scope)
