#!/usr/bin/env bash
# Steps 2 and 9: evaluate one model on every Armenian task (+ English tasks with --english).
# Run from the repo root (or any folder holding tasks/ and data/flores/).
#
#   bash scripts/run_eval.sh google/gemma-3-270m base
#   bash scripts/run_eval.sh google/gemma-3-270m base --english
#   LIMIT=3 bash scripts/run_eval.sh google/gemma-3-270m smoke      # quick test
#   BATCH=4 bash scripts/run_eval.sh ...                            # on a T4 (16 GB)
#   GEN_KWARGS=eos_token_id=1 bash scripts/run_eval.sh ...          # adapted models: stop translations at <eos>
#
# max_length=2048 + a fixed batch size: with batch_size auto, lm-eval probes memory at
# Gemma's full 32k context (fp32 x 262k vocab = tens of GB per sequence). Longest inputs
# (5-shot translation prompts, Belebele passages) are well under 2048 tokens.
#
# Results: results/lm_eval/<name>/  (scores JSON + per-sample outputs for bootstrap CIs)
set -euo pipefail
MODEL=${1:?model id or path}
NAME=${2:?run name, e.g. base}
TASKS="belebele_hye_Armn,include_base_44_armenian,multiblimp_hye,flores_bpb_hye,flores_chrf_en_hy,western_bpb_hyw"
if [[ "${3:-}" == "--english" ]]; then TASKS="$TASKS,belebele_eng_Latn,flores_bpb_eng"; fi
DEVICE=$(python -c "import torch; print('cuda:0' if torch.cuda.is_available() else 'cpu')")

[[ -f data/flores/en_hy.devtest.jsonl ]] || python scripts/make_flores_pairs.py

start=$(date +%s)
# float32: Gemma-3 overflows in fp16 (T4 has no bf16), and 270M fits easily in fp32.
lm_eval --model hf \
  --model_args "pretrained=$MODEL,dtype=float32,max_length=2048" \
  --include_path tasks \
  --tasks "$TASKS" \
  --device "$DEVICE" \
  --batch_size "${BATCH:-16}" \
  --output_path "results/lm_eval/$NAME" \
  --log_samples \
  --seed 1234 \
  ${GEN_KWARGS:+--gen_kwargs $GEN_KWARGS} \
  ${LIMIT:+--limit $LIMIT}
end=$(date +%s)

python - "$MODEL" "$NAME" "$DEVICE" "$TASKS" "$((end-start))" <<'PY'
import json, sys, time, platform, torch
model, name, device, tasks, secs = sys.argv[1:]
gpu = torch.cuda.get_device_name(0) if device.startswith("cuda") else platform.processor()
with open("results/run_log.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps({"step": "eval", "name": name, "model": model, "tasks": tasks,
                        "device": gpu, "seconds": int(secs),
                        "date": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
print(f"done in {int(secs)//60} min on {gpu}")
PY
