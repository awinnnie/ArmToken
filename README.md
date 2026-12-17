# ArmToken: Armenian tokenizer adaptation on a tiny budget

AUA NLP final project (Project J). We add 8,000 Armenian tokens to [Gemma-3-270M](https://huggingface.co/google/gemma-3-270m), compare four ways to initialize their embeddings (mean, subword-average, FOCUS, TokAlign), and recover the model with 20M tokens of Armenian text on a free Colab T4.

| Link | |
|---|---|
| Code | https://github.com/awinnnie/ArmToken |
| Trained models | https://huggingface.co/ArmToken/armtoken-8k-checkpoints (private, access on request) |
| Online demo (tokenizer comparison, runs in the browser) | https://huggingface.co/spaces/ArmToken/armenian-tokenizer-race |

## Main results

| | Base | Mean | Subword-average | FOCUS | TokAlign |
|---|---|---|---|---|---|
| Bits per byte, Armenian (lower is better) | 1.232 | 0.988 | **0.971** | 0.973 | 0.995 |
| Bits per byte, Western Armenian | 1.747 | 1.493 | **1.473** | 1.477 | 1.507 |
| Grammar, MultiBLiMP accuracy | 86.2% | **96.2%** | 96.1% | 95.6% | 94.4% |
| English→Armenian translation, chrF | 11.5 | 13.6 | **15.5** | 12.4 | 11.4 |
| Bits per byte, English | **1.329** | 1.425 | 1.426 | 1.418 | 1.438 |
| Armenian words per second (T4) | 9.4 | **19.8** | **19.8** | 19.4 | 19.4 |

The new tokens shorten Armenian text by 53%. Confidence intervals are in [results/scores.md](results/scores.md) and [results/speed/speed.md](results/speed/speed.md). There is no control run that trains on Armenian without new tokens, so the quality gains cannot be credited to the tokenizer alone.

## Install

Python 3.10 (we used 3.10.5). Package versions are pinned in `requirements.txt`.

```bash
git clone https://github.com/awinnnie/ArmToken.git
cd ArmToken
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
hf auth login                      # a Hugging Face token with read access
```

On Hugging Face, first accept the terms of [Gemma-3-270M](https://huggingface.co/google/gemma-3-270m) and [FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus). Step 1 also reads other gated tokenizers (Llama and Ayb).

## Run the demo

```bash
python demo/app.py                 # then open the address it prints
```

It runs on a laptop CPU: token counts side by side, text generation, and bits per byte for the base and adapted models. The token comparison works for everyone; the other two tabs need access to our trained models.

## Reproduce

Run everything from the repository root. Steps 1, 3, 4 and 5 run on a CPU.

**1. Data and tokenizer comparison**
```bash
python scripts/download_data.py
python scripts/make_flores_pairs.py
python scripts/fertility.py --data data/fineweb2_hye/heldout.txt data/flores/hye_Armn.devtest.txt data/flores/eng_Latn.devtest.txt data/western/hyw.test.txt
python scripts/plot_fertility.py
```

**2. Evaluate the base model** (GPU; use `BATCH=4` or `8` on a T4)
```bash
BATCH=8 bash scripts/run_eval.sh google/gemma-3-270m base --english
```

**3. Train the Armenian tokenizer**
```bash
python scripts/train_tokenizer.py
```

**4. Add the new tokens to Gemma**
```bash
python scripts/graft.py
```

**5. Initialize the new embeddings** (written to `checkpoints/`)
```bash
python scripts/init_embeddings.py --method mean
python scripts/init_embeddings.py --method subword-average
python scripts/init_embeddings.py --method focus
python scripts/init_embeddings.py --method tokalign
```

**6–7. Recovery training** (Colab T4, about 2 hours per stage). Open the notebooks in Colab and choose Run all. They save progress to Google Drive and resume after a disconnect. Their last part uploads the model to our Hugging Face repo, which needs write access to it.

| Method | Stage 1: new embeddings only | Stage 2: LoRA | Evaluation |
|---|---|---|---|
| Mean | [recovery](notebooks/training/mean_recovery.ipynb) | [LoRA](notebooks/training/mean_lora.ipynb) | [evaluate](notebooks/evaluation/eval_mean_lora.ipynb) |
| Subword-average | [recovery](notebooks/training/subword_average_recovery.ipynb) | [LoRA](notebooks/training/subword_average_lora.ipynb) | [evaluate](notebooks/evaluation/eval_subword_average_lora.ipynb) |
| FOCUS | [recovery](notebooks/training/focus_recovery.ipynb) | [LoRA](notebooks/training/focus_lora.ipynb) | [evaluate](notebooks/evaluation/eval_focus_lora.ipynb) |
| TokAlign | [recovery](notebooks/training/tokalign_recovery.ipynb) | [LoRA](notebooks/training/tokalign_lora.ipynb) | [evaluate](notebooks/evaluation/eval_tokalign_lora.ipynb) |
| Subword-average, 16k tokens (extra) | [recovery](notebooks/training/16k_subword_average_recovery.ipynb) | [LoRA](notebooks/training/16k_subword_average_lora.ipynb) | not evaluated |

**9. Evaluate the adapted models.** With access to our model repo you don't need to train. Use the notebooks above together with [eval_chrf_fix.ipynb](notebooks/evaluation/eval_chrf_fix.ipynb), which holds the final translation scores, or run on any GPU:
```bash
hf download ArmToken/armtoken-8k-checkpoints --revision 1ef3aae07e54d7b10fd3e0664a17d7d13540aaac --include "8k-subword-average-lora/*" --local-dir checkpoints/trained
BATCH=8 GEN_KWARGS=eos_token_id=1 bash scripts/run_eval.sh checkpoints/trained/8k-subword-average-lora 8k-subword-average-lora --english
```

Confidence intervals and error analysis, from the saved per-sample outputs (no GPU needed):
```bash
python scripts/bootstrap_ci.py results/lm_eval/base results/lm_eval/8k-mean-lora results/lm_eval/8k-subword-average-lora results/lm_eval/8k-focus-lora results/lm_eval/8k-tokalign-lora --baseline base
python scripts/error_analysis.py
```

Loss curves of the two training stages, from the saved training logs:
```bash
python scripts/plot_losses.py
```

**10. Speed benchmark:** [speed_benchmark.ipynb](notebooks/evaluation/speed_benchmark.ipynb) on a Colab T4.

## Folders

- [src/armtok/](src/armtok): adding tokens and initializing embeddings
- [scripts/](scripts): one entry point per step
- [tasks/](tasks): custom lm-eval tasks (bits per byte and translation on FLORES+, bits per byte on Western Armenian)
- [notebooks/](notebooks): training and evaluation on Colab
- [results/](results): scores, plots, per-sample outputs, and `run_log.jsonl` with the date, hardware and time of the runs
- [demo/](demo): local app and the online demo page
- [presentation/](presentation): slides and script

## License note

Gemma is provided under and subject to the Gemma Terms of Use found at [ai.google.dev/gemma/terms](https://ai.google.dev/gemma/terms). Our models are modified versions of Gemma-3-270M.
