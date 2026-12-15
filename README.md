# ArmToken
AUA NLP Final Project J: Armenian tokenizer adaptation


## Notebooks

[Training](notebooks/training) contains the Colab notebooks for embedding recovery and LoRA. [Evaluation](notebooks/evaluation) contains the Colab notebooks that score the trained checkpoints.

| Method | Stage 1 · Embedding recovery | Stage 2 · LoRA | LoRA evaluation |
| --- | --- | --- | --- |
| Mean | [Recovery](notebooks/training/mean_recovery.ipynb) | [LoRA](notebooks/training/mean_lora.ipynb) | [Evaluate](notebooks/evaluation/eval_mean_lora.ipynb) |
| Subword Average | [Recovery](notebooks/training/subword_average_recovery.ipynb) | [LoRA](notebooks/training/subword_average_lora.ipynb) | [Evaluate](notebooks/evaluation/eval_subword_average_lora.ipynb) |
| FOCUS | [Recovery](notebooks/training/focus_recovery.ipynb) | [LoRA](notebooks/training/focus_lora.ipynb) | [Evaluate](notebooks/evaluation/eval_focus_lora.ipynb) |
| TokAlign | [Combined Stage 1 and Stage 2](notebooks/training/tokalign_recovery.ipynb) | [Standalone LoRA](notebooks/training/tokalign_lora.ipynb) | [Evaluate](notebooks/evaluation/eval_tokalign_lora.ipynb) |

## Repository folders

- [scripts/](scripts) has command-line entry points for data preparation, tokenizer training, evaluation, and confidence intervals.
- [src/armtok/](src/armtok) implements tokenizer grafting and embedding initialization.
- [tasks/](tasks) defines the custom evaluation tasks.
- [results/](results) stores training reports, tokenizer metrics, evaluation results, and figures.
