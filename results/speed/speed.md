Tesla T4, float32, batch 1, 50 sentences, 3 rounds, 2026-12-16 19:38:54

**Same text (every model writes the same words)**

| Model | Words/s [95% CI] | Speed-up vs first model [95% CI] | Tokens/s | Tokens/word | ms per text | Peak GPU memory (MiB) |
|---|---|---|---|---|---|---|
| base | 9.4 [8.9, 9.8] | 1.00x [1.00, 1.00] | 37.9 | 4.04 | 1175 | 1042 |
| 8k-mean-lora | 19.8 [18.3, 21.1] | 2.11x [1.99, 2.22] | 38.0 | 1.92 | 558 | 1058 |
| 8k-subword-average-lora | 19.8 [18.5, 21.1] | 2.11x [2.01, 2.22] | 38.1 | 1.92 | 556 | 1058 |
| 8k-focus-lora | 19.4 [18.0, 20.7] | 2.07x [1.96, 2.18] | 37.3 | 1.92 | 568 | 1058 |
| 8k-tokalign-lora | 19.4 [18.0, 20.7] | 2.07x [1.96, 2.18] | 37.3 | 1.92 | 568 | 1058 |

**Free continuation (greedy, fixed number of tokens)**

| Model | Words/s [95% CI] | Speed-up vs first model [95% CI] | Tokens/s | Tokens/word | ms per text | Peak GPU memory (MiB) |
|---|---|---|---|---|---|---|
| base | 8.8 [8.0, 9.7] | 1.00x [1.00, 1.00] | 38.2 | 4.32 | 1677 | 1042 |
| 8k-mean-lora | 20.2 [18.5, 22.0] | 2.29x [2.06, 2.55] | 38.4 | 1.89 | 1669 | 1058 |
| 8k-subword-average-lora | 19.4 [17.5, 21.4] | 2.20x [1.97, 2.47] | 38.3 | 1.97 | 1673 | 1058 |
| 8k-focus-lora | 18.6 [17.0, 20.2] | 2.11x [1.87, 2.36] | 37.7 | 2.03 | 1696 | 1058 |
| 8k-tokalign-lora | 18.6 [16.9, 20.3] | 2.11x [1.90, 2.35] | 37.6 | 2.02 | 1703 | 1058 |
