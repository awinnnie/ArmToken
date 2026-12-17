# Training and evaluation overlap

Exact 8-word windows are compared after Unicode NFC normalization and case folding. Punctuation separates words. Windows stay within a corpus paragraph or benchmark field. Belebele includes its passages, questions, and all four answer choices as separate fields. Unique percentages count each distinct evaluation window once. Occurrence percentages count repeats.

The full corpus is the local FineWeb-2 training snapshot used for tokenizer development. Recovery rows appear only when both stages' token hashes match the training reports. Exact overlap detects verbatim reuse and gives no estimate of paraphrase overlap or Gemma pretraining exposure.

| FineWeb-2 scope | Evaluation set | Unique matches | Unique overlap | Occurrence matches | Occurrence overlap |
| --- | --- | ---: | ---: | ---: | ---: |
| full_corpus | flores_bpb_hye | 1/12,476 | 0.0080% | 1/12,486 | 0.0080% |
| full_corpus | belebele_hye_Armn | 1/35,189 | 0.0028% | 2/61,771 | 0.0032% |
| full_corpus | western_bpb_hyw | 19/6,788 | 0.2799% | 19/6,788 | 0.2799% |
| 8k stage 1 + 2 | flores_bpb_hye | 0/12,476 | 0.0000% | 0/12,486 | 0.0000% |
| 8k stage 1 + 2 | belebele_hye_Armn | 0/35,189 | 0.0000% | 0/61,771 | 0.0000% |
| 8k stage 1 + 2 | western_bpb_hyw | 0/6,788 | 0.0000% | 0/6,788 | 0.0000% |
| 16k stage 1 + 2 | flores_bpb_hye | 0/12,476 | 0.0000% | 0/12,486 | 0.0000% |
| 16k stage 1 + 2 | belebele_hye_Armn | 0/35,189 | 0.0000% | 0/61,771 | 0.0000% |
| 16k stage 1 + 2 | western_bpb_hyw | 0/6,788 | 0.0000% | 0/6,788 | 0.0000% |

- 8k stage 1 + 2 token hashes matched the training reports.

- 16k stage 1 + 2 token hashes matched the training reports.
