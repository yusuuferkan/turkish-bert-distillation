| Model | Training | Params | Macro-F1 (%) | F1 offensive (%) | Δ vs alone (pp) | Gap closed | ECE (%) | Train time |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| BERT-base (teacher) | fine-tuned | 111 M | 81.3 ± 0.0 | 69.7 ± 0.1 | – | – | 5.8 ± 1.6 | 3.9 min |
| DistilBERT-tr | alone (CE) | 68 M | 79.0 ± 0.6 | 65.5 ± 1.3 | – | – | 6.1 ± 3.4 | 2.2 min |
| DistilBERT-tr | + logit KD | 68 M | 79.7 ± 0.4 | 66.8 ± 0.5 | 0.71 ± 0.96 | 23 % | 9.2 ± 0.2 | 2.9 min |
| DistilBERT-tr | + logit & hidden KD | 68 M | 79.3 ± 0.5 | 66.3 ± 0.7 | 0.36 ± 0.32 | 14 % | 8.3 ± 0.2 | 4.9 min |
| BERT, 4 layers | alone (CE) | 54 M | 78.4 ± 0.4 | 65.6 ± 0.5 | – | – | 10.1 ± 1.9 | 3.6 min |
| BERT, 4 layers | + logit KD | 54 M | 79.6 ± 0.1 | 67.0 ± 0.3 | 1.19 ± 0.34 | 40 % | 8.7 ± 1.1 | 5.4 min |
| BERT, 4 layers | + logit & hidden KD | 54 M | 79.4 ± 0.4 | 66.8 ± 0.7 | 1.00 ± 0.37 | 34 % | 9.4 ± 0.1 | 6.4 min |
| BiLSTM | alone (CE) | 12 M | 75.4 ± 1.0 | 59.4 ± 1.8 | – | – | 8.5 ± 3.1 | 3.5 min |
| BiLSTM | + logit KD | 12 M | 77.0 ± 0.3 | 62.0 ± 0.4 | 1.60 ± 0.70 | 26 % | 10.5 ± 0.3 | 5.8 min |

KD setting (chosen on validation): T = 4, α = 0.9. Mean ± std over seeds 0–2.

CPU: 13th Gen Intel(R) Core(TM) i9-13900K, 4 threads, one tweet at a time, real test tweets.

| Model | Precision | Size (MB) | p50 latency (ms) | p90 (ms) | Macro-F1 (%) |
|---|---|---:|---:|---:|---:|
| BERT-base (teacher) | fp32 | 422 | 19.3 | 32.7 | 81.3 |
| BERT-base (teacher) | int8 | 177 | 10.1 | 18.1 | 81.3 |
| DistilBERT-tr | fp32 | 260 | 9.8 | 16.7 | 79.2 |
| DistilBERT-tr | int8 | 137 | 5.2 | 9.5 | 79.1 |
| BERT, 4 layers | fp32 | 206 | 6.6 | 11.0 | 79.6 |
| BERT, 4 layers | int8 | 123 | 3.8 | 6.7 | 79.8 |
| BiLSTM | fp32 | 47 | 1.7 | 2.9 | 77.1 |
| BiLSTM | int8 | 39 | 1.8 | 3.7 | 76.9 |
