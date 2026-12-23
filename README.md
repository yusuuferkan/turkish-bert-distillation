# turkish-bert-distillation

**How much of a Turkish BERT can you keep in a smaller model? Knowledge distillation for offensive-language
detection, measured across three students, three seeds each, and down to INT8 latency on a CPU.**

[![CI](https://github.com/yusuuferkan/turkish-bert-distillation/actions/workflows/ci.yml/badge.svg)](https://github.com/yusuuferkan/turkish-bert-distillation/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Transformers](https://img.shields.io/badge/🤗-Transformers-ffcc00)
![License](https://img.shields.io/badge/license-MIT-green)

A content-moderation model has to be both accurate and cheap: it runs on every message. This project starts
from a fine-tuned Turkish BERT-base and asks how much of its accuracy survives in smaller students. It also
asks how much of that survival is due to the distillation loss rather than to the student's own pre-training.

## Results

![Macro-F1 per student and recipe](results/figures/students.png)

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

Mean ± sample std over three seeds. Δ is paired by seed; "gap closed" is the share of the distance to the teacher.

- **A 4-layer BERT keeps most of the teacher.** With half the parameters it scores 79.6 % against 81.3 %.
- **Distillation helps the students that start weakest.** Logit KD adds 1.2 points to the 4-layer BERT and 1.6 to
  the BiLSTM, and every seed improves.
- **For DistilBERT the gain is not established.** The mean is +0.7 points, but one of three seeds got worse
  (−0.4, +1.2, +1.3). It was already distilled during pre-training, which may leave less to gain.
- **Matching hidden states did not pay off.** It is no better than plain logit KD on either BERT student, and it
  makes training slower.
- **No calibration benefit.** With KD, ECE stays between 8 % and 11 %, no better than the teacher's 5.8 %. At T = 4
  and α = 0.9 the students mostly learn softened targets, and nothing here re-tunes the temperature afterwards.

### On a CPU

![CPU latency](results/figures/cpu_latency.png)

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

One seed-0 model per student, using the recipe with the best mean *validation* score. Intel i9-13900K, 4 threads
pinned to performance cores, on a machine with other jobs running.

- **The 4-layer BERT in INT8 is 5× faster than the fp32 teacher** (3.8 ms against 19.3 ms) and 1.5 points behind it.
- **INT8 roughly halves BERT latency** and leaves the BiLSTM unchanged.
- **INT8 is not always free.** The table's DistilBERT loses 0.1 points, but the two other DistilBERT checkpoints
  (trained alone, and with hidden KD) lose about 1.6. Always re-score the quantised model.
- **Score INT8 models the way you will serve them.** PyTorch's dynamic quantisation picks its activation range per
  forward pass. The hidden-KD DistilBERT scored 75.4 % in batches of 256, but 78.1 % one tweet at a time.

### What this does not show

- Three seeds is few. Differences below about one point should not be read as a ranking.
- T and α were tuned (lightly) for KD; the students trained alone used fixed default settings. The six sweep
  settings differ by only 0.2 points on validation, so the choice hardly matters here.
- One dataset and one task, with tweets from a single shared task.

## Setup

**Data.** [OffensEval 2020, Turkish](https://aclanthology.org/2020.lrec-1.758/) (Çöltekin, 2020):
- 31,756 training tweets and 3,528 test tweets, labelled offensive or not; about 19 % (train) and 20 % (test) are offensive.
- The official test split is used only for the final numbers.
- 10 % of the training tweets (stratified, fixed seed) are held out for every model-selection decision:
  checkpoint, teacher seed, temperature and α.
- The loader downloads the Hugging Face parquet export. No dataset is stored in this repo, and no tweets are
  quoted here.

**Teacher.** [`dbmdz/bert-base-turkish-cased`](https://huggingface.co/dbmdz/bert-base-turkish-cased), 111 M
parameters.
- Fine-tuned with three seeds; the one with the best validation macro-F1 teaches every student.
- At distillation time it runs frozen in fp16.

**Students.**

| Student | Params | How it starts |
|---|---:|---|
| DistilBERT-tr | 68 M | [`dbmdz/distilbert-base-turkish-cased`](https://huggingface.co/dbmdz/distilbert-base-turkish-cased): 6 layers, already pre-distilled on general text |
| BERT, 4 layers | 54 M | Every third layer (3, 6, 9, 12) copied from the *pre-trained* (not fine-tuned) teacher |
| BiLSTM | 12 M | 2-layer BiLSTM (256 units) on the teacher's WordPiece tokens, embeddings learned from scratch, max + mean pooling |

**Training recipes**, compared on every student:
- **alone (CE):** cross-entropy on the gold labels.
- **+ logit KD** ([Hinton et al., 2015](https://arxiv.org/abs/1503.02531)): (1 − α)·CE + α·T²·KL(teacher_T ‖ student_T).
- **+ logit & hidden KD:** the above, plus the MSE between each student layer and its mapped teacher layer, on
  real tokens only. This is the intermediate-layer term of
  [TinyBERT](https://arxiv.org/abs/1909.10351) and [Patient KD](https://arxiv.org/abs/1908.09355).
  - The embedding outputs are matched too. DistilBERT layer *i* is matched to teacher layer 2*i*, and the 4-layer
    BERT to the layers it was copied from.
  - The BiLSTM has no matching hidden space, so it gets logit KD only.

T and α are chosen once, on validation, with the 4-layer student (T ∈ {1, 2, 4} × α ∈ {0.5, 0.9}), and then
used for all students.

**Training.**
- Optimiser: AdamW with weight decay 0.01, 10 % linear warm-up, then linear decay.
- Mixed precision (fp16 autocast), gradient clipping at 1.0, batch 32, max 128 tokens.
- Learning rate and epochs:

  | Model | Learning rate | Epochs |
  |---|---:|---:|
  | Teacher | 2e-5 | 3 |
  | DistilBERT | 5e-5 | 4 |
  | 4-layer BERT | 5e-5 | 5 |
  | BiLSTM | 1e-3 | 8 |

- Validation runs every half epoch; the best checkpoint by validation macro-F1 is kept.
- Every configuration runs with seeds 0, 1 and 2. Tables report the mean ± sample std. Differences against
  "alone" are paired by seed.
- Hardware: one RTX 4090, shared with other jobs, so training times are indicative.

**Metrics.**
- Macro-F1, the official OffensEval metric, plus F1 on the offensive class and accuracy.
- Expected calibration error (ECE, 15 bins), because distillation is often said to improve calibration.
- *Gap closed* = (student with KD − student alone) / (teacher − student alone).

**CPU inference.**
- Latency is measured one tweet at a time on 500 real test tweets, with 4 threads. The models take turns on every
  tweet, so background load affects all of them alike.
- Each model is measured in fp32 and after PyTorch dynamic INT8 quantisation (Linear and LSTM layers), and scored
  in both forms on the full test set, one tweet at a time.

## Reproduce

```bash
pip install -e ".[dev,figures]"
python scripts/run_all.py      # teacher x3, T/alpha sweep, 24 student runs; resumable; ~2.5 h on one RTX 4090
taskset -c 0,2,4,6 python scripts/cpu_bench.py   # fp32 vs int8; pin to your fast cores
python scripts/report.py       # results/table.md, results/metrics.json, results/figures/
pytest -q
```

One run: `python -m tbkd.train --model bert4 --mode kd_hidden --teacher runs/teacher_s0/model --seed 0 --out runs/x`.

## Layout

| Path | What it holds |
|---|---|
| `tbkd/data.py` | Dataset download, stratified validation split, tokenisation, padding-trimmed batches |
| `tbkd/models.py` | Teacher and student constructors, layer maps |
| `tbkd/distill.py` | CE, logit-KD and hidden-state losses |
| `tbkd/train.py` | One training run: mixed precision, half-epoch validation, best-checkpoint test scoring |
| `tbkd/metrics.py` | Macro-F1, per-class F1, ECE |
| `scripts/` | Full experiment, CPU benchmark, report and figures |
| `results/` | All numbers behind this README (per-seed in `metrics.json`) |

## License

MIT for the code. The dataset and the pre-trained models keep their own licences; see their pages linked
above.
