# Module 2 Training, Evaluation & Sampling Report

- **Runtime:** Python `3.11.15`, PyTorch `2.2.2`, `cpu` (`x86_64`, `.venv-train/`)
- **Licence:** Project-original datasets (zero third-party text copied)
- **Cleaning:** ASCII control-char removal, whitespace normalization, empty-row removal, label allowlist validation, case-insensitive deduplication, train-only tokenizer fitting
- **Checkpoints:** stored locally under gitignored `checkpoints/mod2_{classifier,qgen,seq2seq}/`
- **Full JSON:** [mod2_training_report.json](mod2_training_report.json)

## 1. Encoder-Only Concept Classifier (`train_classifier.py`)
- **Dataset:** `services/mod2_transformers/datasets/classifier_dataset.jsonl` — **120 rows** (6 balanced classes x 20), `sha256: a5dc1aded3dc...`
- **Stratified Split (`seed=42`, `overlap_count=0`):** 84 train / 18 val / 18 test
- **Best Epoch:** `8` (`val_loss=1.7124`)
- **Held-out Test (`n=18`):** `test_loss=1.8275`, **`accuracy=0.3333`** (2x random chance `0.1667`), **`macro_f1=0.2457`**

## 2. Decoder-Only Question Generator (`train_decoder_qgen.py`)
- **Dataset:** `services/mod2_transformers/datasets/qgen_dataset.jsonl` — **48 rows**, `sha256: 02e00eb971bc...`
- **Split (`seed=42`):** 34 train / 7 val / 7 test (`vocab_size=263`)
- **Best Epoch:** `12` -> **`test_loss=4.4044`**, **`test_ppl=81.8079`**, **`question_validity_rate=0.6667`**, **`distinct_1=0.9000`**

### Multi-Token Decoder Sampling Tests (`temperature`, `top_k`, `top_p`)
| Temp | `top_k` | `top_p` | Ends with `?` | Generated Output |
| ---: | ---: | ---: | :---: | :--- |
| `0.3` | `3` | `0.85` | No | `how does increasing k in k-nearest neighbors` |
| `0.8` | `10` | `0.9` | Yes | `how does adamw and values into evaluation?` |
| `1.2` | `0` | `0.95` | Yes | `l2 topic: stratified l1 small stopping dynamically bias attention -> use test too k-fold use gradients?` |

## 3. Encoder-Decoder Topic Summariser (`train_seq2seq_summary.py`)
- **Dataset:** `services/mod2_transformers/datasets/summary_dataset.jsonl` — **30 rows**, `sha256: 98b03ede94c8...`
- **Split (`seed=42`):** 18 train / 6 val / 6 test (`vocab_size=369`)
- **Best Epoch:** `1` -> **`test_loss=6.4202`**, **`test_ppl=614.0954`**, **`test_mean_token_f1=0.0165`**

## Honest Interpretation
Expanding the classifier dataset from 30 to 120 rows lifted test accuracy from `0.1667` to **`0.3333`** (`macro_f1: 0.0476 -> 0.2457`). The decoder question generator reached **`test_ppl=81.81`**, `question_validity_rate=0.6667`, and `distinct_1=0.90`, with clear diversity progression across `temperature`/`top_k`/`top_p`. The from-scratch encoder-decoder summariser still needs a much larger corpus (or pretrained T5 backbone) for fluent summaries.
