# Module 2 Offline Training & Sampling Report (Seed Corpus)

- **Runtime:** Python `3.11.15`, PyTorch `2.2.2`, `cpu` (`x86_64`), `.venv-train/` (gitignored)
- **Checkpoints:** saved locally under gitignored `checkpoints/mod2_{classifier,baseline,seq2seq}/` (never committed)
- **Raw metrics:** [mod2_training_report.json](mod2_training_report.json)

## 1. Encoder-Only Concept Classifier (`train_classifier.py`)
- **Dataset:** `builtin_seed_ml_concepts_v1` (30 rows, 6 classes, `sha256: dc548c0596c5...3767f`)
- **Split (`seed=42`, `overlap_count=0`):** 18 train / 6 val / 6 test
- **Loss & Validation Curve:**
  - Epoch 1 *(best checkpoint)*: `train_loss=1.8634`, `val_loss=1.7905`, `val_accuracy=0.3333`, `val_macro_f1=0.1944`
  - Epoch 5: `train_loss=1.6298`, `val_loss=1.8081`, `val_accuracy=0.3333`, `val_macro_f1=0.2333`
  - Epoch 10: `train_loss=1.5347`, `val_loss=1.8129`, `val_accuracy=0.3333`, `val_macro_f1=0.2222`
- **Held-out Test (`n=6`, best epoch 1):** `test_loss=1.8007`, `accuracy=0.1667`, `macro_f1=0.0476` *(collapsed to majority/single class `overfitting_regularization`)*

## 2. Decoder-Only Causal LM Baseline (`train_baseline.py`)
- **Dataset:** 10 Q/A pairs (`8 train / 2 val`, `vocab_size=159`)
- **Loss & Perplexity:**
  - Epoch 1: `train_loss=5.1980` (`ppl=180.91`), `val_loss=5.1595` (`ppl=174.08`)
  - Epoch 3: `train_loss=5.1049` (`ppl=164.83`), `val_loss=5.1366` (`ppl=170.13`)
  - Epoch 5: `train_loss=5.0433` (`ppl=154.98`), `val_loss=5.1304` (`ppl=169.09`)

### Decoder Sampling Ablation (from trained checkpoint logits)
Prompt: `"Q: What causes overfitting?"` (`seed=42`)

| Temperature | `top_k` | `top_p` | Active Tokens | Entropy (nats) | Sampled Token |
| ---: | ---: | ---: | ---: | ---: | :--- |
| `0.3` | `3` | `0.90` | `3` | `1.0781` | `token` |
| `0.8` | `5` | `0.90` | `5` | `1.6029` | `token` |
| `1.4` | `0` | `0.95` | `143` | `4.9091` | `order` |

## 3. Encoder-Decoder Topic Summariser (`train_seq2seq_summary.py`)
- **Dataset:** 6 pairs (`4 train / 2 val`, `vocab_size=111`)
- **Loss & Perplexity:**
  - Epoch 1: `train_loss=4.8679`, `val_loss=5.5916` (`ppl=268.17`)
  - Epoch 4: `train_loss=4.1606`, `val_loss=5.7646` (`ppl=318.80`)
  - Epoch 8: `train_loss=3.7633`, `val_loss=5.7643` (`ppl=318.72`)

## Key Finding & Next Step
All three PyTorch Transformer families trained and produced valid checkpoints offline with zero runtime errors. As expected on tiny built-in seed corpora (18 / 8 / 4 training examples), the encoder-only classifier and encoder-decoder summariser overfit after epoch 1, while the causal LM dropped smoothly on both train and val loss. **To reach strong accuracy/F1 and coherent generation, pass expanded curated JSONL datasets via `--data` (target 1,500–3,000+ examples) in Review 2/3.**
