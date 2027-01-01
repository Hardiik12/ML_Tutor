"""Encoder-only Transformer classifier for ML concept classification (Module 2).

Features:
- Deterministic text cleaning, deduplication, and SHA-256 dataset fingerprinting.
- Stratified train/val/test splitting with logged split counts and zero-leakage check.
- Pure-Python classification metrics (accuracy, macro/per-class precision/recall/F1,
  confusion matrix) requiring zero external metric libraries.
- Bidirectional PyTorch encoder-only Transformer (`MLConceptEncoderClassifier`) with
  AdamW, cosine LR warmup, gradient clipping, train/val loss tracking, best-checkpoint
  selection, and final test evaluation.
- `--dry-run` mode validating config, cleaning, splits, and tokenizer without PyTorch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from services.mod2_transformers.train_baseline import (
    SimpleWhitespaceTokenizer,
    _lr_lambda,
    resolve_device,
)

DEFAULT_LABELS: tuple[str, ...] = (
    "overfitting_regularization",
    "bias_variance_tradeoff",
    "gradient_descent_learning_rate",
    "backpropagation_gradients",
    "class_imbalance_metrics",
    "transformers_attention",
)

# Small original seed dataset (30 labeled examples, 5 per class) for reproducible smoke runs.
# External/expanded JSONL datasets are kept outside Git (see docs/architecture.md).
_SEED_CLASSIFIED_EXAMPLES: tuple[tuple[str, str], ...] = (
    # overfitting_regularization
    ("Validation loss keeps rising while training accuracy reaches 99 percent.", "overfitting_regularization"),
    ("Should I add dropout and L2 weight decay when my model memorizes training data?", "overfitting_regularization"),
    ("Early stopping stopped training before validation error increased.", "overfitting_regularization"),
    ("Training for more epochs always improves test generalization.", "overfitting_regularization"),
    ("Data augmentation reduced the gap between training and validation loss.", "overfitting_regularization"),
    # bias_variance_tradeoff
    ("Both training error and validation error are high because the linear model is too simple.", "bias_variance_tradeoff"),
    ("Will adding stronger regularization fix an underfitting model?", "bias_variance_tradeoff"),
    ("Increasing polynomial degree lowered bias but raised prediction variance.", "bias_variance_tradeoff"),
    ("Low model capacity causes systematic underfitting across all folds.", "bias_variance_tradeoff"),
    ("Cross-validation helps balance high bias and high variance errors.", "bias_variance_tradeoff"),
    # gradient_descent_learning_rate
    ("My SGD training loss oscillates wildly and explodes to NaN after ten steps.", "gradient_descent_learning_rate"),
    ("Does a larger learning rate always converge faster during optimization?", "gradient_descent_learning_rate"),
    ("Cosine annealing smoothly lowered the AdamW step size after warmup.", "gradient_descent_learning_rate"),
    ("A tiny learning rate makes parameter updates stall near initialization.", "gradient_descent_learning_rate"),
    ("Overshooting the minimum suggests reducing the optimizer step size.", "gradient_descent_learning_rate"),
    # backpropagation_gradients
    ("Deep sigmoid layers suffer from vanishing gradients during the chain rule pass.", "backpropagation_gradients"),
    ("Does backpropagation update the weights directly or only compute gradients?", "backpropagation_gradients"),
    ("Residual skip connections improve gradient flow to earlier layers.", "backpropagation_gradients"),
    ("Gradient clipping prevented exploding gradients in the deep network.", "backpropagation_gradients"),
    ("Switching from sigmoid to ReLU or GELU reduced activation saturation.", "backpropagation_gradients"),
    # class_imbalance_metrics
    ("Only two percent of transactions are fraud, so 98 percent accuracy is misleading.", "class_imbalance_metrics"),
    ("Which metric matters more than accuracy for skewed binary classification?", "class_imbalance_metrics"),
    ("Use precision, recall, F1 score, and PR-AUC alongside the confusion matrix.", "class_imbalance_metrics"),
    ("Predicting the majority class every time gave high accuracy but zero recall.", "class_imbalance_metrics"),
    ("Tuning the decision threshold improved minority-class recall and F1.", "class_imbalance_metrics"),
    # transformers_attention
    ("Why do transformers need positional encoding if self-attention sees every token?", "transformers_attention"),
    ("Scaled dot-product attention divides query-key scores by sqrt of d_k.", "transformers_attention"),
    ("Self-attention alone is permutation-equivariant and ignores sequence order.", "transformers_attention"),
    ("Rotary embeddings RoPE inject relative token order into attention heads.", "transformers_attention"),
    ("Multi-head attention projects queries, keys, and values into parallel subspaces.", "transformers_attention"),
)

_WHITESPACE_RE = re.compile(r"\s+")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass(frozen=True)
class EncoderClassifierConfig:
    """Validated configuration for Module 2 encoder-only ML concept classifier."""

    model_name: str = "ml-tutor-encoder-concept-classifier"
    seed: int = 42
    labels: tuple[str, ...] = DEFAULT_LABELS
    vocab_max_size: int = 4096
    max_seq_len: int = 128
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 256
    dropout: float = 0.15
    pooling: str = "mean"
    batch_size: int = 8
    epochs: int = 10
    learning_rate: float = 5e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    grad_clip: float = 1.0
    train_split: float = 0.7
    val_split: float = 0.15
    test_split: float = 0.15
    device: str = "auto"
    output_dir: str = "checkpoints/mod2_classifier"

    def validate(self) -> None:
        if len(self.labels) < 2 or len(set(self.labels)) != len(self.labels):
            raise ValueError("labels must contain at least 2 unique class names.")
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads}).")
        if self.max_seq_len < 8:
            raise ValueError("max_seq_len must be >= 8.")
        if self.n_layers < 1:
            raise ValueError("n_layers must be >= 1.")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must be in [0.0, 1.0).")
        if self.pooling not in {"mean", "cls"}:
            raise ValueError("pooling must be one of: mean, cls.")
        if self.batch_size < 1 or self.epochs < 1:
            raise ValueError("batch_size and epochs must be >= 1.")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be > 0.")
        total_split = self.train_split + self.val_split + self.test_split
        if not math.isclose(total_split, 1.0, abs_tol=1e-6):
            raise ValueError(f"train_split + val_split + test_split must equal 1.0 (got {total_split}).")
        if self.train_split <= 0.0 or self.val_split <= 0.0 or self.test_split <= 0.0:
            raise ValueError("train_split, val_split, and test_split must all be > 0.")
        if self.device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("device must be one of: auto, cpu, cuda, mps.")


@dataclass(frozen=True)
class LabeledExample:
    text: str
    label: str


def load_classifier_config(config_path: str | Path) -> EncoderClassifierConfig:
    """Load and validate an encoder classifier JSON config."""
    raw: dict[str, Any] = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if "labels" in raw and isinstance(raw["labels"], list):
        raw["labels"] = tuple(str(lbl).strip() for lbl in raw["labels"])
    cfg = EncoderClassifierConfig(**raw)
    cfg.validate()
    return cfg


def clean_text(text: str) -> str:
    """Strip control characters and collapse excess whitespace."""
    cleaned = _CTRL_RE.sub(" ", text)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def load_labeled_examples(
    data_path: str | Path | None,
    allowed_labels: Sequence[str],
) -> tuple[list[LabeledExample], dict[str, Any]]:
    """Load, clean, deduplicate, and fingerprint labeled JSONL or seed examples."""
    allowed_set = set(allowed_labels)
    raw_pairs: list[tuple[str, str]] = []
    source_name = "builtin_seed_ml_concepts_v1"

    if data_path is None:
        raw_pairs = list(_SEED_CLASSIFIED_EXAMPLES)
    else:
        path = Path(data_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        source_name = str(path)
        for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "text" not in row or "label" not in row:
                raise ValueError(f"Line {line_no} in {path} must contain 'text' and 'label'.")
            raw_pairs.append((str(row["text"]), str(row["label"]).strip()))

    cleaned_examples: list[LabeledExample] = []
    seen_texts: set[str] = set()
    dropped_empty = 0
    dropped_duplicates = 0

    for raw_text, raw_label in raw_pairs:
        norm_text = clean_text(raw_text)
        if not norm_text:
            dropped_empty += 1
            continue
        if raw_label not in allowed_set:
            raise ValueError(f"Unknown label '{raw_label}'. Expected one of {sorted(allowed_set)}.")
        dedup_key = norm_text.lower()
        if dedup_key in seen_texts:
            dropped_duplicates += 1
            continue
        seen_texts.add(dedup_key)
        cleaned_examples.append(LabeledExample(text=norm_text, label=raw_label))

    if len(cleaned_examples) < 3:
        raise ValueError("Need at least 3 unique labeled examples for train/val/test splitting.")

    digest_payload = "\n".join(f"{ex.label}\t{ex.text}" for ex in cleaned_examples).encode("utf-8")
    dataset_meta: dict[str, Any] = {
        "source": source_name,
        "raw_rows": len(raw_pairs),
        "cleaned_rows": len(cleaned_examples),
        "dropped_empty": dropped_empty,
        "dropped_duplicates": dropped_duplicates,
        "sha256": hashlib.sha256(digest_payload).hexdigest(),
        "class_distribution": dict(sorted(Counter(ex.label for ex in cleaned_examples).items())),
    }
    return cleaned_examples, dataset_meta


def stratified_split_train_val_test(
    examples: Sequence[LabeledExample],
    *,
    train_split: float,
    val_split: float,
    test_split: float,
    seed: int,
) -> tuple[list[LabeledExample], list[LabeledExample], list[LabeledExample], dict[str, Any]]:
    """Deterministically split labeled examples per class into train/val/test."""
    rng = random.Random(seed)
    by_label: dict[str, list[LabeledExample]] = {}
    for ex in examples:
        by_label.setdefault(ex.label, []).append(ex)

    train_items: list[LabeledExample] = []
    val_items: list[LabeledExample] = []
    test_items: list[LabeledExample] = []

    for label in sorted(by_label):
        bucket = list(by_label[label])
        rng.shuffle(bucket)
        n = len(bucket)
        if n >= 3:
            n_val = max(1, int(round(n * val_split)))
            n_test = max(1, int(round(n * test_split)))
            while n - n_val - n_test < 1:
                if n_val >= n_test and n_val > 1:
                    n_val -= 1
                elif n_test > 1:
                    n_test -= 1
                else:
                    break
        elif n == 2:
            n_val, n_test = 1, 0
        else:
            n_val, n_test = 0, 0

        val_items.extend(bucket[:n_val])
        test_items.extend(bucket[n_val : n_val + n_test])
        train_items.extend(bucket[n_val + n_test :])

    rng.shuffle(train_items)
    rng.shuffle(val_items)
    rng.shuffle(test_items)

    # Explicit leakage check across normalized texts.
    train_keys = {e.text.lower() for e in train_items}
    val_keys = {e.text.lower() for e in val_items}
    test_keys = {e.text.lower() for e in test_items}
    overlap_count = len((train_keys & val_keys) | (train_keys & test_keys) | (val_keys & test_keys))
    if overlap_count != 0:
        raise RuntimeError(f"Detected {overlap_count} overlapping example(s) across splits.")

    split_log: dict[str, Any] = {
        "seed": seed,
        "ratios": {"train": train_split, "val": val_split, "test": test_split},
        "counts": {"train": len(train_items), "val": len(val_items), "test": len(test_items)},
        "overlap_count": overlap_count,
        "class_counts": {
            "train": dict(sorted(Counter(e.label for e in train_items).items())),
            "val": dict(sorted(Counter(e.label for e in val_items).items())),
            "test": dict(sorted(Counter(e.label for e in test_items).items())),
        },
    }
    return train_items, val_items, test_items, split_log


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: Sequence[str],
) -> dict[str, Any]:
    """Compute accuracy, per-class precision/recall/F1, macro-F1, and confusion matrix."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    num_classes = len(labels)
    matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for t, p in zip(y_true, y_pred):
        if not (0 <= t < num_classes and 0 <= p < num_classes):
            raise ValueError(f"Class index out of bounds for {num_classes} labels: true={t}, pred={p}.")
        matrix[t][p] += 1

    total = len(y_true)
    correct = sum(matrix[i][i] for i in range(num_classes))
    accuracy = correct / total if total > 0 else 0.0

    per_class: dict[str, dict[str, Any]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []

    for i, label in enumerate(labels):
        tp = matrix[i][i]
        fp = sum(matrix[r][i] for r in range(num_classes) if r != i)
        fn = sum(matrix[i][c] for c in range(num_classes) if c != i)
        support = sum(matrix[i])

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        if support > 0:
            precisions.append(precision)
            recalls.append(recall)
            f1s.append(f1)

    return {
        "samples": total,
        "accuracy": round(accuracy, 4),
        "macro_precision": round(sum(precisions) / len(precisions), 4) if precisions else 0.0,
        "macro_recall": round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
        "macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def _build_encoded_batches(
    encoded_pairs: Sequence[tuple[list[int], int]],
    batch_size: int,
) -> list[tuple[list[list[int]], list[int]]]:
    batches: list[tuple[list[list[int]], list[int]]] = []
    for i in range(0, len(encoded_pairs), batch_size):
        chunk = encoded_pairs[i : i + batch_size]
        batches.append(([x for x, _ in chunk], [y for _, y in chunk]))
    return batches


def build_encoder_classifier(
    vocab_size: int,
    cfg: EncoderClassifierConfig,
    torch_mod: Any,
) -> Any:
    """Build a bidirectional encoder-only PyTorch Transformer classifier."""
    nn = torch_mod.nn

    class MLConceptEncoderClassifier(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.token_emb = nn.Embedding(vocab_size, cfg.d_model, padding_idx=0)
            self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
            self.emb_drop = nn.Dropout(cfg.dropout)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=cfg.d_model,
                nhead=cfg.n_heads,
                dim_feedforward=cfg.d_ff,
                dropout=cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=cfg.n_layers)
            self.norm = nn.LayerNorm(cfg.d_model)
            self.head_drop = nn.Dropout(cfg.dropout)
            self.classifier = nn.Linear(cfg.d_model, len(cfg.labels))

        def forward(self, input_ids: Any) -> Any:
            _, seq_len = input_ids.shape
            positions = torch_mod.arange(seq_len, device=input_ids.device).unsqueeze(0)
            x = self.emb_drop(self.token_emb(input_ids) + self.pos_emb(positions))
            padding_mask = input_ids.eq(0)
            hidden = self.encoder(x, src_key_padding_mask=padding_mask)
            hidden = self.norm(hidden)

            if cfg.pooling == "cls":
                pooled = hidden[:, 0, :]
            else:
                valid_mask = (~padding_mask).unsqueeze(-1).type_as(hidden)
                denom = valid_mask.sum(dim=1).clamp(min=1.0)
                pooled = (hidden * valid_mask).sum(dim=1) / denom

            return self.classifier(self.head_drop(pooled))

    return MLConceptEncoderClassifier()


def _evaluate_split(
    model: Any,
    batches: Sequence[tuple[list[list[int]], list[int]]],
    criterion: Any,
    labels: Sequence[str],
    device: str,
    torch_mod: Any,
) -> tuple[float, dict[str, Any]]:
    model.eval()
    loss_sum = 0.0
    total_samples = 0
    y_true: list[int] = []
    y_pred: list[int] = []

    with torch_mod.no_grad():
        for x_batch, y_batch in batches:
            inputs = torch_mod.tensor(x_batch, dtype=torch_mod.long, device=device)
            targets = torch_mod.tensor(y_batch, dtype=torch_mod.long, device=device)
            logits = model(inputs)
            loss = criterion(logits, targets)
            batch_n = len(y_batch)
            loss_sum += float(loss.item()) * batch_n
            total_samples += batch_n
            preds = logits.argmax(dim=-1).tolist()
            y_true.extend(y_batch)
            y_pred.extend(preds)

    avg_loss = loss_sum / max(1, total_samples)
    metrics = compute_classification_metrics(y_true, y_pred, labels)
    return avg_loss, metrics


def train_classifier(
    cfg: EncoderClassifierConfig,
    *,
    data_path: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Validate splits/metrics pipeline and optionally train with PyTorch."""
    cfg.validate()
    label_to_id = {label: idx for idx, label in enumerate(cfg.labels)}
    examples, dataset_meta = load_labeled_examples(data_path, cfg.labels)
    train_items, val_items, test_items, split_log = stratified_split_train_val_test(
        examples,
        train_split=cfg.train_split,
        val_split=cfg.val_split,
        test_split=cfg.test_split,
        seed=cfg.seed,
    )

    tokenizer = SimpleWhitespaceTokenizer.fit(
        [item.text for item in train_items],
        max_size=cfg.vocab_max_size,
    )
    train_encoded = [(tokenizer.encode(e.text, cfg.max_seq_len), label_to_id[e.label]) for e in train_items]
    val_encoded = [(tokenizer.encode(e.text, cfg.max_seq_len), label_to_id[e.label]) for e in val_items]
    test_encoded = [(tokenizer.encode(e.text, cfg.max_seq_len), label_to_id[e.label]) for e in test_items]

    summary: dict[str, Any] = {
        "model_name": cfg.model_name,
        "architecture": "encoder_only_transformer",
        "pooling": cfg.pooling,
        "labels": list(cfg.labels),
        "vocab_size": tokenizer.vocab_size,
        "dataset": dataset_meta,
        "splits": split_log,
        "hyperparameters": {
            "n_layers": cfg.n_layers,
            "n_heads": cfg.n_heads,
            "d_model": cfg.d_model,
            "d_ff": cfg.d_ff,
            "max_seq_len": cfg.max_seq_len,
            "dropout": cfg.dropout,
            "batch_size": cfg.batch_size,
            "epochs": cfg.epochs,
            "learning_rate": cfg.learning_rate,
            "weight_decay": cfg.weight_decay,
            "warmup_ratio": cfg.warmup_ratio,
        },
        "dry_run": dry_run,
        "history": [],
        "test_metrics": None,
    }
    if dry_run:
        return summary

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is not installed in this environment. Install dependencies from "
            "services/mod2_transformers/requirements-train.txt or run with --dry-run."
        ) from exc

    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    device = resolve_device(cfg.device, torch)

    model = build_encoder_classifier(tokenizer.vocab_size, cfg, torch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    criterion = torch.nn.CrossEntropyLoss()

    train_batches = _build_encoded_batches(train_encoded, cfg.batch_size)
    val_batches = _build_encoded_batches(val_encoded, cfg.batch_size)
    test_batches = _build_encoded_batches(test_encoded, cfg.batch_size)

    total_steps = max(1, cfg.epochs * len(train_batches))
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: _lr_lambda(step, total_steps, warmup_steps),
    )

    best_val_loss = float("inf")
    best_epoch = 1
    best_state: dict[str, Any] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_n = 0
        for x_batch, y_batch in train_batches:
            inputs = torch.tensor(x_batch, dtype=torch.long, device=device)
            targets = torch.tensor(y_batch, dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            batch_n = len(y_batch)
            train_loss_sum += float(loss.item()) * batch_n
            train_n += batch_n

        avg_train_loss = train_loss_sum / max(1, train_n)
        epoch_entry: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 4),
        }

        if val_batches:
            val_loss, val_metrics = _evaluate_split(model, val_batches, criterion, cfg.labels, device, torch)
            epoch_entry["val_loss"] = round(val_loss, 4)
            epoch_entry["val_accuracy"] = val_metrics["accuracy"]
            epoch_entry["val_macro_f1"] = val_metrics["macro_f1"]
            if val_loss <= best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        summary["history"].append(epoch_entry)

    model.load_state_dict(best_state)
    summary["best_epoch"] = best_epoch
    if test_batches:
        test_loss, test_metrics = _evaluate_split(model, test_batches, criterion, cfg.labels, device, torch)
        summary["test_loss"] = round(test_loss, 4)
        summary["test_metrics"] = test_metrics

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / "encoder_classifier.pt"
    torch.save(
        {
            "config": asdict(cfg),
            "vocab": tokenizer.to_dict(),
            "labels": list(cfg.labels),
            "model_state_dict": best_state,
            "best_epoch": best_epoch,
            "history": summary["history"],
            "test_metrics": summary["test_metrics"],
        },
        ckpt_path,
    )
    (output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["device"] = device
    summary["checkpoint_path"] = str(ckpt_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or validate Module 2 encoder-only concept classifier.")
    parser.add_argument(
        "--config",
        default="services/mod2_transformers/classifier_config.json",
        help="Path to classifier JSON config file.",
    )
    parser.add_argument("--data", default=None, help="Optional JSONL dataset with {text, label} rows.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count.")
    parser.add_argument("--device", default=None, help="Override device (auto|cpu|cuda|mps).")
    parser.add_argument("--output-dir", default=None, help="Override checkpoint output directory.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config, cleaning, SHA-256 fingerprint, splits, and vocab without PyTorch.",
    )
    args = parser.parse_args()

    cfg = load_classifier_config(args.config)
    overrides: dict[str, Any] = {}
    if args.epochs is not None:
        overrides["epochs"] = args.epochs
    if args.device is not None:
        overrides["device"] = args.device
    if args.output_dir is not None:
        overrides["output_dir"] = args.output_dir
    if overrides:
        cfg = EncoderClassifierConfig(**{**asdict(cfg), **overrides})
        cfg.validate()

    result = train_classifier(cfg, data_path=args.data, dry_run=args.dry_run)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
