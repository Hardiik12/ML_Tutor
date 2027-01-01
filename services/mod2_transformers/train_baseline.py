"""Baseline PyTorch Transformer training and configuration script (Module 2).

Supports JSON config loading, deterministic whitespace tokenization, JSONL or
built-in synthetic ML concept pairs, `--dry-run` validation without PyTorch, and
full AdamW + cosine-warmup causal LM training when PyTorch is installed.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<unk>")

_SYNTHETIC_ML_PAIRS: tuple[tuple[str, str], ...] = (
    (
        "What causes overfitting?",
        "Overfitting occurs when a model memorizes training noise and validation loss rises. Use early stopping, L2 weight decay, dropout, or more data.",
    ),
    (
        "What is underfitting?",
        "Underfitting means high bias with poor training and validation performance. Increase model capacity or reduce excessive regularization.",
    ),
    (
        "Why does gradient descent diverge?",
        "A learning rate that is too large overshoots minima and causes loss oscillation or divergence. Reduce the learning rate or add warmup.",
    ),
    (
        "What does backpropagation compute?",
        "Backpropagation applies the chain rule to compute parameter gradients; the optimizer then performs the weight update step.",
    ),
    (
        "Why avoid accuracy on imbalanced datasets?",
        "Accuracy rewards predicting the majority class. Use precision, recall, F1-score, and precision-recall curves instead.",
    ),
    (
        "Why do transformers need positional encoding?",
        "Self-attention is permutation-equivariant, so positional encodings or RoPE supply token order information.",
    ),
    (
        "What is the bias-variance tradeoff?",
        "Simple models suffer high bias while overly complex models suffer high variance. Regularization and cross-validation balance both.",
    ),
    (
        "How do residual connections help deep nets?",
        "Skip connections create shorter gradient paths that mitigate vanishing gradients during backpropagation.",
    ),
    (
        "When should you use L2 regularization?",
        "L2 weight decay penalizes large weights to smooth decision boundaries and reduce variance without zeroing parameters.",
    ),
    (
        "What is cosine annealing?",
        "Cosine learning rate decay smoothly lowers the step size toward a minimum after warmup, aiding late-stage convergence.",
    ),
)


@dataclass(frozen=True)
class TransformerBaselineConfig:
    """Validated hyperparameter and path configuration for Module 2 baseline."""

    model_name: str = "ml-tutor-causal-transformer-baseline"
    seed: int = 42
    vocab_max_size: int = 4096
    max_seq_len: int = 128
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 256
    dropout: float = 0.1
    batch_size: int = 8
    epochs: int = 5
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    grad_clip: float = 1.0
    val_split: float = 0.2
    device: str = "auto"
    output_dir: str = "checkpoints/mod2_baseline"

    def validate(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads}).")
        if self.max_seq_len < 8:
            raise ValueError("max_seq_len must be >= 8.")
        if self.n_layers < 1:
            raise ValueError("n_layers must be >= 1.")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must be in [0.0, 1.0).")
        if self.batch_size < 1 or self.epochs < 1:
            raise ValueError("batch_size and epochs must be >= 1.")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be > 0.")
        if not (0.0 <= self.val_split < 0.5):
            raise ValueError("val_split must be in [0.0, 0.5).")
        if self.device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("device must be one of: auto, cpu, cuda, mps.")


def load_config(config_path: str | Path) -> TransformerBaselineConfig:
    """Load and validate a JSON configuration file."""
    raw: dict[str, Any] = json.loads(Path(config_path).read_text(encoding="utf-8"))
    cfg = TransformerBaselineConfig(**raw)
    cfg.validate()
    return cfg


def load_training_texts(data_path: str | Path | None) -> list[str]:
    """Load JSONL training examples or fall back to built-in ML concept pairs."""
    if data_path is None:
        return [f"Q: {prompt}\nA: {answer}" for prompt, answer in _SYNTHETIC_ML_PAIRS]

    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Training data file not found: {path}")

    texts: list[str] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        row = json.loads(line)
        if "text" in row and str(row["text"]).strip():
            texts.append(str(row["text"]).strip())
        elif "prompt" in row and "completion" in row:
            texts.append(f"Q: {str(row['prompt']).strip()}\nA: {str(row['completion']).strip()}")
        else:
            raise ValueError(f"Line {line_no} in {path} must contain 'text' or ('prompt' and 'completion').")

    if not texts:
        raise ValueError(f"No valid training rows found in {path}.")
    return texts


class SimpleWhitespaceTokenizer:
    """Minimal deterministic tokenizer for baseline smoke testing."""

    def __init__(self, token_to_id: dict[str, int]) -> None:
        self.token_to_id = token_to_id
        self.id_to_token = {idx: tok for tok, idx in token_to_id.items()}
        self.pad_id = token_to_id["<pad>"]
        self.bos_id = token_to_id["<bos>"]
        self.eos_id = token_to_id["<eos>"]
        self.unk_id = token_to_id["<unk>"]

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @classmethod
    def fit(cls, texts: list[str], max_size: int = 4096) -> SimpleWhitespaceTokenizer:
        counts: dict[str, int] = {}
        for text in texts:
            for tok in text.lower().split():
                counts[tok] = counts.get(tok, 0) + 1

        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        token_to_id: dict[str, int] = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
        limit = max(len(SPECIAL_TOKENS), max_size)
        for tok, _ in ranked:
            if len(token_to_id) >= limit:
                break
            if tok not in token_to_id:
                token_to_id[tok] = len(token_to_id)
        return cls(token_to_id)

    def encode(self, text: str, max_seq_len: int) -> list[int]:
        ids = [self.bos_id]
        ids.extend(self.token_to_id.get(tok, self.unk_id) for tok in text.lower().split())
        ids.append(self.eos_id)
        ids = ids[:max_seq_len]
        if len(ids) < max_seq_len:
            ids.extend([self.pad_id] * (max_seq_len - len(ids)))
        return ids

    def to_dict(self) -> dict[str, int]:
        return dict(self.token_to_id)


def split_train_val(texts: list[str], val_split: float, seed: int) -> tuple[list[str], list[str]]:
    """Deterministically partition texts into train and validation subsets."""
    shuffled = list(texts)
    random.Random(seed).shuffle(shuffled)
    if val_split <= 0.0 or len(shuffled) < 2:
        return shuffled, []
    val_count = max(1, int(round(len(shuffled) * val_split)))
    val_count = min(val_count, len(shuffled) - 1)
    return shuffled[val_count:], shuffled[:val_count]


def build_batches(encoded: list[list[int]], batch_size: int) -> list[list[list[int]]]:
    return [encoded[i : i + batch_size] for i in range(0, len(encoded), batch_size)]


def resolve_device(requested: str, torch_mod: Any) -> str:
    if requested != "auto":
        return requested
    if torch_mod.cuda.is_available():
        return "cuda"
    mps_backend = getattr(torch_mod.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return "mps"
    return "cpu"


def build_causal_transformer(vocab_size: int, cfg: TransformerBaselineConfig, torch_mod: Any) -> Any:
    """Construct a compact PyTorch causal Transformer LM."""
    nn = torch_mod.nn

    class MLConceptTransformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.token_emb = nn.Embedding(vocab_size, cfg.d_model, padding_idx=0)
            self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
            self.drop = nn.Dropout(cfg.dropout)
            layer = nn.TransformerEncoderLayer(
                d_model=cfg.d_model,
                nhead=cfg.n_heads,
                dim_feedforward=cfg.d_ff,
                dropout=cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.n_layers)
            self.norm = nn.LayerNorm(cfg.d_model)
            self.lm_head = nn.Linear(cfg.d_model, vocab_size, bias=False)

        def forward(self, input_ids: Any) -> Any:
            _, seq_len = input_ids.shape
            positions = torch_mod.arange(seq_len, device=input_ids.device).unsqueeze(0)
            x = self.drop(self.token_emb(input_ids) + self.pos_emb(positions))
            causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=input_ids.device)
            padding_mask = input_ids.eq(0)
            h = self.encoder(x, mask=causal_mask, src_key_padding_mask=padding_mask)
            return self.lm_head(self.norm(h))

    return MLConceptTransformer()


def _lr_lambda(step: int, total_steps: int, warmup_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))


def train_baseline(
    cfg: TransformerBaselineConfig,
    *,
    data_path: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Validate config/data and optionally run PyTorch causal LM training."""
    cfg.validate()
    texts = load_training_texts(data_path)
    tokenizer = SimpleWhitespaceTokenizer.fit(texts, max_size=cfg.vocab_max_size)
    train_texts, val_texts = split_train_val(texts, cfg.val_split, cfg.seed)
    train_encoded = [tokenizer.encode(t, cfg.max_seq_len) for t in train_texts]
    val_encoded = [tokenizer.encode(t, cfg.max_seq_len) for t in val_texts]

    summary: dict[str, Any] = {
        "model_name": cfg.model_name,
        "vocab_size": tokenizer.vocab_size,
        "train_examples": len(train_texts),
        "val_examples": len(val_texts),
        "max_seq_len": cfg.max_seq_len,
        "dry_run": dry_run,
        "history": [],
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

    model = build_causal_transformer(tokenizer.vocab_size, cfg, torch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)

    train_batches = build_batches(train_encoded, cfg.batch_size)
    val_batches = build_batches(val_encoded, cfg.batch_size)
    total_steps = max(1, cfg.epochs * len(train_batches))
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: _lr_lambda(step, total_steps, warmup_steps),
    )

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        for batch in train_batches:
            tensor = torch.tensor(batch, dtype=torch.long, device=device)
            inputs, targets = tensor[:, :-1], tensor[:, 1:]
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits.reshape(-1, tokenizer.vocab_size), targets.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            train_loss_sum += float(loss.item())

        avg_train_loss = train_loss_sum / max(1, len(train_batches))
        epoch_metrics: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 4),
            "train_ppl": round(math.exp(min(20.0, avg_train_loss)), 4),
        }

        if val_batches:
            model.eval()
            val_loss_sum = 0.0
            with torch.no_grad():
                for batch in val_batches:
                    tensor = torch.tensor(batch, dtype=torch.long, device=device)
                    inputs, targets = tensor[:, :-1], tensor[:, 1:]
                    logits = model(inputs)
                    val_loss = criterion(logits.reshape(-1, tokenizer.vocab_size), targets.reshape(-1))
                    val_loss_sum += float(val_loss.item())
            avg_val_loss = val_loss_sum / len(val_batches)
            epoch_metrics["val_loss"] = round(avg_val_loss, 4)
            epoch_metrics["val_ppl"] = round(math.exp(min(20.0, avg_val_loss)), 4)

        summary["history"].append(epoch_metrics)

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / "baseline_transformer.pt"
    torch.save(
        {
            "config": asdict(cfg),
            "vocab": tokenizer.to_dict(),
            "model_state_dict": model.state_dict(),
            "history": summary["history"],
        },
        ckpt_path,
    )
    (output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["device"] = device
    summary["checkpoint_path"] = str(ckpt_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or validate Module 2 baseline PyTorch Transformer.")
    parser.add_argument(
        "--config",
        default="services/mod2_transformers/config.json",
        help="Path to JSON config file.",
    )
    parser.add_argument("--data", default=None, help="Optional JSONL dataset path.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count from config.")
    parser.add_argument("--device", default=None, help="Override device (auto|cpu|cuda|mps).")
    parser.add_argument("--output-dir", default=None, help="Override checkpoint output directory.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config, dataset, and tokenizer without importing PyTorch or writing checkpoints.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    overrides: dict[str, Any] = {}
    if args.epochs is not None:
        overrides["epochs"] = args.epochs
    if args.device is not None:
        overrides["device"] = args.device
    if args.output_dir is not None:
        overrides["output_dir"] = args.output_dir
    if overrides:
        cfg = TransformerBaselineConfig(**{**asdict(cfg), **overrides})
        cfg.validate()

    result = train_baseline(cfg, data_path=args.data, dry_run=args.dry_run)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
