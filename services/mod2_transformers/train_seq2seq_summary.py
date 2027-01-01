"""Encoder-decoder Transformer topic summariser for Module 2 (T5-style seq2seq).

Supports `--dry-run` without PyTorch installed locally and full `nn.Transformer`
seq2seq training when PyTorch is available.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from services.mod2_transformers.train_baseline import (
    SimpleWhitespaceTokenizer,
    _lr_lambda,
    resolve_device,
)

_SEED_SUMMARY_PAIRS: tuple[tuple[str, str], ...] = (
    (
        "Overfitting occurs when a model memorizes training noise rather than generalizable structure, causing rising validation loss while training loss falls. Early stopping, L2 weight decay, dropout, and more data reduce variance.",
        "Overfitting memorizes noise; fix with early stopping, dropout, L2 decay, or more data.",
    ),
    (
        "Underfitting means high bias because a model is too simple to capture underlying patterns, leaving both train and validation errors high. Relax excessive regularization, add features, or increase model capacity.",
        "Underfitting reflects high bias; raise capacity, improve features, or reduce regularization.",
    ),
    (
        "Gradient descent updates parameters opposite the loss gradient scaled by the learning rate. Too high a learning rate causes oscillation or divergence, while too small a rate stalls progress.",
        "Learning rate controls step size; too large diverges, too small stalls.",
    ),
    (
        "Backpropagation applies the chain rule to compute parameter gradients while the optimizer updates weights. Sigmoid saturation causes vanishing gradients in deep layers, mitigated by ReLU, LayerNorm, and skip connections.",
        "Backprop computes gradients via chain rule; ReLU and skip connections stop vanishing gradients.",
    ),
    (
        "On imbalanced datasets, raw accuracy rewards majority-class predictions and hides missed positives. Inspect the confusion matrix and track precision, recall, F1-score, and PR-AUC.",
        "Accuracy misleads under imbalance; track precision, recall, F1, and PR-AUC.",
    ),
    (
        "Transformers process tokens in parallel using scaled dot-product self-attention divided by sqrt(d_k). Positional encodings or RoPE inject token order because self-attention is permutation-equivariant.",
        "Self-attention scales QK^T by sqrt(d_k) and needs positional encodings for order.",
    ),
)


@dataclass(frozen=True)
class Seq2SeqSummaryConfig:
    model_name: str = "ml-tutor-encoder-decoder-summariser"
    seed: int = 42
    vocab_max_size: int = 4096
    max_src_len: int = 96
    max_tgt_len: int = 32
    d_model: int = 128
    n_heads: int = 4
    num_encoder_layers: int = 2
    num_decoder_layers: int = 2
    d_ff: int = 256
    dropout: float = 0.1
    batch_size: int = 4
    epochs: int = 8
    learning_rate: float = 5e-4
    val_split: float = 0.25
    device: str = "auto"
    output_dir: str = "checkpoints/mod2_seq2seq"

    def validate(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        if self.max_src_len < 8 or self.max_tgt_len < 6:
            raise ValueError("max_src_len must be >= 8 and max_tgt_len >= 6.")
        if not (0.0 < self.val_split < 0.5):
            raise ValueError("val_split must be in (0.0, 0.5).")


def summary_token_f1(pred: str, ref: str) -> float:
    p = pred.lower().split()
    r = ref.lower().split()
    if not p or not r:
        return 0.0
    common = sum((Counter(p) & Counter(r)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return round(2.0 * prec * rec / (prec + rec), 4)


def build_seq2seq_transformer(vocab_size: int, cfg: Seq2SeqSummaryConfig, torch_mod: Any) -> Any:
    nn = torch_mod.nn

    class MLTopicSummariser(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tok_emb = nn.Embedding(vocab_size, cfg.d_model, padding_idx=0)
            self.src_pos = nn.Embedding(cfg.max_src_len, cfg.d_model)
            self.tgt_pos = nn.Embedding(cfg.max_tgt_len, cfg.d_model)
            self.transformer = nn.Transformer(
                d_model=cfg.d_model,
                nhead=cfg.n_heads,
                num_encoder_layers=cfg.num_encoder_layers,
                num_decoder_layers=cfg.num_decoder_layers,
                dim_feedforward=cfg.d_ff,
                dropout=cfg.dropout,
                batch_first=True,
                norm_first=True,
            )
            self.lm_head = nn.Linear(cfg.d_model, vocab_size, bias=False)

        def forward(self, src_ids: Any, tgt_ids: Any) -> Any:
            _, s_len = src_ids.shape
            _, t_len = tgt_ids.shape
            src_pos = torch_mod.arange(s_len, device=src_ids.device).unsqueeze(0)
            tgt_pos = torch_mod.arange(t_len, device=tgt_ids.device).unsqueeze(0)
            src = self.tok_emb(src_ids) + self.src_pos(src_pos)
            tgt = self.tok_emb(tgt_ids) + self.tgt_pos(tgt_pos)
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(t_len, device=tgt_ids.device)
            out = self.transformer(
                src=src,
                tgt=tgt,
                tgt_mask=tgt_mask,
                src_key_padding_mask=src_ids.eq(0),
                tgt_key_padding_mask=tgt_ids.eq(0),
            )
            return self.lm_head(out)

    return MLTopicSummariser()


def train_seq2seq_summary(
    cfg: Seq2SeqSummaryConfig,
    *,
    pairs: Sequence[tuple[str, str]] = _SEED_SUMMARY_PAIRS,
    dry_run: bool = False,
) -> dict[str, Any]:
    cfg.validate()
    rng = random.Random(cfg.seed)
    items = list(pairs)
    rng.shuffle(items)
    val_n = max(1, min(len(items) - 1, int(round(len(items) * cfg.val_split))))
    val_items, train_items = items[:val_n], items[val_n:]
    tokenizer = SimpleWhitespaceTokenizer.fit(
        [text for pair in train_items for text in pair],
        max_size=cfg.vocab_max_size,
    )
    summary: dict[str, Any] = {
        "model_name": cfg.model_name,
        "architecture": "encoder_decoder_transformer",
        "vocab_size": tokenizer.vocab_size,
        "train_examples": len(train_items),
        "val_examples": len(val_items),
        "dry_run": dry_run,
        "history": [],
    }
    if dry_run:
        return summary

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for encoder-decoder training (services/mod2_transformers/requirements-train.txt)."
        ) from exc

    torch.manual_seed(cfg.seed)
    device = resolve_device(cfg.device, torch)
    model = build_seq2seq_transformer(tokenizer.vocab_size, cfg, torch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)
    total_steps = max(1, cfg.epochs)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda s: _lr_lambda(s, total_steps, 1))

    def _encode_batch(batch: Sequence[tuple[str, str]]):
        src = torch.tensor([tokenizer.encode(s, cfg.max_src_len) for s, _ in batch], dtype=torch.long, device=device)
        tgt = torch.tensor([tokenizer.encode(t, cfg.max_tgt_len) for _, t in batch], dtype=torch.long, device=device)
        return src, tgt[:, :-1], tgt[:, 1:]

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        src, tgt_in, tgt_out = _encode_batch(train_items)
        optimizer.zero_grad(set_to_none=True)
        logits = model(src, tgt_in)
        loss = criterion(logits.reshape(-1, tokenizer.vocab_size), tgt_out.reshape(-1))
        loss.backward()
        optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            v_src, v_in, v_out = _encode_batch(val_items)
            v_logits = model(v_src, v_in)
            v_loss = criterion(v_logits.reshape(-1, tokenizer.vocab_size), v_out.reshape(-1))
        summary["history"].append(
            {
                "epoch": epoch,
                "train_loss": round(float(loss.item()), 4),
                "val_loss": round(float(v_loss.item()), 4),
                "val_ppl": round(math.exp(min(20.0, float(v_loss.item()))), 4),
            }
        )

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(cfg), "vocab": tokenizer.to_dict(), "state_dict": model.state_dict()}, out_dir / "seq2seq_summary.pt")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/validate Module 2 encoder-decoder topic summariser.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    cfg = Seq2SeqSummaryConfig(epochs=args.epochs)
    print(json.dumps(train_seq2seq_summary(cfg, dry_run=args.dry_run), indent=2))


if __name__ == "__main__":
    main()
