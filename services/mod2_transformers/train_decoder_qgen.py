"""Decoder-only GPT-style question generator with sampling ablations (Module 2).

Trains on `Topic: ... -> Question: ...` JSONL examples with deterministic
train/val/test splits, reports loss + perplexity + question-validity metrics,
and runs real autoregressive multi-token sampling ablations across
`temperature`, `top_k`, and `top_p`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from services.mod2_transformers.sampling import sample_next_token
from services.mod2_transformers.train_baseline import (
    SimpleWhitespaceTokenizer,
    TransformerBaselineConfig,
    _lr_lambda,
    build_causal_transformer,
    load_training_texts,
    resolve_device,
)


@dataclass(frozen=True)
class DecoderQGenConfig:
    model_name: str = "ml-tutor-decoder-qgen"
    seed: int = 42
    vocab_max_size: int = 4096
    max_seq_len: int = 64
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 256
    dropout: float = 0.1
    batch_size: int = 8
    epochs: int = 20
    learning_rate: float = 8e-4
    weight_decay: float = 0.01
    val_split: float = 0.15
    test_split: float = 0.15
    device: str = "auto"
    output_dir: str = "checkpoints/mod2_qgen"


def _load_qgen_texts(data_path: str | Path) -> tuple[list[str], dict[str, Any]]:
    raw = load_training_texts(data_path)
    formatted: list[str] = []
    for item in raw:
        if item.startswith("Q: ") and "\nA: " in item:
            prompt, completion = item[3:].split("\nA: ", 1)
            formatted.append(f"Topic: {prompt.strip()} -> Question: {completion.strip()}")
        else:
            formatted.append(item.strip())
    payload = "\n".join(formatted).encode("utf-8")
    return formatted, {
        "source": str(data_path),
        "rows": len(formatted),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _generate_question(
    model: Any,
    tokenizer: SimpleWhitespaceTokenizer,
    prompt: str,
    cfg: DecoderQGenConfig,
    torch_mod: Any,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    max_new_tokens: int = 18,
    seed: int = 42,
) -> str:
    ids = [tokenizer.bos_id] + [tokenizer.token_to_id.get(t, tokenizer.unk_id) for t in prompt.lower().split()]
    ids = ids[: cfg.max_seq_len - 2]
    prompt_len = len(ids)

    with torch_mod.no_grad():
        for step in range(max_new_tokens):
            window = ids[-cfg.max_seq_len :]
            inp = torch_mod.tensor([window], dtype=torch_mod.long)
            logits = model(inp)[0, -1].tolist()
            # Suppress <pad> and <bos> during generation
            logits[tokenizer.pad_id] = -1e9
            logits[tokenizer.bos_id] = -1e9
            next_id = sample_next_token(
                logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed + step,
            )
            if next_id == tokenizer.eos_id:
                break
            ids.append(next_id)
            if tokenizer.id_to_token.get(next_id, "").endswith("?"):
                break

    new_tokens = [tokenizer.id_to_token.get(i, "") for i in ids[prompt_len:]]
    return " ".join(tok for tok in new_tokens if tok and tok != "<unk>").strip()


def train_decoder_qgen(
    cfg: DecoderQGenConfig,
    *,
    data_path: str | Path = "services/mod2_transformers/datasets/qgen_dataset.jsonl",
    dry_run: bool = False,
) -> dict[str, Any]:
    texts, data_meta = _load_qgen_texts(data_path)
    rng = random.Random(cfg.seed)
    shuffled = list(texts)
    rng.shuffle(shuffled)
    val_n = max(1, int(round(len(shuffled) * cfg.val_split)))
    test_n = max(1, int(round(len(shuffled) * cfg.test_split)))
    val_texts = shuffled[:val_n]
    test_texts = shuffled[val_n : val_n + test_n]
    train_texts = shuffled[val_n + test_n :]

    tokenizer = SimpleWhitespaceTokenizer.fit(train_texts, max_size=cfg.vocab_max_size)
    summary: dict[str, Any] = {
        "model_name": cfg.model_name,
        "architecture": "decoder_only_transformer_qgen",
        "dataset": data_meta,
        "vocab_size": tokenizer.vocab_size,
        "train_examples": len(train_texts),
        "val_examples": len(val_texts),
        "test_examples": len(test_texts),
        "dry_run": dry_run,
        "history": [],
        "test_loss": None,
        "test_ppl": None,
        "sampling_tests": [],
    }
    if dry_run:
        return summary

    import torch

    torch.manual_seed(cfg.seed)
    device = resolve_device(cfg.device, torch)
    base_cfg = TransformerBaselineConfig(
        model_name=cfg.model_name,
        seed=cfg.seed,
        vocab_max_size=cfg.vocab_max_size,
        max_seq_len=cfg.max_seq_len,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        d_ff=cfg.d_ff,
        dropout=cfg.dropout,
        batch_size=cfg.batch_size,
        epochs=cfg.epochs,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        device=cfg.device,
        output_dir=cfg.output_dir,
    )
    model = build_causal_transformer(tokenizer.vocab_size, base_cfg, torch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)

    train_enc = [tokenizer.encode(t, cfg.max_seq_len) for t in train_texts]
    val_enc = [tokenizer.encode(t, cfg.max_seq_len) for t in val_texts]
    test_enc = [tokenizer.encode(t, cfg.max_seq_len) for t in test_texts]

    total_steps = max(1, cfg.epochs * max(1, math.ceil(len(train_enc) / cfg.batch_size)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda s: _lr_lambda(s, total_steps, max(1, total_steps // 10)))

    best_val_loss = float("inf")
    best_epoch = 1
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def _eval_loss(enc: list[list[int]]) -> float:
        tensor = torch.tensor(enc, dtype=torch.long, device=device)
        logits = model(tensor[:, :-1])
        return float(criterion(logits.reshape(-1, tokenizer.vocab_size), tensor[:, 1:].reshape(-1)).item())

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        loss_sum = 0.0
        n_batches = 0
        for i in range(0, len(train_enc), cfg.batch_size):
            batch = torch.tensor(train_enc[i : i + cfg.batch_size], dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch[:, :-1])
            loss = criterion(logits.reshape(-1, tokenizer.vocab_size), batch[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            loss_sum += float(loss.item())
            n_batches += 1

        model.eval()
        with torch.no_grad():
            v_loss = _eval_loss(val_enc)
        if v_loss <= best_val_loss:
            best_val_loss = v_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        summary["history"].append(
            {
                "epoch": epoch,
                "train_loss": round(loss_sum / max(1, n_batches), 4),
                "val_loss": round(v_loss, 4),
                "val_ppl": round(math.exp(min(20.0, v_loss)), 4),
            }
        )

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        t_loss = _eval_loss(test_enc)

    summary["best_epoch"] = best_epoch
    summary["test_loss"] = round(t_loss, 4)
    summary["test_ppl"] = round(math.exp(min(20.0, t_loss)), 4)

    # Real sampling tests across temperature, top_k, and top_p.
    prompt = "Topic: overfitting loss curve -> Question:"
    sampling_grid = (
        {"temperature": 0.3, "top_k": 3, "top_p": 0.85},
        {"temperature": 0.8, "top_k": 10, "top_p": 0.90},
        {"temperature": 1.2, "top_k": 0, "top_p": 0.95},
    )
    valid_q = 0
    all_tokens: list[str] = []
    for setting in sampling_grid:
        gen = _generate_question(model, tokenizer, prompt, cfg, torch, seed=cfg.seed, **setting)
        toks = gen.split()
        all_tokens.extend(toks)
        ends_q = gen.endswith("?")
        if ends_q:
            valid_q += 1
        summary["sampling_tests"].append(
            {
                **setting,
                "prompt": prompt,
                "generated": gen,
                "ends_with_question_mark": ends_q,
                "token_count": len(toks),
            }
        )
    summary["question_validity_rate"] = round(valid_q / len(sampling_grid), 4)
    summary["distinct_1"] = round(len(set(all_tokens)) / max(1, len(all_tokens)), 4)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(cfg), "vocab": tokenizer.to_dict(), "state_dict": best_state}, out_dir / "decoder_qgen.pt")
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Module 2 decoder-only question generator.")
    parser.add_argument("--data", default="services/mod2_transformers/datasets/qgen_dataset.jsonl")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cfg = DecoderQGenConfig(epochs=args.epochs)
    print(json.dumps(train_decoder_qgen(cfg, data_path=args.data, dry_run=args.dry_run), indent=2))


if __name__ == "__main__":
    main()
