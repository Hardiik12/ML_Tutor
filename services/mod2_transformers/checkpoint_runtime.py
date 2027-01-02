"""Lazy PyTorch checkpoint inference helpers for Module 2 FastAPI service.

Loads the real trained `.pt` checkpoints saved under `checkpoints/mod2_*/`
when PyTorch is available (e.g. `.venv-train/` Python 3.11 + `torch==2.2.2`).
Returns `None` cleanly when PyTorch or checkpoint files are unavailable so
lightweight environments (e.g. Py3.13 `.venv/` CI) can fall back gracefully.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from services.mod2_transformers.sampling import run_sampling_ablation_report
from services.mod2_transformers.train_baseline import (
    SimpleWhitespaceTokenizer,
    TransformerBaselineConfig,
    build_causal_transformer,
)
from services.mod2_transformers.train_classifier import (
    EncoderClassifierConfig,
    build_encoder_classifier,
)
from services.mod2_transformers.train_decoder_qgen import (
    DecoderQGenConfig,
    _generate_question,
)
from services.mod2_transformers.train_seq2seq_summary import (
    Seq2SeqSummaryConfig,
    _greedy_summarise,
    build_seq2seq_transformer,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_CLASSIFIER_CKPT = _REPO_ROOT / "checkpoints" / "mod2_classifier" / "encoder_classifier.pt"
_QGEN_CKPT = _REPO_ROOT / "checkpoints" / "mod2_qgen" / "decoder_qgen.pt"
_SEQ2SEQ_CKPT = _REPO_ROOT / "checkpoints" / "mod2_seq2seq" / "seq2seq_summary.pt"


def _checkpoints_enabled() -> bool:
    return os.getenv("MOD2_USE_CHECKPOINTS", "auto").strip().lower() not in {"0", "false", "off"}


def _import_torch() -> Any | None:
    if not _checkpoints_enabled():
        return None
    try:
        import torch

        return torch
    except ImportError:
        return None


@lru_cache(maxsize=1)
def _load_classifier() -> tuple[Any, SimpleWhitespaceTokenizer, EncoderClassifierConfig, list[str], Any] | None:
    torch = _import_torch()
    if torch is None or not _CLASSIFIER_CKPT.exists():
        return None
    ckpt = torch.load(_CLASSIFIER_CKPT, map_location="cpu")
    cfg_dict = dict(ckpt["config"])
    cfg_dict["labels"] = tuple(cfg_dict["labels"])
    cfg = EncoderClassifierConfig(**cfg_dict)
    tok = SimpleWhitespaceTokenizer(dict(ckpt["vocab"]))
    labels = list(ckpt["labels"])
    model = build_encoder_classifier(tok.vocab_size, cfg, torch)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, tok, cfg, labels, torch


@lru_cache(maxsize=1)
def _load_qgen() -> tuple[Any, SimpleWhitespaceTokenizer, DecoderQGenConfig, Any] | None:
    torch = _import_torch()
    if torch is None or not _QGEN_CKPT.exists():
        return None
    ckpt = torch.load(_QGEN_CKPT, map_location="cpu")
    cfg = DecoderQGenConfig(**ckpt["config"])
    tok = SimpleWhitespaceTokenizer(dict(ckpt["vocab"]))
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
        device="cpu",
        output_dir=cfg.output_dir,
    )
    model = build_causal_transformer(tok.vocab_size, base_cfg, torch)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, tok, cfg, torch


@lru_cache(maxsize=1)
def _load_seq2seq() -> tuple[Any, SimpleWhitespaceTokenizer, Seq2SeqSummaryConfig, Any] | None:
    torch = _import_torch()
    if torch is None or not _SEQ2SEQ_CKPT.exists():
        return None
    ckpt = torch.load(_SEQ2SEQ_CKPT, map_location="cpu")
    cfg = Seq2SeqSummaryConfig(**ckpt["config"])
    tok = SimpleWhitespaceTokenizer(dict(ckpt["vocab"]))
    model = build_seq2seq_transformer(tok.vocab_size, cfg, torch)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, tok, cfg, torch


def predict_with_classifier_ckpt(text: str) -> tuple[str, dict[str, float]] | None:
    loaded = _load_classifier()
    if loaded is None:
        return None
    model, tok, cfg, labels, torch = loaded
    ids = torch.tensor([tok.encode(text, cfg.max_seq_len)], dtype=torch.long)
    with torch.no_grad():
        logits = model(ids)[0]
        probs = torch.softmax(logits, dim=-1).tolist()
    scores = {label: round(float(p), 4) for label, p in zip(labels, probs)}
    best = max(scores.items(), key=lambda kv: kv[1])[0]
    return best, scores


def generate_with_qgen_ckpt(
    topic: str,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
) -> tuple[str, list[dict[str, Any]]] | None:
    loaded = _load_qgen()
    if loaded is None:
        return None
    model, tok, cfg, torch = loaded
    prompt = f"Topic: {topic.strip()} -> Question:"
    generated = _generate_question(
        model,
        tok,
        prompt,
        cfg,
        torch,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        seed=cfg.seed,
    )

    # Real next-token logits from the trained decoder for sampling ablation reporting.
    ids = [tok.bos_id] + [tok.token_to_id.get(t, tok.unk_id) for t in prompt.lower().split()]
    ids = ids[: cfg.max_seq_len]
    with torch.no_grad():
        inp = torch.tensor([ids], dtype=torch.long)
        raw_logits = model(inp)[0, -1]
        raw_logits[tok.pad_id] = -1e9
        raw_logits[tok.bos_id] = -1e9
        top_vals, top_idx = torch.topk(raw_logits, k=min(12, tok.vocab_size))
    top_vocab = [tok.id_to_token.get(int(i), "<unk>") for i in top_idx.tolist()]
    ablation = run_sampling_ablation_report(top_vals.tolist(), top_vocab, seed=cfg.seed)
    return generated, ablation


def summarise_with_seq2seq_ckpt(text: str) -> str | None:
    loaded = _load_seq2seq()
    if loaded is None:
        return None
    model, tok, cfg, torch = loaded
    return _greedy_summarise(model, tok, text, cfg, "cpu", torch)
