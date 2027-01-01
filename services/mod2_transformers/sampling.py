"""Decoder sampling helpers (temperature, top-k, top-p) for Module 2."""

from __future__ import annotations

import math
import random
from typing import Sequence


def softmax_with_temperature(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    if temperature <= 0.0:
        raise ValueError("temperature must be > 0.")
    scaled = [float(x) / temperature for x in logits]
    max_val = max(scaled)
    exps = [math.exp(x - max_val) for x in scaled]
    total = sum(exps)
    return [e / total for e in exps]


def filter_top_k(probs: Sequence[float], top_k: int) -> list[float]:
    if top_k < 0:
        raise ValueError("top_k must be >= 0.")
    if top_k == 0 or top_k >= len(probs):
        return list(probs)
    keep = {idx for idx, _ in sorted(enumerate(probs), key=lambda item: item[1], reverse=True)[:top_k]}
    filtered = [p if i in keep else 0.0 for i, p in enumerate(probs)]
    total = sum(filtered)
    return [p / total if total > 0 else 0.0 for p in filtered]


def filter_top_p(probs: Sequence[float], top_p: float = 1.0) -> list[float]:
    if not (0.0 < top_p <= 1.0):
        raise ValueError("top_p must be in (0.0, 1.0].")
    if top_p == 1.0:
        return list(probs)
    ranked = sorted(enumerate(probs), key=lambda item: item[1], reverse=True)
    cumulative = 0.0
    keep: set[int] = set()
    for idx, prob in ranked:
        keep.add(idx)
        cumulative += prob
        if cumulative >= top_p:
            break
    filtered = [p if i in keep else 0.0 for i, p in enumerate(probs)]
    total = sum(filtered)
    return [p / total if total > 0 else 0.0 for p in filtered]


def sample_next_token(
    logits: Sequence[float],
    *,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    seed: int | None = None,
) -> int:
    """Apply temperature, top-k, and top-p nucleus filtering and sample an index."""
    if not logits:
        raise ValueError("logits must not be empty.")
    probs = softmax_with_temperature(logits, temperature=temperature)
    probs = filter_top_k(probs, top_k=top_k)
    probs = filter_top_p(probs, top_p=top_p)
    rng = random.Random(seed)
    return rng.choices(range(len(probs)), weights=probs, k=1)[0]


def run_sampling_ablation_report(logits: Sequence[float], vocab: Sequence[str], *, seed: int = 42) -> list[dict]:
    """Compare greedy-like, balanced, and creative temperature/top-k/top-p settings."""
    configs = (
        {"temperature": 0.3, "top_k": 3, "top_p": 0.9},
        {"temperature": 0.8, "top_k": 5, "top_p": 0.9},
        {"temperature": 1.4, "top_k": 0, "top_p": 0.95},
    )
    results = []
    for cfg in configs:
        probs = filter_top_p(
            filter_top_k(softmax_with_temperature(logits, cfg["temperature"]), cfg["top_k"]),
            cfg["top_p"],
        )
        token_idx = sample_next_token(logits, seed=seed, **cfg)
        active = sum(1 for p in probs if p > 0.0)
        entropy = -sum(p * math.log(p + 1e-12) for p in probs if p > 0.0)
        results.append(
            {
                **cfg,
                "active_tokens": active,
                "entropy": round(entropy, 4),
                "sampled_token": vocab[token_idx] if token_idx < len(vocab) else str(token_idx),
            }
        )
    return results
