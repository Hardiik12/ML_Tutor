"""Tests for Module 2 encoder-only ML concept classifier, splits, cleaning, and metrics."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from services.mod2_transformers.train_classifier import (
    EncoderClassifierConfig,
    clean_text,
    compute_classification_metrics,
    load_classifier_config,
    load_labeled_examples,
    stratified_split_train_val_test,
    train_classifier,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "services" / "mod2_transformers" / "classifier_config.json"


def test_classifier_config_loads_and_validates() -> None:
    cfg = load_classifier_config(CONFIG_PATH)
    assert cfg.d_model % cfg.n_heads == 0
    assert len(cfg.labels) == 6
    assert cfg.pooling in {"mean", "cls"}

    with pytest.raises(ValueError, match="divisible"):
        EncoderClassifierConfig(d_model=130, n_heads=4).validate()

    with pytest.raises(ValueError, match="equal 1.0"):
        EncoderClassifierConfig(train_split=0.6, val_split=0.2, test_split=0.1).validate()

    with pytest.raises(ValueError, match="pooling"):
        EncoderClassifierConfig(pooling="max").validate()


def test_cleaning_dedup_and_fingerprint(tmp_path: Path) -> None:
    assert clean_text("  Overfitting\x00\twith\n  dropout  ") == "Overfitting with dropout"

    jsonl_path = tmp_path / "concepts.jsonl"
    rows = [
        {"text": "Validation loss rose while train accuracy hit 99%.", "label": "overfitting_regularization"},
        {"text": "  validation loss rose while train accuracy hit 99%. ", "label": "overfitting_regularization"},
        {"text": "   \x00  ", "label": "overfitting_regularization"},
        {"text": "High bias causes underfitting.", "label": "bias_variance_tradeoff"},
        {"text": "Large learning rate causes divergence.", "label": "gradient_descent_learning_rate"},
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    cfg = load_classifier_config(CONFIG_PATH)
    examples, meta = load_labeled_examples(jsonl_path, cfg.labels)
    assert len(examples) == 3
    assert meta["raw_rows"] == 5
    assert meta["dropped_empty"] == 1
    assert meta["dropped_duplicates"] == 1
    assert len(meta["sha256"]) == 64

    bad_label_path = tmp_path / "bad.jsonl"
    bad_label_path.write_text(
        json.dumps({"text": "Example", "label": "unknown_class"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown label"):
        load_labeled_examples(bad_label_path, cfg.labels)


def test_stratified_split_is_deterministic_and_leak_free() -> None:
    cfg = load_classifier_config(CONFIG_PATH)
    examples, _meta = load_labeled_examples(None, cfg.labels)

    tr1, va1, te1, log1 = stratified_split_train_val_test(
        examples,
        train_split=cfg.train_split,
        val_split=cfg.val_split,
        test_split=cfg.test_split,
        seed=cfg.seed,
    )
    tr2, va2, te2, log2 = stratified_split_train_val_test(
        examples,
        train_split=cfg.train_split,
        val_split=cfg.val_split,
        test_split=cfg.test_split,
        seed=cfg.seed,
    )

    assert tr1 == tr2 and va1 == va2 and te1 == te2
    assert log1 == log2
    assert log1["overlap_count"] == 0
    assert sum(log1["counts"].values()) == len(examples)
    # Every class appears in train, val, and test for the 5-per-class seed corpus.
    for split_name in ("train", "val", "test"):
        assert set(log1["class_counts"][split_name].keys()) == set(cfg.labels)


def test_classification_metrics_exact_values() -> None:
    labels = ["a", "b", "c"]
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]

    metrics = compute_classification_metrics(y_true, y_pred, labels)
    assert metrics["samples"] == 6
    assert metrics["accuracy"] == pytest.approx(4 / 6, abs=1e-4)
    assert metrics["per_class"]["a"] == {"precision": 0.5, "recall": 0.5, "f1": 0.5, "support": 2}
    assert metrics["per_class"]["b"] == {"precision": 0.6667, "recall": 1.0, "f1": 0.8, "support": 2}
    assert metrics["per_class"]["c"] == {"precision": 1.0, "recall": 0.5, "f1": 0.6667, "support": 2}
    assert metrics["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]


def test_classifier_dry_run_without_pytorch() -> None:
    cfg = load_classifier_config(CONFIG_PATH)
    summary = train_classifier(cfg, dry_run=True)

    assert summary["dry_run"] is True
    assert summary["architecture"] == "encoder_only_transformer"
    assert summary["dataset"]["cleaned_rows"] == 30
    assert summary["splits"]["overlap_count"] == 0
    assert summary["test_metrics"] is None
    assert summary["vocab_size"] > 4


def test_classifier_pytorch_train_if_installed(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    cfg = EncoderClassifierConfig(
        d_model=32,
        n_heads=4,
        n_layers=1,
        d_ff=64,
        max_seq_len=32,
        batch_size=4,
        epochs=2,
        device="cpu",
        output_dir=str(tmp_path / "clf_ckpt"),
    )
    summary = train_classifier(cfg, dry_run=False)
    assert len(summary["history"]) == 2
    assert "train_loss" in summary["history"][0]
    assert "val_loss" in summary["history"][0]
    assert summary["test_metrics"] is not None
    assert "macro_f1" in summary["test_metrics"]
    assert Path(summary["checkpoint_path"]).exists()
