"""Smoke tests for Module 4 offline model config, PEFT/QLoRA dry-run, and eval runner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from services.mod4_finetune.eval_compare import (
    evaluate_comparison,
    format_training_curve_markdown,
    load_heldout_cases,
    load_training_curve,
    render_markdown_report,
)
from services.mod4_finetune.train_peft import (
    check_eval_leakage,
    estimate_qlora_budget,
    load_peft_config,
    run_peft_training,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MOD4_DIR = REPO_ROOT / "services" / "mod4_finetune"
CONFIG_PATH = MOD4_DIR / "model_config.json"
EVAL_PATH = MOD4_DIR / "heldout_eval_qa.jsonl"


def test_offline_model_config_and_qlora_budget() -> None:
    cfg = load_peft_config(CONFIG_PATH)
    assert cfg.selected_model.offline_only is True
    assert cfg.selected_model.licence == "Apache-2.0"
    assert cfg.selected_model.approx_params_billions > 0
    assert cfg.quantization.load_in_4bit is True
    assert cfg.quantization.bnb_4bit_quant_type == "nf4"

    budget = estimate_qlora_budget(cfg)
    assert budget["approx_trainable_lora_params"] > 0
    assert budget["effective_batch_size"] == (
        cfg.training.per_device_batch_size * cfg.training.gradient_accumulation_steps
    )


def test_peft_dry_run_without_gpu_or_weights() -> None:
    cfg = load_peft_config(CONFIG_PATH)
    summary = run_peft_training(cfg, eval_path=EVAL_PATH, dry_run=True)

    assert summary["dry_run"] is True
    assert summary["offline_only"] is True
    assert summary["dataset"]["eval_leakage_overlap"] == 0
    assert summary["dataset"]["train_examples"] > 0
    assert summary["dataset"]["val_examples"] > 0
    assert len(summary["dataset"]["sha256"]) == 64


def test_peft_rejects_train_eval_leakage() -> None:
    cases = load_heldout_cases(EVAL_PATH)
    leaking_pair = [(cases[0].question, "Memorized answer")]
    with pytest.raises(RuntimeError, match="leakage"):
        check_eval_leakage(leaking_pair, EVAL_PATH)


def test_heldout_eval_has_at_least_20_cases_and_compares_side_by_side(tmp_path: Path) -> None:
    cases = load_heldout_cases(EVAL_PATH)
    assert len(cases) >= 20

    # Synthetic stub predictions strictly to verify the scoring/comparison runner math.
    base_preds = {c.case_id: "I am unsure about that concept." for c in cases}
    ft_preds = {c.case_id: c.reference_answer for c in cases}

    curve_file = tmp_path / "training_curve.json"
    curve_file.write_text(
        json.dumps(
            [
                {"epoch": 1, "train_loss": 2.1, "val_loss": 2.0},
                {"epoch": 2, "train_loss": 1.6, "val_loss": 1.7},
            ]
        ),
        encoding="utf-8",
    )
    curve = load_training_curve(curve_file)
    report = evaluate_comparison(
        cases,
        base_predictions=base_preds,
        finetuned_predictions=ft_preds,
        training_curve=curve,
    )
    assert report["summary"]["total_cases"] == len(cases)
    assert report["summary"]["wins_finetuned"] == len(cases)
    assert report["summary"]["finetuned_mean_score"] > report["summary"]["base_mean_score"]

    md = render_markdown_report(report)
    assert "## Training Curve" in md
    assert "## Side-by-Side Comparison" in md
    assert "| qa-01 |" in md
    assert "| 1 | 2.1000 | 2.0000 | -0.1000 |" in format_training_curve_markdown(curve)

    # Fewer than 20 cases must fail validation.
    tiny_eval = tmp_path / "tiny.jsonl"
    tiny_eval.write_text(
        json.dumps({"id": "q1", "topic": "t", "question": "q?", "reference_answer": "a."}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=">= 20"):
        load_heldout_cases(tiny_eval)
