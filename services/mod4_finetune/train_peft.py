"""Offline PEFT/QLoRA fine-tuning script for ML explanation feedback (Module 4).

Supports `--dry-run` without requiring GPU, pretrained weights, PyTorch, PEFT,
or bitsandbytes locally. Validates model selection metadata, QLoRA/LoRA config,
dataset cleaning + SHA-256 fingerprint, deterministic train/val split, and
leakage against `heldout_eval_qa.jsonl`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

_WHITESPACE_RE = re.compile(r"\s+")

# Small original seed feedback set (disjoint from heldout_eval_qa.jsonl) for dry-run checks.
_SEED_FEEDBACK_PAIRS: tuple[tuple[str, str], ...] = (
    (
        "Explain why mini-batch gradient descent is noisy compared to full-batch GD.",
        "Mini-batch GD estimates the gradient from a subset of examples each step, introducing variance that can help escape sharp local minima while cutting step cost.",
    ),
    (
        "Give feedback to a learner who says 'normalization only helps linear models'.",
        "Deep networks also benefit from normalization because feature scaling keeps activations and gradients in stable ranges, speeding convergence.",
    ),
    (
        "Briefly explain the purpose of a validation set versus a test set.",
        "Use the validation set repeatedly to tune hyperparameters and early stopping; reserve the test set for a single final unbiased estimate.",
    ),
    (
        "What does label smoothing prevent during classification training?",
        "Label smoothing softens one-hot targets toward a small uniform mass, discouraging overconfident logits and improving calibration.",
    ),
    (
        "Explain cosine learning rate decay in one short paragraph.",
        "After a brief warmup, cosine decay reduces the learning rate smoothly along a half-cosine curve so late updates settle into flatter minima.",
    ),
    (
        "Why do decision trees tend to have high variance when grown very deep?",
        "Unpruned trees partition training data down to tiny leaves, capturing dataset noise so small training perturbations shift the splits sharply.",
    ),
    (
        "Explain the difference between bagging and boosting concisely.",
        "Bagging averages independent high-variance models trained on bootstrap samples; boosting fits models sequentially to correct earlier residuals.",
    ),
    (
        "What does the softmax temperature parameter control?",
        "Dividing logits by T > 1 flattens probabilities for higher entropy, while T < 1 sharpens the distribution toward the top-scoring token or class.",
    ),
    (
        "Give feedback on: 'More RAG chunks always improve answer accuracy'.",
        "Retrieving too many chunks can introduce irrelevant noise and dilute key evidence; tune top_k with recall and relevance thresholds.",
    ),
    (
        "Explain gradient accumulation when VRAM is limited.",
        "Gradient accumulation sums gradients over several small micro-batches before stepping the optimizer, matching a larger effective batch size with less memory.",
    ),
)


@dataclass(frozen=True)
class ModelSelectionConfig:
    model_id: str
    local_weights_dir: str
    offline_only: bool
    approx_params_billions: float
    licence: str
    context_length_native: int
    domain_fit: str
    memory_estimate_gb: dict[str, float]
    speed_notes: str


@dataclass(frozen=True)
class QuantizationConfig:
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    compute_dtype: str = "bfloat16"


@dataclass(frozen=True)
class LoRAConfigSpec:
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    bias: str = "none"


@dataclass(frozen=True)
class TrainingConfigSpec:
    seed: int = 42
    max_seq_len: int = 512
    epochs: int = 3
    per_device_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    val_split: float = 0.2
    output_dir: str = "checkpoints/mod4_peft"


@dataclass(frozen=True)
class PeftPipelineConfig:
    selected_model: ModelSelectionConfig
    quantization: QuantizationConfig
    lora: LoRAConfigSpec
    training: TrainingConfigSpec

    def validate(self) -> None:
        if not self.selected_model.model_id.strip():
            raise ValueError("selected_model.model_id must not be empty.")
        if not self.selected_model.licence.strip():
            raise ValueError("selected_model.licence must not be empty.")
        if self.selected_model.approx_params_billions <= 0:
            raise ValueError("selected_model.approx_params_billions must be > 0.")
        if self.quantization.bnb_4bit_quant_type not in {"nf4", "fp4"}:
            raise ValueError("bnb_4bit_quant_type must be 'nf4' or 'fp4'.")
        if self.quantization.compute_dtype not in {"bfloat16", "float16", "float32"}:
            raise ValueError("compute_dtype must be one of: bfloat16, float16, float32.")
        if self.lora.r < 1 or self.lora.lora_alpha < 1:
            raise ValueError("LoRA r and lora_alpha must be >= 1.")
        if not (0.0 <= self.lora.lora_dropout < 1.0):
            raise ValueError("lora_dropout must be in [0.0, 1.0).")
        if not self.lora.target_modules:
            raise ValueError("lora.target_modules must not be empty.")
        if self.training.max_seq_len < 32:
            raise ValueError("training.max_seq_len must be >= 32.")
        if self.training.epochs < 1 or self.training.per_device_batch_size < 1:
            raise ValueError("epochs and per_device_batch_size must be >= 1.")
        if self.training.gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be >= 1.")
        if self.training.learning_rate <= 0.0:
            raise ValueError("learning_rate must be > 0.")
        if not (0.0 < self.training.val_split < 0.5):
            raise ValueError("val_split must be in (0.0, 0.5).")


def load_peft_config(config_path: str | Path) -> PeftPipelineConfig:
    raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
    lora_raw = dict(raw["lora"])
    if isinstance(lora_raw.get("target_modules"), list):
        lora_raw["target_modules"] = tuple(str(m) for m in lora_raw["target_modules"])

    cfg = PeftPipelineConfig(
        selected_model=ModelSelectionConfig(**raw["selected_model"]),
        quantization=QuantizationConfig(**raw["quantization"]),
        lora=LoRAConfigSpec(**lora_raw),
        training=TrainingConfigSpec(**raw["training"]),
    )
    cfg.validate()
    return cfg


def _norm_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def load_feedback_pairs(data_path: str | Path | None) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    raw_pairs: list[tuple[str, str]] = []
    source = "builtin_seed_feedback_v1"

    if data_path is None:
        raw_pairs = list(_SEED_FEEDBACK_PAIRS)
    else:
        path = Path(data_path)
        if not path.exists():
            raise FileNotFoundError(f"Feedback dataset not found: {path}")
        source = str(path)
        for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            prompt = row.get("prompt") or row.get("instruction") or row.get("question")
            response = row.get("response") or row.get("output") or row.get("completion")
            if not prompt or not response:
                raise ValueError(
                    f"Line {line_no} in {path} must contain prompt/instruction/question and response/output/completion."
                )
            raw_pairs.append((str(prompt), str(response)))

    cleaned: list[tuple[str, str]] = []
    seen_prompts: set[str] = set()
    dropped_duplicates = 0

    for prompt, response in raw_pairs:
        p, r = _norm_text(prompt), _norm_text(response)
        if not p or not r:
            continue
        key = p.lower()
        if key in seen_prompts:
            dropped_duplicates += 1
            continue
        seen_prompts.add(key)
        cleaned.append((p, r))

    if len(cleaned) < 2:
        raise ValueError("Need at least 2 unique feedback pairs for train/val splitting.")

    digest_src = "\n".join(f"{p}\t{r}" for p, r in cleaned).encode("utf-8")
    meta = {
        "source": source,
        "raw_rows": len(raw_pairs),
        "cleaned_rows": len(cleaned),
        "dropped_duplicates": dropped_duplicates,
        "sha256": hashlib.sha256(digest_src).hexdigest(),
    }
    return cleaned, meta


def check_eval_leakage(
    train_pairs: Sequence[tuple[str, str]],
    eval_path: str | Path | None,
) -> int:
    """Ensure zero normalized prompt overlap with the held-out evaluation Q&A file."""
    if eval_path is None:
        return 0
    path = Path(eval_path)
    if not path.exists():
        raise FileNotFoundError(f"Held-out evaluation file not found: {path}")

    eval_questions: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        q = _norm_text(str(row.get("question", ""))).lower()
        if q:
            eval_questions.add(q)

    overlap = sum(1 for p, _ in train_pairs if p.lower() in eval_questions)
    if overlap > 0:
        raise RuntimeError(f"Train/eval leakage detected: {overlap} prompt(s) overlap with {path}.")
    return overlap


def split_feedback_pairs(
    pairs: Sequence[tuple[str, str]],
    *,
    val_split: float,
    seed: int,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    shuffled = list(pairs)
    random.Random(seed).shuffle(shuffled)
    val_count = max(1, int(round(len(shuffled) * val_split)))
    val_count = min(val_count, len(shuffled) - 1)
    return shuffled[val_count:], shuffled[:val_count]


def estimate_qlora_budget(cfg: PeftPipelineConfig) -> dict[str, Any]:
    """Provide rough parameter/memory sizing without loading weights."""
    total_params = cfg.selected_model.approx_params_billions * 1e9
    # Heuristic: LoRA r=16 on all linear attention/MLP projections typically trains ~0.8-1.5%
    ratio_estimate = min(0.05, 0.0006 * cfg.lora.r * (len(cfg.lora.target_modules) / 7.0))
    trainable_params = int(total_params * ratio_estimate)
    effective_batch = cfg.training.per_device_batch_size * cfg.training.gradient_accumulation_steps
    return {
        "approx_total_params": int(total_params),
        "approx_trainable_lora_params": trainable_params,
        "trainable_pct_estimate": round(ratio_estimate * 100.0, 2),
        "effective_batch_size": effective_batch,
        "memory_estimate_gb": dict(cfg.selected_model.memory_estimate_gb),
    }


def _format_sft_example(prompt: str, response: str) -> str:
    return (
        "### System\n"
        "You are an ML concept tutor. Give concise, accurate diagnostic feedback.\n\n"
        f"### Learner Question\n{prompt}\n\n"
        f"### Tutor Feedback\n{response}"
    )


def run_peft_training(
    cfg: PeftPipelineConfig,
    *,
    data_path: str | Path | None = None,
    eval_path: str | Path | None = "services/mod4_finetune/heldout_eval_qa.jsonl",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Validate offline PEFT/QLoRA config/data and optionally fine-tune with GPU libraries."""
    cfg.validate()
    pairs, data_meta = load_feedback_pairs(data_path)
    leakage_count = check_eval_leakage(pairs, eval_path)
    train_pairs, val_pairs = split_feedback_pairs(
        pairs,
        val_split=cfg.training.val_split,
        seed=cfg.training.seed,
    )
    budget = estimate_qlora_budget(cfg)

    summary: dict[str, Any] = {
        "model_id": cfg.selected_model.model_id,
        "licence": cfg.selected_model.licence,
        "offline_only": cfg.selected_model.offline_only,
        "local_weights_dir": cfg.selected_model.local_weights_dir,
        "quantization": asdict(cfg.quantization),
        "lora": {**asdict(cfg.lora), "target_modules": list(cfg.lora.target_modules)},
        "training": asdict(cfg.training),
        "budget_estimate": budget,
        "dataset": {
            **data_meta,
            "train_examples": len(train_pairs),
            "val_examples": len(val_pairs),
            "eval_leakage_overlap": leakage_count,
        },
        "dry_run": dry_run,
        "training_curve": [],
    }
    if dry_run:
        return summary

    try:
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        raise RuntimeError(
            "Offline PEFT training requires torch, transformers, peft, and bitsandbytes "
            "(see services/mod4_finetune/requirements-train.txt). Use --dry-run on CPU-only machines."
        ) from exc

    weights_path = Path(cfg.selected_model.local_weights_dir)
    if cfg.selected_model.offline_only and not weights_path.exists():
        raise FileNotFoundError(
            f"Offline mode enabled, but local weights directory not found: {weights_path}. "
            "Download the model locally (never commit weights to Git)."
        )

    model_src = str(weights_path) if cfg.selected_model.offline_only else cfg.selected_model.model_id
    compute_dtype = getattr(torch, cfg.quantization.compute_dtype)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=cfg.quantization.load_in_4bit,
        bnb_4bit_quant_type=cfg.quantization.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=cfg.quantization.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_src, local_files_only=cfg.selected_model.offline_only)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        model_src,
        quantization_config=bnb_config,
        device_map="auto",
        local_files_only=cfg.selected_model.offline_only,
    )
    base_model = prepare_model_for_kbit_training(base_model)
    lora_cfg = LoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.lora_alpha,
        lora_dropout=cfg.lora.lora_dropout,
        target_modules=list(cfg.lora.target_modules),
        bias=cfg.lora.bias,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)

    torch.manual_seed(cfg.training.seed)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )

    def _encode(items: Sequence[tuple[str, str]]) -> list[dict[str, Any]]:
        encoded = []
        for p, r in items:
            tok = tokenizer(
                _format_sft_example(p, r),
                truncation=True,
                max_length=cfg.training.max_seq_len,
                padding="max_length",
                return_tensors="pt",
            )
            labels = tok["input_ids"].clone()
            labels[tok["attention_mask"] == 0] = -100
            encoded.append({**tok, "labels": labels})
        return encoded

    train_enc = _encode(train_pairs)
    val_enc = _encode(val_pairs)
    device = next(model.parameters()).device

    for epoch in range(1, cfg.training.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss_sum = 0.0
        for step, sample in enumerate(train_enc, start=1):
            batch = {k: v.to(device) for k, v in sample.items()}
            out = model(**batch)
            loss = out.loss / cfg.training.gradient_accumulation_steps
            loss.backward()
            train_loss_sum += float(out.loss.item())
            if step % cfg.training.gradient_accumulation_steps == 0 or step == len(train_enc):
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        avg_train_loss = train_loss_sum / max(1, len(train_enc))
        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for sample in val_enc:
                batch = {k: v.to(device) for k, v in sample.items()}
                val_loss_sum += float(model(**batch).loss.item())
        avg_val_loss = val_loss_sum / max(1, len(val_enc))

        summary["training_curve"].append(
            {
                "epoch": epoch,
                "train_loss": round(avg_train_loss, 4),
                "val_loss": round(avg_val_loss, 4),
            }
        )

    output_dir = Path(cfg.training.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = output_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    (output_dir / "training_curve.json").write_text(
        json.dumps(summary["training_curve"], indent=2),
        encoding="utf-8",
    )
    (output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["adapter_dir"] = str(adapter_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline PEFT/QLoRA fine-tuning runner (Module 4).")
    parser.add_argument(
        "--config",
        default="services/mod4_finetune/model_config.json",
        help="Path to offline model & QLoRA config JSON.",
    )
    parser.add_argument("--data", default=None, help="Optional JSONL feedback dataset.")
    parser.add_argument(
        "--eval-file",
        default="services/mod4_finetune/heldout_eval_qa.jsonl",
        help="Held-out Q&A file checked for train/eval leakage.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config, memory estimate, data cleaning, and leakage check without GPU/weights.",
    )
    args = parser.parse_args()

    cfg = load_peft_config(args.config)
    result = run_peft_training(
        cfg,
        data_path=args.data,
        eval_path=args.eval_file,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
