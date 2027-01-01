"""Generate base vs. fine-tuned JSONL predictions on the 24 held-out Q&A cases.

Run this on your GPU host after `train_peft.py` finishes saving the LoRA adapter
to `checkpoints/mod4_peft/adapter/`. Feeds directly into `eval_compare.py`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from services.mod4_finetune.eval_compare import load_heldout_cases
from services.mod4_finetune.train_peft import load_peft_config


def _format_prompt(question: str) -> str:
    return (
        "### System\n"
        "You are an ML concept tutor. Give concise, accurate diagnostic feedback.\n\n"
        f"### Learner Question\n{question}\n\n"
        "### Tutor Feedback\n"
    )


def _generate_all(model, tokenizer, cases, max_new_tokens: int) -> list[dict[str, str]]:
    import torch

    rows: list[dict[str, str]] = []
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        for case in cases:
            inputs = tokenizer(_format_prompt(case.question), return_tensors="pt").to(device)
            prompt_len = inputs["input_ids"].shape[1]
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            answer = tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True).strip()
            rows.append({"id": case.case_id, "answer": answer})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate base & fine-tuned predictions for Mod 4 eval.")
    parser.add_argument("--config", default="services/mod4_finetune/model_config.json")
    parser.add_argument("--eval-file", default="services/mod4_finetune/heldout_eval_qa.jsonl")
    parser.add_argument("--adapter-dir", default="checkpoints/mod4_peft/adapter")
    parser.add_argument("--base-out", default="data/base_preds.jsonl")
    parser.add_argument("--ft-out", default="data/ft_preds.jsonl")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    args = parser.parse_args()

    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        raise RuntimeError("Install services/mod4_finetune/requirements-train.txt on a GPU host.") from exc

    cfg = load_peft_config(args.config)
    cases = load_heldout_cases(args.eval_file)
    model_dir = Path(cfg.selected_model.local_weights_dir)
    model_src = str(model_dir) if cfg.selected_model.offline_only else cfg.selected_model.model_id

    bnb = BitsAndBytesConfig(
        load_in_4bit=cfg.quantization.load_in_4bit,
        bnb_4bit_quant_type=cfg.quantization.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=cfg.quantization.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=getattr(torch, cfg.quantization.compute_dtype),
    )
    tokenizer = AutoTokenizer.from_pretrained(model_src, local_files_only=cfg.selected_model.offline_only)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        model_src,
        quantization_config=bnb,
        device_map="auto",
        local_files_only=cfg.selected_model.offline_only,
    )
    base_rows = _generate_all(base_model, tokenizer, cases, args.max_new_tokens)

    ft_model = PeftModel.from_pretrained(base_model, args.adapter_dir)
    ft_rows = _generate_all(ft_model, tokenizer, cases, args.max_new_tokens)

    for path_str, rows in ((args.base_out, base_rows), (args.ft_out, ft_rows)):
        out_path = Path(path_str)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        print(f"Wrote {len(rows)} predictions to {out_path}")


if __name__ == "__main__":
    main()
