# Module 4 Offline Open-Source Model Selection

No pretrained model weights are prescribed by the prompt or committed to Git. For offline PEFT/QLoRA fine-tuning of ML concept explanation feedback, **`Qwen/Qwen2.5-3B-Instruct`** is configured as the default candidate in [model_config.json](model_config.json).

## Candidate Comparison

| Criterion | `Qwen/Qwen2.5-3B-Instruct` *(Selected)* | `microsoft/Phi-3.5-mini-instruct` | `meta-llama/Llama-3.2-3B-Instruct` |
| :--- | :--- | :--- | :--- |
| **Size (approx.)** | ~3.09B dense params | ~3.82B dense params | ~3.21B dense params |
| **Licence** | **Apache-2.0** (permissive academic & commercial reuse, no gated approval) | MIT (permissive) | Llama 3.2 Community Licence (gated download + redistribution terms) |
| **Domain Fit** | Strong math/STEM/code instruction following; clean concise explanations | Strong reasoning; slightly heavier prompt/formatting quirks | Good general chat; weaker zero-shot math/ML rubric formatting than Qwen2.5-3B |
| **Memory (4-bit QLoRA)** | ~2.1 GB base weights (NF4) + activations/adapters → fits on **8 GB VRAM** (or Colab T4 16 GB) | ~2.6 GB base weights (NF4) → slightly tighter on 8 GB VRAM | ~2.2 GB base weights (NF4) → fits on 8 GB VRAM |
| **Speed & Tooling** | Native Hugging Face `transformers` + `peft` + `bitsandbytes` support; smaller than 3.8B for faster iteration | Slightly slower per step due to 3.8B size | Fast, but requires gated HF token setup before offline caching |

## Why `Qwen/Qwen2.5-3B-Instruct`
1. **Size vs. Quality:** ~3.1B parameters gives reliable rubric-following for misconception feedback without 7B/8B VRAM overhead.
2. **Licence & Offline Workflow:** Apache-2.0 requires no gated click-through; weights can be fetched once into ignored `models/qwen2.5-3b-instruct/` and run with `local_files_only=True`.
3. **Domain Fit:** Performs strongly on Python, linear algebra, probability, and ML debugging phrasing.
4. **Memory Budget:** 4-bit NF4 double-quantization keeps base weights near ~2.1 GB so LoRA adapters (`r=16`, ~1–2% trainable parameters) train comfortably with `batch_size=2` and `grad_accum=4` (effective batch 8).
5. **Speed:** Compact 3B footprint keeps offline epoch turnaround practical; **exact tokens/sec and VRAM peaks must be measured on the target GPU** during Review 2/3.

## Leakage & Artifact Policy
- Base weights (`models/`), LoRA adapters (`checkpoints/`), and raw feedback logs stay outside Git (excluded via `.gitignore`).
- Keep `heldout_eval_qa.jsonl` strictly frozen for base vs. fine-tuned comparison — never include those rows in PEFT training splits.
