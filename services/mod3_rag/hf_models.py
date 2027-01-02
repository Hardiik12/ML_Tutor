"""Optional local Hugging Face models for Module 3 RAG (offline/CPU-friendly).

- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` (384-dim normalized)
- Grounded generation: `google/flan-t5-small` (seq2seq, CPU-friendly)

Both load lazily only when installed (e.g., `.venv-train/` Python 3.11 + torch)
and enabled by env vars (`RAG_EMBEDDER`, `RAG_GENERATOR`).
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any, Callable, Sequence

DEFAULT_HF_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_HF_GEN_MODEL = "google/flan-t5-small"

EmbedderFn = Callable[[Sequence[str]], list[list[float]]]


def hf_embeddings_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401

        return True
    except ImportError:
        return False


def hf_generator_available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401

        return True
    except ImportError:
        return False


@lru_cache(maxsize=2)
def _load_sentence_transformer(model_name: str) -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device="cpu")


def get_hf_embedder(model_name: str | None = None) -> tuple[EmbedderFn, str] | None:
    """Return `(embedder_fn, name)` for SentenceTransformer, or `None` if disabled/unavailable."""
    mode = os.getenv("RAG_EMBEDDER", "auto").strip().lower()
    if mode in {"hashed", "tfidf", "local"}:
        return None
    if not hf_embeddings_available():
        return None
    chosen = (model_name or os.getenv("MOD3_EMBEDDING_MODEL") or DEFAULT_HF_EMBED_MODEL).strip()
    model = _load_sentence_transformer(chosen)

    def _embed(texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs = model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        return [[float(x) for x in row] for row in vecs]

    return _embed, chosen


@lru_cache(maxsize=2)
def _load_flan_t5(model_name: str) -> tuple[Any, Any]:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    model.eval()
    return tokenizer, model


def generate_flan_t5_answer(
    question: str,
    citations: Sequence[dict[str, Any]],
    *,
    model_name: str | None = None,
    max_new_tokens: int = 120,
) -> str | None:
    """Generate a grounded answer from retrieved chunks using FLAN-T5 on CPU."""
    mode = os.getenv("RAG_GENERATOR", "auto").strip().lower()
    if mode in {"extractive", "sklearn", "off", "none"}:
        return None
    if not citations or not hf_generator_available():
        return None

    import torch

    chosen = (model_name or os.getenv("MOD3_GENERATOR_MODEL") or DEFAULT_HF_GEN_MODEL).strip()
    tokenizer, model = _load_flan_t5(chosen)

    context_blocks = [
        str(c.get("snippet") or "").strip()
        for c in citations[:3]
        if str(c.get("snippet") or "").strip()
    ]
    if not context_blocks:
        return None

    prompt = (
        "Answer the question concisely in one or two sentences using only the facts below.\n\n"
        + "\n".join(context_blocks)
        + f"\n\nQuestion: {question}\nAnswer:"
    )
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=2,
            no_repeat_ngram_size=3,
        )
    text = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
    if not text:
        return None
    refs = ", ".join(f"[{idx}: {c['source_id']}]" for idx, c in enumerate(citations[:3], start=1))
    return f"{text} (Sources: {refs})"
