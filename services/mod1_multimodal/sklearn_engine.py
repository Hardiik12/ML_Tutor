"""Offline scikit-learn ML concept classifier & similarity ranker (Module 1).

Uses `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` +
`LogisticRegression` trained directly on the project's 120-row ML concept
dataset (`services/mod2_transformers/datasets/classifier_dataset.jsonl`) with
zero external API calls and zero committed binary pickle artifacts.
"""

from __future__ import annotations

import inspect
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_DATASET = (
    _REPO_ROOT / "services" / "mod2_transformers" / "datasets" / "classifier_dataset.jsonl"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

_FALLBACK_SAMPLES: tuple[tuple[str, str], ...] = (
    ("validation loss rising while training loss drops overfitting dropout l2 early stopping", "overfitting_regularization"),
    ("underfitting high bias both train and validation loss high increase capacity", "bias_variance_tradeoff"),
    ("learning rate too large gradient descent oscillates diverges sgd adam", "gradient_descent_learning_rate"),
    ("backpropagation chain rule vanishing exploding gradient sigmoid relu skip connection", "backpropagation_gradients"),
    ("class imbalance confusion matrix precision recall f1 pr-auc accuracy misleading", "class_imbalance_metrics"),
    ("transformer self attention softmax sqrt d_k positional encoding query key value", "transformers_attention"),
)


def _load_training_rows(dataset_path: Path = _DEFAULT_DATASET) -> tuple[list[str], list[str], str]:
    if dataset_path.exists():
        texts: list[str] = []
        labels: list[str] = []
        for raw in dataset_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            row = json.loads(line)
            text = str(row.get("text") or "").strip()
            label = str(row.get("label") or "").strip()
            if text and label:
                texts.append(text)
                labels.append(label)
        if texts and len(set(labels)) >= 2:
            return texts, labels, str(dataset_path.relative_to(_REPO_ROOT))
    return [t for t, _ in _FALLBACK_SAMPLES], [l for _, l in _FALLBACK_SAMPLES], "builtin_fallback"


def _build_pipeline() -> Pipeline:
    lr_kwargs: dict[str, Any] = {"max_iter": 1000, "random_state": 42}
    if "alpha" in inspect.signature(LogisticRegression.__init__).parameters:
        lr_kwargs["alpha"] = 0.25
    else:
        lr_kwargs["C"] = 4.0
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    token_pattern=r"(?u)\b[a-zA-Z0-9_]+\b",
                ),
            ),
            (
                "clf",
                LogisticRegression(**lr_kwargs),
            ),
        ]
    )


@lru_cache(maxsize=1)
def get_classifier_pipeline() -> tuple[Pipeline, list[str], str]:
    texts, labels, source = _load_training_rows()
    pipe = _build_pipeline()
    pipe.fit(texts, labels)
    return pipe, list(pipe.classes_), source


def classify_ml_concept(text: str) -> tuple[str, float, dict[str, float]]:
    """Classify an ML learner query/transcript using TF-IDF + LogisticRegression."""
    cleaned = (text or "").strip()
    pipe, classes, _source = get_classifier_pipeline()
    if not cleaned:
        uniform = round(1.0 / max(1, len(classes)), 4)
        return "general_ml_query", 0.0, {c: uniform for c in classes}

    # Check whether any learned TF-IDF term actually appeared in the query.
    vec = pipe.named_steps["tfidf"].transform([cleaned])
    if vec.nnz == 0:
        uniform = round(1.0 / max(1, len(classes)), 4)
        return "general_ml_query", 0.0, {c: uniform for c in classes}

    probs = pipe.predict_proba([cleaned])[0]
    scores = {label: round(float(p), 4) for label, p in zip(classes, probs)}
    best_label = max(scores.items(), key=lambda kv: kv[1])[0]
    return best_label, scores[best_label], scores


def rank_texts_by_tfidf(query: str, documents: list[str], top_k: int = 3) -> list[tuple[int, float]]:
    """Rank candidate documents/sentences by scikit-learn TF-IDF cosine similarity."""
    if not query.strip() or not documents:
        return []
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        sublinear_tf=True,
        stop_words="english",
    )
    matrix = vectorizer.fit_transform(documents + [query])
    sims = cosine_similarity(matrix[-1:], matrix[:-1]).flatten()
    ranked = sorted(enumerate(sims.tolist()), key=lambda pair: pair[1], reverse=True)
    return [(idx, round(float(score), 4)) for idx, score in ranked[:top_k] if score > 0.0]


def evaluate_sklearn_classifier() -> dict[str, Any]:
    """Run stratified train/val/test + 5-fold CV evaluation on the ML dataset."""
    texts, labels, source = _load_training_rows()
    x_train, x_temp, y_train, y_temp = train_test_split(
        texts, labels, test_size=0.30, stratify=labels, random_state=42
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )

    pipe = _build_pipeline()
    pipe.fit(x_train, y_train)
    val_preds = pipe.predict(x_val)
    test_preds = pipe.predict(x_test)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_acc = cross_val_score(_build_pipeline(), texts, labels, cv=cv, scoring="accuracy")
    cv_f1 = cross_val_score(_build_pipeline(), texts, labels, cv=cv, scoring="f1_macro")

    return {
        "model": "scikit-learn Pipeline(TfidfVectorizer(1-2gram, sublinear_tf) + LogisticRegression(alpha=0.25 / C=4.0))",
        "dataset_source": source,
        "total_rows": len(texts),
        "classes": sorted(set(labels)),
        "splits": {"train": len(x_train), "val": len(x_val), "test": len(x_test)},
        "val_accuracy": round(float(accuracy_score(y_val, val_preds)), 4),
        "val_macro_f1": round(float(f1_score(y_val, val_preds, average="macro")), 4),
        "test_accuracy": round(float(accuracy_score(y_test, test_preds)), 4),
        "test_macro_f1": round(float(f1_score(y_test, test_preds, average="macro")), 4),
        "cv_5fold_accuracy_mean": round(float(cv_acc.mean()), 4),
        "cv_5fold_accuracy_std": round(float(cv_acc.std()), 4),
        "cv_5fold_macro_f1_mean": round(float(cv_f1.mean()), 4),
        "cv_5fold_macro_f1_std": round(float(cv_f1.std()), 4),
    }


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]


if __name__ == "__main__":
    print(json.dumps(evaluate_sklearn_classifier(), indent=2))
