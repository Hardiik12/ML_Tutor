"""Evaluate Module 3 RAG retrieval hit rate, faithfulness (20 ML Qs), and abstentions."""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from services.mod3_rag.ingest_retrieve import (  # noqa: E402
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MIN_SCORE,
    DEFAULT_OVERLAP,
    DEFAULT_TOP_K,
    LocalJsonVectorStore,
    chunk_documents,
    load_corpus_documents,
)

BASE_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = BASE_DIR / "rag_eval_questions.json"
REPORT_PATH = BASE_DIR / "rag_eval_report.json"
CORPUS_DIRS = (
    REPO_ROOT / "services" / "mod3_rag" / "knowledge_base",
    REPO_ROOT / "services" / "mod3_rag" / "sample_corpus",
)
OUT_OF_DOMAIN_QUESTIONS = (
    "medieval sourdough baking fermentation recipe",
    "fifa world cup penalty shootout rules",
    "how to prune tomato plants in summer",
    "classical guitar fingerpicking chord progression",
    "best airline baggage allowance for europe flights",
)
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "for", "from",
        "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "with",
    }
)


def _content_tokens(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if tok not in _STOPWORDS}


def _extractive_answer(citations) -> str:
    parts = []
    for cite in citations[:2]:
        snippet = (cite.snippet or "").strip()
        if snippet:
            parts.append(re.split(r"(?<=[.!?])\s+", snippet)[0])
    return " ".join(parts).strip()


def evaluate() -> dict:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    docs = []
    for folder in CORPUS_DIRS:
        if folder.exists():
            docs.extend(load_corpus_documents(folder))

    chunks = chunk_documents(docs, chunk_size=DEFAULT_CHUNK_SIZE, overlap=DEFAULT_OVERLAP)
    source_formats = sorted({Path(d[0].split("#", 1)[0]).suffix.lower() for d in docs})

    with tempfile.TemporaryDirectory() as tmp_dir:
        store = LocalJsonVectorStore(tmp_dir)
        store.index(chunks)

        results = []
        for item in questions:
            expected = [kw.lower() for kw in item["expected_keywords"]]
            grounded = store.retrieve_grounded(
                item["question"],
                top_k=DEFAULT_TOP_K,
                min_score=DEFAULT_MIN_SCORE,
            )
            retrieved_text = " ".join(
                f"{c.title or ''} {c.snippet or ''}" for c in grounded.citations
            ).lower()
            matched_keywords = [kw for kw in expected if kw in retrieved_text]
            keyword_recall = round(len(matched_keywords) / len(expected), 4) if expected else 1.0
            hit = bool(grounded.grounded and matched_keywords)

            answer = _extractive_answer(grounded.citations)
            ans_tokens = _content_tokens(answer)
            ctx_tokens = _content_tokens(retrieved_text)
            faithfulness = round(len(ans_tokens & ctx_tokens) / len(ans_tokens), 4) if ans_tokens else None

            results.append(
                {
                    "id": item["id"],
                    "question": item["question"],
                    "retrieval_hit": hit,
                    "abstained": grounded.abstained,
                    "keyword_recall": keyword_recall,
                    "faithfulness_score": faithfulness,
                    "top_sources": [c.source_id for c in grounded.citations[:3]],
                    "top_score": grounded.citations[0].score if grounded.citations else 0.0,
                    "status": "evaluated",
                }
            )

        abstention_checks = []
        for ood_q in OUT_OF_DOMAIN_QUESTIONS:
            g = store.retrieve_grounded(ood_q, top_k=DEFAULT_TOP_K, min_score=DEFAULT_MIN_SCORE)
            abstention_checks.append(
                {
                    "question": ood_q,
                    "abstained": g.abstained,
                    "citations_returned": len(g.citations),
                    "passed": bool(g.abstained and not g.citations),
                    "reason": g.abstention_reason,
                }
            )

    total = len(results)
    hits = sum(1 for r in results if r["retrieval_hit"])
    faith_values = [r["faithfulness_score"] for r in results if r["faithfulness_score"] is not None]
    ood_abstained = sum(1 for c in abstention_checks if c["abstained"])

    report = {
        "backend": "local_hashed_tfidf_2048",
        "corpus_sources": [str(p.relative_to(REPO_ROOT)) for p in CORPUS_DIRS if p.exists()],
        "source_formats": source_formats,
        "documents_indexed": len(docs),
        "chunks_indexed": len(chunks),
        "chunk_size": DEFAULT_CHUNK_SIZE,
        "overlap": DEFAULT_OVERLAP,
        "top_k": DEFAULT_TOP_K,
        "min_score": DEFAULT_MIN_SCORE,
        "total_questions": total,
        "retrieval_hits": hits,
        "retrieval_hit_rate": round(hits / total, 4) if total else 0.0,
        "mean_keyword_recall": round(sum(r["keyword_recall"] for r in results) / total, 4) if total else 0.0,
        "faithfulness_score": round(sum(faith_values) / len(faith_values), 4) if faith_values else None,
        "out_of_domain_abstention_rate": round(ood_abstained / len(abstention_checks), 4) if abstention_checks else 0.0,
        "ood_checks_passed": sum(1 for c in abstention_checks if c["passed"]),
        "ood_checks_total": len(abstention_checks),
        "ood_checks_all_passed": bool(abstention_checks) and all(c["passed"] for c in abstention_checks),
        "abstention_checks": abstention_checks,
        "note": (
            "Evaluated offline across mixed knowledge sources (.md, .json, .csv) using hashed "
            "unigram+bigram embeddings and extractive citation-grounded synthesis."
        ),
        "results": results,
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    summary = evaluate()
    print(json.dumps({k: v for k, v in summary.items() if k not in {"results"}}, indent=2))
    print(f"\nReport saved to: {REPORT_PATH}")
