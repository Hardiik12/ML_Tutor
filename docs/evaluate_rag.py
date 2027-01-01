import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "rag_eval_questions.json", encoding="utf-8") as f:
    questions = json.load(f)


def normalize(text):
    return set(re.findall(r"\b[a-z0-9]+\b", text.lower()))


def evaluate():
    results = []

    for item in questions:
        expected = set(item["expected_keywords"])

        # Placeholder until Module 3 retrieval is implemented.
        retrieved_chunks = []

        retrieved_text = " ".join(retrieved_chunks).lower()

        hit = any(keyword.lower() in retrieved_text for keyword in expected)

        results.append({
            "id": item["id"],
            "question": item["question"],
            "retrieval_hit": hit,
            "faithfulness_score": None,
            "status": "retrieval_not_connected"
        })

    total = len(results)
    hits = sum(result["retrieval_hit"] for result in results)

    report = {
        "total_questions": total,
        "retrieval_hits": hits,
        "retrieval_hit_rate": round(hits / total, 4) if total else 0,
        "faithfulness_score": None,
        "note": "Retrieval and generation are not connected yet. Faithfulness requires retrieved context and generated answers.",
        "results": results
    }

    output = BASE_DIR / "rag_eval_report.json"

    with open(output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"\nReport saved to: {output}")


if __name__ == "__main__":
    evaluate()
