"""Base vs. fine-tuned evaluation runner for Module 4 (>= 20 held-out ML Q&A cases).

Produces side-by-side comparison output (JSON + Markdown table), token-overlap F1,
required-keyword rubric recall, win/tie/loss tallies, and formatted training curve
logs from `training_curve.json` / `run_summary.json`.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

MIN_HELDOUT_CASES = 20
_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class HeldoutCase:
    case_id: str
    topic: str
    question: str
    reference_answer: str
    required_keywords: tuple[str, ...]


def load_heldout_cases(
    eval_path: str | Path,
    *,
    min_cases: int = MIN_HELDOUT_CASES,
) -> list[HeldoutCase]:
    """Load and validate held-out ML Q&A cases."""
    path = Path(eval_path)
    if not path.exists():
        raise FileNotFoundError(f"Held-out evaluation file not found: {path}")

    cases: list[HeldoutCase] = []
    seen_ids: set[str] = set()
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        row = json.loads(line)
        case_id = str(row.get("id", "")).strip()
        topic = str(row.get("topic", "general")).strip()
        question = str(row.get("question", "")).strip()
        ref = str(row.get("reference_answer", "")).strip()
        keywords = tuple(str(k).strip().lower() for k in row.get("required_keywords", []) if str(k).strip())
        if not case_id or not question or not ref:
            raise ValueError(f"Line {line_no} in {path} is missing id, question, or reference_answer.")
        if case_id in seen_ids:
            raise ValueError(f"Duplicate held-out case id '{case_id}' in {path}.")
        seen_ids.add(case_id)
        cases.append(
            HeldoutCase(
                case_id=case_id,
                topic=topic,
                question=question,
                reference_answer=ref,
                required_keywords=keywords,
            )
        )

    if len(cases) < min_cases:
        raise ValueError(f"Held-out evaluation requires >= {min_cases} cases (found {len(cases)}).")
    return cases


def load_predictions_map(preds_path: str | Path) -> dict[str, str]:
    """Load JSONL predictions keyed by `id` -> `answer`."""
    path = Path(preds_path)
    if not path.exists():
        raise FileNotFoundError(f"Predictions file not found: {path}")
    mapping: dict[str, str] = {}
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        row = json.loads(line)
        case_id = str(row.get("id", "")).strip()
        answer = str(row.get("answer", "")).strip()
        if not case_id:
            raise ValueError(f"Line {line_no} in {path} is missing 'id'.")
        mapping[case_id] = answer
    return mapping


def token_f1(prediction: str, reference: str) -> float:
    pred_tokens = _TOKEN_RE.findall(prediction.lower())
    ref_tokens = _TOKEN_RE.findall(reference.lower())
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    return round(2.0 * precision * recall / (precision + recall), 4)


def keyword_recall(prediction: str, required_keywords: Sequence[str]) -> float:
    if not required_keywords:
        return 1.0
    pred_lower = prediction.lower()
    hits = sum(1 for kw in required_keywords if kw in pred_lower)
    return round(hits / len(required_keywords), 4)


def _combined_score(f1: float, kw: float) -> float:
    return round(0.5 * f1 + 0.5 * kw, 4)


def evaluate_comparison(
    cases: Sequence[HeldoutCase],
    *,
    base_predictions: dict[str, str],
    finetuned_predictions: dict[str, str],
    training_curve: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compare base vs. fine-tuned answers side by side across all held-out cases."""
    rows: list[dict[str, Any]] = []
    wins = 0
    ties = 0
    losses = 0

    for case in cases:
        base_ans = base_predictions.get(case.case_id, "")
        ft_ans = finetuned_predictions.get(case.case_id, "")

        base_f1 = token_f1(base_ans, case.reference_answer)
        base_kw = keyword_recall(base_ans, case.required_keywords)
        base_score = _combined_score(base_f1, base_kw)

        ft_f1 = token_f1(ft_ans, case.reference_answer)
        ft_kw = keyword_recall(ft_ans, case.required_keywords)
        ft_score = _combined_score(ft_f1, ft_kw)

        if ft_score > base_score:
            winner = "finetuned"
            wins += 1
        elif ft_score < base_score:
            winner = "base"
            losses += 1
        else:
            winner = "tie"
            ties += 1

        rows.append(
            {
                "id": case.case_id,
                "topic": case.topic,
                "question": case.question,
                "base_answer": base_ans,
                "finetuned_answer": ft_ans,
                "base_token_f1": base_f1,
                "base_keyword_recall": base_kw,
                "base_score": base_score,
                "finetuned_token_f1": ft_f1,
                "finetuned_keyword_recall": ft_kw,
                "finetuned_score": ft_score,
                "delta": round(ft_score - base_score, 4),
                "winner": winner,
            }
        )

    n = len(cases)
    summary = {
        "total_cases": n,
        "base_mean_token_f1": round(sum(r["base_token_f1"] for r in rows) / n, 4),
        "base_mean_keyword_recall": round(sum(r["base_keyword_recall"] for r in rows) / n, 4),
        "base_mean_score": round(sum(r["base_score"] for r in rows) / n, 4),
        "finetuned_mean_token_f1": round(sum(r["finetuned_token_f1"] for r in rows) / n, 4),
        "finetuned_mean_keyword_recall": round(sum(r["finetuned_keyword_recall"] for r in rows) / n, 4),
        "finetuned_mean_score": round(sum(r["finetuned_score"] for r in rows) / n, 4),
        "wins_finetuned": wins,
        "ties": ties,
        "losses_finetuned": losses,
    }
    return {
        "summary": summary,
        "training_curve": list(training_curve or []),
        "comparisons": rows,
    }


def load_training_curve(curve_path: str | Path | None) -> list[dict[str, Any]]:
    """Read `training_curve.json` (list) or `run_summary.json` (dict with `training_curve`)."""
    if curve_path is None:
        return []
    path = Path(curve_path)
    if not path.exists():
        raise FileNotFoundError(f"Training curve file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("training_curve"), list):
        return list(data["training_curve"])
    raise ValueError(f"Unrecognized training curve JSON format in {path}.")


def format_training_curve_markdown(curve: Sequence[dict[str, Any]]) -> str:
    if not curve:
        return "_No training curve provided yet (offline GPU run pending)._"
    lines = ["| Epoch | Train Loss | Val Loss | Delta (Val - Train) |", "| :--- | ---: | ---: | ---: |"]
    for point in curve:
        epoch = point.get("epoch", "?")
        tr = float(point.get("train_loss", 0.0))
        va = float(point.get("val_loss", 0.0))
        lines.append(f"| {epoch} | {tr:.4f} | {va:.4f} | {va - tr:+.4f} |")
    return "\n".join(lines)


def render_markdown_report(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        "# Module 4 Evaluation Report: Base vs. Fine-Tuned",
        "",
        f"- **Held-out cases:** {s['total_cases']}",
        f"- **Base mean score (F1 / KW):** {s['base_mean_score']:.4f} ({s['base_mean_token_f1']:.4f} / {s['base_mean_keyword_recall']:.4f})",
        f"- **Fine-tuned mean score (F1 / KW):** {s['finetuned_mean_score']:.4f} ({s['finetuned_mean_token_f1']:.4f} / {s['finetuned_mean_keyword_recall']:.4f})",
        f"- **Outcome (FT vs. Base):** {s['wins_finetuned']} wins / {s['ties']} ties / {s['losses_finetuned']} losses",
        "",
        "## Training Curve",
        "",
        format_training_curve_markdown(report.get("training_curve", [])),
        "",
        "## Side-by-Side Comparison",
        "",
        "| ID | Topic | Base Score | FT Score | Delta | Winner |",
        "| :--- | :--- | ---: | ---: | ---: | :--- |",
    ]
    for row in report["comparisons"]:
        lines.append(
            f"| {row['id']} | {row['topic']} | {row['base_score']:.4f} | "
            f"{row['finetuned_score']:.4f} | {row['delta']:+.4f} | {row['winner']} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate base vs. fine-tuned answers on >= 20 held-out ML Q&A cases.")
    parser.add_argument(
        "--eval-file",
        default="services/mod4_finetune/heldout_eval_qa.jsonl",
        help="Path to held-out Q&A JSONL (>= 20 cases).",
    )
    parser.add_argument("--base-preds", default=None, help="JSONL predictions from base model ({id, answer}).")
    parser.add_argument("--finetuned-preds", default=None, help="JSONL predictions from fine-tuned adapter ({id, answer}).")
    parser.add_argument("--curve", default=None, help="Optional training_curve.json or run_summary.json path.")
    parser.add_argument("--format", choices=("json", "markdown"), default="json")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate held-out Q&A set and scoring pipeline without model predictions (no fabricated FT scores).",
    )
    args = parser.parse_args()

    cases = load_heldout_cases(args.eval_file)
    curve = load_training_curve(args.curve)

    if args.dry_run or not (args.base_preds and args.finetuned_preds):
        empty_preds = {c.case_id: "" for c in cases}
        report = evaluate_comparison(
            cases,
            base_predictions=empty_preds,
            finetuned_predictions=empty_preds,
            training_curve=curve,
        )
        report["dry_run"] = True
        report["note"] = "Dry-run validated held-out Q&A schema and scoring runner; supply --base-preds and --finetuned-preds for real model scores."
    else:
        base_map = load_predictions_map(args.base_preds)
        ft_map = load_predictions_map(args.finetuned_preds)
        report = evaluate_comparison(
            cases,
            base_predictions=base_map,
            finetuned_predictions=ft_map,
            training_curve=curve,
        )
        report["dry_run"] = False

    if args.format == "markdown":
        print(render_markdown_report(report))
    else:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
