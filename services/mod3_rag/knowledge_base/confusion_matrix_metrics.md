# Confusion Matrix and Classification Metrics

Source: Original educational content authored for ML Tutor.
Content licence: CC0-1.0.
Reference title: Model Evaluation: Confusion Matrix and Classification Metrics.
Reference URL: https://scikit-learn.org/stable/modules/model_evaluation.html
Reference project licence: BSD-3-Clause (scikit-learn project).
Topic: Binary classification evaluation.

## Confusion matrix
A binary confusion matrix contains four outcomes:

- True Positive (TP): Positive case correctly predicted positive.
- True Negative (TN): Negative case correctly predicted negative.
- False Positive (FP): Negative case incorrectly predicted positive.
- False Negative (FN): Positive case incorrectly predicted negative.

## Metrics

Precision = TP / (TP + FP)

Precision answers: Of all predicted positives, how many were actually positive?

Recall = TP / (TP + FN)

Recall answers: Of all actual positives, how many did the model find?

F1-score = 2 * Precision * Recall / (Precision + Recall)

F1 balances precision and recall through their harmonic mean.

Accuracy = (TP + TN) / (TP + TN + FP + FN)

## Worked example

Suppose TP=40, TN=50, FP=10 and FN=20.

Precision = 40/50 = 0.80.

Recall = 40/60 = 0.667.

F1 = 2 * 0.80 * 0.667 / (0.80 + 0.667) = approximately 0.727.

Accuracy = 90/120 = 0.75.

## When to use which metric
Precision matters when false positives are costly. Recall matters when missing positive cases is costly. F1 is useful when both error types matter. For imbalanced datasets, accuracy alone can be misleading.

PR-AUC summarizes the precision-recall trade-off across classification thresholds.
