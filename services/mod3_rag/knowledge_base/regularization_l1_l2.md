# L1 and L2 Regularization

Source: Original educational content authored for ML Tutor.
Content licence: CC0-1.0.
Reference title: Linear Models: Ridge and Lasso.
Reference URL: https://scikit-learn.org/stable/modules/linear_model.html
Reference project licence: BSD-3-Clause (scikit-learn project).
Topic: Model regularization.

## Why regularization?
Regularization discourages overly complex models and can reduce overfitting by adding a penalty to the training objective.

## L1 regularization
L1 adds the sum of absolute parameter values to the loss:

Objective = Original Loss + lambda * sum(abs(w))

L1 can drive some coefficients exactly to zero. This creates sparse models and can perform a form of feature selection.

## L2 regularization
L2 adds the sum of squared parameter values:

Objective = Original Loss + lambda * sum(w^2)

L2 generally shrinks coefficients toward zero without usually making them exactly zero.

## Main differences
- L1 uses absolute values and can produce sparse coefficients.
- L2 uses squared values and spreads shrinkage across coefficients.
- Both use a regularization strength parameter, commonly called lambda.
- A larger penalty generally applies stronger constraints to model parameters.

## Choosing
L1 can be useful when many features may be irrelevant. L2 is a common default when many features contribute gradually. The best choice should be determined using validation data.
