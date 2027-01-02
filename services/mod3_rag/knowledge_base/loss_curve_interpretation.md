# Loss Curve Interpretation

Source: Original educational content authored for ML Tutor.
Content licence: CC0-1.0.
Reference title: Learning Curves.
Reference URL: https://scikit-learn.org/stable/modules/learning_curve.html
Reference project licence: BSD-3-Clause (scikit-learn project).
Topic: Training and validation loss.

## What is a loss curve?
A loss curve plots model error against training epochs. Training loss measures error on training data; validation loss measures error on unseen validation data.

## Common patterns

### Healthy learning
Both losses decrease and eventually stabilize. The model is learning patterns that generalize.

### Overfitting
Training loss keeps decreasing while validation loss begins increasing. The model is memorizing training examples instead of generalizing.

Possible remedies:
- Early stopping.
- Dropout.
- L1 or L2 regularization.
- More representative training data.
- Data augmentation where appropriate.

### Underfitting
Both training and validation losses remain high. The model may be too simple, insufficiently trained, or poorly configured.

Possible remedies:
- Increase model capacity.
- Train longer when optimization is incomplete.
- Improve features.
- Tune the learning rate.

### Unstable learning rate
A learning rate that is too high can cause oscillating or diverging loss. A very low learning rate can make convergence extremely slow.

## Practical interpretation
Always compare training and validation curves together. A low training loss alone does not prove good generalization.
