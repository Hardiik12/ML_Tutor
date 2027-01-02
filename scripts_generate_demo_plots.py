from pathlib import Path
import matplotlib.pyplot as plt

out = Path("docs/fixtures")
out.mkdir(parents=True, exist_ok=True)

# 1. Overfitting curve
epochs = range(1, 16)
train = [1.4, 1.1, .85, .65, .48, .35, .25, .18, .13, .10, .08, .06, .05, .04, .03]
val = [1.5, 1.2, .95, .78, .65, .58, .60, .66, .74, .83, .94, 1.05, 1.17, 1.30, 1.42]

plt.figure()
plt.plot(epochs, train, label="Training loss")
plt.plot(epochs, val, label="Validation loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Overfitting: Training vs Validation Loss")
plt.legend()
plt.savefig(out / "overfitting_curve.png", dpi=150, bbox_inches="tight")
plt.close()

# 2. Underfitting curve
train = [1.5, 1.4, 1.35, 1.30, 1.27, 1.24, 1.22, 1.20, 1.19, 1.18, 1.17, 1.16, 1.15, 1.14, 1.13]
val = [1.55, 1.45, 1.40, 1.36, 1.33, 1.31, 1.29, 1.28, 1.27, 1.26, 1.25, 1.24, 1.23, 1.22, 1.21]

plt.figure()
plt.plot(epochs, train, label="Training loss")
plt.plot(epochs, val, label="Validation loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Underfitting: Training vs Validation Loss")
plt.legend()
plt.savefig(out / "underfitting_curve.png", dpi=150, bbox_inches="tight")
plt.close()

# 3. Imbalanced confusion matrix
matrix = [[986, 4], [8, 2]]

plt.figure()
plt.imshow(matrix)
plt.xticks([0, 1], ["Predicted Negative", "Predicted Positive"])
plt.yticks([0, 1], ["Actual Negative", "Actual Positive"])
plt.title("Imbalanced Classification Confusion Matrix")

for i in range(2):
    for j in range(2):
        plt.text(j, i, str(matrix[i][j]), ha="center", va="center")

plt.savefig(out / "imbalanced_confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close()

print("SUCCESS: Three demo plots generated.")
