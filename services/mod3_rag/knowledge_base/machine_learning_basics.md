# Machine Learning Basics

## 1. Machine Learning
Machine learning is a branch of artificial intelligence that enables computer systems to learn patterns from data and make predictions or decisions without being explicitly programmed for every task.

## 2. Supervised Learning
Supervised learning trains a model using labelled training data. Each training example contains input features and a known target output. Classification and regression are common supervised learning tasks.

## 3. Unsupervised Learning
Unsupervised learning works with unlabelled data. The algorithm discovers hidden patterns, groups, or structures. Clustering and dimensionality reduction are common examples.

## 4. Reinforcement Learning
Reinforcement learning trains an agent to make decisions by interacting with an environment. The agent receives rewards or penalties and learns a policy that maximizes cumulative reward.

## 5. Classification
Classification is a supervised learning task that predicts a discrete category or class. Examples include spam detection and disease classification.

## 6. Regression
Regression is a supervised learning task that predicts continuous numerical values. Examples include house-price prediction and temperature forecasting.

## 7. Overfitting
Overfitting occurs when a model learns training data too closely, including noise and irrelevant patterns. It performs well on training data but poorly on unseen data. Regularization, cross-validation, and more training data can help reduce overfitting.

## 8. Underfitting
Underfitting occurs when a model is too simple to learn the underlying patterns in the data. It performs poorly on both training and test data. A more suitable model or better features may help.

## 9. Bias-Variance Tradeoff
Bias is error caused by overly simple assumptions in a model. Variance measures sensitivity to changes in training data. The bias-variance tradeoff aims to balance both to improve generalization.

## 10. Decision Tree
A decision tree makes predictions through a sequence of feature-based decisions. Internal nodes represent tests, branches represent outcomes, and leaf nodes represent predictions.

## 11. Random Forest
Random forest is an ensemble learning algorithm that combines multiple decision trees. It uses random samples of training data and features. Classification commonly uses majority voting, while regression commonly averages predictions.

## 12. Gradient Descent
Gradient descent is an optimization algorithm used to minimize a loss function. It updates model parameters in the direction opposite to the gradient. The learning rate controls the size of each update.

## 13. Loss Function
A loss function measures the difference between a model's prediction and the actual target. Training algorithms attempt to minimize this error. Mean squared error and cross-entropy are common loss functions.

## 14. Confusion Matrix
A confusion matrix compares actual class labels with predicted class labels. For binary classification, it contains true positives, true negatives, false positives, and false negatives.

## 15. Precision
Precision measures how many predicted positive cases are actually positive. Formula: Precision = TP / (TP + FP). High precision means fewer false positive predictions.

## 16. Recall
Recall measures how many actual positive cases are correctly identified. Formula: Recall = TP / (TP + FN). High recall means fewer false negative predictions.

## 17. F1 Score
The F1 score is the harmonic mean of precision and recall. Formula: F1 = 2 * (Precision * Recall) / (Precision + Recall). It is useful when both false positives and false negatives matter.

## 18. Feature Scaling
Feature scaling transforms numerical features to comparable ranges. Standardization commonly subtracts the mean and divides by the standard deviation. Min-max normalization maps values to a specified range. Scaling is important for algorithms sensitive to feature magnitudes.

## 19. Principal Component Analysis
Principal Component Analysis (PCA) is a dimensionality reduction technique. It transforms correlated features into a smaller set of uncorrelated principal components that preserve as much data variance as possible.

## 20. Cross-Validation
Cross-validation evaluates how well a model generalizes to unseen data. In k-fold cross-validation, data is divided into k subsets. The model is trained and validated repeatedly, using a different subset for validation each time.
