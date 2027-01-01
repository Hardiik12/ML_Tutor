# Overfitting and Regularization
Overfitting occurs when a model memorizes noise and spurious patterns in the training set rather than learning generalizable structure. A classic symptom is decreasing training loss paired with rising validation loss. To mitigate overfitting, apply early stopping, L2 regularization (weight decay), dropout, data augmentation, or collect additional diverse training examples.

# Bias-Variance Tradeoff
Underfitting corresponds to high bias: the model is too simple to capture the underlying relationship, producing high error on both training and validation splits. High variance corresponds to overfitting, where predictions fluctuate sensitively with small changes in training data. Stronger regularization increases bias while decreasing variance, so tuning model capacity with cross-validation balances both errors.

# Gradient Descent and Optimization
Gradient descent updates parameters in the opposite direction of the loss gradient scaled by the learning rate. If the learning rate is too large, updates overshoot the minimum and the loss oscillates or diverges. If the learning rate is too small, convergence stalls. Common practice uses AdamW with linear warmup followed by cosine learning rate decay.

# Backpropagation and Gradient Flow
Backpropagation computes partial derivatives of the loss with respect to each parameter using the chain rule; the optimizer applies the parameter update. In deep networks, saturating activations such as sigmoid can cause vanishing gradients, while unscaled weights can produce exploding gradients. ReLU or GELU activations, layer normalization, residual skip connections, and gradient clipping stabilize training.

# Evaluation Metrics and Class Imbalance
Raw classification accuracy can be misleading on imbalanced datasets because predicting only the majority class can achieve very high accuracy while failing on minority cases. For skewed distributions, inspect the confusion matrix and track precision, recall, F1-score, and the area under the precision-recall curve (PR-AUC).

# Transformers and Self-Attention
Transformers process sequences in parallel using scaled dot-product self-attention, computing weights from queries, keys, and values scaled by the square root of the key dimension. Because self-attention is permutation-equivariant, positional encodings or rotary embeddings (RoPE) are required to represent token order. Causal masking ensures autoregressive models attend only to previous positions.
