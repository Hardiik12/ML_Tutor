# Transformers and Self-Attention

Source: Original educational content authored for ML Tutor.
Content licence: CC0-1.0.
Reference title: Hugging Face Transformers Documentation.
Reference URL: https://huggingface.co/docs/transformers/index
Reference project licence: Apache-2.0 (Transformers project).
Topic: Transformer architecture.

## What is a Transformer?
A Transformer is a neural-network architecture that processes sequences using attention mechanisms rather than relying on recurrence as its primary sequence-processing operation.

## Self-attention
Self-attention lets each token build a representation using information from other tokens in the same sequence.

Each token is projected into:
- Query (Q): what information the token seeks.
- Key (K): what information the token offers.
- Value (V): the information that is combined.

Scaled dot-product attention is:

Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) V

Here d_k is the key-vector dimension.

## Multi-head attention
Multiple attention heads learn different relationships in parallel. Their outputs are combined and projected.

## Main architecture families
- Encoder-only: builds bidirectional contextual representations; useful for classification and understanding.
- Decoder-only: uses causal attention to predict subsequent tokens; useful for text generation.
- Encoder-decoder: an encoder represents input and a decoder generates output; useful for sequence-to-sequence tasks.

## Other components
Transformers commonly use positional information, feed-forward layers, residual connections and layer normalization.

## Complexity consideration
Standard self-attention has a computation and memory cost that grows approximately quadratically with sequence length.
