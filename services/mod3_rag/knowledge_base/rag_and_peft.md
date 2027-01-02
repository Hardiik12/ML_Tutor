# Retrieval-Augmented Generation and PEFT

Source: Original educational content authored for ML Tutor.
Content licence: CC0-1.0.
Reference title: Transformers RAG Documentation and PEFT Documentation.
Reference URL: https://huggingface.co/docs/transformers/model_doc/rag
Reference project licence: Apache-2.0 (Transformers and PEFT projects).
Topic: Retrieval and parameter-efficient fine-tuning.

## Retrieval-Augmented Generation
RAG combines information retrieval with language generation.

Typical pipeline:
1. Load source documents.
2. Split documents into chunks.
3. Convert chunks into searchable representations.
4. Retrieve relevant chunks for a user question.
5. Generate an answer grounded in retrieved evidence.
6. Return citations linking claims to source documents.

## Why use RAG?
RAG can provide external knowledge without updating model weights. It can improve traceability through citations and allow the knowledge base to be updated independently of the generator.

## Grounding and abstention
A reliable RAG system should avoid unsupported claims. If no retrieved source meets a relevance threshold, it should abstain instead of inventing an answer. Citations should refer to retrieved evidence actually used.

## Parameter-Efficient Fine-Tuning
PEFT adapts a pretrained model while training only a small subset of parameters or additional parameter modules.

## LoRA
Low-Rank Adaptation adds trainable low-rank matrices to selected model layers while keeping the original weights frozen.

This reduces the number of trainable parameters compared with full fine-tuning.

## QLoRA
QLoRA combines quantized pretrained weights with LoRA adapters. Quantization reduces memory requirements, while adapters provide trainable parameters.

## RAG versus PEFT
- RAG supplies external information at inference time.
- PEFT changes model behaviour through learned parameters.
- RAG is useful for frequently updated knowledge.
- PEFT is useful for adapting style, task behaviour or domain patterns.
- They can be combined in one application.
