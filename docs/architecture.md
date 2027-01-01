# ML Tutor – System Architecture

## 1. Project Overview

ML Tutor is a Machine Learning Concept Tutor designed to explain machine learning concepts using text, audio, video and images.

The application follows a microservices architecture using Docker Compose.

## 2. Docker Services

The system contains nine Docker services.

| Service | Responsibility | Port |
|---|---|---|
| Gateway | Public API entry point and request routing | 8000 |
| Auth | User authentication and JWT token management | 8001 |
| Module 1 | Multimodal ML concept explanation | 8002 |
| Module 2 | Transformer models and text generation | 8003 |
| Module 3 | Retrieval-Augmented Generation (RAG) | 8004 |
| Module 4 | Model fine-tuning and evaluation | 8005 |
| Frontend | User interface | 3000 |
| MongoDB | User and application data storage | 27017 |
| ChromaDB | Vector database for document retrieval | 8000 |

## 3. Network Architecture

All nine services communicate through the Docker bridge network:

`ml_tutor_internal`

Only the Gateway publishes a port to the host machine.

The other services use internal Docker networking and are not directly exposed to the public internet.

The frontend communicates through the Gateway.

## 4. Authentication and RBAC

The application supports three roles:

### Learner
- Access learning modules.
- Ask machine learning questions.
- View personal learning progress.

### Faculty
- Access learning and evaluation features.
- Review learner progress.

### Admin
- Manage users and application access.
- Manage system-level operations.

JWT tokens are used for authentication.
Role-based access control determines which operations each user can perform.

Passwords should be stored using secure password hashing such as bcrypt or Argon2.

## 5. Module Responsibilities

### Module 1 – Multimodal Tutor
Accepts text, audio, video and image inputs and returns structured responses.

### Module 2 – Transformer Models
Works with encoder-only, decoder-only and encoder-decoder transformer architectures.

### Module 3 – RAG
Ingests documents, creates embeddings, stores vectors and retrieves relevant chunks to generate answers with citations.

### Module 4 – Fine-tuning
Fine-tunes an open-source language model and evaluates its performance against the base model.

## 6. Data Storage

MongoDB stores application-related data.

ChromaDB stores document embeddings for semantic retrieval.

FAISS can also be used as an alternative vector index. Its persistent data is stored using the `faiss_data` Docker volume.

## 7. Dataset Metadata – Module 2

For every training dataset, document:

- Dataset name and source.
- Licence and usage permissions.
- Dataset size.
- Cleaning and preprocessing steps.
- Training, validation and test split.

## 8. Module 2 Model Mapping

| Architecture | Model Type | Purpose |
|---|---|---|
| Encoder-only | BERT | Classification |
| Decoder-only | GPT-style model | Question generation |
| Encoder-decoder | T5 | Topic summarisation |

## 9. ChromaDB / FAISS Setup

1. Collect learning documents.
2. Extract and clean text.
3. Divide documents into chunks.
4. Generate embeddings.
5. Store embeddings in ChromaDB or FAISS.
6. Retrieve the top 5 relevant chunks for a question.
7. Generate an answer using retrieved information.
8. Display citations and source chunks.

## 10. Viva Summary

ML Tutor uses a microservices architecture with nine Docker services connected through a private Docker network.

The Gateway is the only publicly exposed service. Authentication uses JWT, while RBAC supports learner, faculty and admin roles.

Module 1 handles multimodal inputs, Module 2 uses transformer architectures, Module 3 provides RAG-based answers, and Module 4 handles model fine-tuning and evaluation.
