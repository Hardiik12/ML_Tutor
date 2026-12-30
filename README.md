# ML Tutor — SDP Project #42

Monorepo scaffold for the **Machine Learning Concept Tutor**.

## Structure

```text
.
├── .env.example
├── .gitignore
├── docker-compose.yml
├── shared/
│   ├── contracts/mod1_schemas.py   # Pydantic v2 schemas (text, audio, video, plot)
│   └── auth_dep/jwt_guard.py       # Shared JWT validation + RBAC (learner/faculty/admin)
├── services/
│   ├── gateway/                    # Public entry point (only exposed port)
│   ├── auth/                       # Auth / JWT issuing service (starter)
│   ├── mod1_multimodal/            # Module 1: multimodal diagnosis (starter)
│   ├── mod2_transformers/          # Module 2: transformer reasoning (starter)
│   ├── mod3_rag/                   # Module 3: ChromaDB / FAISS RAG (starter)
│   └── mod4_finetune/              # Module 4: fine-tuning & eval (starter)
└── frontend/                       # Starter UI container with /health
```

## Quick Start

1. Copy `.env.example` to `.env` and replace placeholder secrets (`JWT_SECRET_KEY`, `MONGO_INITDB_ROOT_PASSWORD`, `MONGO_URI`).
2. Start the stack:
   ```bash
   docker compose up --build
   ```
3. Only `gateway` (`http://localhost:8000`) is published to the host. All other services and data stores (`mongodb`, `chromadb`, `faiss_data` volume) run on the private `ml_tutor_internal` bridge network.

> Note: This is an initial scaffold with `/health` endpoints and contract definitions only. Full model logic, gateway proxying, and frontend framework setup are not yet implemented.
