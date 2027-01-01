# ML Tutor — SDP Project #42

**Machine Learning Concept Tutor** — a modular, RBAC-protected microservice platform that diagnoses learner ML misconceptions across text, audio, video, and diagnostic plots, pairs a PyTorch Transformer baseline with citation-grounded RAG retrieval (ChromaDB / FAISS), and reserves fine-tuning workflows for faculty/admin users.

See [docs/architecture.md](docs/architecture.md) for the full system diagram, dataset/source planning notes, and the **Review-1 rubric mapping table**.

## Repository Structure

```text
.
├── .env.example
├── .gitignore
├── docker-compose.yml
├── docs/
│   └── architecture.md                # Scope, Mermaid diagram, datasets, Review-1 rubric
├── shared/
│   ├── contracts/mod1_schemas.py      # Pydantic v2 schemas (text, audio, video, plot)
│   └── auth_dep/jwt_guard.py          # Shared JWT validation + RBAC (learner/faculty/admin)
├── services/
│   ├── gateway/                       # Public entry point (only exposed port) + RBAC proxy
│   ├── auth/                          # Argon2id auth, access/refresh JWTs, demo seeding
│   ├── mod1_multimodal/               # Module 1: validated /diagnose/text + 501 modality stubs
│   ├── mod2_transformers/             # Module 2: baseline PyTorch Transformer config + trainer
│   ├── mod3_rag/                      # Module 3: ingest/chunk + ChromaDB/FAISS retrieval CLI
│   └── mod4_finetune/                 # Module 4: fine-tuning & eval scaffold (faculty/admin)
├── frontend/                          # Starter UI container with /health
└── tests/
    ├── test_auth_gateway.py           # Auth, JWT refresh, RBAC & proxy error tests
    └── test_review1_smoke.py          # Schema, Mod 1 text, Mod 2 config & Mod 3 RAG tests
```

## Quick Start

1. Copy `.env.example` to `.env` and replace placeholder secrets (`JWT_SECRET_KEY`, `MONGO_INITDB_ROOT_PASSWORD`, `MONGO_URI`).
2. Start the stack:
   ```bash
   docker compose up --build
   ```
   *(On environments with standalone Compose v2/v5, use `docker-compose up --build`.)*
3. Only `gateway` (`http://localhost:8000`) is published to the host. All other services and data stores (`mongodb`, `chromadb`, `faiss_data` volume) run on the private `ml_tutor_internal` bridge network.

## Demo Accounts (Development Only)

`services/auth` seeds the following accounts at startup when `AUTH_SEED_DEMO_USERS=true` (passwords are hashed with Argon2id):

| Role | Email | Password |
| :--- | :--- | :--- |
| `learner` | `learner@mltutor.edu` | `LearnerDemo!2026` |
| `faculty` | `faculty@mltutor.edu` | `FacultyDemo!2026` |
| `admin` | `admin@mltutor.edu` | `AdminDemo!2026` |

## Auth & Gateway Routing

| Public Gateway Route | Upstream Service | Required Role(s) |
| :--- | :--- | :--- |
| `GET /health` | `gateway` | Public |
| `GET /health/services` | Internal `/health` fan-out | `admin` |
| `POST /auth/login` | `auth:8001` | Public |
| `POST /auth/refresh` | `auth:8001` | Valid single-use refresh JWT |
| `POST /auth/logout` | `auth:8001` | Refresh JWT (revokes `jti`) |
| `GET /auth/me` | `auth:8001` | Any valid access JWT |
| `/api/mod1/*` | `mod1_multimodal:8002` | `learner`, `faculty`, `admin` |
| `/api/mod2/*` | `mod2_transformers:8003` | `learner`, `faculty`, `admin` |
| `/api/mod3/*` | `mod3_rag:8004` | `learner`, `faculty`, `admin` |
| `/api/mod4/*` | `mod4_finetune:8005` | `faculty`, `admin` |

## Review-1 Runnable Commands (Local Python)

```bash
# Run auth/gateway + Review-1 smoke tests
.venv/bin/python -m pytest -v

# Validate Module 2 baseline Transformer config & dataset (dry run, no GPU required)
.venv/bin/python services/mod2_transformers/train_baseline.py --dry-run

# Run Module 2 PyTorch training (in an environment with PyTorch installed)
python services/mod2_transformers/train_baseline.py --config services/mod2_transformers/config.json

# Ingest sample corpus and retrieve cited chunks (auto | chroma | faiss | local)
.venv/bin/python -m services.mod3_rag.ingest_retrieve \
  --corpus services/mod3_rag/sample_corpus \
  --backend local \
  --persist-dir data/local_rag \
  --query "How does regularization reduce overfitting?" \
  --top-k 3
```

## Review-1 Readiness Snapshot

| Area | Status | Details |
| :--- | :--- | :--- |
| Docs & planning | Ready | Scope, architecture diagram, dataset plan, and rubric mapping in `docs/architecture.md` |
| Auth & Gateway | Ready | Argon2id hashing, access/refresh JWT rotation, RBAC (`401`/`403`), JSON proxy errors |
| Mod 1 (Multimodal) | Baseline live | Pydantic-validated `POST /diagnose/text` with JSON error handlers; audio/video/plot return `501` |
| Mod 2 (Transformers) | Baseline ready | `config.json` + PyTorch `MLConceptTransformer` trainer with `--dry-run` validation |
| Mod 3 (RAG) | Baseline ready | Chunking + ChromaDB / FAISS / local-JSON adapters returning `CitationRef` citations |
| Mod 4 & Frontend | Scaffolded | `/health` containers ready; full fine-tuning & UI scheduled for Reviews 2–3 |

> Note: Set `AUTH_SEED_DEMO_USERS=false` and rotate `JWT_SECRET_KEY` before deploying outside development. Do not commit `.env`, raw datasets, vector indices, or model checkpoints.
