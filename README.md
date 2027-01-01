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
| `POST /auth/login` | `auth:8001` | Public |
| `POST /auth/refresh` | `auth:8001` | Refresh JWT |
| `GET /auth/me` | `auth:8001` | Any valid access JWT |
| `/api/mod1/*` | `mod1_multimodal:8002` | `learner`, `faculty`, `admin` |
| `/api/mod2/*` | `mod2_transformers:8003` | `learner`, `faculty`, `admin` |
| `/api/mod3/*` | `mod3_rag:8004` | `learner`, `faculty`, `admin` |
| `/api/mod4/*` | `mod4_finetune:8005` | `faculty`, `admin` |

> Note: Set `AUTH_SEED_DEMO_USERS=false` and rotate `JWT_SECRET_KEY` before deploying outside development. Model inference logic in `mod1`–`mod4` and the frontend framework are not yet implemented.
