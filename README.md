# ML Tutor — SDP Project #42

**Machine Learning Concept Tutor** — a modular, RBAC-protected microservice platform that diagnoses learner ML misconceptions across text, audio, video, and diagnostic plots, pairs causal and encoder-only PyTorch Transformers with citation-grounded RAG retrieval (ChromaDB / FAISS), and reserves offline PEFT/QLoRA fine-tuning workflows for faculty/admin users.

## System Architecture

```mermaid
flowchart LR
    Client["Learner / Faculty / Admin"] -->|HTTP :8000 or :80| GW["API Gateway\n(services/gateway)"]

    subgraph Internal["Private Docker Network: ml_tutor_internal"]
        GW -->|/auth/*| Auth["Auth Service (:8001)"]
        GW -->|/api/mod1/* - learner+| M1["Mod 1: Multimodal (:8002)"]
        GW -->|/api/mod2/* - learner+| M2["Mod 2: Transformers (:8003)"]
        GW -->|/api/mod3/* - learner+| M3["Mod 3: RAG (:8004)"]
        GW -->|/api/mod4/* - faculty+| M4["Mod 4: Fine-tuning (:8005)"]
        GW --> FE["Frontend Scaffold (:3000)"]

        Auth & M1 & M2 & M3 & M4 --> Mongo[("MongoDB 7\nmongo_data")]
        M3 --> Chroma[("ChromaDB\nchroma_data")]
        M3 --> FAISS[("FAISS Index\nfaiss_data")]
    end
```

Deep-dive design docs:
- **[docs/architecture.md](docs/architecture.md)** — project scope, full RBAC matrix, Module 2 dataset metadata (source, licence, size, cleaning, SHA-256 fingerprint, split), hyperparameter justifications, and Review-1 rubric mapping table.
- **[services/mod4_finetune/MODEL_SELECTION.md](services/mod4_finetune/MODEL_SELECTION.md)** — offline open-source model selection trade-offs (size, licence, domain fit, memory, speed).

## Repository Structure

```text
.
├── .env.example
├── .gitignore
├── docker-compose.yml
├── docs/
│   └── architecture.md                  # Scope, diagram, datasets, rubric mapping
├── shared/
│   ├── contracts/mod1_schemas.py        # Pydantic v2 schemas (text, audio, video, plot)
│   └── auth_dep/jwt_guard.py            # Hardened JWT validation + RBAC (401/403)
├── services/
│   ├── gateway/                         # ONLY public port; RBAC proxy, headers, /health/services
│   ├── auth/                            # Argon2id auth, single-use refresh rotation, /auth/logout
│   ├── mod1_multimodal/
│   │   └── main.py                      # /diagnose/text + /diagnose/audio baselines; video/plot 501
│   ├── mod2_transformers/
│   │   ├── config.json                  # Causal LM baseline config
│   │   ├── train_baseline.py            # PyTorch causal LM baseline (--dry-run)
│   │   ├── classifier_config.json       # 6-class encoder-only classifier config
│   │   ├── train_classifier.py          # Encoder classifier, split logs & metrics (--dry-run)
│   │   └── requirements-train.txt       # Training-only deps (torch)
│   ├── mod3_rag/
│   │   ├── ingest_retrieve.py           # ChromaDB / FAISS / local JSON + top_k=5 & abstentions
│   │   └── sample_corpus/ml_concepts.md # Original 6-topic smoke corpus
│   └── mod4_finetune/
│       ├── MODEL_SELECTION.md           # Candidate comparison & rationale
│       ├── model_config.json            # Offline QLoRA/LoRA config (Qwen2.5-3B-Instruct)
│       ├── train_peft.py                # Offline PEFT/QLoRA trainer (--dry-run)
│       ├── eval_compare.py              # Base vs. FT comparison + training curve logger
│       ├── heldout_eval_qa.jsonl        # 24 held-out ML Q&A evaluation cases
│       └── requirements-train.txt       # GPU training deps (torch, transformers, peft, bnb)
├── frontend/                            # Starter UI container serving /health
└── tests/
    ├── test_auth_gateway.py             # Auth, JWT refresh replay, logout, RBAC & proxy tests
    ├── test_mod1_audio.py               # Audio endpoint, gaps[], 401/403/422/500 JSON tests
    ├── test_mod2_classifier.py          # Encoder classifier config, splits, metrics & dry-run
    ├── test_mod3_vector_backends.py     # ChromaDB/FAISS adapters, top_k=5 & abstention tests
    ├── test_mod4_peft_eval.py           # Offline model config, leakage, QLoRA & eval runner
    └── test_review1_smoke.py            # Shared schema & end-to-end Review-1 smoke tests
```

## Quick Start & Scaling (`docker compose`)

1. Copy `.env.example` to `.env` and set strong values for `JWT_SECRET_KEY`, `MONGO_INITDB_ROOT_PASSWORD`, and `MONGO_URI`.
   - Local dev defaults to `GATEWAY_PORT=8000` (`http://localhost:8000`).
   - On a public host, set `GATEWAY_PORT=80` to serve directly at `http://<public-ip>` while keeping every backend service and data store private on `ml_tutor_internal`.
2. Validate config and start detached:
   ```bash
   docker compose config --quiet
   docker compose up -d --build
   docker compose ps
   ```
   *(On hosts with standalone Compose v5, replace `docker compose` with `docker-compose`.)*
3. **Scale heavy inference services independently** (`auth`, `mod1_multimodal`, `mod2_transformers`, `mod3_rag`, and `mod4_finetune` omit `container_name:` so Docker DNS load-balances replicas automatically):
   ```bash
   docker compose up -d --scale mod1_multimodal=2 --scale mod3_rag=2
   docker compose up -d --scale mod2_transformers=2
   ```
   > **Scaling caveats:**
   > - For multi-replica `mod3_rag`, prefer **ChromaDB** for concurrent writes; keep `faiss_data` populated by a single offline ingest job (read-only on replicas).
   > - For multi-replica `auth`, swap the in-memory refresh-token revocation store for MongoDB/Redis so revoked `jti`s are shared across replicas.
   > - For GPU-backed `mod2_transformers` / `mod4_finetune`, layer a Compose override file pinning GPU reservations without restarting `gateway`.
4. Stop containers without deleting persistent volumes (`mongo_data`, `chroma_data`, `faiss_data`):
   ```bash
   docker compose down
   ```

## Demo Accounts (Development Only)

`services/auth` seeds the following accounts at startup when `AUTH_SEED_DEMO_USERS=true` (passwords hashed with Argon2id):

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

### Quick API Smoke Test (`curl`)

```bash
# 1. Gateway health
curl -s http://localhost:8000/health | jq .

# 2. Log in as demo learner and capture access token
TOKEN=$(curl -s -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email":"learner@mltutor.edu","password":"LearnerDemo!2026"}' | jq -r .access_token)

# 3. Call Module 1 text & audio diagnosis endpoints
curl -s -X POST http://localhost:8000/api/mod1/diagnose/text \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"query":"My validation loss keeps rising while training accuracy hits 99%."}' | jq .

curl -s -X POST http://localhost:8000/api/mod1/diagnose/audio \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"audio_uri":"s3://ml-tutor/sample.wav","transcript":"More epochs always fixes overfitting."}' | jq .

# 4. Verify RBAC: learner is denied Module 4 (expects HTTP 403 JSON)
curl -i -s http://localhost:8000/api/mod4/health -H "Authorization: Bearer $TOKEN"
```

## Local Verification & Dry-Run Commands

```bash
# Full unit & smoke suite (latest local run: 44 passed, 4 skipped without torch/chromadb/faiss)
.venv/bin/python -m pytest -v

# Module 2: causal baseline & encoder-only classifier dry runs
.venv/bin/python services/mod2_transformers/train_baseline.py --dry-run
.venv/bin/python -m services.mod2_transformers.train_classifier --dry-run

# Module 3: ingest/chunk + top-5 grounded retrieval (auto | chroma | faiss | local)
.venv/bin/python -m services.mod3_rag.ingest_retrieve \
  --corpus services/mod3_rag/sample_corpus \
  --backend local \
  --persist-dir data/local_rag \
  --query "How does regularization reduce overfitting?" \
  --top-k 5

# Module 4: offline QLoRA dry-run & 24-case held-out eval runner
.venv/bin/python -m services.mod4_finetune.train_peft --dry-run
.venv/bin/python -m services.mod4_finetune.eval_compare --dry-run --format markdown
```

### Optional Training / Vector Dependencies
- **Mod 2 PyTorch training:** `pip install -r services/mod2_transformers/requirements-train.txt`
- **Mod 4 offline QLoRA:** `pip install -r services/mod4_finetune/requirements-train.txt` (download weights locally under ignored `models/`)
- **Mod 3 vector backends:** `chromadb>=0.5.0` and/or `faiss-cpu` + `numpy`

## Release Readiness Snapshot

| Area | Status | Details |
| :--- | :--- | :--- |
| Docs & architecture | Ready | Mermaid diagram, dataset metadata, hyperparameter rationale & Review-1 rubric in `docs/architecture.md` |
| Auth & Gateway | Hardened | Argon2id, single-use refresh rotation, logout revocation, `alg` allowlist, security headers, path-traversal guard, admin `/health/services` |
| Mod 1 (Multimodal) | Baseline live | Pydantic-validated `POST /diagnose/text` & `POST /diagnose/audio` (`transcript`, `gaps[]`); `video`/`plot` return `501` |
| Mod 2 (Transformers) | Ready (`--dry-run`) | Causal LM baseline + 6-class encoder-only classifier with SHA-256 fingerprint, stratified split logs & metrics |
| Mod 3 (RAG) | Ready | Configurable chunking, ChromaDB / FAISS / local JSON backends, `top_k=5`, grounded citations & explicit abstentions |
| Mod 4 (Fine-tuning) | Ready (`--dry-run`) | Offline Apache-2.0 candidate config, QLoRA script, leakage checks & 24-case base vs. FT eval runner |
| Compose Infra | Ready (`config` verified) | Private `ml_tutor_internal`, gateway-only exposure, persistent volumes, `/health` on every service, scalable app replicas |
| Frontend | Scaffolded | Minimal container serving `/health` on internal port `3000` |

## Production & Hygiene Checklist

- Set `APP_ENV=production`, `AUTH_SEED_DEMO_USERS=false`, a 32+ char `JWT_SECRET_KEY`, and `GATEWAY_PORT=80` (or place TLS termination in front of `gateway`).
- Swap `InMemoryUserStore` / `RefreshTokenRevocationStore` for MongoDB/Redis before running multiple `auth` replicas.
- Never commit `.env`, raw datasets, vector indices, model weights, or checkpoints (all excluded by `.gitignore`).
