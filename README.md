# ML Tutor — SDP Project #42

**Machine Learning Concept Tutor** — a modular, RBAC-protected microservice platform that diagnoses learner ML misconceptions across text, audio, video, and diagnostic plots, pairs causal and encoder-only PyTorch Transformers with citation-grounded RAG retrieval (ChromaDB / FAISS), and reserves offline PEFT/QLoRA fine-tuning workflows for faculty/admin users.

## Architecture Diagram & Design Docs

See **[docs/architecture.md](docs/architecture.md)** for:
- Full **Mermaid system architecture diagram** (edge gateway, `ml_tutor_internal` private network, MongoDB, ChromaDB/FAISS)
- Module 2 dataset metadata (source, licence, size, cleaning, SHA-256 fingerprint, split) and hyperparameter justifications
- Dataset/source planning notes and the **Review-1 rubric mapping table**

See **[services/mod4_finetune/MODEL_SELECTION.md](services/mod4_finetune/MODEL_SELECTION.md)** for offline open-source model selection trade-offs (size, licence, domain fit, memory, speed).

## Repository Structure

```text
.
├── .env.example
├── .gitignore
├── docker-compose.yml
├── docs/
│   └── architecture.md                # Scope, Mermaid diagram, datasets, rubric mapping
├── shared/
│   ├── contracts/mod1_schemas.py      # Pydantic v2 schemas (text, audio, video, plot)
│   └── auth_dep/jwt_guard.py          # Hardened JWT validation + RBAC (401/403)
├── services/
│   ├── gateway/                       # ONLY public port; RBAC proxy, headers, /health/services
│   ├── auth/                          # Argon2id auth, single-use refresh rotation, /auth/logout
│   ├── mod1_multimodal/               # /diagnose/text + /diagnose/audio baselines; video/plot 501
│   ├── mod2_transformers/             # Causal baseline + encoder-only classifier (--dry-run)
│   ├── mod3_rag/                      # ChromaDB / FAISS / local JSON retrieval + abstentions
│   └── mod4_finetune/                 # Offline QLoRA config, PEFT trainer, >=20 Q&A eval runner
├── frontend/                          # Starter UI container with /health
└── tests/
    ├── test_auth_gateway.py           # Auth, JWT refresh replay, logout, RBAC & proxy tests
    ├── test_mod1_audio.py             # Audio endpoint, gaps[], 401/403/422/500 JSON tests
    ├── test_mod2_classifier.py        # Encoder classifier config, splits, metrics & dry-run tests
    ├── test_mod3_vector_backends.py   # ChromaDB/FAISS adapters, top_k=5 & abstention tests
    ├── test_mod4_peft_eval.py         # Offline model config, leakage, QLoRA & eval runner tests
    └── test_review1_smoke.py          # Shared schema & end-to-end Review-1 smoke tests
```

## Quick Start & Scaling (`docker compose`)

1. Copy `.env.example` to `.env` and set strong values for `JWT_SECRET_KEY`, `MONGO_INITDB_ROOT_PASSWORD`, and `MONGO_URI`.
   - Local dev defaults to `GATEWAY_PORT=8000` (`http://localhost:8000`).
   - On a public host, set `GATEWAY_PORT=80` to serve directly on `http://<public-ip>` while keeping every backend service and data store private on `ml_tutor_internal`.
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

## Local Verification & Dry-Run Commands

```bash
# Run full unit & smoke suite (optional torch/chromadb/faiss tests skip gracefully)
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

> **Production checklist:** Set `APP_ENV=production`, `AUTH_SEED_DEMO_USERS=false`, a 32+ char `JWT_SECRET_KEY`, and `GATEWAY_PORT=80` (or place TLS termination in front of `gateway`). Never commit `.env`, raw datasets, vector indices, model weights, or checkpoints.
