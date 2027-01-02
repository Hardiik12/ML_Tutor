# ML Tutor — SDP Project #42

**Machine Learning Concept Tutor Interpreting Loss Curves and Confusion Matrices with Worked Maths** — an RBAC-protected microservice platform with a React + Vite frontend, worked-math multimodal diagnosis (Module 1), encoder/decoder/encoder-decoder Transformers (Module 2), citation-grounded RAG with ChromaDB/FAISS (Module 3), and offline PEFT/QLoRA fine-tuning (Module 4).

## System Architecture

```mermaid
flowchart LR
    Client["Learner / Faculty / Admin"] -->|HTTP :8000 or :80| GW["API Gateway\n(services/gateway)"]

    subgraph Internal["Private Docker Network: ml_tutor_internal"]
        GW -->|/auth/* & /api/progress/*| Auth["Auth & Progress (:8001)"]
        GW -->|/api/mod1/* - learner+| M1["Mod 1: Multimodal (:8002)"]
        GW -->|/api/mod2/* - learner+| M2["Mod 2: Transformers (:8003)"]
        GW -->|/api/mod3/* - learner+| M3["Mod 3: RAG (:8004)"]
        GW -->|/api/mod4/* - faculty+| M4["Mod 4: Fine-tuning (:8005)"]
        GW -->|/| FE["React + Vite Frontend (:3000)"]

        Auth & M1 & M2 & M3 & M4 --> Mongo[("MongoDB 7\nmongo_data")]
        M3 --> Chroma[("ChromaDB\nchroma_data")]
        M3 --> FAISS[("FAISS Index\nfaiss_data")]
    end
```

Design & evaluation assets:
- **[docs/architecture.md](docs/architecture.md)** — scope, RBAC matrix, Module 2 dataset metadata & hyperparameter justifications, rubric mapping, and viva summary.
- **[docs/architecture.png](docs/architecture.png)** / **[docs/ML_Tutor_Demo.pptx](docs/ML_Tutor_Demo.pptx)** — diagram and demo slide deck.
- **[docs/sklearn_engine_report.json](docs/sklearn_engine_report.json)** — offline `scikit-learn` (`TfidfVectorizer` 1–2 gram + `LogisticRegression`) evaluation on the 120-row dataset (`val_accuracy: 0.7778`, `test_accuracy: 0.7222`, `test_macro_f1: 0.6968`, 5-fold CV `0.7583 ± 0.0808`).
- **[docs/mod2_training_report.md](docs/mod2_training_report.md)** / **[docs/mod2_training_report.json](docs/mod2_training_report.json)** — measured CPU PyTorch `2.2.2` training/eval/sampling report across all three Module 2 Transformer families (`120`/`48`/`30` project-original JSONL rows).
- **[docs/rag_eval_report.json](docs/rag_eval_report.json)** — 20-question RAG evaluation + 5 OOD abstention checks (hashed TF-IDF fallback: `1.0` hit rate, `0.8325` recall, `1.0` OOD abstention).
- **[docs/rag_hf_eval_report.json](docs/rag_hf_eval_report.json)** — live Hugging Face CPU evaluation (`sentence-transformers/all-MiniLM-L6-v2` + `google/flan-t5-small`): `20/20` hit rate, `0.8325` recall, `5/5` OOD abstentions (`ML 0.6498–0.8634` vs `OOD 0.0655–0.1830`).
- **[services/mod4_finetune/MODEL_SELECTION.md](services/mod4_finetune/MODEL_SELECTION.md)** — offline model selection rationale (`Qwen/Qwen2.5-3B-Instruct`, Apache-2.0).

## Repository Structure

```text
.
├── .env.example
├── .gitignore
├── docker-compose.yml
├── docs/
│   ├── architecture.{md,dot,png}
│   ├── ML_Tutor_Demo.pptx
│   ├── create_demo_slides.py
│   ├── evaluate_rag.py
│   ├── mod2_training_report.{md,json}   # CPU PyTorch 2.2.2 report for all 3 Transformer families
│   ├── rag_eval_questions.json          # 20 ML evaluation questions
│   └── rag_eval_report.json             # Latest 20-Q + 5-OOD mixed-format eval report
├── shared/
│   ├── contracts/mod1_schemas.py        # Pydantic v2 schemas matching Problem #42 keys
│   └── auth_dep/jwt_guard.py            # Hardened JWT validation + RBAC (401/403)
├── services/
│   ├── gateway/                         # ONLY public port; RBAC proxy, /api/progress, / -> frontend
│   ├── auth/                            # Argon2id auth, refresh rotation, logout & progress API
│   ├── mod1_multimodal/                 # Text, Audio, Video & Plot diagnosis (offline scikit-learn)
│   ├── mod2_transformers/               # Datasets, API (/report /classify /generate-question /summarise) & 3 trainers
│   ├── mod3_rag/                        # Multi-format RAG (.md/.txt/.json/.jsonl/.csv/.html/.pdf) + ChromaDB/FAISS/local
│   └── mod4_finetune/                   # Offline QLoRA trainer, pred generator & 24-case eval runner
├── frontend/                            # React 19 + Vite 8 + TypeScript UI (multi-stage Docker)
└── tests/
    ├── test_auth_gateway.py
    ├── test_mod1_audio.py
    ├── test_mod1_to_3_strict.py         # Strict Problem #42 Mod 1–3 schema/API/RAG tests
    ├── test_mod2_classifier.py
    ├── test_mod3_vector_backends.py
    ├── test_mod4_peft_eval.py
    ├── test_review1_smoke.py
    └── test_sdp42_complete.py           # Exact #42 schemas, progress RBAC, Mod 3 API & proxy tests
```

## Quick Start & Scaling (`docker compose`)

1. Copy `.env.example` to `.env` and set strong values for `JWT_SECRET_KEY`, `MONGO_INITDB_ROOT_PASSWORD`, and `MONGO_URI`.
   - Local dev defaults to `GATEWAY_PORT=8000` (`http://localhost:8000`).
   - On a public host, set `GATEWAY_PORT=80` to serve the React UI and APIs at `http://<public-ip>`.
2. Validate config and start detached:
   ```bash
   docker compose config --quiet
   docker compose up -d --build
   docker compose ps
   ```
   *(On standalone Compose v5 hosts, replace `docker compose` with `docker-compose`.)*
3. Scale heavy services independently (`auth` and `mod1`–`mod4` omit `container_name:`):
   ```bash
   docker compose up -d --scale mod1_multimodal=2 --scale mod3_rag=2
   ```
4. Stop containers without deleting persistent volumes (`mongo_data`, `chroma_data`, `faiss_data`):
   ```bash
   docker compose down
   ```

## Demo Accounts (Development / Evaluation Only)

| Role | Email | Password |
| :--- | :--- | :--- |
| `learner` | `learner@mltutor.edu` | `LearnerDemo!2026` |
| `faculty` | `faculty@mltutor.edu` | `FacultyDemo!2026` |
| `admin` | `admin@mltutor.edu` | `AdminDemo!2026` |

## Gateway Routing & RBAC

| Public Route | Upstream Service | Required Role(s) |
| :--- | :--- | :--- |
| `/` (SPA assets) | `frontend:3000` | Public |
| `GET /health` | `gateway` | Public |
| `GET /health/services` | Internal `/health` fan-out | `admin` |
| `POST /auth/login`, `/auth/refresh`, `/auth/logout` | `auth:8001` | Public / Refresh JWT |
| `GET /auth/me` | `auth:8001` | Any valid access JWT |
| `GET /api/progress/me`, `POST /api/progress/events` | `auth:8001` | `learner`, `faculty`, `admin` |
| `GET /api/progress/learners/{user_id}` | `auth:8001` | `faculty`, `admin` |
| `/api/mod1/*` | `mod1_multimodal:8002` | `learner`, `faculty`, `admin` |
| `/api/mod2/*` | `mod2_transformers:8003` | `learner`, `faculty`, `admin` |
| `/api/mod3/retrieve`, `/api/mod3/answer` | `mod3_rag:8004` | `learner`, `faculty`, `admin` |
| `/api/mod3/ingest` | `mod3_rag:8004` | `faculty`, `admin` |
| `/api/mod4/*` | `mod4_finetune:8005` | `faculty`, `admin` |

## Local Verification Commands

```bash
# Python tests (latest local run: 55 passed, 4 skipped without torch/chromadb/faiss in Py3.13 .venv)
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -p no:cacheprovider -v

# Frontend build & lint
cd frontend && npm ci && npm run build && npm run lint

# Module 2 CPU PyTorch training (use .venv-train/ Python 3.11 + torch==2.2.2) or dry runs
.venv/bin/python services/mod2_transformers/train_baseline.py --dry-run
.venv/bin/python -m services.mod2_transformers.train_classifier --data services/mod2_transformers/datasets/classifier_dataset.jsonl --dry-run
.venv/bin/python -m services.mod2_transformers.train_decoder_qgen --data services/mod2_transformers/datasets/qgen_dataset.jsonl --dry-run
.venv/bin/python -m services.mod2_transformers.train_seq2seq_summary --data services/mod2_transformers/datasets/summary_dataset.jsonl --dry-run

# Module 3 20-question + 5-OOD mixed-format RAG evaluation
.venv/bin/python docs/evaluate_rag.py

# Module 4 offline QLoRA dry run & 24-case held-out eval runner
.venv/bin/python -m services.mod4_finetune.train_peft --dry-run
.venv/bin/python -m services.mod4_finetune.eval_compare --dry-run --format markdown
```

## Module Readiness Summary

| Area | Status | Details |
| :--- | :--- | :--- |
| Auth, Progress & Gateway | Ready | Argon2id, refresh rotation, logout revocation, per-learner progress RBAC, security headers, SPA proxy |
| Mod 1 (Multimodal) | Ready (offline `scikit-learn` + optional local Whisper) | Zero external APIs; `TfidfVectorizer` + `LogisticRegression` (`0.7222` test acc, `0.7583` 5-fold CV) + `openai/whisper-tiny` WAV ASR via `.venv-train/` (`requirements-hf.txt`) |
| Mod 2 (Transformers) | Ready (trained on CPU) | JWT API (`/report`, `/classify`, `/generate-question`, `/summarise`); encoder (`0.3333` acc / `0.2457` macro-F1), decoder QGen (`test_ppl=81.81`, `q_valid=0.6667`, `distinct_1=0.90` + sampling tests), seq2seq summariser (`test_ppl=614.10`, `token_f1=0.0165`) |
| Mod 3 (RAG) | Ready (HF MiniLM + FLAN-T5 + fallback) | Mixed `.md`/`.txt`/`.json`/`.jsonl`/`.csv`/`.html`/optional `.pdf`; ChromaDB/FAISS/local; `all-MiniLM-L6-v2` + `flan-t5-small` via `.venv-train/` (`ML 0.65–0.86` vs `OOD 0.07–0.18`, `20/20` hit rate, `5/5` abstentions) with hashed TF-IDF + `scikit-learn` extractive fallback |
| Mod 4 (Fine-tuning) | Ready (`--dry-run`) | `Qwen/Qwen2.5-3B-Instruct` config, QLoRA trainer, `generate_eval_preds.py` & 24-case comparison runner *(GPU run pending)* |
| Frontend & Compose | Build & config OK | React 19 + Vite 8 + multi-stage Dockerfile wired to live Gateway APIs *(Docker Desktop E2E pending)* |

> **Hygiene checklist:** Set `APP_ENV=production`, a 32+ char `JWT_SECRET_KEY`, and swap in-memory auth/revocation/progress stores to MongoDB (`motor`) before multi-replica production. Never commit `.env`, datasets, vector indices, model weights, or checkpoints.
