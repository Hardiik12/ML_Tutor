# Architecture — ML Concept Tutor (SDP Project #42)

## 1. Project Scope

**Machine Learning Concept Tutor (SDP Project #42)** is a modular, microservice-based AI tutoring platform that diagnoses learner misconceptions across ML concepts, generates step-by-step explanations, grounds answers in verifiable course citations, and supports faculty-managed fine-tuning workflows.

### Core Goals
- **Multimodal Diagnosis (Module 1):** Validate and diagnose learner submissions across text, audio explanations, whiteboard/lecture videos, and ML diagnostic plots (loss curves, confusion matrices, ROC/PR curves, residual plots).
- **Transformer Reasoning (Module 2):** Train and evaluate a baseline PyTorch Transformer on ML concept explanation pairs and integrate sequence-level reasoning behind a clean service contract.
- **Citation-Grounded RAG (Module 3):** Ingest curated ML notes, textbooks, and lecture handouts into chunked vector indices (ChromaDB / FAISS) and return top-k evidence snippets with structured `CitationRef` citations.
- **Domain Fine-Tuning & Evaluation (Module 4):** Faculty/admin-only workflow for curated fine-tuning jobs, adapter management, and rubric-based evaluation (planned for Reviews 2–3).
- **Zero-Trust Edge Gateway & RBAC:** Expose only the API Gateway publicly; isolate all microservices, MongoDB, ChromaDB, and FAISS volumes on the private `ml_tutor_internal` Docker bridge network with Argon2id password hashing and short-lived access + refresh JWTs.

### Non-Goals for Review 1
- Production-scale GPU training or large pretrained weight commits in Git.
- Live audio/video ASR/VLM inference in Module 1 (contracts and `501` stubs are ready; text diagnosis runs a deterministic baseline).
- Full React/Next.js frontend UI implementation (container scaffold with `/health` is in place).

---

## 2. System Architecture

![ML Tutor System Architecture](architecture.png)

```mermaid
flowchart LR
    Client["Learner / Faculty / Admin Client"] -->|HTTPS / Port 8000| GW["API Gateway\n(services/gateway)"]

    subgraph Internal["Private Docker Network: ml_tutor_internal"]
        GW -->|/auth/*| Auth["Auth Service\n(services/auth :8001)"]
        GW -->|/api/mod1/* - learner+| M1["Mod 1: Multimodal\n(services/mod1_multimodal :8002)"]
        GW -->|/api/mod2/* - learner+| M2["Mod 2: Transformers\n(services/mod2_transformers :8003)"]
        GW -->|/api/mod3/* - learner+| M3["Mod 3: RAG\n(services/mod3_rag :8004)"]
        GW -->|/api/mod4/* - faculty+| M4["Mod 4: Fine-tuning\n(services/mod4_finetune :8005)"]
        GW -->|/frontend| FE["Frontend Scaffold\n(frontend :3000)"]

        Auth --> Mongo[("MongoDB 7\nmongo_data volume")]
        M1 --> Mongo
        M2 --> Mongo
        M3 --> Mongo
        M3 --> Chroma[("ChromaDB\nchroma_data volume")]
        M3 --> FAISS[("FAISS Index\nfaiss_data volume")]
        M4 --> Mongo
    end
```

### Service Responsibilities & RBAC Matrix

| Component | Internal Address | Role / Responsibility | Auth / RBAC Policy |
| :--- | :--- | :--- | :--- |
| `gateway` | `:8000` (only published port) | CORS, JSON error normalization, JWT enforcement, reverse proxy, strips spoofed `X-User-*` headers | Enforces `shared/auth_dep/jwt_guard.py` |
| `auth` | `auth:8001` | Argon2id password verification, short-lived access + refresh JWT issuing, `/auth/refresh` rotation, `/auth/me` | Public login; refresh token for rotation; access token for `/auth/me` |
| `mod1_multimodal` | `mod1_multimodal:8002` | Pydantic-validated diagnosis APIs (`text` and `audio` baselines live; `video`, `plot` `501` stubs) | `learner`, `faculty`, `admin` |
| `mod2_transformers` | `mod2_transformers:8003` | Causal baseline (`config.json`, `train_baseline.py`) + encoder-only concept classifier (`classifier_config.json`, `train_classifier.py`) | `learner`, `faculty`, `admin` |
| `mod3_rag` | `mod3_rag:8004` | Corpus ingestion, overlapping chunking, ChromaDB / FAISS / local-JSON retrieval with `CitationRef` output | `learner`, `faculty`, `admin` |
| `mod4_finetune` | `mod4_finetune:8005` | Fine-tuning & evaluation pipeline scaffold | `faculty`, `admin` only (`learner` gets `403`) |
| `frontend` | `frontend:3000` | Minimal HTTP scaffold serving `/health` (UI framework planned next) | Proxied behind gateway |
| `mongodb` | `mongodb:27017` | Persistent store for users, sessions, diagnosis history, and job metadata | Private network only (`mongo_data` volume) |
| `chromadb` | `chromadb:8000` | Persistent vector store for RAG chunks | Private network only (`chroma_data` volume) |

### Shared Contracts & Security Controls
- `shared/contracts/mod1_schemas.py`: Single source of truth for Pydantic v2 request/response contracts across `text`, `audio`, `video`, and `plot` diagnosis, `CitationRef`, `DiagnosisResponse`, and `HealthResponse`.
- `shared/auth_dep/jwt_guard.py`: Validates HS256 Bearer JWTs (`iss`, `aud`, `exp`, `sub`, `role`), rejects `token_type="refresh"` on protected access endpoints with HTTP `401`, and enforces RBAC returning HTTP `403` on insufficient role permissions.
- Secret hygiene: `.env`, local indices, caches, and model checkpoints (`*.pt`, `*.pth`, `*.safetensors`, `*.bin`, `*.onnx`, `*.faiss`) are excluded via `.gitignore`.

---

## 3. Dataset & Source Planning Notes

> **Status:** External datasets and model weights are intentionally **not committed** to Git. Only a small original sample corpus (`services/mod3_rag/sample_corpus/ml_concepts.md`) is tracked for smoke testing.

| Module | Modality / Task | Planned Data Sources | Preprocessing & Storage Plan | Licensing / Privacy Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Mod 1** | Text concept queries | Curated ML FAQ & misconception pairs (synthetic + faculty-authored seed set + anonymized lab Q&A) | Strip PII, normalize LaTeX/code blocks, validate with `TextDiagnosisRequest` | Exclude student identifiers; faculty approval for internal lab Q&A |
| **Mod 1** | Audio explanations | Short 30–120 s recorded learner explanations + LibriSpeech/custom ML term eval clips | Resample to 16 kHz mono WAV, Whisper ASR transcripts with segment timestamps | Explicit recording consent; store audio in object storage outside Git |
| **Mod 1** | Video explanations | Screencast / whiteboard walkthrough clips with equation slides | Keyframe sampling (`0.5–1.0 fps`), OCR/equation extraction + ASR alignment | Consent required for human faces/voices; store media outside Git |
| **Mod 1** | Diagnostic plots | Synthetic matplotlib/scikit-learn plots (overfitting, underfitting, class imbalance, ROC/PR, residual patterns) | Label plot type + issue taxonomy, PNG/JPEG resize & normalization | Synthetic generation avoids third-party copyright restrictions |
| **Mod 2** | Concept reasoning (Transformer baseline) | Structured JSONL `{"prompt", "completion"}` pairs derived from open ML textbooks & syllabus notes | Deterministic train/val split (90/10), whitespace/BPE tokenization, fixed context window | Track source URL/license per JSONL row; keep checkpoints in `checkpoints/` |
| **Mod 3** | RAG knowledge base | Open-licensed ML references (e.g., *Dive into Deep Learning*, *scikit-learn* docs, *CS229* public notes, course handouts, sample corpus) | Recursive/overlapping word chunking (`chunk_size=120`, `overlap=30`), deterministic `source_id` + chunk metadata, persist to `chroma_data` / `faiss_data` | Preserve attribution (`source_id`, `title`, `url`); respect CC-BY / BSD / MIT terms |
| **Mod 4** | Fine-tuning & eval | Faculty-reviewed prompt/response preference pairs + held-out misconception rubric set | Deduplicate against Mod 2/3 eval splits to prevent leakage | Access restricted to `faculty`/`admin` via gateway RBAC |

### Module 2 Dataset Metadata (`train_classifier.py` & `train_baseline.py`)

| Field | Seed Dataset (Tracked in Code for Smoke Runs) | Planned Expanded Dataset (Reviews 2–3, Outside Git) |
| :--- | :--- | :--- |
| **Source** | `builtin_seed_ml_concepts_v1` — original project-authored ML concept queries/answers aligned with Mod 1 & Mod 3 taxonomy | Curated JSONL from open ML course FAQs (*Dive into Deep Learning*, *scikit-learn* docs, *CS229* public notes) + faculty-reviewed anonymized learner queries |
| **Licence** | Project-original (same licence as repository; zero third-party text copied) | Respect source licences (CC-BY / BSD / MIT) with per-row `source_url` & `licence` attribution |
| **Size** | **Classifier:** 30 examples across 6 balanced classes (5/class)<br>**Causal LM baseline:** 10 Q/A concept pairs | Target 1,500–3,000+ labeled queries (classifier) and 500–2,000+ curated explanation pairs (causal LM) |
| **Cleaning** | Strip ASCII control characters (`\x00-\x08`, `\x0b-\x0c`, `\x0e-\x1f`, `\x7f`), collapse repeated whitespace, drop empty rows, validate labels against allowed set, case-insensitive deduplication | Same pipeline plus PII redaction, Unicode normalization, LaTeX block preservation, and near-duplicate filtering |
| **Split & Reproducibility** | **Classifier:** Configured stratified `70% / 15% / 15%` (`seed=42`; min 1 example/class in val & test, yielding `18 / 6 / 6` on the 30-row seed set) with logged `counts`, `class_counts`, `overlap_count == 0`, and **SHA-256** dataset fingerprint<br>**Causal LM:** Deterministic `80% / 20%` (`seed=42`) | Stratified `70% / 15% / 15%` with frozen SHA-256 manifests and group-aware splitting so paraphrases of the same question do not leak across splits |
| **Artifacts** | Checkpoints saved under `.gitignore`-d `checkpoints/mod2_classifier/` and `checkpoints/mod2_baseline/` | Versioned externally in object storage / DVC (never committed to Git) |

> **Tokenizer Fit Note:** In `train_classifier.py`, `SimpleWhitespaceTokenizer.fit(...)` is fit **strictly on the `train` split** (never on `val` or `test`) to prevent vocabulary leakage.

### Module 2 Hyperparameter Justification

Both configurations (`config.json` for the causal baseline and `classifier_config.json` for the encoder-only classifier) are sized for reproducible CPU/laptop smoke testing and small-corpus experimentation without overfitting severely or requiring multi-GPU hardware.

| Hyperparameter | Causal (`config.json`) | Classifier (`classifier_config.json`) | Rationale |
| :--- | :--- | :--- | :--- |
| **Architecture** | Decoder-style causal mask (`TransformerEncoder` + square subsequent mask) | Bidirectional encoder-only (`TransformerEncoder`, no causal mask) | Next-token Q/A generation requires left-to-right causality; concept classification benefits from full bidirectional context across the entire question. |
| **Layers (`n_layers`)** | `2` | `2` | Shallow 2-layer stack avoids severe over-parameterization and vanishing gradients on small corpora while still modeling multi-hop token interactions. |
| **Attention Heads (`n_heads`)** | `4` | `4` | `d_model / n_heads = 32` dims per head — enough subspace diversity to track syntax, negation (e.g., *"not overfitting"*), and ML domain keywords simultaneously. |
| **Embedding Size (`d_model` / `d_ff`)** | `128` / `256` | `128` / `256` | `2×` FFN expansion (vs. `4×` in BERT-base) cuts parameter count roughly in half for fast CPU iteration while maintaining sufficient capacity for a 6-class taxonomy. |
| **Context Length (`max_seq_len`)** | `128` | `128` | Learner concept questions and short explanations typically fit within 20–80 words; 128 tokens accommodates context + special tokens without wasting quadratic attention compute. |
| **Pooling** | LM head over all positions | `"mean"` (supports `"cls"`) | Masked mean pooling aggregates signal across every valid token, which converges more reliably than a single `[CLS]` token when training from scratch on small datasets. |
| **Learning Rate (`learning_rate`)** | `3e-4` | `5e-4` | Standard AdamW regime for small Transformers trained from scratch; slightly higher (`5e-4`) suits supervised 6-class cross-entropy with linear warmup (`10%`) and cosine decay. |
| **Batch Size (`batch_size`)** | `8` | `8` | Produces multiple gradient updates per epoch on small splits (e.g., 21–24 train items) while keeping peak CPU/MPS memory minimal. |
| **Epochs (`epochs`)** | `5` | `10` | Causal LM smoke run checks convergence trend in 5 epochs; classification runs 10 epochs with best-`val_loss` checkpoint selection to avoid keeping an overfit final epoch. |
| **Dropout & Weight Decay** | `0.10` / `0.01` | `0.15` / `0.01` | Slightly stronger dropout (`0.15`) regularizes the small-sample classifier head against memorizing seed phrasings; `weight_decay=0.01` stabilizes AdamW norms alongside `grad_clip=1.0`. |

### Leakage & Evaluation Safeguards
- Separate seed prompts used for RAG corpus authoring from held-out misconception evaluation prompts.
- Version datasets with SHA-256 manifests before running Review-2/3 training experiments; never commit raw datasets or large binaries to Git.
- Track retrieval metrics (Recall@k, MRR, citation accuracy) alongside Mod 2 validation loss/perplexity and Mod 1 schema compliance.

---

## 4. Review-1 Rubric Mapping Table

| Review-1 Criterion | Expected Evidence | Repo Artifact(s) | Status | Next Steps (Review 2–3) |
| :--- | :--- | :--- | :--- | :--- |
| **Problem Statement & Scope** | Clear objectives, target users, module boundaries, non-goals | `README.md`, `docs/architecture.md` (§1) | Ready | Refine KPIs with faculty mentor feedback |
| **System Architecture & Security** | Microservice diagram, private networking, auth/RBAC, secret hygiene | `docker-compose.yml`, `services/gateway/main.py`, `services/auth/`, `shared/auth_dep/jwt_guard.py`, `docs/architecture.md` (§2) | Ready (verified with `pytest`; Docker runtime pending Docker Desktop) | Swap `InMemoryUserStore` for MongoDB (`motor`); add TLS termination & rate limiting |
| **Dataset & Source Planning** | Source list, preprocessing plan, licensing/PII/leakage controls | `docs/architecture.md` (§3), `services/mod3_rag/sample_corpus/ml_concepts.md` | Ready | Assemble versioned JSONL splits & synthetic plot dataset |
| **API Contracts & Mod 1 Baseline** | Validated Pydantic v2 schemas + working text & audio endpoints + JSON errors | `shared/contracts/mod1_schemas.py`, `services/mod1_multimodal/main.py`, `tests/test_mod1_audio.py` | Ready (`text` & `audio` baselines live; `video`/`plot` return `501`) | Wire learned classifier/LLM, Whisper ASR, keyframe VLM, and plot CV pipeline |
| **Mod 2 Transformers (Causal + Encoder)** | Reproducible PyTorch causal baseline + encoder-only classifier + rationale | `services/mod2_transformers/config.json`, `train_baseline.py`, `classifier_config.json`, `train_classifier.py`, `docs/architecture.md` (§3) | Ready (`--dry-run` verified locally; `torch` training runs in PyTorch/Docker env) | Train on expanded JSONL splits on GPU; record loss/macro-F1 curves & confusion matrices |
| **Mod 3 RAG Ingest & Retrieval** | Chunking, ChromaDB/FAISS adapters, cited retrieval results | `services/mod3_rag/ingest_retrieve.py`, `services/mod3_rag/sample_corpus/ml_concepts.md` | Ready (local cosine backend verified via `pytest`; ChromaDB & FAISS adapters included) | Switch default embedder to `sentence-transformers`; wire HTTP endpoint to `chromadb` service |
| **Testing & Engineering Hygiene** | Automated unit/smoke tests, Conventional Commits, feature branches, clean repo | `tests/test_auth_gateway.py`, `tests/test_review1_smoke.py`, `.gitignore`, `.env.example` | Ready | Add GitHub Actions CI running `pytest` + lint on PRs; run Compose integration tests |

---

## 5. Module 2 Architecture Mapping & Viva Summary

| Architecture | Style | Task in Project #42 | Repo Implementation |
| :--- | :--- | :--- | :--- |
| **Encoder-only** | BERT-style bidirectional | ML concept classification | `services/mod2_transformers/train_classifier.py` |
| **Decoder-only** | GPT-style causal | Question generation + sampling tests (`temperature`, `top-k`, `top-p`) | `services/mod2_transformers/train_baseline.py` |
| **Encoder-decoder** | T5-style seq2seq | Topic summarisation | `services/mod2_transformers/train_seq2seq_summary.py` |

**Quick Viva Summary:** ML Tutor runs nine Docker services on the private `ml_tutor_internal` bridge network with only `gateway` exposed publicly. Authentication uses Argon2id + short-lived access/refresh JWTs with single-use rotation (`learner`, `faculty`, `admin`). Module 1 validates all four modalities with Pydantic v2 JSON schemas; Module 2 covers encoder-only, decoder-only, and encoder-decoder Transformers; Module 3 retrieves top-5 overlapping chunks from ChromaDB/FAISS with grounded citations and explicit abstentions; Module 4 runs offline 4-bit QLoRA fine-tuning and evaluates ≥20 held-out Q&A cases.
