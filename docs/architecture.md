# Architecture — ML Concept Tutor (SDP Project #42)

## 1. Project Scope

**Machine Learning Concept Tutor (SDP Project #42)** is a modular, microservice-based AI tutoring platform that diagnoses learner misconceptions across ML concepts, generates step-by-step explanations, grounds answers in verifiable course citations, and supports faculty-managed fine-tuning workflows.

### Core Goals
- **Multimodal Diagnosis (Module 1):** Validate and diagnose learner submissions across text, audio explanations, whiteboard/lecture videos, and ML diagnostic plots (loss curves, confusion matrices, ROC/PR curves, residual plots).
- **Transformer Reasoning (Module 2):** Train and evaluate a baseline PyTorch Transformer on ML concept explanation pairs and integrate sequence-level reasoning behind a clean service contract.
- **Citation-Grounded RAG (Module 3):** Ingest curated ML notes, textbooks, and lecture handouts into chunked vector indices (ChromaDB / FAISS) and return top-k evidence snippets with structured `CitationRef` citations.
- **Domain Fine-Tuning & Evaluation (Module 4):** Faculty/admin-only workflow for curated fine-tuning jobs, adapter management, and rubric-based evaluation (planned for Reviews 2–3).
- **Zero-Trust Edge Gateway & RBAC:** Expose only the API Gateway publicly; isolate all microservices, MongoDB, ChromaDB, and FAISS volumes on the private `ml_tutor_internal` Docker bridge network with Argon2id password hashing and short-lived access + refresh JWTs.

### Scope Notes
- Production-scale GPU training and large pretrained weight commits are intentionally excluded from Git.
- Module 1 runs 100% offline using a `scikit-learn` `Pipeline` (`TfidfVectorizer` 1–2 grams + `LogisticRegression` + TF-IDF cosine similarity) in `services/mod1_multimodal/sklearn_engine.py`, plus optional local Hugging Face `openai/whisper-tiny` WAV transcription in `services/mod1_multimodal/hf_audio.py` (no external API calls).
- Module 2 trains all three Transformer families offline on CPU (`.venv-train/`, Python 3.11 + `torch==2.2.2`) using project-original JSONL datasets (`120`/`48`/`30` rows); checkpoints stay gitignored.
- Module 4 GPU QLoRA execution is deferred pending GPU access (`--dry-run` and 24-case eval harness are ready).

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
| `mod1_multimodal` | `mod1_multimodal:8002` | Pydantic-validated diagnosis APIs for all 4 modalities powered by offline `scikit-learn` (`TfidfVectorizer` + `LogisticRegression` + cosine similarity), optional local `openai/whisper-tiny` WAV ASR (`hf_audio.py`), and worked maths | `learner`, `faculty`, `admin` |
| `mod2_transformers` | `mod2_transformers:8003` | JWT-protected `/health`, `/report`, `/classify`, `/generate-question`, `/summarise` wired to trained `.pt` checkpoints via `checkpoint_runtime.py` (with lightweight fallback when PyTorch/checkpoints are absent); offline PyTorch trainers (`train_classifier.py`, `train_decoder_qgen.py`, `train_seq2seq_summary.py`, `train_baseline.py`) | `learner`, `faculty`, `admin` |
| `mod3_rag` | `mod3_rag:8004` | Multi-format ingestion (`.md`, `.txt`, `.json`, `.jsonl`, `.csv`, `.html`/`.htm`, optional `.pdf`), overlapping chunking, ChromaDB / FAISS / local JSON; optional local Hugging Face `sentence-transformers/all-MiniLM-L6-v2` (384-dim) + `google/flan-t5-small` (`hf_models.py`), falling back cleanly to hashed TF-IDF + `scikit-learn` extractive synthesis | `learner`, `faculty`, `admin` |
| `mod4_finetune` | `mod4_finetune:8005` | Offline QLoRA config (`Qwen/Qwen2.5-3B-Instruct`), trainer, and 24-case held-out eval runner | `faculty`, `admin` only (`learner` gets `403`) |
| `frontend` | `frontend:3000` | React 19 + Vite 8 + TypeScript SPA built via multi-stage Dockerfile (`frontend/server.mjs` + `/health`) | Proxied behind gateway |
| `mongodb` | `mongodb:27017` | Persistent store for users, sessions, diagnosis history, and job metadata | Private network only (`mongo_data` volume) |
| `chromadb` | `chromadb:8000` | Persistent vector store for RAG chunks | Private network only (`chroma_data` volume) |

### Shared Contracts & Security Controls
- `shared/contracts/mod1_schemas.py`: Single source of truth for Pydantic v2 request/response contracts across `text`, `audio`, `video`, and `plot` diagnosis, `CitationRef`, `DiagnosisResponse`, and `HealthResponse`.
- `shared/auth_dep/jwt_guard.py`: Validates HS256 Bearer JWTs (`iss`, `aud`, `exp`, `sub`, `role`), rejects `token_type="refresh"` on protected access endpoints with HTTP `401`, and enforces RBAC returning HTTP `403` on insufficient role permissions.
- Secret hygiene: `.env`, local indices, caches, and model checkpoints (`*.pt`, `*.pth`, `*.safetensors`, `*.bin`, `*.onnx`, `*.faiss`) are excluded via `.gitignore`.

---

## 3. Dataset & Source Planning Notes

> **Status:** External datasets and model weights are intentionally **not committed** to Git. Small project-original datasets (`services/mod2_transformers/datasets/*.jsonl`) and mixed RAG sources (`services/mod3_rag/knowledge_base/{machine_learning_basics.md,solved_problems.json,metrics_formulas.csv}`, `services/mod3_rag/sample_corpus/ml_concepts.md`) are tracked for reproducible offline verification.

| Module | Modality / Task | Planned Data Sources | Preprocessing & Storage Plan | Licensing / Privacy Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Mod 1** | Text concept queries | Curated ML FAQ & misconception pairs (synthetic + faculty-authored seed set + anonymized lab Q&A) | Strip PII, normalize LaTeX/code blocks, validate with `TextDiagnosisRequest` | Exclude student identifiers; faculty approval for internal lab Q&A |
| **Mod 1** | Audio explanations | Short 30–120 s recorded learner explanations + LibriSpeech/custom ML term eval clips | Resample to 16 kHz mono WAV, Whisper ASR transcripts with segment timestamps | Explicit recording consent; store audio in object storage outside Git |
| **Mod 1** | Video explanations | Screencast / whiteboard walkthrough clips with equation slides | Keyframe sampling (`0.5–1.0 fps`), OCR/equation extraction + ASR alignment | Consent required for human faces/voices; store media outside Git |
| **Mod 1** | Diagnostic plots | Synthetic matplotlib/scikit-learn plots (overfitting, underfitting, class imbalance, ROC/PR, residual patterns) | Label plot type + issue taxonomy, PNG/JPEG resize & normalization | Synthetic generation avoids third-party copyright restrictions |
| **Mod 2** | Concept reasoning (Transformer baseline) | Structured JSONL `{"prompt", "completion"}` pairs derived from open ML textbooks & syllabus notes | Deterministic train/val split (90/10), whitespace/BPE tokenization, fixed context window | Track source URL/license per JSONL row; keep checkpoints in `checkpoints/` |
| **Mod 3** | RAG knowledge base | Open-licensed ML references (e.g., *Dive into Deep Learning*, *scikit-learn* docs, *CS229* public notes, course handouts, sample corpus) | Recursive/overlapping word chunking (`chunk_size=120`, `overlap=30`), deterministic `source_id` + chunk metadata, persist to `chroma_data` / `faiss_data` | Preserve attribution (`source_id`, `title`, `url`); respect CC-BY / BSD / MIT terms |
| **Mod 4** | Fine-tuning & eval | Faculty-reviewed prompt/response preference pairs + held-out misconception rubric set | Deduplicate against Mod 2/3 eval splits to prevent leakage | Access restricted to `faculty`/`admin` via gateway RBAC |

### Module 2 Dataset Metadata (`train_classifier.py`, `train_decoder_qgen.py`, `train_seq2seq_summary.py`)

| Field | Curated Offline Datasets (Tracked, Project-Original) | Planned Expanded Dataset (Future GPU Runs, Outside Git) |
| :--- | :--- | :--- |
| **Source** | `services/mod2_transformers/datasets/classifier_dataset.jsonl` (`sha256: a5dc1aded3dc002aa5a5e13115e3928ca60a5636b8c2f7debadff44bc559e531`)<br>`qgen_dataset.jsonl` (`sha256: 02e00eb971bc78bf446307c31846954fd4394cf23f38f2ffb1f2b5861397f416`)<br>`summary_dataset.jsonl` (`sha256: 98b03ede94c87c0ce953c0c59829c42cddace49383ebc7a7d7c41ba457be93c7`) | Curated JSONL from open ML course FAQs (*Dive into Deep Learning*, *scikit-learn* docs, *CS229* public notes) + faculty-reviewed anonymized learner queries |
| **Licence** | Project-original (repository licence; zero third-party text copied) | Respect source licences (CC-BY / BSD / MIT) with per-row `source_url` & `licence` attribution |
| **Size** | **Classifier:** 120 rows (6 balanced classes × 20)<br>**Decoder QGen:** 48 rows<br>**Encoder-Decoder Summariser:** 30 rows | Target 1,500–3,000+ labeled queries (classifier) and 500–2,000+ curated generation/summary pairs |
| **Cleaning** | Strip ASCII control characters (`\x00-\x08`, `\x0b-\x0c`, `\x0e-\x1f`, `\x7f`), collapse repeated whitespace, drop empty rows (`dropped_empty: 0`), validate labels against allowed set, case-insensitive deduplication (`dropped_duplicates: 0`) | Same pipeline plus PII redaction, Unicode normalization, LaTeX block preservation, and near-duplicate filtering |
| **Split & Reproducibility** | **Classifier:** Stratified `70% / 15% / 15%` (`seed=42`, `84 / 18 / 18`, `overlap_count: 0`, train-only vocab fit)<br>**Decoder QGen:** `34 / 7 / 7` (`seed=42`, `vocab_size: 263`)<br>**Summariser:** `18 / 6 / 6` (`seed=42`, `vocab_size: 369`) | Stratified `70% / 15% / 15%` with frozen SHA-256 manifests and group-aware splitting so paraphrases do not leak across splits |
| **Artifacts & Results** | Checkpoints saved under `.gitignore`-d `checkpoints/mod2_{classifier,qgen,seq2seq}/`. Measured CPU metrics (`torch==2.2.2`, Py 3.11.15) recorded in [mod2_training_report.md](mod2_training_report.md) & [mod2_training_report.json](mod2_training_report.json):<br>• Classifier (`best_epoch=8`): `test_loss=1.8275`, `accuracy=0.3333`, `macro_f1=0.2457`<br>• QGen (`best_epoch=12`): `test_loss=4.4044`, `test_ppl=81.8079`, `question_validity_rate=0.6667`, `distinct_1=0.90`<br>• Summariser (`best_epoch=1`): `test_loss=6.4202`, `test_ppl=614.0954`, `test_mean_token_f1=0.0165` | Versioned externally in object storage / DVC (never committed to Git); fine-tune pretrained T5/BART backbone for stronger summarisation fluency |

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
| **API Contracts & Mod 1 Baseline** | Validated Pydantic v2 schemas + working text, audio, video & plot endpoints + JSON errors | `shared/contracts/mod1_schemas.py`, `services/mod1_multimodal/{main.py,sklearn_engine.py}`, `docs/sklearn_engine_report.json`, `tests/test_mod1_audio.py`, `tests/test_mod1_to_3_strict.py` | Ready (all 4 modalities live offline with `scikit-learn`: `test_accuracy=0.7222`, 5-fold CV `0.7583 ± 0.0808`; zero external API calls) | Add local Whisper ASR, keyframe OCR/VLM, and CV plot extraction if raw media parsing is required |
| **Mod 2 Transformers (All 3 Families)** | Reproducible PyTorch encoder-only, decoder-only (with `temperature`/`top_k`/`top_p`), and encoder-decoder + JWT API + rationale | `services/mod2_transformers/{datasets/,main.py,train_classifier.py,train_decoder_qgen.py,train_seq2seq_summary.py,train_baseline.py}`, `docs/mod2_training_report.{md,json}`, `docs/architecture.md` (§3) | Ready (all 3 trained on CPU in `.venv-train/` with PyTorch `2.2.2`; report & API live) | Scale datasets / swap in pretrained T5 backbone for higher encoder/summariser metrics |
| **Mod 3 RAG Ingest & Retrieval** | Mixed-format ingestion, chunking, ChromaDB/FAISS adapters, cited `top_k=5` retrieval, abstentions & 20-Q eval | `services/mod3_rag/{ingest_retrieve.py,main.py,knowledge_base/}`, `docs/evaluate_rag.py`, `docs/rag_eval_report.json` | Ready (`.csv`/`.json`/`.md` indexed: `20/20` hit rate, `0.8325` keyword recall, `1.0` extractive faithfulness, `5/5` OOD abstentions) | Switch default embedder to `sentence-transformers`; run live `chromadb` service in Compose |
| **Testing & Engineering Hygiene** | Automated unit/smoke tests, Conventional Commits, feature branches, clean repo | `tests/` (`55 passed, 4 skipped`), `.gitignore`, `.env.example` | Ready | Add GitHub Actions CI running `pytest` + lint on PRs; run Compose integration tests |

---

## 5. Module 2 Architecture Mapping & Viva Summary

| Architecture | Style | Task in Project #42 | Repo Implementation |
| :--- | :--- | :--- | :--- |
| **Encoder-only** | BERT-style bidirectional | ML concept classification (`120` rows, `accuracy=0.3333`, `macro_f1=0.2457`) | `services/mod2_transformers/train_classifier.py` |
| **Decoder-only** | GPT-style causal | Question generation (`48` rows, `test_ppl=81.81`, `q_valid=0.6667`, `distinct_1=0.90`) + sampling tests (`temperature`, `top-k`, `top-p`) | `services/mod2_transformers/train_decoder_qgen.py` (+ `train_baseline.py`) |
| **Encoder-decoder** | T5-style seq2seq | Topic summarisation (`30` rows, `test_ppl=614.10`, `token_f1=0.0165`) | `services/mod2_transformers/train_seq2seq_summary.py` |

**Quick Viva Summary:** ML Tutor runs nine Docker services on the private `ml_tutor_internal` bridge network with only `gateway` exposed publicly. Authentication uses Argon2id + short-lived access/refresh JWTs with single-use rotation (`learner`, `faculty`, `admin`). Module 1 validates all four modalities with Pydantic v2 JSON schemas; Module 2 trains and serves encoder-only, decoder-only, and encoder-decoder Transformers; Module 3 ingests mixed formats (`.md`, `.txt`, `.json`, `.jsonl`, `.csv`, `.html`/`.htm`, optional `.pdf`) and retrieves top-5 overlapping chunks from ChromaDB/FAISS (or local 2048-dim hashed TF-IDF with `min_score=0.18`) with grounded citations and explicit abstentions (`5/5` OOD abstained); Module 4 runs offline 4-bit QLoRA fine-tuning and evaluates ≥20 held-out Q&A cases.

## Module 4 Dataset Metadata

### ML Explanation Q&A Dataset

- File: `services/mod4_finetune/datasets/ml_explanation_qa.jsonl`
- Format: JSONL (`prompt`, `response`)
- Source: Original educational examples authored for ML Tutor.
- Licence: CC0-1.0.
- Metadata and SHA-256: `services/mod4_finetune/datasets/dataset_metadata.json`.
- Proposed split: 80% training, 10% validation and 10% testing.
- Held-out evaluation: `services/mod4_finetune/heldout_eval_qa.jsonl`.
- Leakage validation: performed using the Module 4 dry-run harness.

GPU-based QLoRA training remains deferred until suitable GPU access is available. Dry-run validation does not represent completed model training.

## Module 3 Knowledge Base Expansion

### Knowledge-base contents

The knowledge base contains eight files:

- `machine_learning_basics.md`
- `metrics_formulas.csv`
- `solved_problems.json`
- `loss_curve_interpretation.md`
- `confusion_matrix_metrics.md`
- `regularization_l1_l2.md`
- `transformers_attention.md`
- `rag_and_peft.md`

The five new Markdown notes contain original ML Tutor educational
content dedicated under CC0-1.0. Each note records its reference
title, URL and reference project's licence. Reference licences
describe the referenced projects; they do not replace the CC0
licence of the original notes.

### Retrieval configuration

- Backend: local hashed TF-IDF, 2048 dimensions.
- Retrieval: top-k = 5.
- Chunk size: 80.
- Chunk overlap: 20.
- Minimum relevance score: 0.18.
- Supported corpus formats include Markdown, JSON and CSV.

### Latest RAG evaluation

Evaluation performed offline using 20 in-domain questions
and five out-of-domain abstention checks.

| Metric | Result |
|---|---:|
| Documents indexed | 73 |
| Chunks indexed | 74 |
| In-domain retrieval hits | 20/20 |
| Retrieval hit rate | 1.00 |
| Mean keyword recall | 0.82 |
| Faithfulness score | 1.00 |
| OOD abstention rate | 1.00 |
| OOD checks passed | 5/5 |

Report: `docs/rag_eval_report.json`.
