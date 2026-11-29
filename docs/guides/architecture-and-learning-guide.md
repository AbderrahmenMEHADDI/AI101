# AI101 — Architecture Reference & Engineering Learning Guide

This guide documents **everything inside the AI101 repository** — how data enters, how it is cleaned, gated, indexed, retrieved, and served, which components are active vs. scaffolded, and the key AI & systems-engineering lessons illustrated by the codebase.

> **Companion CLI Guide:** For copy-paste operational commands (running `course_corpus`, Qdrant, `search_course`, `vector_chat`, and local `llama-server`), see [system-guide.md](system-guide.md).

---

## 1. End-to-End System Architecture

AI101 currently contains **one active preprocessing + dual-RAG architecture**, **one legacy PDF region-extraction pipeline**, and **scaffolded application/ML layers** (`app/frontend`, `quiz`/`grading`/`analytics`, `training/`, `grading/`, `evaluation/`).

```mermaid
flowchart TD
    RAW["data/raw (PDF, .ipynb, .md)"] --> CC["course_corpus.py (Active Ingestion)"]
    POL["configs/course-policy.json"] --> CC

    CC --> SNAP["Snapshot current/: records.jsonl, manifest.jsonl, review.jsonl, quality_report.json, lm_*.jsonl, previews/, visual_assets/"]
    CC --> FTS_A["course.sqlite (FTS5 Student Index)"]

    subgraph PATH_A["Path A: Lightweight Lexical Chat (Wired to FastAPI)"]
        FTS_A --> CCHAT["course_chat.py"]
        API["FastAPI POST /api/chat/"] --> CCHAT
        CCHAT --> LLAMA1["llama-server :18081 (OpenAI-compatible)"]
    end

    subgraph PATH_B["Path B: Modular Hybrid Vector RAG (CLI & RAGPipeline)"]
        SNAP -->|"audience == student (includes unverified vision)"| IDX["index_course.py (Qdrant + bge-base-en-v1.5)"]
        SNAP -->|"optional manual fix -> review_status: approved"| RV["review_vision.py"]
        RV -->|"new reviewed records.jsonl"| IDX
        SNAP -->|"exact same records.jsonl"| LEX["search_course build-lexical (FTS5)"]
        RV -->|"optional new snapshot"| LEX

        IDX --> HYB["retrieve_hybrid (RRF k=60 + SHA-256 check)"]
        LEX --> HYB
        HYB --> RR["Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2)"]
        RR --> CTX["ContextBuilder (4000 token budget + 4-gram dedup)"]
        CTX --> PRM["PromptBuilder (8 grounding rules)"]
        PRM --> GEN["RAGPipeline / vector_chat.py"]
        GEN --> LLAMA2["OpenAICompatibleGenerator or OllamaGenerator"]
    end

    subgraph LEGACY["Legacy Alternative PDF Path"]
        RAW --> ING["pipelines/ingestion.py (pdfplumber + PyMuPDF + hybrid_chunker)"]
        ING --> IDX_L["QdrantStore"]
    end

    subgraph SCAFFOLD["Scaffolded / Placeholder Layers"]
        STUBS["FastAPI quiz / grading / analytics stubs"]
        FE["app/frontend (Next.js starter)"]
        ML["training/ + grading/ + evaluation/ + data/annotated/"]
    end
```

### Current Implementation Status

| Layer / Area | Status | Files | Notes |
|---|---|---|---|
| **Active Corpus Ingestion** | Working | [`rag_ingestion/preprocessing/course_corpus.py`](../../rag_ingestion/preprocessing/course_corpus.py) | Extracts PDFs, `.ipynb`, `.md`; cleans margins; runs OCR fallback, tables, visual assets, optional VLM captioning; publishes atomic `current/` snapshots |
| **Manual Vision Review CLI** | Working | [`rag_ingestion/preprocessing/review_vision.py`](../../rag_ingestion/preprocessing/review_vision.py) | Optional post-hoc correction tool: marks one reviewed vision record `review_status: "approved"` in a new `records.jsonl` (does not gate indexing) |
| **Path A — SQLite Chat** | Working | [`rag_ingestion/generation/course_chat.py`](../../rag_ingestion/generation/course_chat.py) | FTS5 retrieval + query expansion (`A*`, `bfs`, `dfs`, `csp`) → local `llama-server` |
| **Path B — Hybrid Vector RAG** | Working | [`index_course.py`](../../rag_ingestion/storage/index_course.py), [`hybrid.py`](../../rag_ingestion/retrieval/hybrid.py), [`reranker.py`](../../rag_ingestion/retrieval/reranker.py), [`rag.py`](../../rag_ingestion/pipelines/rag.py) | Qdrant cosine search + snapshot-bound FTS5 + RRF + Cross-Encoder + ContextBuilder + PromptBuilder |
| **Legacy PDF Ingestion** | Working (older path) | [`rag_ingestion/pipelines/ingestion.py`](../../rag_ingestion/pipelines/ingestion.py) | Region classification (`pdfplumber` + `PyMuPDF`), `hybrid_chunker.py`, `atomic_chunker.py` |
| **FastAPI Backend** | Partial | [`app/backend/main.py`](../../app/backend/main.py) | `GET /api/health` and `POST /api/chat/` work via `course_chat`; `quiz`, `grading`, `analytics` return stub payloads |
| **Frontend** | Starter template | [`app/frontend/app/page.js`](../../app/frontend/app/page.js) | Default Next.js App Router scaffold (Next.js 16.4.3 / React 19.3.0); not yet connected to FastAPI |
| **Training / Grading / Eval** | Scaffolded | `training/`, `grading/`, `evaluation/`, `data/annotated/` | Currently `__init__.py` placeholders / empty directories; [`configs/config.yaml`](../../configs/config.yaml) is an older template config |
| **Kaggle / HPC Notebook** | Working | [`kaggle_full_preprocessing.ipynb`](../../notebooks/preprocessing/kaggle_full_preprocessing.ipynb) | Offloads `course_corpus` + `--vision` (`llama.cpp`, default `qwen3-vl-8b-q4` preset; also `qwen3-vl-8b-q8`, `qwen3-vl-32b`, `qwen2.5-vl-3b`) to Kaggle/HPC GPUs and zips outputs |

---

## 2. Repository Structure Map

```text
AI101/
├── configs/
│   ├── course-policy.json              # Active student access & held-out split policy
│   └── config.yaml                     # Older template config (not read by rag_ingestion)
├── data/
│   ├── raw/                            # Source Lectures, Textbooks, Exams, Tests, Labs, Tutorials, Resources, Additional
│   ├── preprocessing/outputs/          # Default production snapshot target (run-* + current symlink)
│   ├── figures/                        # Default figure output dir (created by rag_ingestion.core.config)
│   └── annotated/                      # Empty placeholders: alignment_dataset/, qa_pairs/, rubrics/
├── rag_ingestion/
│   ├── core/                           # config.py (env settings), schema.py (Chunk Pydantic model)
│   ├── loaders/                        # notebook_loader.py (active), pdf_loader.py & router.py (legacy)
│   ├── classifiers/                    # record_classifier.py (active), content_classifier.py (legacy)
│   ├── extractors/                     # vision.py, prepared_tables.py, visual_assets.py (active); text/table/figure/ocr_extractor.py (legacy)
│   ├── preprocessing/                  # course_corpus.py, cleaning.py, cache.py, exercise_pairs.py, review_vision.py
│   ├── chunking/                       # hybrid_chunker.py, atomic_chunker.py (legacy)
│   ├── embeddings/                     # embedder.py (BAAI/bge-base-en-v1.5 singleton, loaded on import)
│   ├── storage/                        # qdrant_store.py, index_course.py
│   ├── retrieval/                      # retriever.py, hybrid.py, reranker.py, search_course.py
│   ├── generation/                     # context_builder.py, prompt_builder.py, generator.py, course_chat.py, vector_chat.py
│   ├── pipelines/                      # rag.py (active RAGPipeline), ingestion.py (legacy PDF ingestion)
│   ├── requirements/                   # course.txt, vector.txt, dev.txt
│   └── tests/                          # Unit tests for chunker, context builder, embedder, OCR, Qdrant, tables
├── app/
│   ├── backend/                        # FastAPI app (chat wired to course_chat; quiz/grading/analytics stubs)
│   └── frontend/                       # Next.js starter template
├── notebooks/                          # Kaggle/HPC preprocessing notebook (kaggle_full_preprocessing.ipynb) & scaffolded subdirs
├── docs/guides/                        # system-guide.md & this architecture-and-learning-guide.md
├── tests/                              # Integration/unit tests for course_corpus, vision, index_course, hybrid retrieval
├── training/, grading/, evaluation/    # Scaffolded Python packages (__init__.py placeholders)
└── temp/                               # Git-ignored local experiments & snapshots
```

---

## 3. Data Flow Visualizations

### 3.1 Active Ingestion & Cleaning Pipeline (`course_corpus.py`)

```mermaid
flowchart TD
    IN["Input: data/raw or single file"] --> SCAN["Discover .pdf, .ipynb, .md"]
    SCAN --> KEY["Compute cache_key (source_id + SHA-256 + options + code/pymupdf/tessdata fingerprint)"]
    KEY -->|"--incremental and --vision off and artifacts complete"| HIT["Restore cached units + assets from current/source_cache/"]
    KEY -->|"cache miss or --vision active"| TYPE{"File type?"}

    TYPE -->|".pdf"| MARGIN["Detect repeated top/bottom 10% margins across 60%+ of pages"]
    MARGIN --> NAT["Extract sorted native text + strip repeated margins & page numbers"]
    NAT --> OCRCHK{"non-ws chars under 35 and visual elements?"}
    OCRCHK -->|"yes"| OCR["Tesseract OCR (200 DPI, eng) if longer than native text"]
    OCRCHK -->|"no"| TABCHK
    OCR --> TABCHK{"--extract-tables?"}
    TABCHK -->|"yes"| TAB["PyMuPDF find_tables() -> Markdown + bbox"]
    TABCHK -->|"no"| VISCHK
    TAB --> VISCHK{"--vision visual/all?"}
    VISCHK -->|"yes"| CROP["Crop embedded images (at least 50px & 1% area; --vision all adds full page) at 150 DPI"]
    CROP --> VLM["Vision LLM via Ollama or llama-server (NO_VISUAL -> empty)"]
    VISCHK -->|"no"| PREVIEW

    TYPE -->|".ipynb"| CELLS["Read cells without executing; emit code, markdown, and bounded 4000-char cell_output"]
    CELLS --> NBVIS["If --vision != off: describe PNG/JPEG outputs via Vision LLM"]
    TYPE -->|".md"| MD["Emit single markdown document unit"]

    VLM --> PREVIEW["Flag equations, suspicious chars, OCR, tables, sparse visuals, missing vision -> review.jsonl + previews/"]
    NBVIS --> PREVIEW
    MD --> PREVIEW
    HIT --> PUB
    PREVIEW --> PUB["Clean NFC text, split up to 300-word passages, assign audience & LM split"]
    PUB --> ART["Write run-* outputs + course.sqlite + atomically swap current symlink"]
```

### 3.2 Access Policy, Held-Out Splits & Vision Review State

```mermaid
flowchart LR
    subgraph POLICY["configs/course-policy.json"]
        SRC["Source Path"] --> CHK{"Single file with --student?"}
        CHK -->|"yes"| STU["audience: student"]
        CHK -->|"no"| GRP{"Top folder in student_source_groups? (Lectures, Resources, Textbooks)"}
        GRP -->|"no (Exams, Tests, Labs, Tutorials, Additional)"| RES["audience: restricted"]
        GRP -->|"yes"| TB{"Is textbook?"}
        TB -->|"no (Lectures, Resources)"| STU
        TB -->|"yes: textbook chapter"| TBC{"Chapter in 1..11?"}
        TBC -->|"yes"| STU
        TBC -->|"no"| SUP["audience: supplementary"]
    end

    subgraph LMSPLIT["LM Export Gate (native/code/markdown >= 35 words, deduplicated)"]
        STU -->|"chapter == 4"| VAL["lm_validation.jsonl"]
        STU -->|"chapter == 8"| TST["lm_test.jsonl"]
        STU -->|"all other chapters"| TRN["lm_train.jsonl"]
    end

    subgraph VISGATE["Vision Labeling & Optional Manual Review"]
        VGEN["method: vision (from course_corpus)"] --> UNV["review_status: unverified (INDEXED in course.sqlite, Qdrant & lexical.sqlite when student)"]
        UNV -->|"optional review_vision.py --id --text"| APP["review_status: approved (human-reviewed replacement in new records.jsonl)"]
    end
```

### 3.3 End-to-End Hybrid RAG Query Lifecycle (`RAGPipeline.answer`)

```mermaid
sequenceDiagram
    actor User
    participant CLI as vector_chat / RAGPipeline
    participant Emb as Embedder (bge-base-en-v1.5)
    participant Q as QdrantStore
    participant SQL as SQLite FTS5
    participant Hyb as retrieve_hybrid
    participant RR as CrossEncoder (MiniLM-L-6-v2)
    participant CB as ContextBuilder + PromptBuilder
    participant LLM as llama-server / Ollama

    User->>CLI: Query + --collection + --lexical-index
    CLI->>Emb: Embed query (768-dim float32)
    Emb-->>CLI: query_vector
    CLI->>Q: Cosine search (top_k = 20, score_threshold = 0.0)
    Q-->>Hyb: Dense candidates + metadata (audience, snapshot_sha256)
    Hyb->>Hyb: Fail closed if non-student or snapshot_sha256 != lexical metadata
    Hyb->>SQL: FTS5 OR-term query (porter unicode61, up to 40 terms, top 20)
    SQL-->>Hyb: Lexical candidates
    Hyb->>Hyb: Reciprocal Rank Fusion sum(1 / (60 + rank)), top 20
    Hyb-->>RR: Merged candidate list
    RR->>RR: Score (query, passage) pairs (if > 1 candidate) and keep top 5
    RR-->>CB: Reranked chunks sorted by logit score
    CB->>CB: Format [Source N], drop >= 85% 4-gram duplicates, cap 4000 tokens
    CB->>CB: Inject 8 grounding rules (SYSTEM / CONTEXT / QUESTION / ANSWER)
    CB->>LLM: Send full prompt (temperature = 0.1, max_tokens = 1024)
    LLM-->>CLI: Generated answer text
    CLI-->>User: RAGResult (answer, sources, grounded, latency_ms, debug)
```

---

## 4. Detailed Component Breakdown

### 4.1 Core Configuration & Schema (`rag_ingestion/core/`)
- **[`config.py`](../../rag_ingestion/core/config.py)**: Central settings read from environment variables (and `.env`):
  - **Embeddings:** `EMBEDDING_MODEL="BAAI/bge-base-en-v1.5"`, `EMBEDDING_DEVICE=None` (auto `cuda` or `cpu`), `EMBEDDING_BATCH_SIZE=32`.
  - **Vector DB:** `QDRANT_URL="http://localhost:6333"`, `QDRANT_API_KEY=None`, `COLLECTION_NAME="rag_system_0"`.
  - **Retrieval & Reranking:** `TOP_K_RETRIEVAL=20`, `TOP_K_RERANK=5`, `FINAL_TOP_K=5`, `CROSS_ENCODER_MODEL="cross-encoder/ms-marco-MiniLM-L-6-v2"`.
  - **Context & Generation:** `MAX_CONTEXT_TOKENS=4000`, `MAX_OUTPUT_TOKENS=1024`, `TEMPERATURE=0.1`, `GENERATION_TIMEOUT=120`, `GENERATOR_BACKEND="ollama"` (`"ollama"` or `"openai-compatible"`), `GENERATION_MODEL="qwen3:8b"`, `ENABLE_THINKING=false`, `ENABLE_WARMUP=true`.
  - **Vision & Legacy Chunking/OCR:** `VISION_MODEL="qwen2.5vl:3b"`, `OLLAMA_URL="http://localhost:11434"`, `FIGURES_DIR="./data/figures"` (created on import), `OCR_DPI=300`, `OCR_LANG="eng+fra+ara"`, `OCR_PSM=3`, `MIN_OCR_CONFIDENCE=60`, `MAX_CHUNK_TOKENS=400`, `MIN_CHUNK_TOKENS=80`, `OVERLAP_TOKENS=50`, `SIMILARITY_THRESHOLD=0.65`.
- **[`schema.py`](../../rag_ingestion/core/schema.py)**: Unified Pydantic `Chunk` (`chunk_id`, `doc_id`, `chunk_type`, `content`, `page` 0-based, `atomic`, `token_count`, `image_path`, `parent_section`, `metadata`).

### 4.2 Preprocessing, Extractors & Classifiers (`rag_ingestion/preprocessing/`, `extractors/`, `classifiers/`, `loaders/`)
- **[`course_corpus.py`](../../rag_ingestion/preprocessing/course_corpus.py)**: Active CLI builder (`python -m rag_ingestion.preprocessing.course_corpus`). Handles recursive discovery, margin stripping, OCR fallback, table extraction, visual rendering, optional VLM captioning, FTS5 `course.sqlite` creation, LM dataset splits, and atomic snapshot rotation (`run-*` + `current` symlink).
- **[`cleaning.py`](../../rag_ingestion/preprocessing/cleaning.py)**:
  - `clean_text()`: NFC normalization (preserving mathematical superscripts) and stripping null/soft-hyphen characters.
  - `repeated_page_margins()` & `clean_page_margins()`: Removes repeated headers/footers ($\ge 60\%$ of pages in top/bottom 10%) and bottom page numbers without mangling body text.
  - `has_equation()` & `suspicious_text()`: Flags math symbols, `\ufffd`, and Private Use Area characters (`\ue000-\uf8ff`) into `review.jsonl`.
  - `passages(max_words=300)`: Paragraph-aware chunking preserving line breaks.
- **[`cache.py`](../../rag_ingestion/preprocessing/cache.py)**: Content-addressed per-source cache (`source_cache/<sha256>.json`) verifying all expected preview and visual-asset files exist before restoring.
- **[`vision.py`](../../rag_ingestion/extractors/vision.py)**: Sends base64 PNG/JPEG crops to a local VLM (`timeout=900` s) via either `/v1/chat/completions` (`llama` backend, `max_tokens=256`, `temperature=0`, `repeat_penalty=1.15`) or `/api/chat` (`ollama` backend, `stream=False`). Raises `ValueError` on empty output and normalizes `"NO_VISUAL"` to `""`. (When vision returns nothing for a detected visual page/output, `course_corpus.py` logs a missing-vision item to `review.jsonl` instead of writing a caption.)
- **[`prepared_tables.py`](../../rag_ingestion/extractors/prepared_tables.py)** & **[`visual_assets.py`](../../rag_ingestion/extractors/visual_assets.py)**: PyMuPDF `find_tables()` Markdown extractor and `150 DPI` full-page (`pdf_page`) + embedded-image crop (`pdf_image_crop`) + notebook `png`/`jpg`/`svg` output (`notebook_output`) extractor with `nearby_text` (`max_chars=1600`) and `related_text_ids` / `visual_asset_ids` linkage.
- **[`review_vision.py`](../../rag_ingestion/preprocessing/review_vision.py)**: Optional manual review CLI (`approve()`) that clones `records.jsonl` via `os.link`, rewriting one `method: "vision"` record to `"Visual description (human reviewed): ..."` with `review_status: "approved"` without mutating the source snapshot.
- **[`exercise_pairs.py`](../../rag_ingestion/preprocessing/exercise_pairs.py)**: Matches numbered `Exercise N` blocks between `Tutorials/TutoN.pdf` and `Tutorials/solutions/Tuto N...pdf` into `annotation_candidates.jsonl` during full `data/raw` runs.
- **[`record_classifier.py`](../../rag_ingestion/classifiers/record_classifier.py)** & **[`notebook_loader.py`](../../rag_ingestion/loaders/notebook_loader.py)**: Maps `(unit_kind, method)` to `content_type` and reads Jupyter cells + `stream`/`execute_result`/`display_data`/`error` outputs without executing code.

### 4.3 Storage, Indexing & Hybrid Retrieval (`rag_ingestion/embeddings/`, `storage/`, `retrieval/`)
- **[`embedder.py`](../../rag_ingestion/embeddings/embedder.py)**: Singleton wrapping `SentenceTransformer("BAAI/bge-base-en-v1.5")` (`768`-dim normalized float32 vectors). Note that `embedder_instance = Embedder()` executes at module import time.
- **[`qdrant_store.py`](../../rag_ingestion/storage/qdrant_store.py)**: Cosine-similarity Qdrant wrapper supporting `doc_id` and `chunk_type` payload filters and schema validation against the embedding dimension.
- **[`index_course.py`](../../rag_ingestion/storage/index_course.py)**: Enforces `audience == "student"` (note: both `unverified` and `approved` student vision records are included; `review_status` is preserved in payload metadata), deterministically hashes `record["id"]` into UUIDv5, forbids overwriting existing collections, and supports `--reuse-collection` for unchanged text with matching `EMBEDDING_MODEL` and vector dimension.
- **[`hybrid.py`](../../rag_ingestion/retrieval/hybrid.py)** & **[`search_course.py`](../../rag_ingestion/retrieval/search_course.py)**: Builds snapshot-bound FTS5 lexical indexes (`build-lexical` via `read_student_chunks()`) and runs `retrieve_hybrid()` (up to 40 deduplicated FTS5 `OR` terms, without `course_chat`'s synonym expansions) + `rerank()` (`search`) for retrieval-only evaluation.
- **[`reranker.py`](../../rag_ingestion/retrieval/reranker.py)**: Cross-Encoder singleton (`cross-encoder/ms-marco-MiniLM-L-6-v2`) outputting unbounded relevance logits (skipped when `<= 1` candidate).

### 4.4 Context, Prompting & Generation (`rag_ingestion/generation/`, `pipelines/`)
- **[`context_builder.py`](../../rag_ingestion/generation/context_builder.py)**: Enforces `MAX_CONTEXT_TOKENS` (`4000`), formats `[Source N]` metadata headers, and removes $\ge 85\%$ 4-gram near-duplicates.
- **[`prompt_builder.py`](../../rag_ingestion/generation/prompt_builder.py)**: Wraps context and query with 8 strict grounding rules (inline `[Source N]` citation, accurate table numbers, explicit figure attribution, exact refusal string when evidence is missing).
- **[`generator.py`](../../rag_ingestion/generation/generator.py)**: Abstract `BaseGenerator` with `OllamaGenerator` (full token/speed telemetry via `ollama.generate`) and `OpenAICompatibleGenerator` (`COURSE_CHAT_URL` / `COURSE_MODEL`).
- **[`rag.py`](../../rag_ingestion/pipelines/rag.py)** & **[`vector_chat.py`](../../rag_ingestion/generation/vector_chat.py)**: `RAGPipeline` orchestrating warmup (enabled by default via `ENABLE_WARMUP=true`), dense or hybrid retrieval, reranking (`FINAL_TOP_K=5`), context/prompt construction, generation, and structured `debug` telemetry.
- **[`course_chat.py`](../../rag_ingestion/generation/course_chat.py)**: Path A standalone FTS5 chat over `course.sqlite` (top 4 passages truncated to `1600` chars each, `temperature=0`, `max_tokens=220`).

### 4.5 Legacy PDF Region Pipeline (`rag_ingestion/pipelines/ingestion.py`)
Kept alongside the newer `course_corpus` path and covered by its own unit tests:
- [`loaders/pdf_loader.py`](../../rag_ingestion/loaders/pdf_loader.py) & [`loaders/router.py`](../../rag_ingestion/loaders/router.py): PDF loading and extension routing.
- [`classifiers/content_classifier.py`](../../rag_ingestion/classifiers/content_classifier.py): `PyMuPDF` + `pdfplumber` bounding-box geometry rules separating `table`, `figure`, `text`, and `scanned` regions.
- [`extractors/table_extractor.py`](../../rag_ingestion/extractors/table_extractor.py), [`figure_extractor.py`](../../rag_ingestion/extractors/figure_extractor.py), [`ocr_extractor.py`](../../rag_ingestion/extractors/ocr_extractor.py), [`text_extractor.py`](../../rag_ingestion/extractors/text_extractor.py): `pdfplumber` + `pandas` Markdown tables, `200 DPI` figure crop + OCR + Ollama vision, `300 DPI` OCR (discarding Tesseract `-1` confidences), and native text extraction excluding table/figure bounding boxes.
- [`chunking/hybrid_chunker.py`](../../rag_ingestion/chunking/hybrid_chunker.py) & [`atomic_chunker.py`](../../rag_ingestion/chunking/atomic_chunker.py): NLTK sentence tokenization + SentenceTransformer cosine similarity boundary cuts (`< 0.65`) + `MAX_CHUNK_TOKENS=400` cap (with a trailing-merge exception when the final chunk is under `MIN_CHUNK_TOKENS=80`) + non-additive `OVERLAP_TOKENS=50` overlap, while keeping tables/figures `atomic=True`.

### 4.6 FastAPI Backend & Next.js Frontend (`app/`)
- **[`app/backend/main.py`](../../app/backend/main.py)**: Exposes `/api/health`, `/api/docs`, and four route modules:
  - `/api/chat/` ([`chat.py`](../../app/backend/api/routes/chat.py) → [`chat_service.py`](../../app/backend/services/chat_service.py)): calls `course_chat.answer` via `asyncio.to_thread`, mapping SQLite/network failures to HTTP `503` (currently stateless per request, echoing or generating `conversation_id`).
  - `/api/quiz/generate`, `/api/grading/submit`, `/api/analytics/{student_id}`: currently return stub responses (`TODO`).
- **[`app/backend/core/config.py`](../../app/backend/core/config.py)** & **[`app/backend/models/schemas.py`](../../app/backend/models/schemas.py)**: Backend Pydantic settings (`APP_NAME`, `PORT=8000`, `CORS_ORIGINS`, plus unused template fields `EMBEDDING_MODEL="sentence-transformers/all-MiniLM-L6-v2"`, `VECTOR_STORE_PATH`, `MODEL_PATH`, `DATABASE_URL`) and entity schemas (`Student`, `QuizAttempt`, `Conversation`).
- **[`app/frontend/app/page.js`](../../app/frontend/app/page.js)**: Default Next.js starter template.

---

## 5. Key Engineering & AI Concepts to Learn from This Codebase

### 1. Why Hybrid Retrieval + Cross-Encoder Reranking Beats Single-Method Search
- **Bi-encoder dense search** (`BAAI/bge-base-en-v1.5`) encodes query and chunk *independently* into `768`-dim vectors. It captures meaning and paraphrases, but can rank exact symbols/acronyms (like `A*`, `BFS`, `CSP`, city names) poorly.
- **Lexical FTS5 (`porter unicode61`)** matches exact words and stems fast, so technical terms aren't lost.
- **Reciprocal Rank Fusion (`1 / (k + rank)` with `k=60`)** combines dense and lexical rankings using **ranks instead of raw scores**, avoiding fragile normalization between cosine similarities and SQLite BM25 scores.
- **Cross-Encoder reranking** (`ms-marco-MiniLM-L-6-v2`) feeds `[query + passage]` *together* through full self-attention. Because it is too slow to run over thousands of chunks, it runs only on the top `20` merged candidates — giving high precision in ~`150–200 ms` on CPU. Remember its outputs are **unbounded logits** (e.g., `+3.19` vs `-2.37`), not `0..1` probabilities.

### 2. Fail-Closed Data Integrity & Snapshot Synchronization
- **Hash-pinned indexes:** `index_course.py` stamps `snapshot_sha256` on every Qdrant point, and `build_lexical_index()` stores `(collection, records_sha256)` inside `lexical.sqlite`. `retrieve_hybrid()` **fails closed** if Qdrant and SQLite come from different snapshots or if a non-student record leaks in.
- **Atomic publishing:** `course_corpus.py` builds inside an isolated `run-*` directory and swaps the `current` symlink via `os.replace`; `review_vision.py` and `build_lexical_index()` write temp files and publish via `os.link`. Readers never observe a half-written snapshot or index.
- **Idempotent vector IDs:** Mapping `record["id"]` → `uuid5` lets `--reuse-collection` copy unchanged vectors across rebuilds without creating duplicate points.

### 3. Policy Enforcement & Train/Test Leakage Prevention
- Extracting everything (`records.jsonl`) while gating student retrieval (`audience == "student"`) lets instructors inspect and annotate exams/solutions without exposing answer keys to the student chatbot.
- Splitting `held_out_chapters` (`4` → validation, `8` → test) and excluding `ocr`, `cell_output`, `table`, and `vision` records during export prevents evaluation data leakage and noisy artifacts in `lm_train.jsonl`.

### 4. Provenance Labeling for Vision/OCR & Atomic Chunking
- **Small VLMs hallucinate structured diagrams:** Running `Qwen2.5-VL 3B` on dense graph/table images frequently mixes up edges/weights or truncates at `256` tokens, while OCR struggles on math equations. `course_corpus.py` prefixes VLM outputs with `"Visual description (model generated; unverified): "` and sets `review_status: "unverified"`. Note that currently `course.sqlite`, `index_course.py`, and `build_lexical_index()` index **all** `audience == "student"` records including unverified vision captions; [`review_vision.py`](../../rag_ingestion/preprocessing/review_vision.py) provides an atomic copy workflow to replace bad captions (`review_status: "approved"`), and strict gating could be added inside `read_student_chunks()` if human verification is required before production deployment.
- **Structure matters as much as correctness:** Keeping tables/figures `atomic=True` preserves row-column meaning, and formatting approved visual data as Markdown tables or one-item-per-line bullets helps downstream LLMs avoid mixing adjacent numbers.

### 5. Isolating Retrieval Quality vs. Generator Capacity with Telemetry
- Inspecting `RAGResult.debug` (`retrieval_ms`, `rerank_ms`, `context_tokens`, `generation_ms`) separates **retrieval bugs** from **LLM capacity limits**:
  - In local CPU experiments, retrieval + reranking finishes in `~0.27 s` and ranks the right source `#1`, while tiny local models (`0.5B` / `3B`) account for `>99%` of latency (`~35 s`) and still loop, refuse, or confuse multi-edge facts.
  - Never treat `"grounded": true` in `RAGResult` as proof of factual accuracy — in [`rag.py`](../../rag_ingestion/pipelines/rag.py#L280), it only indicates that the LLM HTTP call completed without raising an exception.
  - Also note the `OpenAICompatibleGenerator` telemetry gap (`output_tokens: 0`, `tokens_per_sec: 0.0`) vs. `OllamaGenerator`, and remember that [`app/backend`](../../app/backend/services/chat_service.py) is still wired to **Path A** (`course_chat.py`) rather than **Path B** (`RAGPipeline`).
