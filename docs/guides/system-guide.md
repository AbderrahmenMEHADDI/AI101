# AI101 — Complete System Documentation & User Guide

This guide documents every implemented part of the **AI101** platform as of its current state, how all components fit together, and the exact commands to prepare course data, run retrieval/chat (both SQLite-only and Hybrid Qdrant + SQLite), start the API server, and run tests.

---

## 1. Current Project Status (Implemented vs. Scaffolded)

| Area | Status | What exists right now |
|---|---|---|
| **Preprocessing & Extraction** | **Working** | [`rag_ingestion/preprocessing/course_corpus.py`](../../rag_ingestion/preprocessing/course_corpus.py) extracts PDFs (native text, margin cleaning, Tesseract OCR, optional tables, page renders, optional Ollama vision), Jupyter notebooks (Markdown, code, and saved text outputs), and Markdown files, with incremental caching and quality reports. |
| **Local SQLite Chat** | **Working** | [`rag_ingestion/generation/course_chat.py`](../../rag_ingestion/generation/course_chat.py) retrieves passages from FTS5 `course.sqlite` and generates answers via an OpenAI-compatible `llama-server`. |
| **Hybrid Vector + Lexical RAG** | **Working** | [`index_course.py`](../../rag_ingestion/storage/index_course.py), [`search_course.py`](../../rag_ingestion/retrieval/search_course.py), [`hybrid.py`](../../rag_ingestion/retrieval/hybrid.py), [`reranker.py`](../../rag_ingestion/retrieval/reranker.py), and [`vector_chat.py`](../../rag_ingestion/generation/vector_chat.py) combine Qdrant dense search (`BAAI/bge-base-en-v1.5`), SQLite FTS5 lexical search, Reciprocal Rank Fusion (RRF), Cross-Encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`), and LLM generation. |
| **FastAPI Backend** | **Partial** | `GET /api/health` and `POST /api/chat/` are wired to [`course_chat.py`](../../rag_ingestion/generation/course_chat.py). `/api/quiz/generate`, `/api/grading/submit`, and `/api/analytics/{student_id}` currently return placeholder responses. |
| **Automated Tests** | **Working** | Unit/integration test suites in [`tests/`](../../tests) and [`rag_ingestion/tests/`](../../rag_ingestion/tests). |
| **Frontend (`app/frontend`)** | **Starter Template** | Default Next.js App Router scaffold (`app/frontend/app/page.js`); not yet wired to the backend API. |
| **Training / Grading / Evaluation** | **Scaffolded** | Directories in `training/`, `grading/`, and `evaluation/` currently contain package placeholders (`__init__.py`) and `.gitkeep` folders; `configs/config.yaml` is an older template config. |

> **Legacy vs. Active Ingestion Path:** [`rag_ingestion/pipelines/ingestion.py`](../../rag_ingestion/pipelines/ingestion.py) provides an older PDF region-classification (`pdfplumber`) ingestion flow. The active course workflow uses **`course_corpus` → `index_course`**.

---

## 2. Architecture Overview

```mermaid
flowchart TD
    RAW["data/raw/ (PDF, .ipynb, .md)"] --> PREP["rag_ingestion.preprocessing.course_corpus"]
    POLICY["configs/course-policy.json"] --> PREP

    PREP --> SNAP["Snapshot current/: records.jsonl, review.jsonl, quality_report.json, lm_*.jsonl"]
    PREP --> FTS["course.sqlite (FTS5 student index)"]

    %% Path A: SQLite Chat & Backend
    FTS --> CCHAT["rag_ingestion.generation.course_chat"]
    API["FastAPI POST /api/chat/"] --> CCHAT
    CCHAT --> LLM["llama-server (127.0.0.1:18081)"]

    %% Path B: Modular Vector / Hybrid RAG
    SNAP -->|"audience == student"| IDX["rag_ingestion.storage.index_course"]
    IDX --> QDRANT["Qdrant Collection (BAAI/bge-base-en-v1.5)"]
    SNAP -->|"audience == student"| LEX["search_course build-lexical"]
    LEX --> LEXDB["Snapshot-bound lexical.sqlite"]

    QDRANT --> HYB["retrieve_hybrid (RRF k=60)"]
    LEXDB --> HYB
    HYB --> RR["Cross-Encoder Reranker (MiniLM-L-6-v2)"]
    RR --> SCHAT["search_course search (chunks & timings)"]
    RR --> VCHAT["rag_ingestion.generation.vector_chat (RAGPipeline)"]
    VCHAT --> LLM
```

### Three Available Retrieval Modes

| Mode | Command / Entry Point | Retrieval Engines | Reranking | Backend API Default? |
|---|---|---|---|---|
| **1. Lexical-only (SQLite FTS5)** | `rag_ingestion.generation.course_chat` | SQLite FTS5 (`course.sqlite`) | No | **Yes** (`POST /api/chat/`) |
| **2. Dense-only (Qdrant)** | `rag_ingestion.generation.vector_chat` *(without `--lexical-index`)* | Qdrant cosine similarity | Cross-Encoder (unless `--no-rerank`) | No |
| **3. Hybrid RAG (Dense + Lexical)** | `rag_ingestion.retrieval.search_course search` or `rag_ingestion.generation.vector_chat` *(with `--lexical-index`)* | Qdrant + SQLite FTS5 merged via **Reciprocal Rank Fusion (RRF)** | Cross-Encoder (unless `--no-rerank`) | No |

---

## 3. Prerequisites & Environment Setup

Run all commands from the repository root (`cd ~/AI101`).

For running heavy preprocessing, `--vision`, Qdrant embeddings, or 8B+ LLMs on Kaggle GPUs instead of locally, upload [`notebooks/demos/ai101_kaggle_hybrid_rag.ipynb`](../../notebooks/demos/ai101_kaggle_hybrid_rag.ipynb).

### 3.1 Python Virtual Environment & Dependencies

Choose the requirements file matching what you want to run:

```sh
# 1. Create venv (if not already present)
python3 -m venv .venv

# 2a. Minimal: local preprocessing + SQLite course_chat only (PyMuPDF)
.venv/bin/python -m pip install -r rag_ingestion/requirements/course.txt

# 2b. Full RAG + Vector + Hybrid search (includes course.txt, qdrant-client, sentence-transformers, pytesseract, pdfplumber, etc.)
.venv/bin/python -m pip install -r rag_ingestion/requirements/vector.txt

# 2c. Add pytest for running the test suites
.venv/bin/python -m pip install -r rag_ingestion/requirements/dev.txt

# 2d. FastAPI backend dependencies
.venv/bin/python -m pip install -r app/backend/requirements.txt
```

For OCR on sparse scanned PDF pages, ensure English Tesseract data (`eng.traineddata`) is present in `.venv/share/tessdata/` or point `TESSDATA_PREFIX` to its directory.

### 3.2 Local LLM Server (`llama-server`)

Both `course_chat` and `vector_chat` (with `GENERATOR_BACKEND=openai-compatible`) call an OpenAI-compatible endpoint defaulting to `http://127.0.0.1:18081/v1/chat/completions`.

In this workspace, `llama.cpp` (`b12776`) and `Qwen2.5-0.5B-Instruct Q4_K_M` (`tutor.gguf`) are located under `.venv/local-rag/`:

```sh
# Run in a dedicated terminal
.venv/local-rag/llama-b12776/llama-server -m .venv/local-rag/tutor.gguf --host 127.0.0.1 --port 18081 -c 4096 -t 4
```

To use a different local or remote OpenAI-compatible endpoint (e.g., a larger model hosted via tunnel), export:

```sh
export COURSE_CHAT_URL="http://127.0.0.1:18081/v1/chat/completions"
export COURSE_MODEL="local"
```

### 3.3 Qdrant Vector Database (for Dense & Hybrid RAG)

Run Qdrant locally via Podman (defaults to `http://localhost:6333`):

```sh
# Create and start the container the first time
podman run -d --name ai101-qdrant -p 127.0.0.1:6333:6333 docker.io/qdrant/qdrant:latest

# On later sessions, start the existing container
podman start ai101-qdrant

# Verify Qdrant is reachable
curl -s http://127.0.0.1:6333/
```

Point your shell to Qdrant (and optionally to a pre-cached Hugging Face directory so models load locally without re-downloading):

```sh
export QDRANT_URL=http://127.0.0.1:6333
export QDRANT_API_KEY=""
# Optional: if BAAI/bge-base-en-v1.5 and cross-encoder/ms-marco-MiniLM-L-6-v2 are cached there:
export HF_HOME=/tmp/ai101-hybrid-model-cache
```

### 3.4 Optional: Ollama Vision Server (only for `--vision`)

Only needed if you pass `--vision visual` or `--vision all` to `course_corpus`:

```sh
ollama pull qwen2.5vl:3b
# Default endpoint: http://127.0.0.1:11434 (override with --vision-url or OLLAMA_URL)
```

---

## 4. Access Policy & Dataset Splits (`configs/course-policy.json`)

[`configs/course-policy.json`](../../configs/course-policy.json) controls which extracted documents are eligible for student retrieval and how LM training splits are assigned:

```json
{
  "student_source_groups": ["Lectures", "Resources", "Textbooks"],
  "lecture_topics": ["Course organisation", "Introduction", "Intelligent agents", "Search", "Beyond classical search", "Adversarial search", "Constraint satisfaction", "Logical agents", "First-order logic", "First-order inference"],
  "textbook_source": "Textbooks/artificial intelligence a modern approach.pdf",
  "textbook_student_chapters": [1, 11],
  "held_out_chapters": {"4": "validation", "8": "test"}
}
```

- **Full `data/raw/` runs**: **All** folders (`Lectures`, `Resources`, `Textbooks`, `Labs`, `Exams`, `Tests`, `Tutorials`, `Additional`) are extracted into `records.jsonl`, **but only** `student_source_groups` (and textbook chapters `1–11`) get `audience: "student"` and enter `course.sqlite`, Qdrant, and `lexical.sqlite`. Everything else is marked `audience: "restricted"`.
- **Single-file runs**: Pass `--student` to mark a single PDF, `.ipynb`, or `.md` file as `audience: "student"`. (`--student` is rejected for directories.)
- **Subfolder pitfall**: Running `course_corpus 'data/raw/Labs'` on a subfolder strips `"Labs/"` from `source`, so every record becomes `"restricted"` (good for inspecting `records.jsonl`, but rejected by `index_course`). To test Hybrid RAG on a single restricted folder locally without modifying [`configs/course-policy.json`](../../configs/course-policy.json), pass a temporary `--policy` file or slice `records.jsonl` (see Section 7.4).
- **LM splits**: Lecture and textbook chapter 4 go to `lm_validation.jsonl`, chapter 8 goes to `lm_test.jsonl`, and all other student-eligible native passages (≥ 35 words, deduplicated) go to `lm_train.jsonl`.

---

## 5. Preparing & Extracting Course Documents (`course_corpus`)

### 5.1 Build the Main Production Corpus (`data/preprocessing/outputs`)

```sh
.venv/bin/python -m rag_ingestion.preprocessing.course_corpus --extract-tables --extract-visuals detected --incremental
```

Each successful run writes an immutable `run-*` directory and atomically updates `data/preprocessing/outputs/current` (failed runs preserve the previous `current` symlink and write `last-failure.json`).

### 5.2 All `course_corpus` CLI Options

| Flag | Default | Description |
|---|---|---|
| `source` | `data/raw` | File or folder to process (`.pdf`, `.ipynb`, `.md`). Non-default sources require `--output`. |
| `--output PATH` | `data/preprocessing/outputs` | Output parent directory (writes `run-*` and updates `current/`). |
| `--student` | `False` | Mark a single input file as `audience: "student"` for RAG & LM exports. |
| `--policy PATH` | `configs/course-policy.json` | Custom policy JSON defining student groups, lecture topics, textbook range, and splits. |
| `--extract-tables` | `False` | Use PyMuPDF `find_tables()` to emit Markdown `table` records (with `bbox`) flagged in `review.jsonl`. |
| `--extract-visuals {off,detected,all}` | `off` | Save PNG renders of detected/all PDF pages and embedded notebook output images under `visual_assets/`. |
| `--vision {off,visual,all}` | `off` | Send detected visual or all PDF pages to Ollama (`qwen2.5vl:3b`) to generate retrieval captions (`method: "vision"`). Disables extraction cache reuse. |
| `--vision-model MODEL` | `VISION_MODEL` or `qwen2.5vl:3b` | Ollama model name for `--vision`. |
| `--vision-url URL` | `OLLAMA_URL` or `http://127.0.0.1:11434` | Ollama server URL for `--vision`. |
| `--incremental` | `False` | Reuse cached extractions (`source_cache/`) for unchanged files from the previous `current/` snapshot. |

### 5.3 What Each File in `current/` Contains

| File / Folder | Contents |
|---|---|
| `records.jsonl` | All extracted chunks: PDF text (with repeated margin/page-number cleanup), OCR text, Markdown, notebook Markdown/code, bounded `cell_output` records (`parent_record_id` links back to code cell), optional `table` records, and optional `vision` descriptions. |
| `course.sqlite` | SQLite FTS5 (`porter unicode61`) index of `audience == "student"` passages for `course_chat`. |
| `manifest.jsonl` | Per-file SHA-256 checksum, topic, `student_access`, and unit/record counts. |
| `quality_report.json` | Summary counts, `content_types` breakdown, `review_reasons`, short-record count (`< 10` words), duplicate count, and deleted files. |
| `summary.json` | Raw aggregate run counters. |
| `review.jsonl` & `previews/` | Flagged pages/tables (OCR pages, sparse visuals, detected equations, replacement/PUA characters, tables, VLM captions, empty pages) with 1.25× PNG renders for verification. |
| `visual_assets.jsonl` & `visual_assets/` | Saved page renders (`pdf_page`) and notebook embedded PNG/JPEG/SVG outputs (`notebook_output`). |
| `lm_train.jsonl`, `lm_validation.jsonl`, `lm_test.jsonl` | Deduplicated student-approved native passages ≥ 35 words (excludes `ocr` and `cell_output`). |
| `annotation_candidates.jsonl` | On full `data/raw` runs only: pairs numbered exercises between `Tutorials/TutoN.pdf` and `Tutorials/solutions/Tuto N...pdf` for human rubric annotation. |
| `changes.json` & `source_cache/` | List of deleted sources since previous snapshot and cached per-file extraction artifacts for `--incremental`. |

---

## 6. Running Local SQLite Chat & Web Backend (Path A)

### 6.1 CLI Tutoring Chat (`course_chat`)

Make sure `llama-server` is running on `127.0.0.1:18081` (Section 3.2):

```sh
# Query the default corpus (data/preprocessing/outputs/current/course.sqlite)
.venv/bin/python -m rag_ingestion.generation.course_chat 'How does a rational agent choose an action?'

# Or query a custom test directory (e.g., temp/full-hybrid)
.venv/bin/python -m rag_ingestion.generation.course_chat 'What is artificial intelligence?' --output temp/full-hybrid
```

You can also override the default corpus directory via `COURSE_CORPUS=/path/to/output`.

### 6.2 FastAPI Backend

```sh
.venv/bin/python -m uvicorn app.backend.main:app --reload --port 8000
```

- Interactive OpenAPI docs: `http://localhost:8000/api/docs`
- Health check: `curl http://localhost:8000/api/health`
- Chat endpoint (`POST /api/chat/` — uses `course_chat` + `COURSE_CORPUS` or default corpus):

```sh
curl -X POST http://localhost:8000/api/chat/ \
  -H "Content-Type: application/json" \
  -d '{"message": "What is a rational agent?"}'
```

*(Note: `/api/quiz/generate`, `/api/grading/submit`, and `/api/analytics/{student_id}` currently return stubbed placeholder payloads.)*

### 6.3 Frontend (Next.js Starter)

```sh
cd app/frontend
npm install
npm run dev
# Available at http://localhost:3000
```

---

## 7. Running Modular Vector & Hybrid RAG (Path B)

### 7.1 Index into Qdrant + Build Snapshot-Matched Lexical Index

`index_course` imports **only** `audience == "student"` records and refuses to overwrite an existing Qdrant collection (use a fresh collection name per snapshot):

```sh
# Choose a fresh collection name
AI101_COLLECTION="ai101_full_$(date +%Y%m%d_%H%M%S)"

# Optional dry run (validates records without connecting to Qdrant)
.venv/bin/python -m rag_ingestion.storage.index_course data/preprocessing/outputs --collection "$AI101_COLLECTION" --dry-run

# Index embeddings into Qdrant (use --reuse-collection OLD_NAME on subsequent snapshots to skip re-embedding unchanged chunks)
.venv/bin/python -m rag_ingestion.storage.index_course data/preprocessing/outputs --collection "$AI101_COLLECTION" --batch-size 32

# Build the snapshot-bound SQLite lexical index from the exact same records.jsonl
.venv/bin/python -m rag_ingestion.retrieval.search_course build-lexical \
  data/preprocessing/outputs/current/records.jsonl \
  --collection "$AI101_COLLECTION" \
  --output "temp/lexical-$AI101_COLLECTION.sqlite"
```

> **Snapshot integrity check:** `build-lexical` stores the SHA-256 of `records.jsonl` and the collection name inside `lexical-*.sqlite`, and `index_course` stores `snapshot_sha256` in each Qdrant point. Hybrid search fails closed if dense and lexical indexes come from different snapshots or if any non-student record appears.

### 7.2 Retrieval-Only Inspection (`search_course search`)

Inspect retrieved passages, fusion scores, reranker scores, and latency without calling an LLM:

```sh
# Hybrid (Qdrant + SQLite FTS5 + RRF) + Cross-Encoder Reranking
.venv/bin/python -m rag_ingestion.retrieval.search_course search \
  'How does a rational agent choose an action?' \
  --collection "$AI101_COLLECTION" \
  --lexical-index "temp/lexical-$AI101_COLLECTION.sqlite" \
  --candidates 20 \
  --top-k 5

# Compare RRF fusion without Cross-Encoder reranking
.venv/bin/python -m rag_ingestion.retrieval.search_course search \
  'How does a rational agent choose an action?' \
  --collection "$AI101_COLLECTION" \
  --lexical-index "temp/lexical-$AI101_COLLECTION.sqlite" \
  --no-rerank
```

### 7.3 End-to-End Hybrid Chat (`vector_chat`)

Ensure `llama-server` is running on `127.0.0.1:18081` (or set `GENERATOR_BACKEND=ollama` with Ollama):

```sh
# Hybrid RAG (Qdrant + SQLite + RRF + Cross-Encoder + llama-server)
GENERATOR_BACKEND=openai-compatible .venv/bin/python -m rag_ingestion.generation.vector_chat \
  'How does a rational agent choose an action?' \
  --collection "$AI101_COLLECTION" \
  --lexical-index "temp/lexical-$AI101_COLLECTION.sqlite"

# Dense-only Qdrant + Cross-Encoder (omit --lexical-index)
GENERATOR_BACKEND=openai-compatible .venv/bin/python -m rag_ingestion.generation.vector_chat \
  'How does a rational agent choose an action?' \
  --collection "$AI101_COLLECTION"
```

### 7.4 Testing on Subsets (Full Dataset with Restricted Folders, Single Type, Single File, or Specific Page)

Keep all temporary test artifacts in `temp/` (already ignored via [`.gitignore`](../../.gitignore)) so you can delete `temp/` when finished.

#### A. Run Hybrid RAG over **all 8 raw folders** (including `Labs`, `Exams`, `Tests`, `Tutorials`, `Additional`)

```sh
mkdir -p temp
.venv/bin/python -c 'import json; p=json.load(open("configs/course-policy.json")); p["student_source_groups"]=["Lectures","Resources","Textbooks","Labs","Exams","Tests","Tutorials","Additional"]; p["textbook_student_chapters"]=[1,99]; open("temp/all-policy.json","w").write(json.dumps(p,indent=2))'

.venv/bin/python -m rag_ingestion.preprocessing.course_corpus \
  --policy temp/all-policy.json --extract-tables --extract-visuals detected --output temp/full-all

.venv/bin/python -m rag_ingestion.storage.index_course temp/full-all --collection ai101_all_v1
.venv/bin/python -m rag_ingestion.retrieval.search_course build-lexical temp/full-all/current/records.jsonl --collection ai101_all_v1 --output temp/full-all/lexical.sqlite
```

*(Warning: Keep any index containing `Exams/`, `Tests/`, or `Labs/` solutions strictly private for local evaluation; never publish it to a student-facing service.)*

#### B. Run Hybrid RAG on **one material type only** (`Lectures`, `Labs`, `Exams`, `Tests`, `Tutorials`, `Resources`, `Additional`, or `Textbooks`)

Slice `temp/full-all/current/records.jsonl` (or `data/preprocessing/outputs/current/records.jsonl`) by folder prefix and index it (pass `--reuse-collection ai101_all_v1` if `ai101_all_v1` is already indexed so vectors aren't recomputed):

```sh
GROUP=Labs   # Change to Lectures, Exams, Tests, Tutorials, Resources, Additional, or Textbooks
OUT="temp/test-$GROUP"
COL="ai101_test_${GROUP,,}_v1"

mkdir -p "$OUT"
.venv/bin/python -c '
import json, sys
grp, src, dst = sys.argv[1], sys.argv[2], sys.argv[3]
with open(src) as fin, open(dst, "w") as fout:
    for line in fin:
        row = json.loads(line)
        if row["source"].startswith(grp + "/"):
            row["audience"] = "student"
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
' "$GROUP" temp/full-all/current/records.jsonl "$OUT/records.jsonl"

.venv/bin/python -m rag_ingestion.storage.index_course "$OUT" --collection "$COL" --reuse-collection ai101_all_v1
.venv/bin/python -m rag_ingestion.retrieval.search_course build-lexical "$OUT/records.jsonl" --collection "$COL" --output "$OUT/lexical.sqlite"
.venv/bin/python -m rag_ingestion.retrieval.search_course search 'How is BFS frontier implemented?' --collection "$COL" --lexical-index "$OUT/lexical.sqlite"
```

#### C. Single file (`--student`) test

```sh
.venv/bin/python -m rag_ingestion.preprocessing.course_corpus 'data/raw/Labs/2024-2025/lab 4.ipynb' --student --output temp/single-lab
.venv/bin/python -m rag_ingestion.storage.index_course temp/single-lab --collection ai101_single_lab_v1
.venv/bin/python -m rag_ingestion.retrieval.search_course build-lexical temp/single-lab/current/records.jsonl --collection ai101_single_lab_v1 --output temp/single-lab/lexical.sqlite
GENERATOR_BACKEND=openai-compatible .venv/bin/python -m rag_ingestion.generation.vector_chat 'What does the Goal-Based Agent do?' --collection ai101_single_lab_v1 --lexical-index temp/single-lab/lexical.sqlite
```

#### D. Specific page (or cell) test

```sh
.venv/bin/python -m rag_ingestion.preprocessing.course_corpus 'data/raw/Lectures/chapter 1.pdf' --student --extract-tables --output temp/page-src
mkdir -p temp/only-page15
.venv/bin/python -c '
import json
with open("temp/page-src/current/records.jsonl") as fin, open("temp/only-page15/records.jsonl", "w") as fout:
    for line in fin:
        if json.loads(line)["location"] == "page 15":
            fout.write(line)
'
.venv/bin/python -m rag_ingestion.storage.index_course temp/only-page15 --collection ai101_page15_v1
.venv/bin/python -m rag_ingestion.retrieval.search_course build-lexical temp/only-page15/records.jsonl --collection ai101_page15_v1 --output temp/only-page15/lexical.sqlite
GENERATOR_BACKEND=openai-compatible .venv/bin/python -m rag_ingestion.generation.vector_chat 'What does this page say about rational agents?' --collection ai101_page15_v1 --lexical-index temp/only-page15/lexical.sqlite
```

---

## 8. Configuration & Environment Variables Reference

Values are read from environment variables (and `.env` if `python-dotenv` is installed) in [`rag_ingestion/core/config.py`](../../rag_ingestion/core/config.py), [`course_chat.py`](../../rag_ingestion/generation/course_chat.py), [`generator.py`](../../rag_ingestion/generation/generator.py), and [`app/backend/core/config.py`](../../app/backend/core/config.py).

| Variable | Default | Used By |
|---|---|---|
| `COURSE_CORPUS` | `data/preprocessing/outputs` | `course_chat` / FastAPI `/api/chat/` |
| `COURSE_CHAT_URL` | `http://127.0.0.1:18081/v1/chat/completions` | `course_chat` & `OpenAICompatibleGenerator` |
| `COURSE_MODEL` | `local` | `course_chat` & `OpenAICompatibleGenerator` |
| `QDRANT_URL` | `http://localhost:6333` | `QdrantStore`, `index_course`, `search_course`, `vector_chat` |
| `QDRANT_API_KEY` | `None` | `QdrantStore` |
| `COLLECTION_NAME` | `rag_system_0` | `RAGPipeline` default collection |
| `EMBEDDING_MODEL` | `BAAI/bge-base-en-v1.5` | `Embedder` & `index_course` |
| `EMBEDDING_DEVICE` | auto (`cuda` if available else `cpu`) | `Embedder` |
| `CROSS_ENCODER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `reranker.py` |
| `TOP_K_RETRIEVAL` / `FINAL_TOP_K` | `20` / `5` | `RAGPipeline` |
| `MAX_CONTEXT_TOKENS` / `MAX_OUTPUT_TOKENS` | `4000` / `1024` | `ContextBuilder` / `Generator` |
| `GENERATOR_BACKEND` | `ollama` (`ollama`, `openai-compatible`) | `RAGPipeline` / `vector_chat` |
| `GENERATION_MODEL` / `TEMPERATURE` | `qwen3:8b` / `0.1` | `OllamaGenerator` / `Generator` |
| `VISION_MODEL` / `OLLAMA_URL` | `qwen2.5vl:3b` / `http://127.0.0.1:11434` | `course_corpus --vision` & `figure_extractor` |
| `TESSDATA_PREFIX` | `.venv/share/tessdata` (if present) | `course_corpus` OCR |
| `HF_HOME` | `~/.cache/huggingface` | Hugging Face model cache (`SentenceTransformer` / `CrossEncoder`) |

---

## 9. Running Tests & Cleanup

### Run Automated Tests

```sh
.venv/bin/python -m pytest tests rag_ingestion/tests -q
```

### Common Troubleshooting

| Error | Cause & Fix |
|---|---|
| `ConnectionRefusedError` on port `18081` | `llama-server` is not running. Start `.venv/local-rag/llama-b12776/llama-server` (Section 3.2) or point `COURSE_CHAT_URL` to your server. |
| Connection refused on port `6333` | Qdrant is not running. Run `podman start ai101-qdrant` (Section 3.3). |
| `ValueError: Collection already exists` | `index_course` never overwrites collections. Pick a new `--collection` name (and optionally `--reuse-collection OLD`). |
| `ValueError: Qdrant results do not match the student lexical snapshot` | `lexical.sqlite` and Qdrant collection were built from different `records.jsonl` files. Rebuild both from the exact same `records.jsonl`. |
| `ValueError: No student-approved records found` | You ran `course_corpus` on a restricted subfolder without `--student` (on a single file) or a custom `--policy`. See Section 4 & 7.4. |
| `ValueError: No supported sources found` | Typo in file path (e.g., `lab1.pdf` instead of `'lab 1.pdf'`), so `course_corpus` checked it as an empty directory. |

### Clean Up Temporary Test Files

```sh
rm -rf temp/
podman rm -f ai101-qdrant
```
