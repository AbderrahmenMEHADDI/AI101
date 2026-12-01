# AI101 — Complete System Documentation & User Guide

This guide documents every implemented part of the **AI101** platform as of its current state, how all components fit together, and the exact commands to prepare course data, run retrieval/chat (both SQLite-only and Hybrid Qdrant + SQLite), start the API server, and run tests.

> **Deep-Dive Architecture & Learning Notes:** See [architecture-and-learning-guide.md](architecture-and-learning-guide.md) for full component walkthroughs, visual Mermaid diagrams (ingestion, access policy, and Hybrid RAG query sequence), and key engineering takeaways.

---

## 1. Current Project Status (Implemented vs. Scaffolded)

| Area | Status | What exists right now |
|---|---|---|
| **Preprocessing & Extraction** | **Working** | [`rag_ingestion/preprocessing/course_corpus.py`](../../rag_ingestion/preprocessing/course_corpus.py) extracts PDFs (native text, margin cleaning, Tesseract OCR, optional tables, page/crop renders, optional Ollama or `llama-server` vision), Jupyter notebooks (Markdown, code, and saved text outputs), and Markdown files, with incremental caching, quality reports, and optional manual vision correction via [`review_vision.py`](../../rag_ingestion/preprocessing/review_vision.py). |
| **Local SQLite Chat** | **Working** | [`rag_ingestion/generation/course_chat.py`](../../rag_ingestion/generation/course_chat.py) retrieves passages from FTS5 `course.sqlite` and generates answers via an OpenAI-compatible `llama-server`. |
| **Hybrid Vector + Lexical RAG** | **Working** | [`index_course.py`](../../rag_ingestion/storage/index_course.py), [`search_course.py`](../../rag_ingestion/retrieval/search_course.py), [`hybrid.py`](../../rag_ingestion/retrieval/hybrid.py), [`lexical_query.py`](../../rag_ingestion/retrieval/lexical_query.py), [`reranker.py`](../../rag_ingestion/retrieval/reranker.py), and [`vector_chat.py`](../../rag_ingestion/generation/vector_chat.py) combine Qdrant dense search (`BAAI/bge-base-en-v1.5`), SQLite FTS5 lexical search (with shared stopword filtering and `A*`/`BFS`/`DFS`/`CSP` query expansion), Reciprocal Rank Fusion (RRF), Cross-Encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`), and LLM generation. |
| **FastAPI Backend** | **Partial** | `GET /api/health` and `POST /api/chat/` are wired to [`course_chat.py`](../../rag_ingestion/generation/course_chat.py). `/api/quiz/generate`, `/api/grading/submit`, and `/api/analytics/{student_id}` currently return placeholder responses. |
| **Automated Tests** | **Working** | Unit/integration test suites in [`tests/`](../../tests) and [`rag_ingestion/tests/`](../../rag_ingestion/tests). |
| **Frontend (`app/frontend`)** | **Starter Template** | Default Next.js App Router scaffold (`app/frontend/app/page.js`); not yet wired to the backend API. |
| **Training / Grading / Evaluation** | **Scaffolded** | Directories in `training/`, `grading/`, and `evaluation/` currently contain package placeholders (`__init__.py`) and `.gitkeep` folders; `configs/config.yaml` is an older template config. |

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
    SNAP -->|"audience == student (includes unverified vision)"| IDX["rag_ingestion.storage.index_course"]
    SNAP -.->|"optional manual fix -> review_status == approved"| RV["rag_ingestion.preprocessing.review_vision (Optional CLI)"]
    RV -.->|"optional reviewed records.jsonl"| IDX
    IDX --> QDRANT["Qdrant Collection (BAAI/bge-base-en-v1.5)"]
    SNAP -->|"audience == student (includes unverified vision)"| LEX["search_course build-lexical"]
    RV -.->|"optional reviewed records.jsonl"| LEX
    LEX --> LEXDB["Snapshot-bound lexical.sqlite"]

    QDRANT --> HYB["retrieve_hybrid (RRF k=60 + SHA-256 check)"]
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

For running heavy preprocessing or `--vision` on Kaggle or HPC GPUs (using `llama.cpp`, defaulting to `VISION_PRESET="qwen3-vl-8b-q4"` with `qwen3-vl-8b-q8`, `qwen3-vl-32b`, and `qwen2.5-vl-3b` options, plus native text export and ZIP packaging), use [`notebooks/preprocessing/kaggle_full_preprocessing.ipynb`](../../notebooks/preprocessing/kaggle_full_preprocessing.ipynb).

### 3.1 Python Virtual Environment & Dependencies

Choose the requirements file matching what you want to run:

```sh
# 1. Create venv (if not already present)
python3 -m venv .venv

# 2a. Minimal: local preprocessing + SQLite course_chat only (PyMuPDF)
.venv/bin/python -m pip install -r rag_ingestion/requirements/course.txt

# 2b. Full RAG and hybrid search (includes course.txt, qdrant-client, and sentence-transformers)
.venv/bin/python -m pip install -r rag_ingestion/requirements/vector.txt

# 2c. Add pytest for running the test suites
.venv/bin/python -m pip install -r rag_ingestion/requirements/dev.txt

# 2d. FastAPI backend dependencies
.venv/bin/python -m pip install -r app/backend/requirements.txt
```

For OCR on sparse scanned PDF pages, ensure English Tesseract data (`eng.traineddata`) is present in `.venv/share/tessdata/` or point `TESSDATA_PREFIX` to its directory.

### 3.2 Local LLM Server (`llama-server`)

Both `course_chat` and `vector_chat` (with `GENERATOR_BACKEND=openai-compatible`) call an OpenAI-compatible endpoint defaulting to `http://127.0.0.1:18081/v1/chat/completions`.

This workspace uses the local Qwen2.5-VL-3B-Instruct Q4_K_M weights for chat. Run them in text mode with the installed llama.cpp build:

```sh
# Run in a dedicated terminal
.venv/local-rag/llama-b12776/llama-server -m .venv/local-rag/vision/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf --no-mmproj --alias local --host 127.0.0.1 --port 18081 -c 4096 -t 4 -np 1
```

To use the smaller Qwen2.5-0.5B-Instruct model again, set `-m .venv/local-rag/tutor.gguf` in the same command.

The [Kaggle 20B question-answering notebook](../../notebooks/evaluation/kaggle_course_qa_20b.ipynb) runs full Path B on `records.jsonl`, with persistent on-disk Qdrant and SQLite indexes saved under `ai101-qa/indexes/` (reused across reruns or attached datasets), reranking, and gpt-oss-20b on a GPU. Attach the current AI101 source bundle or checkout as a private input.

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

### 3.4 Optional: Vision Server (only for `--vision`)

Only needed if you pass `--vision visual` or `--vision all` to `course_corpus`. Two backends are supported:

#### Option A: Local `llama-server` (`--vision-backend llama`)

Download `Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf` and its vision projector (`mmproj-model-f16.gguf`) into `.venv/local-rag/vision/` (already present in this workspace):

```sh
HF_HUB_DISABLE_XET=1 .venv/bin/python -c 'from huggingface_hub import hf_hub_download; repo="lmstudio-community/Qwen2.5-VL-3B-Instruct-GGUF"; [hf_hub_download(repo_id=repo, filename=f, local_dir=".venv/local-rag/vision") for f in ("Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf", "mmproj-model-f16.gguf")]'
```

Start the multimodal server on port `18082` in its own terminal (add `--image-max-tokens 512` if CPU prefill on large full-page renders is too slow):

```sh
.venv/local-rag/llama-b12776/llama-server -m .venv/local-rag/vision/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf --mmproj .venv/local-rag/vision/mmproj-model-f16.gguf --host 127.0.0.1 --port 18082 -c 4096 -t 4
```

#### Option B: Ollama (`--vision-backend ollama`, CLI default)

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

- **Full `data/raw/` runs**: **All** folders (`Lectures`, `Resources`, `Textbooks`, `Labs`, `Exams`, `Tests`, `Tutorials`, `Additional`) are extracted into `records.jsonl`, **but only** `student_source_groups` (and textbook chapters `1–11`) get `audience: "student"` and enter `course.sqlite`, Qdrant, and `lexical.sqlite`. Textbook pages outside chapters `1–11` (such as front matter or later chapters) are marked `audience: "supplementary"`, and folders outside `student_source_groups` are marked `audience: "restricted"`.
- **Single-file runs**: Pass `--student` to mark a single PDF, `.ipynb`, or `.md` file as `audience: "student"`. (`--student` is rejected for directories.)
- **Subfolder pitfall**: Running `course_corpus 'data/raw/Labs'` on a subfolder strips `"Labs/"` from `source`, so every record becomes `"restricted"` (good for inspecting `records.jsonl`, but rejected by `index_course`). To test Hybrid RAG on a single restricted folder locally without modifying [`configs/course-policy.json`](../../configs/course-policy.json), pass a temporary `--policy` file or slice `records.jsonl` (see Section 7.4).
- **LM splits**: Lecture and textbook chapter 4 go to `lm_validation.jsonl`, chapter 8 goes to `lm_test.jsonl`, and all other student-eligible `native`, `markdown`, and `code` passages ($\ge 35$ words, deduplicated; excluding `ocr`, `cell_output`, `table`, and `vision`) go to `lm_train.jsonl`.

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
| `--extract-visuals {off,detected,all}` | `off` | Save PNG renders of detected/all PDF pages (`pdf_page`), embedded image crops (`pdf_image_crop`), and notebook visual outputs (`notebook_output`) under `visual_assets/`. |
| `--vision {off,visual,all}` | `off` | Send detected visual or all PDF pages (and PNG/JPEG notebook outputs) to the configured VLM (`qwen2.5vl:3b` default on Ollama, or `llama-server`) to generate retrieval captions (`method: "vision"`). Disables extraction cache reuse. |
| `--vision-backend {ollama,llama}` | `ollama` | Vision server API: `ollama` (`/api/chat`) or `llama` (`/v1/chat/completions` on `llama-server`). |
| `--vision-model MODEL` | `qwen2.5vl:3b` (`ollama`) / `local` (`llama`) | Model name sent to the vision server (`VISION_MODEL` overrides Ollama default). |
| `--vision-url URL` | `http://127.0.0.1:11434` (`ollama`) / `http://127.0.0.1:18082` (`llama`) | Vision server root URL (`OLLAMA_URL` overrides Ollama default). |
| `--incremental` | `False` | Reuse cached extractions (`source_cache/`) for unchanged files from the previous `current/` snapshot. |

### 5.3 What Each File in `current/` Contains

| File / Folder | Contents |
|---|---|
| `records.jsonl` | All extracted chunks: PDF text (with repeated margin/page-number cleanup), OCR text, Markdown, notebook Markdown/code, bounded `cell_output` records (`parent_record_id` links back to code cell), optional `table` records, and optional `vision` descriptions. |
| `course.sqlite` | SQLite FTS5 (`porter unicode61`) index of `audience == "student"` passages for `course_chat`. |
| `manifest.jsonl` | Per-file SHA-256 checksum, topic, `student_access`, and unit/record counts. |
| `quality_report.json` | Summary counts, `content_types` breakdown, `review_reasons`, short-record count (`< 10` words), duplicate count, and deleted files. |
| `summary.json` | Raw aggregate run counters. |
| `review.jsonl` & `previews/` | Flagged items (OCR pages, sparse visuals, detected equations, replacement/PUA characters, tables, missing vision descriptions, empty pages) with `1.25×` PNG renders (`150 DPI` when vision succeeds, plus notebook PNG/JPEG output previews when `--vision != off`). |
| `visual_assets.jsonl` & `visual_assets/` | Saved `150 DPI` PDF page renders (`pdf_page`), embedded image crops (`pdf_image_crop`) with `bbox`, `nearby_text`, and `related_text_ids`, and notebook `png`/`jpg`/`svg` outputs (`notebook_output`). |
| `lm_train.jsonl`, `lm_validation.jsonl`, `lm_test.jsonl` | Deduplicated student-approved native/markdown/code passages ≥ 35 words (excludes `ocr`, `cell_output`, `table`, and `vision`). |
| `annotation_candidates.jsonl` | On full `data/raw` runs only: pairs numbered exercises between `Tutorials/TutoN.pdf` and `Tutorials/solutions/Tuto N...pdf` for human rubric annotation. |
| `changes.json` & `source_cache/` | List of deleted sources since previous snapshot and cached per-file extraction artifacts for `--incremental`. |

### 5.4 Optional: Inspecting Outputs & Manually Fixing Vision Descriptions (`review_vision`)

> **Optional step:** `method == "vision"` records start with `review_status: "unverified"` (prefixed `"Visual description (model generated; unverified): "`) and **are automatically indexed** into `course.sqlite`, Qdrant (`index_course`), and `lexical.sqlite` (`search_course build-lexical`) whenever `audience == "student"`. You do **not** need to run `review_vision` for the pipeline to work. Because small VLMs can misread graph edges/weights or truncate at `256` tokens, you can optionally inspect `records.jsonl` against `previews/` and use `review_vision` to manually correct inaccurate captions. On CPU, multi-page slide decks with decorative vector shapes on every page can take many minutes per document — slice single pages first for fast testing, or run full-deck vision on Kaggle/HPC GPU.

Run `course_corpus` with `--vision visual --vision-backend llama`:

```sh
.venv/bin/python -m rag_ingestion.preprocessing.course_corpus 'data/raw/Additional/sample-midterm.pdf' --student --extract-tables --extract-visuals detected --vision visual --vision-backend llama --output temp/exp-sample-midterm
```

Inspect `summary.json`, `quality_report.json`, `review.jsonl`, and `records.jsonl`:

```sh
OUT=temp/exp-sample-midterm
cat "$OUT/current/summary.json"
cat "$OUT/current/quality_report.json"
.venv/bin/python -c 'import json,sys; [print("[{}] {} | {}".format(r["location"], r["method"], r["reason"])) for r in map(json.loads, open(sys.argv[1]))]' "$OUT/current/review.jsonl"
.venv/bin/python -c 'import json,sys; [print("="*50, "\nID:", r["id"], "\nPage:", r["location"], "| Status:", r.get("review_status"), "\nPreview:", r.get("preview"), "\n", r["text"]) for r in map(json.loads, open(sys.argv[1])) if r.get("method")=="vision"]' "$OUT/current/records.jsonl"
```

Compare each caption against its PNG under `$OUT/current/previews/`, then write a corrected `records.jsonl` (setting `review_status: "approved"` and prefix `"Visual description (human reviewed): "`) via [`review_vision.py`](../../rag_ingestion/preprocessing/review_vision.py) (use a new `--output` path on each subsequent correction):

```sh
.venv/bin/python -m rag_ingestion.preprocessing.review_vision "$OUT/current/records.jsonl" --id 'RECORD_ID' --text 'Your manually verified description.' --output "$OUT/reviewed/records.jsonl"
```

Pass `"$OUT/reviewed"` to `index_course` and `"$OUT/reviewed/records.jsonl"` to `search_course build-lexical` to build a new Qdrant + SQLite snapshot with the updated captions (without modifying the original snapshot).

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

`index_course` imports **all** `audience == "student"` records (including `method == "vision"` records with `review_status == "unverified"` unless you have edited or excluded them in a reviewed `records.jsonl`). It refuses to overwrite an existing Qdrant collection, so use a fresh collection name per snapshot (pass `$OUT/reviewed` instead of `data/preprocessing/outputs` when indexing manually reviewed vision descriptions):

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

Path B defaults to 2,200 retrieved context tokens and up to 512 generated tokens to reduce CPU inference work. Set `MAX_CONTEXT_TOKENS` and `MAX_OUTPUT_TOKENS` before starting `vector_chat` to tune either budget for your model. A smaller context budget can exclude passages, and a smaller output budget can cut off longer answers.

> **Interpreting `vector_chat` JSON output:**
> - `sources[].score` is the Cross-Encoder **logit** (`ms-marco-MiniLM-L-6-v2`), not a `0..1` cosine similarity (positive = stronger match; negative = weaker match).
> - `grounded: true` only indicates the LLM request succeeded with retrieved context, not that facts/numbers were verified.
> - `debug.output_tokens: 0` and `tokens_per_sec: 0.0` are placeholder defaults for `OpenAICompatibleGenerator` (only `OllamaGenerator` reports token throughput).
> - Tiny `0.5B`/`3B` local CPU models work best for conceptual lookups; dense multi-edge graphs or step-by-step A* arithmetic typically need an `8B+` model (e.g. `qwen3:8b` on Kaggle GPU).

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

Values are read from environment variables (and `.env` if `python-dotenv` is installed) in [`rag_ingestion/core/config.py`](../../rag_ingestion/core/config.py), [`course_chat.py`](../../rag_ingestion/generation/course_chat.py), [`generator.py`](../../rag_ingestion/generation/generator.py), and [`app/backend/core/config.py`](../../app/backend/core/config.py). Note that `app/backend/core/config.py` currently holds unused template fields (`EMBEDDING_MODEL`, `VECTOR_STORE_PATH`, `MODEL_PATH`, `DATABASE_URL`) while `POST /api/chat/` delegates directly to `course_chat`.

| Variable | Default | Used By |
|---|---|---|
| `COURSE_CORPUS` | `data/preprocessing/outputs` | `course_chat` / FastAPI `/api/chat/` |
| `COURSE_CHAT_URL` | `http://127.0.0.1:18081/v1/chat/completions` | `course_chat` & `OpenAICompatibleGenerator` |
| `COURSE_MODEL` | `local` | `course_chat` & `OpenAICompatibleGenerator` |
| `QDRANT_URL` | `http://localhost:6333` | `QdrantStore`, `index_course`, `search_course`, `vector_chat` |
| `QDRANT_API_KEY` | `None` | `QdrantStore` |
| `COLLECTION_NAME` | `rag_system_0` | `RAGPipeline` default collection |
| `EMBEDDING_MODEL` | `BAAI/bge-base-en-v1.5` | `Embedder` (loaded at module import) & `index_course` |
| `EMBEDDING_DEVICE` / `EMBEDDING_BATCH_SIZE` | auto (`cuda` if available else `cpu`) / `32` | `Embedder` |
| `CROSS_ENCODER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `reranker.py` |
| `TOP_K_RETRIEVAL` / `TOP_K_RERANK` / `FINAL_TOP_K` | `20` / `5` / `5` | `retriever.py`, `reranker.py`, `RAGPipeline` |
| `MAX_CONTEXT_TOKENS` / `MAX_OUTPUT_TOKENS` | `2200` / `512` | `ContextBuilder` / `Generator` |
| `GENERATOR_BACKEND` | `ollama` (`ollama`, `openai-compatible`) | `RAGPipeline` / `vector_chat` |
| `GENERATION_MODEL` / `TEMPERATURE` / `GENERATION_TIMEOUT` | `qwen3:8b` / `0.1` / `120` | `OllamaGenerator` / `Generator` |
| `ENABLE_THINKING` / `ENABLE_WARMUP` | `false` / `true` | `OllamaGenerator` / `RAGPipeline` |
| `VISION_MODEL` / `OLLAMA_URL` | `qwen2.5vl:3b` / `http://localhost:11434` (`127.0.0.1:11434` in `course_corpus`) | `course_corpus --vision` with the Ollama backend. The `llama` backend defaults to `local` at `http://127.0.0.1:18082`. |
| `TESSDATA_PREFIX` | `.venv/share/tessdata` (if present) | `course_corpus` OCR |
| `HF_HOME` / `HF_HUB_OFFLINE` | `~/.cache/huggingface` / unset | Hugging Face model cache (`SentenceTransformer` / `CrossEncoder`); set `HF_HUB_OFFLINE=1` when using a local cache offline |

---

## 9. Running Tests & Cleanup

### Run Automated Tests

```sh
# Fast ingestion, indexing, hybrid retrieval, and vision tests (mocked models, runs offline)
.venv/bin/python -m pytest tests -q

# Full suite, including tests that load BAAI/bge-base-en-v1.5
.venv/bin/python -m pytest tests rag_ingestion/tests -q

# Offline run against a local Hugging Face cache (e.g., /tmp/ai101-hybrid-model-cache):
HF_HOME=/tmp/ai101-hybrid-model-cache HF_HUB_OFFLINE=1 .venv/bin/python -m pytest tests rag_ingestion/tests -q
```

### Common Troubleshooting

| Error | Cause & Fix |
|---|---|
| `ConnectionRefusedError` on port `18081` or `18082` | `llama-server` is not running on that port. Start the tutor (`18081`) or vision (`18082`) server (Sections 3.2 & 3.4), or check existing listeners with `ss -tlnp \| grep -E '18081\|18082'`. |
| Connection refused on port `6333` | Qdrant is not running. Run `podman start ai101-qdrant` (Section 3.3). |
| `ValueError: Collection already exists` | `index_course` never overwrites collections. Pick a new `--collection` name (and optionally `--reuse-collection OLD`). |
| `ValueError: Qdrant results do not match the student lexical snapshot` | `lexical.sqlite` and Qdrant collection were built from different `records.jsonl` files. Rebuild both from the exact same `records.jsonl`. |
| `ValueError: No student-approved records found` | No records in `records.jsonl` have `audience == "student"` (e.g., you ran `course_corpus` on a restricted subfolder without single-file `--student` or a custom `--policy`, or extraction yielded no text). See Sections 4 & 7.4. |
| `ValueError: Expected exactly one matching vision record; found 0` | `review_vision` `--id` must match an exact `id` with `method == "vision"` in `records.jsonl` (not a placeholder string or text record ID). |
| `course_corpus` processes all of `data/raw` unexpectedly | A line wrap or pasted newline split the command right after `course_corpus`, causing `source` to default to `data/raw`. Paste as one unwrapped line or use a zsh `args=(...)` array. |
| `ValueError: No supported sources found` | Typo in file path (e.g., `lab1.pdf` instead of `'lab 1.pdf'`), so `course_corpus` checked it as an empty directory. |

### Clean Up Temporary Test Files

```sh
rm -rf temp/
podman rm -f ai101-qdrant
```
