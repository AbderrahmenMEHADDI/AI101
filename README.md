# AI101 — An Adaptive Learning System for the Introduction to AI Course

An AI-powered adaptive learning platform that uses LLMs to provide personalised tutoring, generate quizzes and exams, and automatically grade student answers using course materials and marking rubrics.

---

## Team guide: prepare and search the full dataset

Run the following steps from the repository root (`cd ~/AI101`). Copy **one command at a time** and wait for it to finish before running the next one. If your shell displays `heredoc>` or another continuation prompt, press **Ctrl+C** and paste the command again as a single line.

For Kaggle, use [the full preprocessing notebook](notebooks/preprocessing/kaggle_full_preprocessing.ipynb). By default it clones the `Data_preprocessing` GitHub branch and uses its tracked `data/raw` files. You can optionally attach different raw data or an unpushed project checkout. The notebook includes extraction options, optional GPU vision processing, and downloadable outputs.

If you already have the extracted `records.jsonl`, use the [Kaggle 20B question-answering notebook](notebooks/evaluation/kaggle_course_qa_20b.ipynb) to evaluate the full Path B hybrid pipeline with gpt-oss-20b.

### 1. Check the data and install dependencies

Place the course documents under `data/raw/`, preserving the course folders such as `Lectures/`, `Labs/`, `Exams/` and `Textbooks/`. The builder reads PDF, Jupyter notebook and Markdown files recursively. It does not download missing course documents.

```bash
ls data/raw
```

Review `configs/course-policy.json` with the team before indexing: it determines which source groups are approved for student retrieval. The generated files can contain restricted exams and solutions even when those files are excluded from the student index. Keep the complete snapshot private and verify your right to share the raw course materials.

Create the environment if you do not already have `.venv`, then install the preprocessing and vector-search dependencies:

```bash
python3 -m venv .venv
```

```bash
.venv/bin/python -m pip install -r rag_ingestion/requirements/vector.txt
```

The installation can download large packages. The embedding and reranking models are downloaded on their first use. Sparse scanned PDF pages also need English Tesseract language data: provide `eng.traineddata` through `TESSDATA_PREFIX` or under `.venv/share/tessdata/`. If the build reports missing tessdata, install the English language data for your system and set `TESSDATA_PREFIX` to its directory.

### 2. Prepare the complete dataset

```bash
.venv/bin/python -m rag_ingestion.preprocessing.course_corpus --extract-tables --extract-visuals detected --incremental --output temp/full-hybrid
```

This processes the full `data/raw/` dataset. It can take considerable time and disk space, particularly for the textbook, OCR, table detection, and rendered pages. `--incremental` reuses compatible unchanged extraction results on later runs. New or changed documents are processed again; deleted documents are omitted from the new snapshot. A successful build prints counts and updates `temp/full-hybrid/current`; a failed build leaves the previous snapshot in place and writes `temp/full-hybrid/last-failure.json`.

Inspect the results:

```bash
cat temp/full-hybrid/current/quality_report.json
```

```bash
cat temp/full-hybrid/current/manifest.jsonl
```

The most useful outputs are:

| Path under `temp/full-hybrid/current/` | Contents |
|---|---|
| `records.jsonl` | Extracted text, code, saved notebook text outputs, and detected tables, with source and page/cell metadata |
| `manifest.jsonl` | Per-document checksums and counts |
| `quality_report.json` | Build counts, review reasons, duplicate and short-record counts |
| `review.jsonl` and `previews/` | Pages or tables to check against the originals |
| `visual_assets.jsonl` and `visual_assets/` | Saved PDF page renders and supported embedded notebook output images |
| `course.sqlite` | Student-approved keyword index |
| `lm_*.jsonl` | Prepared text exports; review them before use |
| `annotation_candidates.jsonl` | Candidate tutorial question–solution pairs for human review (full `data/raw` build only) |

The output is a snapshot of the full dataset, but **only records marked `student` are placed in the student retrieval indexes**. The build does not create synthetic question–answer or `sft_*.jsonl` files. Older snapshots may still contain them. OCR, equations, tables and notebook outputs can contain errors or stale information. The separate PDF region classifier is not used by this preparation path.

#### Optional: describe PDF visuals and notebook plots locally

The standard command saves visual files but does not interpret them. To generate descriptions locally with llama.cpp, download the Qwen2.5-VL 3B GGUF model and its vision projector (about 3.3 GB total). The following uses `huggingface_hub`, installed with the vector dependencies above:

```bash
HF_HUB_DISABLE_XET=1 .venv/bin/python -c 'from huggingface_hub import hf_hub_download; repo="lmstudio-community/Qwen2.5-VL-3B-Instruct-GGUF"; [hf_hub_download(repo_id=repo, filename=f, local_dir=".venv/local-rag/vision") for f in ("Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf", "mmproj-model-f16.gguf")]'
```

Start a multimodal-capable `llama-server` in another terminal. The binary path below is specific to the workspace where it was installed; use your own compatible binary if needed:

```bash
.venv/local-rag/llama-b12776/llama-server -m .venv/local-rag/vision/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf --mmproj .venv/local-rag/vision/mmproj-model-f16.gguf --host 127.0.0.1 --port 18082 -c 4096 -t 4
```

Try a separate sample first; this does not mark the exam as student-approved:

```bash
.venv/bin/python -m rag_ingestion.preprocessing.course_corpus 'data/raw/Additional/sample-midterm.pdf' --vision visual --vision-backend llama --extract-visuals detected --output /tmp/ai101-vision-sample
```

Inspect `records.jsonl` for `method: vision`. The model can miss or invent graph labels, edges, and weights. For PDF pages it describes substantial embedded-image crops when found, otherwise the full page; vector drawings outside those crops can be missed. It also describes saved PNG/JPEG notebook outputs; SVG notebook outputs are preserved as assets but not described. A detected visual with no generated description is flagged in `review.jsonl`.

All generated vision descriptions are automatically eligible for student search when their source is student-approved. They remain labelled **model generated; unverified**: no confidence threshold or accuracy guarantee is applied. Manual review with `review_vision` is **completely optional** and not required by the pipeline; if you choose to manually correct a description against the original, create a new records file with the corrected text (replace the ID and example text):

```bash
.venv/bin/python -m rag_ingestion.preprocessing.review_vision temp/full-hybrid/current/records.jsonl --id 'RECORD_ID' --text 'The manually verified description.' --output temp/reviewed-vision/records.jsonl
```

Repeat using the previous reviewed file as input and a new output path for each additional approval. Then build a **new** Qdrant collection with `index_course temp/reviewed-vision --collection NEW_COLLECTION` and build the corresponding lexical index from that same reviewed `records.jsonl`. The tool does not change the original snapshot or its SQLite chat index. Audience restrictions still apply. On a CPU, a full visual corpus can take a very long time; `--vision visual` may process decorative visuals too. The old indexes do not gain descriptions automatically.

### 3. Start a local Qdrant service

Install and start Podman on your machine. Create the container once:

```bash
podman run -d --name ai101-qdrant -p 127.0.0.1:6333:6333 docker.io/qdrant/qdrant
```

If `ai101-qdrant` already exists and is stopped, use `podman start ai101-qdrant` instead. Verify the service:

```bash
curl http://127.0.0.1:6333/
```

In this terminal, point the pipeline to the local service:

```bash
export QDRANT_URL=http://127.0.0.1:6333
```

```bash
export QDRANT_API_KEY=""
```

The container stores its data in the container unless you configure persistent storage; removing the container can remove its collections. Keep Qdrant restricted to trusted users and do not put API keys in project files.

### 4. Build the hybrid indexes

Use the **same terminal** for the following commands. Create a fresh collection name for this snapshot:

```bash
AI101_COLLECTION="ai101_full_$(date +%Y%m%d_%H%M%S)"
```

Build the Qdrant vector index. Only explicitly student-approved records are imported:

```bash
.venv/bin/python -m rag_ingestion.storage.index_course temp/full-hybrid --collection "$AI101_COLLECTION"
```

Build the keyword index from the **same current snapshot** and associate it with that collection:

```bash
.venv/bin/python -m rag_ingestion.retrieval.search_course build-lexical temp/full-hybrid/current/records.jsonl --collection "$AI101_COLLECTION" --output "temp/full-hybrid/lexical-$AI101_COLLECTION.sqlite"
```

Keep the collection name and lexical-index path together. A failed vector indexing run may leave an incomplete collection: choose a new name before retrying. Each new snapshot needs a new collection and lexical index. For a later rebuild, `--reuse-collection OLD_COLLECTION` can reuse compatible unchanged vectors; do not reuse them if the model weights changed under the same model name. The lexical index is rebuilt in full.

### 5. Test hybrid retrieval and reranking

```bash
.venv/bin/python -m rag_ingestion.retrieval.search_course search 'How does a rational agent choose an action?' --collection "$AI101_COLLECTION" --lexical-index "temp/full-hybrid/lexical-$AI101_COLLECTION.sqlite" --candidates 20 --top-k 5
```

The result lists retrieved passages, source locations, scores and timings. Check whether the cited passages answer the question. Add `--no-rerank` to compare the fused search without the cross-encoder. This command tests retrieval; it does not require an answer-generation model.

To install the test dependencies and run the Python test suites:

```bash
.venv/bin/python -m pip install -r rag_ingestion/requirements/dev.txt
```

```bash
.venv/bin/python -m pytest tests rag_ingestion/tests -q
```

### 6. Optional: generate an answer

This step needs a compatible OpenAI-style local model server. On the workspace where these files are already installed, start it in a **second terminal**:

```bash
.venv/local-rag/llama-b12776/llama-server -m .venv/local-rag/vision/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf --no-mmproj --alias local --host 127.0.0.1 --port 18081 -c 4096 -t 4 -np 1
```

Those paths are local to that workspace; on another machine supply a compatible llama-server and model, or configure `COURSE_CHAT_URL` and `COURSE_MODEL` for your server. Once it is ready, return to the first terminal, where `AI101_COLLECTION` is set:

```bash
GENERATOR_BACKEND=openai-compatible .venv/bin/python -m rag_ingestion.generation.vector_chat 'How does a rational agent choose an action?' --collection "$AI101_COLLECTION" --lexical-index "temp/full-hybrid/lexical-$AI101_COLLECTION.sqlite"
```

If the server connection is refused, check that it is running at port 18081. Compare the answer and cited sources with the original materials. The existing application chat uses the separate SQLite path; this command tests the modular hybrid path.

---

## Project Overview

This platform is fine-tuned on the official curriculum, lecture slides, textbooks, and assessment rubrics of the *Introduction to AI* course. It combines:

- **Conversational tutoring** with RAG-grounded explanations
- **Dynamic quiz/exam generation** with variable difficulty
- **Automated student answer parsing** (free-text and code)
- **Objective evaluation** based on LLM-generated marking grids
- **Student performance analytics** dashboard

### Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Next.js (App Router, JavaScript) |
| Backend | FastAPI (Python, Uvicorn) |
| Data/ML | Transformers, PEFT, LangChain, FAISS |

---

## Repository Structure

```
AI101/
│
├── data/
│   ├── raw/                       # Original unprocessed course materials
│   ├── preprocessing/             # Data cleaning & transformation
│   └── annotated/                 # Curated datasets for training
│
├── rag_ingestion/                 # Retrieval-Augmented Generation & Ingestion
├── training/                      # LLM fine-tuning
├── grading/                       # Automated grading engine
├── evaluation/                    # System evaluation
│
├── app/
│   ├── frontend/                  # Next.js
│   └── backend/                   # FastAPI
│
├── docs/                          # Documentation
├── notebooks/                     # Jupyter notebooks
├── configs/                       # Global configuration files
├── tests/                         # Unit and integration tests
│
├── .gitignore
├── LICENSE
└── README.md
```

---

## Module Details

### 1. Data — `data/`

#### `data/raw/`
Original, unprocessed course materials. **Do NOT modify files here** — all transformations happen in `data/preprocessing/`.

| Subdirectory | Contents |
|---|---|
| `Lectures/` | Lecture slides and notes |
| `Textbooks/` | Course textbooks and reference materials |
| `Exams/` | Past midterms and final exams |
| `Tests/` | Past tests and quizzes |
| `Labs/` | Lab materials and exercises |
| `Tutorials/` | Tutorial worksheets and solutions |
| `Resources/` | Additional academic materials |
| `Additional/` | Supplementary materials (syllabi, code repos, marking grids) |

#### `data/preprocessing/`
Scripts and pipelines for cleaning, parsing, chunking, and transforming raw materials.

```
preprocessing/
├── scripts/          # Python scripts for each preprocessing step
└── outputs/          # Processed and cleaned data outputs
```

**Pipeline steps:**
1. **PDF/Slide Parsing** — Extract text, tables, and figures from PDFs and PPTX files.
2. **Text Cleaning** — Remove noise, fix encoding issues, normalise whitespace.
3. **Chunking** — Split documents into semantically meaningful chunks for RAG indexing.
4. **Format Conversion** — Convert to structured JSON/JSONL for downstream tasks.

#### `data/annotated/`
Human-annotated and synthetically generated datasets curated for fine-tuning and evaluation.

```
annotated/
├── qa_pairs/              # Question-answer pairs covering core AI topics
├── rubrics/               # Official marking grids and grading rubrics
└── alignment_dataset/     # Instruction-tuning alignment dataset (prompt-response pairs)
```

- All datasets stored in **JSONL** format.
- QA pairs cover all core AI topics: intelligent agents, search, adversarial search, CSP, knowledge representation, and logic & inference.
- Rubrics map to the official marking grids used in assessments.

---

### 2. RAG & Ingestion — `rag_ingestion/`

End-to-end Retrieval-Augmented Generation (RAG) and document ingestion pipeline for grounding LLM tutoring in actual course materials.

```
rag_ingestion/
├── classifiers/     # Course record classification
├── core/            # Shared configuration and chunk schema
├── embeddings/      # Embedding model wrappers & utilities
├── extractors/      # Table extraction, visual assets, and vision descriptions
├── generation/      # Context, generators, and chat commands
├── loaders/         # Notebook loader
├── pipelines/       # End-to-end RAG orchestration
├── preprocessing/   # Corpus builder, cleaning, caching, and candidate pairing
├── requirements/    # Preparation and optional vector-search dependencies
├── retrieval/       # Hybrid search command, retrieval, and reranking
├── storage/         # Qdrant operations and course indexing command
├── tests/           # Unit and integration tests for RAG pipeline
└── ...
```

- **Course preprocessing** — `course_corpus.py` reads `data/raw/`, extracts text, tables, and visual assets, and uses OCR when needed. It cleans and splits text into passages and labels the resulting records.
- **Embeddings & Storage** — Compute dense vector embeddings and index them in vector storage (Qdrant).
- **Retrieval & Reranking** — Retrieve candidate chunks and rerank using cross-encoders for high-precision context.
- **Generation** — Token-budgeted context construction and prompt generation for LLM response synthesis.

---

### 3. Training — `training/`

Fine-tuning open-source LLMs on the curated AI course educational corpus.

```
training/
├── configs/         # Training hyperparameter configs (YAML)
├── scripts/         # Training, validation, and export scripts
├── checkpoints/     # Saved model checkpoints (git-ignored)
└── logs/            # Training logs and TensorBoard runs
```

**Training focus areas:**
- Step-by-step reasoning for problem solving
- Mathematical problem solving aligned with course exercises
- Precise alignment with standardised answer keys
- Pedagogical tone appropriate for educational tutoring

> Model checkpoints are **not tracked in git**. Use Weights & Biases or TensorBoard for experiment tracking.

---

### 4. Grading — `grading/`

Automated grading engine that parses student answers and evaluates them against official marking rubrics.

```
grading/
├── rubric_engine/     # Rubric loading, parsing, and matching logic
├── answer_parsing/    # Student answer parsing (free-text and code)
└── scoring/           # Score computation and breakdown generation
```

**Features:**
- Rubric-based grading — maps student responses to rubric criteria.
- Free-text and code parsing.
- Detailed per-criterion score breakdowns with explanations.
- Prevents direct solution leakage during exam mode.
- Complete transparency in marking criteria display.

---

### 5. Evaluation — `evaluation/`

Systematic evaluation of the system's grading accuracy and educational quality.

```
evaluation/
├── metrics/       # Metric computation scripts (correlation, accuracy, etc.)
├── benchmarks/    # Gold-standard benchmark datasets
└── results/       # Evaluation run outputs and reports
```

**Metrics:**
- **Grading accuracy** — Correlation between automated scores and human-provided key answers.
- **Pedagogical explanation clarity** — Quality assessment of generated explanations.
- **Retrieval relevance** — Precision and recall of RAG-retrieved context.
- **Answer alignment** — Degree of match with standardised answer keys.

---

### 6. App — `app/`

The web application layer, split into **Next.js** frontend and **FastAPI** backend.

#### Backend — `app/backend/`

```
backend/
├── main.py            # FastAPI application entry point
├── core/
│   ├── config.py      # Settings (env vars via pydantic-settings)
│   └── dependencies.py
├── api/
│   ├── routes/        # API route handlers
│   │   ├── chat.py    # POST /api/chat — Tutoring chatbot
│   │   ├── quiz.py    # POST /api/quiz/generate — Quiz generation
│   │   ├── grading.py # POST /api/grading/submit — Answer grading
│   │   └── analytics.py # GET /api/analytics/{id} — Performance
│   └── middleware/
├── services/          # Business logic layer
│   ├── chat_service.py
│   ├── quiz_service.py
│   └── grading_service.py
├── models/
│   └── schemas.py     # Pydantic data models
├── utils/
└── requirements.txt
```

**API Endpoints:**

See the [API reference and planned endpoints](docs/api_docs/README.md) for current implementation status and proposed contracts. The interactive `/api/docs` page lists registered routes only.

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Health check |
| `POST` | `/api/chat/` | Send message to tutoring chatbot |
| `POST` | `/api/quiz/generate` | Generate a quiz |
| `POST` | `/api/grading/submit` | Submit answer for grading |
| `GET` | `/api/analytics/{student_id}` | Get student performance analytics |

#### Frontend — `app/frontend/`

Next.js application with App Router (JavaScript). Provides:
1. **Conversational Tutoring Chatbot** — Concept explanations grounded in course materials via RAG.
2. **Quiz & Exam Generator** — Automated generation with variable difficulty levels.
3. **Submission Evaluation Interface** — Students submit free-text or code answers for automated grading.
4. **Grading Dashboard** — Detailed score breakdowns against marking rubrics.
5. **Student Performance Analytics** — Track progress and identify weak areas.

---

### 7. Documentation — `docs/`

```
docs/
├── project_report/    # Final project report and deliverables
├── api_docs/          # API reference documentation
└── guides/            # Setup guides, contribution guidelines, user manuals
```

---

### 8. Notebooks — `notebooks/`

```
notebooks/
├── exploration/     # Data exploration and initial analysis
├── experiments/     # Model training experiments and ablation studies
└── demos/           # End-to-end demonstration notebooks
```

---

## Getting Started

```bash
# Clone the repository
git clone https://github.com/AbderrahmenMEHADDI/AI101.git
cd AI101

# Follow "Team guide: prepare and search the full dataset" above
```

### Run the Backend (FastAPI)

```bash
.venv/bin/python -m pip install -r app/backend/requirements.txt
.venv/bin/python -m uvicorn app.backend.main:app --reload --port 8000
# API docs → http://localhost:8000/api/docs
```

### Run the Frontend (Next.js)

```bash
cd app/frontend
npm install
npm run dev
# App → http://localhost:3000
```

---

## Core AI Topics Covered

| Topic | Description |
|-------|-------------|
| Intelligent Agents | Agent architectures and environments |
| State-Space Search | BFS, DFS, UCS, A* |
| Adversarial Search | Minimax, Alpha-Beta Pruning |
| CSP | Constraint Satisfaction Problems |
| Knowledge Representation | Propositional & First-Order Logic |
| Logic & Inference | Forward/Backward Chaining, Resolution |

---

## Expected Outcomes

- A fine-tuned open-source educational LLM
- An annotated benchmark dataset of student AI solutions with gold-standard rubrics
- A student performance analytics dashboard
- A fully functional adaptive learning web application

---

## License

This project is licensed under the terms of the [MIT License](LICENSE).
