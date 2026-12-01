# AI101 — Models, Specifications & Licensing Reference

This document catalogues every AI/ML model referenced, configured, or stored in the **AI101** workspace and notebooks, including architectural specifications, pipeline roles, local/Kaggle configurations, and open-source licensing status.

> **Companion Guides:** See [system-guide.md](system-guide.md) for setup and CLI commands, and [architecture-and-learning-guide.md](architecture-and-learning-guide.md) for end-to-end architecture diagrams.

---

## Licensing Overview (Open Source vs. Open-Weight)

Every model used in AI101 provides **downloadable model weights**—no proprietary cloud LLM APIs (such as OpenAI, Anthropic, or Gemini APIs) are called by the codebase. However, their licenses fall into two distinct categories:

* **Open Source (OSI-approved licenses):** Models released under **MIT** or **Apache-2.0**, permitting commercial use, modification, and redistribution with minimal conditions (`BAAI/bge-base-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`, `Qwen2.5-0.5B-Instruct`, `Qwen3-8B`, `Qwen3-VL-8B-Instruct`, `Qwen3-VL-32B-Instruct`, `gpt-oss-20b`, Tesseract `eng.traineddata`, and `all-MiniLM-L6-v2`).
* **Open-Weight with Custom / Restrictive Licenses (not OSI-approved open source):**
  * **`Qwen2.5-VL-3B-Instruct`:** Released under the **Qwen Research License Agreement** (`qwen-research`), which imposes custom research/commercial restrictions unlike Alibaba's Apache-2.0 Qwen2.5 text and Qwen3 models.
  * **`meta-llama/Llama-2-7b-hf` (unused template):** Released under the **Llama 2 Community License Agreement**, which requires gated acceptance and includes a 700M monthly active users cap and acceptable-use restrictions.

---

## Summary Matrix

Each model in AI101 serves one of five active pipeline roles—**Embedding** (vector indexing/search), **Reranking** (filtering top candidates), **Tutor / QA Generation** (answering questions from retrieved context), **Vision Captioning** (describing PDF figures and notebook plots), and **OCR** (reading scanned pages)—or exists only as an **Unused Template** placeholder.

| Model | Role | What It Does in AI101 | Status | Parameters | Open Source? (License) |
|---|---|---|---|---|---|
| `BAAI/bge-base-en-v1.5` | **Semantic Embedding** | Encodes course passages and queries into 768-dim vectors for Qdrant dense search | **Active** | ~109M | **Yes** — MIT |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | **Reranking** | Re-scores the top-20 hybrid candidates to select the best 5 passages | **Active** | ~22M | **Yes** — Apache-2.0 |
| `Qwen2.5-VL-3B-Instruct` (`Q4_K_M` + `mmproj-f16`) | **Local Tutor LLM & VLM** | Answers student chat via `llama-server` (`--no-mmproj`) and captions local PDF/notebook visuals | **Active (Local)** | ~3.75B total (~3B LLM + 669M ViT) | **No (Open-weight only)** — Qwen Research License |
| `Qwen2.5-0.5B-Instruct` (`Q4_K_M` imatrix) | **Fallback Tutor LLM** | Lightweight, faster local CPU chat alternative (`tutor.gguf`) | **Present (Fallback)** | ~0.49B | **Yes** — Apache-2.0 |
| `qwen3:8b` (`Qwen/Qwen3-8B`) | **Tutor LLM (Ollama)** | Default answer generator for Path B when `GENERATOR_BACKEND=ollama` | **Active Default (Config)** | ~8.2B | **Yes** — Apache-2.0 |
| `gpt-oss-20b` (`gpt-oss-20b-MXFP4.gguf`) | **QA Evaluation LLM** | Generates cited answers in the Kaggle GPU Path B evaluation notebook | **Active (Kaggle Eval)** | 21B total / 3.6B active (MoE) | **Yes** — Apache-2.0 |
| `Qwen3-VL-8B-Instruct` (`Q4_K_M` / `Q8_0`) | **Vision Captioning (VLM)** | Default Kaggle/HPC GPU model for describing PDF diagrams and notebook plots | **Active (Kaggle/HPC Prep)** | ~9B total (ViT + 8B LLM) | **Yes** — Apache-2.0 |
| `Qwen3-VL-32B-Instruct` (`Q4_K_M`) | **Vision Captioning (VLM)** | High-capacity optional Kaggle/HPC GPU preset for complex diagrams | **Optional (Kaggle/HPC Prep)** | ~33.4B total (ViT + 32B LLM) | **Yes** — Apache-2.0 |
| Tesseract OCR (`eng.traineddata`) | **OCR** | Fallback text extraction for sparse or scanned PDF pages (`< 35` native chars) | **Active** | N/A (LSTM RNN, 4.11 MB) | **Yes** — Apache-2.0 |
| `sentence-transformers/all-MiniLM-L6-v2` | **Embedding (Template)** | Legacy placeholder in `config.yaml` and backend settings; unused at runtime | **Unused (Template)** | ~22.7M | **Yes** — Apache-2.0 |
| `meta-llama/Llama-2-7b-hf` | **Fine-Tuning Base (Template)** | Scaffolded LoRA/QLoRA base model in `config.yaml`; training is not implemented | **Unused (Template)** | ~7B | **No (Open-weight only)** — Llama 2 Community License |

---

## 1. Retrieval & Reranking Models (Active — Path B Hybrid RAG)

### 1.1 `BAAI/bge-base-en-v1.5` (Dense Bi-Encoder)

* **Where used:**
  * Default `EMBEDDING_MODEL` in [`rag_ingestion/core/config.py`](../../rag_ingestion/core/config.py)
  * Loaded as a singleton at module import in [`rag_ingestion/embeddings/embedder.py`](../../rag_ingestion/embeddings/embedder.py)
  * Used for indexing and dense search in [`rag_ingestion/storage/index_course.py`](../../rag_ingestion/storage/index_course.py), [`rag_ingestion/retrieval/retriever.py`](../../rag_ingestion/retrieval/retriever.py), and [`notebooks/evaluation/kaggle_course_qa_20b.ipynb`](../../notebooks/evaluation/kaggle_course_qa_20b.ipynb)
* **Specifications:**
  * **Architecture:** `BertModel` bi-encoder pre-trained with RetroMAE (12 hidden layers, 12 attention heads, 768 hidden size, 3072 intermediate FFN size, GELU activation)
  * **Parameters:** ~109M
  * **Embedding Output:** 768-dimensional L2-normalized `float32` vector (indexed with Cosine distance in Qdrant)
  * **Max Sequence Length:** 512 tokens
  * **Runtime Settings:** `EMBEDDING_BATCH_SIZE=32` (`64` in Kaggle indexing); device auto-selects `cuda` when available, otherwise `cpu` (configurable via `EMBEDDING_DEVICE`)
* **Open Source?** **Yes** — **MIT License**.

### 1.2 `cross-encoder/ms-marco-MiniLM-L-6-v2` (Cross-Encoder Reranker)

* **Where used:**
  * Default `CROSS_ENCODER_MODEL` in [`rag_ingestion/core/config.py`](../../rag_ingestion/core/config.py)
  * Singleton wrapper in [`rag_ingestion/retrieval/reranker.py`](../../rag_ingestion/retrieval/reranker.py)
  * Invoked by [`rag_ingestion/retrieval/search_course.py`](../../rag_ingestion/retrieval/search_course.py) and [`rag_ingestion/pipelines/rag.py`](../../rag_ingestion/pipelines/rag.py)
* **Specifications:**
  * **Architecture:** 6-layer MiniLM (`BertForSequenceClassification` cross-encoder; 6 hidden layers, 12 attention heads, 384 hidden size). Feeds `(query, passage)` jointly through full self-attention and outputs unbounded relevance logits.
  * **Parameters:** ~22M
  * **Max Sequence Length:** 512 tokens
  * **Runtime Settings:** Reranks `TOP_K_RETRIEVAL=20` RRF-fused candidates down to `TOP_K_RERANK=5` / `FINAL_TOP_K=5` (skipped when `<= 1` candidate or `--no-rerank` is set)
* **Open Source?** **Yes** — **Apache-2.0 License**.

---

## 2. Text Generation / Tutoring LLMs

### 2.1 `Qwen2.5-VL-3B-Instruct` (`Q4_K_M` — Active Local CPU Tutor)

* **Where used:**
  * Local GGUF weights stored at `.venv/local-rag/vision/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf` (sourced from `lmstudio-community/Qwen2.5-VL-3B-Instruct-GGUF`; upstream `Qwen/Qwen2.5-VL-3B-Instruct`).
  * Served locally via `llama.cpp` (`llama-b12776/llama-server`) on `127.0.0.1:18081` with `--no-mmproj` for text-only chat (confirmed in `.venv/local-rag/tutor-3b.log`, [`README.md`](../../README.md), and [`docs/guides/system-guide.md`](system-guide.md)).
  * Called by Path A ([`rag_ingestion/generation/course_chat.py`](../../rag_ingestion/generation/course_chat.py)) and Path B when `GENERATOR_BACKEND=openai-compatible` ([`rag_ingestion/generation/generator.py`](../../rag_ingestion/generation/generator.py)).
* **Specifications (verified from GGUF header & upstream config):**
  * **Architecture:** `qwen2vl` causal decoder-only Transformer (36 decoder layers, 2048 embedding/hidden dimension, 11008 FFN length, Grouped-Query Attention with 16 query heads and 2 KV heads, mRoPE with `freq_base=1,000,000`, RMSNorm `eps=1e-6`, 434 tensors)
  * **Parameters:** ~3B language backbone (~3.75B total multimodal model including the vision encoder)
  * **Quantization & File Size:** `Q4_K_M` (`general.file_type: 15`, 4-bit K-quant medium), `1,929,901,056` bytes (~1.93 GB)
  * **Context Length:** 32,768 native tokens (128,000 `qwen2vl.context_length` in GGUF header); run locally with `-c 4096`
* **Open Source?** **No (Open-weight, non-OSI license)** — Upstream `Qwen/Qwen2.5-VL-3B-Instruct` is licensed under the **Qwen Research License Agreement** (`qwen-research`).

### 2.2 `Qwen2.5-0.5B-Instruct` (`Q4_K_M` — Lightweight Local CPU Fallback)

* **Where used:**
  * Local GGUF weights stored at `.venv/local-rag/tutor.gguf` and documented in [`docs/guides/system-guide.md`](system-guide.md) as a smaller, faster CPU alternative for `llama-server`.
* **Specifications (verified from GGUF header & Hugging Face):**
  * **Architecture:** `qwen2` causal decoder-only Transformer (24 layers, 896 embedding/hidden dimension, 4864 FFN length, GQA with 14 query heads and 2 KV heads, SwiGLU, RMSNorm `eps=1e-6`, RoPE `freq_base=1,000,000`, tied word embeddings, 290 tensors)
  * **Parameters:** ~0.49B total (~0.36B non-embedding)
  * **Quantization & File Size:** `Q4_K_M` (`general.file_type: 15`) with imatrix calibration (`calibration_datav3.txt`), `397,808,192` bytes (~397.8 MB)
  * **Context Length:** 32,768 tokens (max generation 8,192 tokens)
* **Open Source?** **Yes** — **Apache-2.0 License** (`general.license: apache-2.0` embedded in GGUF metadata).

### 2.3 `qwen3:8b` (`Qwen/Qwen3-8B` — Default Ollama Generator)

* **Where used:**
  * Default `GENERATION_MODEL="qwen3:8b"` when `GENERATOR_BACKEND="ollama"` in [`rag_ingestion/core/config.py`](../../rag_ingestion/core/config.py) and `OllamaGenerator` in [`rag_ingestion/generation/generator.py`](../../rag_ingestion/generation/generator.py).
* **Specifications:**
  * **Architecture:** Dense causal Transformer (36 hidden layers, 4096 hidden size, GQA with 32 query heads and 8 KV heads; supports optional `<think>` reasoning mode controlled via `ENABLE_THINKING=false` default)
  * **Parameters:** ~8.2B total (~6.95B non-embedding)
  * **Context Length:** 32,768 native tokens (up to 131,072 with YaRN); pipeline defaults to `MAX_CONTEXT_TOKENS=2200`, `MAX_OUTPUT_TOKENS=512`, `TEMPERATURE=0.1`
* **Open Source?** **Yes** — **Apache-2.0 License**.

### 2.4 `gpt-oss-20b` (`ggml-org/gpt-oss-20b-GGUF` — Kaggle GPU Evaluation LLM)

* **Where used:**
  * Path B hybrid RAG evaluation in [`notebooks/evaluation/kaggle_course_qa_20b.ipynb`](../../notebooks/evaluation/kaggle_course_qa_20b.ipynb) (`gpt-oss-20b-MXFP4.gguf` via CUDA `llama-server` on port `18085`), with qualitative/citation results documented in [`evaluation/results/kaggle_20b_qa_evaluation.pdf`](../../evaluation/results/kaggle_20b_qa_evaluation.pdf).
* **Specifications:**
  * **Architecture:** Mixture-of-Experts (MoE) causal Transformer (24 layers, 2880 hidden size, 32 local experts with top-4 active experts per token, GQA with 64 query heads and 8 KV heads, `head_dim=64`, `vocab_size=201,088`, alternating dense and 128-token locally banded sparse attention, SwiGLU, RoPE, learned attention sinks)
  * **Parameters:** **21B total** / **3.6B active per token**
  * **Quantization & Size:** Native post-trained **MXFP4** (~12.1 GB GGUF download; fits in 16 GB Kaggle GPU VRAM)
  * **Context Length:** 131,072 (128K) tokens native; configured in the evaluation notebook with `-c 4096`, `MAX_OUTPUT_TOKENS=512`, `REASONING_BUDGET=256`, `--reasoning-effort low`
* **Open Source?** **Yes** — **Apache-2.0 License**.

---

## 3. Vision-Language Models (VLMs for Visual Extraction)

Used during document preprocessing only when `--vision visual` or `--vision all` is passed to [`rag_ingestion/preprocessing/course_corpus.py`](../../rag_ingestion/preprocessing/course_corpus.py) (which calls [`rag_ingestion/extractors/vision.py`](../../rag_ingestion/extractors/vision.py)).

### 3.1 `Qwen2.5-VL-3B-Instruct` (`qwen2.5vl:3b` / Local Multimodal GGUF)

* **Where used:**
  * Default `VISION_MODEL="qwen2.5vl:3b"` for the Ollama backend in [`rag_ingestion/core/config.py`](../../rag_ingestion/core/config.py) and [`course_corpus.py`](../../rag_ingestion/preprocessing/course_corpus.py)
  * Local `llama-server` vision setup on port `18082` ([`README.md`](../../README.md), [`system-guide.md`](system-guide.md))
  * Preset `qwen2.5-vl-3b` in [`notebooks/preprocessing/kaggle_full_preprocessing.ipynb`](../../notebooks/preprocessing/kaggle_full_preprocessing.ipynb)
* **Local Multimodal File & Projector Specs (verified from GGUF headers):**
  * **Language + Merger GGUF:** `.venv/local-rag/vision/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf` (`Q4_K_M`, `1,929,901,056` bytes / ~1.93 GB)
  * **Vision Projector (`mmproj`):** `.venv/local-rag/vision/mmproj-model-f16.gguf` (`clip-vision`, `qwen2.5vl_merger`, **669M** vision parameters, `F16` precision, 32 ViT blocks, 1280 embedding dimension, 3420 FFN length, 16 attention heads, patch size 14, image size 560, projection dimension 2048, 519 tensors, `1,338,428,128` bytes / ~1.34 GB; ~3.27 GB combined)
* **Open Source?** **No (Open-weight, non-OSI license)** — **Qwen Research License Agreement** (`qwen-research`).

### 3.2 `Qwen3-VL-8B-Instruct` (Kaggle / HPC Default VLM Preset)

* **Where used:**
  * Default `VISION_PRESET = "qwen3-vl-8b-q4"` (and alternative `"qwen3-vl-8b-q8"`) in [`notebooks/preprocessing/kaggle_full_preprocessing.ipynb`](../../notebooks/preprocessing/kaggle_full_preprocessing.ipynb), downloaded from `Qwen/Qwen3-VL-8B-Instruct-GGUF` (`Qwen3VL-8B-Instruct-Q4_K_M.gguf` or `Q8_0.gguf` + `mmproj-Qwen3VL-8B-Instruct-F16.gguf`).
* **Specifications:**
  * **Architecture:** Dense VLM (`qwen3_vl_text` decoder: 36 layers, 4096 hidden size, 12288 FFN, 32 query heads / 8 KV heads) paired with a dynamic-resolution Vision Transformer featuring DeepStack multi-level ViT feature fusion and Interleaved-MRoPE
  * **Parameters:** ~9B total (~8B LLM backbone + ViT encoder)
  * **Quantization & Size:** `Q4_K_M` (~6.2 GB total with F16 `mmproj`) or `Q8_0` (~9.9 GB total with F16 `mmproj`)
  * **Context Length:** 256,000 native tokens (expandable to 1M); configured with `-c 4096` in notebook `llama-server`
* **Open Source?** **Yes** — **Apache-2.0 License**.

### 3.3 `Qwen3-VL-32B-Instruct` (Kaggle / HPC Large VLM Preset)

* **Where used:**
  * Optional high-capacity preset `VISION_PRESET = "qwen3-vl-32b"` in [`notebooks/preprocessing/kaggle_full_preprocessing.ipynb`](../../notebooks/preprocessing/kaggle_full_preprocessing.ipynb), downloaded from `Qwen/Qwen3-VL-32B-Instruct-GGUF` (`Qwen3VL-32B-Instruct-Q4_K_M.gguf` + `mmproj-Qwen3VL-32B-Instruct-F16.gguf`).
* **Specifications:**
  * **Architecture:** Dense VLM (`qwen3_vl_text` decoder: 64 layers, 5120 hidden size, 25600 FFN, 64 query heads / 8 KV heads) + ViT with DeepStack & Interleaved-MRoPE
  * **Parameters:** ~33.4B total (~32B LLM backbone + ViT encoder)
  * **Quantization & Size:** `Q4_K_M` + F16 `mmproj` (~21 GB total)
  * **Context Length:** 256,000 native tokens (expandable to 1M)
* **Open Source?** **Yes** — **Apache-2.0 License**.

---

## 4. OCR Model (Active — Sparse Scanned PDF Extraction)

### 4.1 Tesseract English OCR (`eng.traineddata`)

* **Where used:**
  * Language data stored at `.venv/share/tessdata/eng.traineddata` (`4,113,088` bytes / ~4.0 MB) or located via `TESSDATA_PREFIX`.
  * Invoked via PyMuPDF `page.get_textpage_ocr(full=True, dpi=200, language="eng", tessdata=tessdata)` in [`rag_ingestion/preprocessing/course_corpus.py`](../../rag_ingestion/preprocessing/course_corpus.py) whenever a PDF page has fewer than 35 non-whitespace native characters and contains images/drawings (processed 97 OCR pages in [`data/preprocessing/outputs/current/quality_report.json`](../../data/preprocessing/outputs/current/quality_report.json)).
* **Specifications:** LSTM-based Recurrent Neural Network (RNN) OCR model for English text recognition.
* **Open Source?** **Yes** — **Apache-2.0 License**.

---

## 5. Legacy / Unused Template Models

As noted in [`docs/guides/system-guide.md`](system-guide.md) and [`docs/guides/architecture-and-learning-guide.md`](architecture-and-learning-guide.md), [`configs/config.yaml`](../../configs/config.yaml) and unused settings in [`app/backend/core/config.py`](../../app/backend/core/config.py) are older scaffold templates not read by `rag_ingestion` or FastAPI `/api/chat/`:

### 5.1 `sentence-transformers/all-MiniLM-L6-v2` (Unused Embedding Template)

* **Where referenced:** `rag.embedding_model` in [`configs/config.yaml`](../../configs/config.yaml) and `Settings.EMBEDDING_MODEL` in [`app/backend/core/config.py`](../../app/backend/core/config.py).
* **Specifications:** 6-layer MiniLM/BERT bi-encoder (6 hidden layers, 12 attention heads, 384 hidden size / 384-dim embeddings, ~22.7M parameters, 256-token max sequence length).
* **Open Source?** **Yes** — **Apache-2.0 License**.

### 5.2 `meta-llama/Llama-2-7b-hf` (Unused Fine-Tuning Template)

* **Where referenced:** `training.base_model` in [`configs/config.yaml`](../../configs/config.yaml) (configured for LoRA fine-tuning: `lora_r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `max_seq_length=2048`; [`training/`](../../training) currently contains only scaffolded subdirectories and `__init__.py` placeholders).
* **Specifications:** ~7B-parameter causal decoder-only Transformer (32 hidden layers, 32 attention heads, 4096 hidden size, 11008 FFN intermediate size, RoPE, RMSNorm, SwiGLU, 4,096-token context window).
* **Open Source?** **No (Open-weight, restrictive community license)** — **Llama 2 Community License Agreement** (requires gated access acceptance and imposes commercial user-scale and acceptable-use restrictions).

---

## 6. Non-Neural Tokenization & Lexical Components

For completeness, the pipeline also uses two deterministic (non-neural) text utilities:

* **`tiktoken` (`cl100k_base`):** Fast Rust-backed BPE tokenizer (**MIT License**) used solely for token counting and context-budget enforcement in [`rag_ingestion/generation/context_builder.py`](../../rag_ingestion/generation/context_builder.py) and [`rag_ingestion/generation/prompt_builder.py`](../../rag_ingestion/generation/prompt_builder.py).
* **SQLite FTS5 (`porter unicode61`):** Classical inverted-index full-text search (Public Domain) used for Path A ([`course_chat.py`](../../rag_ingestion/generation/course_chat.py)) and Path B hybrid lexical retrieval ([`hybrid.py`](../../rag_ingestion/retrieval/hybrid.py)).
