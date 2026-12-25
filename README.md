<div align="center">
  <img src="assets/logo.png" alt="RAG Tutor Logo" width="260"/>
  <h1>🦉 RAG Tutor</h1>
  <p><strong>An Interactive RAG Curriculum &amp; Playground</strong></p>
  <p>
    <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-%3E%3D3.15-3776AB?logo=python&amp;logoColor=white" alt="Python >=3.15"/></a>
    <a href="https://duckdb.org/"><img src="https://img.shields.io/badge/DuckDB-%3E%3D2.0.1-FFF000?logo=duckdb&amp;logoColor=white" alt="DuckDB >=2.0.1"/></a>
    <a href="https://github.com/ggml-org/llama.cpp"><img src="https://img.shields.io/badge/llama.cpp-local%20LLM-EA580C" alt="llama.cpp local LLM"/></a>
    <a href="https://docs.astral.sh/uv/"><img src="https://img.shields.io/badge/uv-Astral-DE5FE9?logo=uv&amp;logoColor=white" alt="uv Astral"/></a>
    <a href="https://marimo.io/"><img src="https://img.shields.io/badge/marimo-%3E%3D0.26.1-008080" alt="marimo >=0.26.1"/></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-BSD--3--Clause-2563EB" alt="License BSD-3-Clause"/></a>
  </p>
</div>

> [!TIP]
> **Run locally for live LLM answers:** `uv run marimo edit ...` connects to a local `llama.cpp` server (`http://localhost:9931`). The `molab` badges below open read-only notebook previews.

---

## ✨ Overview

![2D Embedding Space PCA Map and 128-D Barcode Inspector in Notebook 1](assets/screenshots/01-embedding-space.png)

**RAG Tutor** is a hands-on, local-first curriculum for learning **Retrieval-Augmented Generation (RAG)**—starting from a 50-line pure-Python prototype ([inspired by Xuan-Son Nguyen's guide](https://huggingface.co/blog/ngxson/make-your-own-rag)) and progressing to a modular, production-style studio.

- **First principles to production:** Build intuition for vectors and cosine similarity, then move through DuckDB (`FLOAT[N]` cosine + in-process Python Okapi BM25), Hybrid Search (RRF & Convex fusion), a deterministic lexical reranker proxy, Local/Global GraphRAG, Contextual/Parent-Child retrieval, and Agentic verification.
- **Evaluation & guardrails:** Benchmark pipelines across a 15-case suite (**Recall@K**, **MRR**, **nDCG@K**, **The RAG Triad**) and calibrate abstention thresholds on out-of-corpus traps.
- **Real-world ingestion:** Convert PDFs, DOCX, and HTML into clean chunks with optional local [`docling-slim`](https://github.com/docling-project/docling) and `HybridChunker` (offline snapshots included).
- **Local-first & inspectable:** Powered by DuckDB, Marimo, and local `llama.cpp`—every score, rank shift, SQL query, and prompt trace is visible in the UI.

---

## ⚡ Quickstart

**Prerequisites:** [`git`](https://git-scm.com/), Python `>=3.15`, [`uv`](https://docs.astral.sh/uv/), and optionally a local [`llama.cpp`](https://github.com/ggml-org/llama.cpp) server on `http://localhost:9931` *(deterministic offline fallbacks are built in)*.

```bash
git clone https://github.com/NewGuy012/rag-tutor.git && cd rag-tutor
uv sync
uv run marimo edit notebooks/01_rag_fundamentals.py
```

### Optional Backends & Commands

- **Local LLM (`:9931`):** Launch [**`Llama.app`**](https://github.com/ggml-org/Llama-macOS) on macOS with a GGUF chat model, or run:
  ```bash
  llama-server -hf ggml-org/gemma-4-E4B-it-GGUF:Q8_0 --host 127.0.0.1 --port 9931
  ```
- **Neural embeddings (`:9932`, optional):** Serve `/v1/embeddings` *(select **Neural** in Notebooks 04 & 06; otherwise offline 128-D hash embeddings are used)*:
  ```bash
  llama-server -hf ggml-org/Qwen3-Embedding-0.6B-GGUF --embedding --host 127.0.0.1 --port 9932
  # (Or: ggml-org/Nomic-Embed-Text-v1.5-GGUF)
  ```
- **Neural reranker (`:9933`, optional reference):** Host a GGUF cross-encoder via `llama.cpp`'s `POST /v1/rerank` endpoint *(the notebooks ship with an offline deterministic lexical reranker proxy)*:
  ```bash
  llama-server -m ./bge-reranker-v2-m3-q8_0.gguf --reranking --host 127.0.0.1 --port 9933
  ```
- **Live Docling ingestion (PDF/DOCX):** `uv run --extra ingest marimo edit notebooks/07_document_ingestion.py` *(add `--extra ingest-ocr` for scanned PDFs)*
- **App mode & tests:** `uv run marimo run notebooks/04_final_project_studio.py` · `uv run python -m unittest discover -s tests -v`

---

## 🏗️ How RAG Works at a Glance

```mermaid
flowchart LR
    subgraph Index["1. Ingest & Index (Offline)"]
        Docs["PDF / DOCX / HTML / MD"] --> Ingest["Stage-0 Ingest (Opt. Docling)"]
        Ingest --> Split["Chunk & Embed"]
        Split --> DB[("DuckDB\nVectors + BM25")]
    end

    subgraph Ask["2. Retrieve & Generate (Online)"]
        Q["Question"] --> Search["Hybrid Search + Reranker"]
        DB --> Search
        Search --> Prompt["Top-K Context Prompt"]
        Prompt --> LLM["Local llama.cpp (:9931)"]
        LLM --> Ans["Grounded Cited Answer"]
    end
```

---

## 🗺️ Notebooks

| Notebook | Preview | What You'll Explore |
| :--- | :--- | :--- |
| **[`01_rag_fundamentals.py`](notebooks/01_rag_fundamentals.py)** | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/NewGuy012/rag-tutor/blob/master/notebooks/01_rag_fundamentals.py) | Hallucinations vs. RAG, 2D vector compass, PCA map, 128-D barcode, and 50-line scratch RAG |
| **[`02_chunking_and_duckdb.py`](notebooks/02_chunking_and_duckdb.py)** | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/NewGuy012/rag-tutor/blob/master/notebooks/02_chunking_and_duckdb.py) | Chunk boundaries & overlap minimap, DuckDB `FLOAT[128]` indexing, and read-only SQL playground |
| **[`03_advanced_rag.py`](notebooks/03_advanced_rag.py)** | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/NewGuy012/rag-tutor/blob/master/notebooks/03_advanced_rag.py) | Hybrid search (BM25 + RRF), Cross-Encoder reranking, and Agentic multi-hop verification |
| **[`04_final_project_studio.py`](notebooks/04_final_project_studio.py)** | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/NewGuy012/rag-tutor/blob/master/notebooks/04_final_project_studio.py) | Capstone A/B Arena: upload PDF/DOCX/HTML or edit Markdown, toggle stages, and compare Basic vs. Production |
| **[`05_advanced_modular_graph_rag.py`](notebooks/05_advanced_modular_graph_rag.py)** | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/NewGuy012/rag-tutor/blob/master/notebooks/05_advanced_modular_graph_rag.py) | Dense + Sparse + Local/Global GraphRAG + SQL filters, RRF vs. Convex, Contextual/Parent-Child/Late Chunking, HyDE & Multi-Query |
| **[`06_evaluation_and_guardrails.py`](notebooks/06_evaluation_and_guardrails.py)** | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/NewGuy012/rag-tutor/blob/master/notebooks/06_evaluation_and_guardrails.py) | Hash vs. `/v1/embeddings`, abstention threshold sweeps, Recall/MRR/nDCG leaderboard, and RAG Triad |
| **[`07_document_ingestion.py`](notebooks/07_document_ingestion.py)** | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/NewGuy012/rag-tutor/blob/master/notebooks/07_document_ingestion.py) | Naive vs. Docling (Layout + TableFormer), Fixed vs. Markdown vs. `HybridChunker`, and DuckDB RAG proof |

- **Preview snapshots:** `molab` links render pre-saved outputs from [`notebooks/__marimo__/session/`](notebooks/__marimo__/session/); refresh them after edits with `uv run marimo export session notebooks/`.
- **Companion docs:** Read [**`docs/RAG_REFERENCE_GUIDE.md`**](docs/RAG_REFERENCE_GUIDE.md) for the math and SQL cheat sheets, and [**`docs/architecture.md`**](docs/architecture.md) for the system architecture and security boundaries.

---

## 📁 Project Structure

```text
rag-tutor/
├── notebooks/       # 7 interactive Marimo notebooks + pre-rendered session snapshots
├── src/rag_tutor/   # Core RAG pipelines, DuckDB store, evaluators & SVG visualizations
├── data/            # EV facts, sample Markdown corpus, PDFs/HTML & Docling snapshots
├── docs/            # System architecture diagrams & beginner-to-production guide
├── assets/          # Project logo and UI screenshots
├── tests/           # Unit test suite
└── pyproject.toml   # Project metadata & uv dependencies
```

> See [**`docs/architecture.md`**](docs/architecture.md) for the full module reference and Mermaid data-flow diagrams.

---

## 📚 References & Inspiration

1. [Code a simple RAG from scratch — Xuan-Son Nguyen (`ngxson`), Hugging Face Blog](https://huggingface.co/blog/ngxson/make-your-own-rag)
2. [LLM RAG Tutorial — LaunchDarkly](https://launchdarkly.com/blog/llm-rag-tutorial/)
3. [RAG Solution Design and Evaluation Guide — Microsoft Azure Architecture Center](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/rag/rag-solution-design-and-evaluation-guide)
4. [Building Production RAG Systems from Zero to Hero — DEV Community](https://dev.to/gautamvhavle/building-production-rag-systems-from-zero-to-hero-2f1i)
5. [`ggml-org/Llama-macOS` — Native macOS Local LLM App (`llama.cpp`)](https://github.com/ggml-org/Llama-macOS)
6. [`ggml-org/llama.cpp` — LLM Inference in C/C++](https://github.com/ggml-org/llama.cpp)
7. [`docling-project/docling` — Open-Source Document Conversion for GenAI & RAG](https://github.com/docling-project/docling)
