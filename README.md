<div align="center">
  <img src="assets/logo.png" alt="RAG Tutor Logo" width="280"/>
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

> [!IMPORTANT]
> **Local Mode with `llama.cpp` Is Preferred**: Run these notebooks locally (`uv run marimo edit ...`) with a local **`llama.cpp`** server (`Llama.app` or `llama-server` on `http://localhost:9931`) for live LLM answers; `molab` badges are read-only previews.

---

## ✨ Overview

**RAG Tutor** is a hands-on curriculum for learning how **Retrieval-Augmented Generation (RAG)** works—starting from a 50-line pure-Python prototype ([inspired by Xuan-Son Nguyen's guide](https://huggingface.co/blog/ngxson/make-your-own-rag)) and progressing to a modular, production-style RAG studio.

- **Start from First Principles**: See why LLMs hallucinate, explore embeddings and cosine similarity visually, and build RAG in plain Python with no framework magic.
- **Store & Search in DuckDB**: Experiment with document chunking, `FLOAT[128]` vector search, Okapi BM25 keyword search, and SQL metadata filtering.
- **Add Production Techniques**: Compare Hybrid Search (RRF vs. Convex fusion), Cross-Encoder reranking, Agentic multi-hop verification, GraphRAG, and HyDE / Multi-Query expansion.
- **Evaluate & Guardrail**: Measure **Recall@K**, **MRR**, **nDCG@K**, and **The RAG Triad** across a 15-case benchmark, and calibrate confidence cutoffs so pipelines abstain on out-of-corpus questions.
- **Real-World Document Ingestion**: Convert multi-column PDFs, DOCX files, and messy HTML into clean Markdown & structure-preserving `HybridChunker` chunks via optional local [`docling-slim`](https://github.com/docling-project/docling) (with offline snapshots included).
- **Local-First & Inspectable**: Powered by DuckDB, Marimo, and local `llama.cpp` inference (plus optional `/v1/embeddings`)—every score, rank shift, prompt, and citation trace is visible in the UI.

---

## ⚡ Quickstart & Prerequisites

- **Prerequisites**: [`git`](https://git-scm.com/), **Python `>=3.15`**, [`uv`](https://docs.astral.sh/uv/) (installs `duckdb` & `marimo`), and a local [`llama.cpp`](https://github.com/ggml-org/llama.cpp) server on `http://localhost:9931` *(optional offline fallback is built in, but `llama.cpp` is preferred)*:
  - **macOS**: Launch [**`Llama.app`**](https://github.com/ggml-org/Llama-macOS) with a GGUF chat model (e.g. `ggml-org/gemma-4-E4B-it-GGUF:Q8_0`).
  - **CLI / Linux / Windows**: `llama-server -hf ggml-org/gemma-4-E4B-it-GGUF:Q8_0 --host 127.0.0.1 --port 9931`
  - **Optional Neural Embeddings (`/v1/embeddings`)**: `llama-server -hf ggml-org/Nomic-Embed-Text-v1.5-GGUF --embedding --host 127.0.0.1 --port 9932` *(select **Neural** in Notebooks 04 & 06; otherwise 128-D local hash embeddings run offline)*
  - **Optional Live Docling Ingestion (PDF/DOCX)**: `uv run --extra ingest marimo edit notebooks/07_document_ingestion.py` *(add `--extra ingest-ocr` for scanned-PDF OCR; plain `uv sync` stays lightweight and uses offline snapshots + native `.md`/`.txt`/`.html` parsers)*

```bash
git clone https://github.com/NewGuy012/rag-tutor.git && cd rag-tutor
uv sync
uv run marimo edit notebooks/01_rag_fundamentals.py
```

- **Other commands**: `uv run marimo run notebooks/04_final_project_studio.py` (app mode) · `uv run python -m unittest discover -s tests -v` (tests) · see **Notebooks** below for `02`–`07`.

---

## 🏗️ How RAG Works at a Glance

```mermaid
flowchart LR
    subgraph Index["1. Ingest & Index (Offline)"]
        Docs["Docs (PDF / DOCX / HTML / MD)"] --> Ingest["Stage-0 Ingest (Opt. Docling)"]
        Ingest --> Split["Chunk & Embed"]
        Split --> DB[("DuckDB (Vectors + BM25)")]
    end

    subgraph Ask["2. Retrieve & Generate (Online)"]
        Q["User Question"] --> Search["Hybrid Search + Reranker"]
        DB --> Search
        Search --> Prompt["Augmented Prompt (Top-K)"]
        Prompt --> LLM["Local llama.cpp (:9931)"]
        LLM --> Ans["Grounded Cited Answer"]
    end
```

---

## 🗺️ Notebooks

| Notebook | Read-Only Preview | Focus |
| :--- | :--- | :--- |
| **[`01_rag_fundamentals.py`](notebooks/01_rag_fundamentals.py)** | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/NewGuy012/rag-tutor/blob/master/notebooks/01_rag_fundamentals.py) | **Fundamentals**: Hallucinations vs. RAG, 2D vector compass, PCA map, 128-D barcode, and 50-line scratch RAG. |
| **[`02_chunking_and_duckdb.py`](notebooks/02_chunking_and_duckdb.py)** | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/NewGuy012/rag-tutor/blob/master/notebooks/02_chunking_and_duckdb.py) | **Chunking & DuckDB**: Chunk boundaries/overlap minimap, `FLOAT[128]` indexing, and read-only SQL playground. |
| **[`03_advanced_rag.py`](notebooks/03_advanced_rag.py)** | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/NewGuy012/rag-tutor/blob/master/notebooks/03_advanced_rag.py) | **Production RAG**: Hybrid search (BM25 + RRF), Cross-Encoder reranking, and Agentic verification. |
| **[`04_final_project_studio.py`](notebooks/04_final_project_studio.py)** | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/NewGuy012/rag-tutor/blob/master/notebooks/04_final_project_studio.py) | **Capstone Studio**: Paste Markdown or upload local PDF/DOCX/HTML docs, toggle pipeline stages live, and compare Basic vs. Production in an A/B Arena. |
| **[`05_advanced_modular_graph_rag.py`](notebooks/05_advanced_modular_graph_rag.py)** | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/NewGuy012/rag-tutor/blob/master/notebooks/05_advanced_modular_graph_rag.py) | **Graph & Modular RAG**: Dense + Sparse + Knowledge Graph + SQL filters, RRF vs. Convex fusion, HyDE, and Multi-Query. |
| **[`06_evaluation_and_guardrails.py`](notebooks/06_evaluation_and_guardrails.py)** | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/NewGuy012/rag-tutor/blob/master/notebooks/06_evaluation_and_guardrails.py) | **Evaluation & Guardrails**: Toy Hash vs. `/v1/embeddings`, abstention threshold sweeps, IR leaderboard (Recall/MRR/nDCG), and RAG Triad scoring. |
| **[`07_document_ingestion.py`](notebooks/07_document_ingestion.py)** | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/NewGuy012/rag-tutor/blob/master/notebooks/07_document_ingestion.py) | **Stage-0 Document Ingestion**: Naive extraction vs. local Docling (Layout + TableFormer), Fixed vs. Markdown vs. `HybridChunker`, and downstream DuckDB RAG proof. |

> 💡 **About `molab` previews**: Badges above show static pre-rendered outputs from [`notebooks/__marimo__/session/`](notebooks/__marimo__/session/). Run locally via Quickstart above for live LLM inference and interactive editing. After editing notebooks, refresh snapshots with `uv run marimo export session notebooks/`.

📖 **Companion Docs**: See [**`docs/RAG_REFERENCE_GUIDE.md`**](docs/RAG_REFERENCE_GUIDE.md) for the math, SQL cheat sheets, and deep dives, and [**`docs/architecture.md`**](docs/architecture.md) for system architecture and Mermaid data-flow diagrams.

---

## 📸 Screenshots

All screenshots below are captured from local `marimo run` sessions connected to `Llama.app` (`ggml-org/gemma-4-E4B-it-GGUF:Q8_0` on `http://localhost:9931`).

### 1. Fundamentals — 2D Embedding Space & 128-D Barcode ([`01_rag_fundamentals.py`](notebooks/01_rag_fundamentals.py))
Explore a live PCA projection of 128-D embeddings, Top-N cosine similarity matches, and per-dimension dot-product contributions.

![2D Embedding Space PCA Map and 128-D Barcode Inspector in Notebook 1](assets/screenshots/01-embedding-space.png)

### 2. Chunking & DuckDB — Document Chunking & Overlap Lab ([`02_chunking_and_duckdb.py`](notebooks/02_chunking_and_duckdb.py))
Compare Markdown section-aware splitting against fixed-character sliding windows with swimlane boundaries and amber overlap zones.

![Interactive Document Chunking Minimap and Overlap Visualizer in Notebook 2](assets/screenshots/02-chunking-lab.png)

### 3. Production RAG — Hybrid Search (`BM25 + Vector + RRF`) ([`03_advanced_rag.py`](notebooks/03_advanced_rag.py))
Tune fusion weight `α` and RRF smoothing constant `k` to inspect stacked semantic/lexical score contributions and the rank discount curve.

![Hybrid Search Reciprocal Rank Fusion Decomposition and Rank Discount Curve in Notebook 3](assets/screenshots/03-hybrid-rrf.png)

### 4. Production RAG — Agentic Multi-Hop Execution Graph ([`03_advanced_rag.py`](notebooks/03_advanced_rag.py))
Decompose multi-part questions into sub-queries, inspect the live Mermaid execution graph, and verify retrieval confidence before synthesis.

![Agentic RAG Live Mermaid Execution Flowchart and Sub-Query Planner in Notebook 3](assets/screenshots/03-agentic-rag.png)

### 5. Capstone Studio — Live A/B Pipeline Arena ([`04_final_project_studio.py`](notebooks/04_final_project_studio.py))
Upload local docs or edit Markdown runbooks, tune hybrid search, reranking, agentic verification, and abstention cutoffs (with optional `/v1/embeddings`), and compare Basic Scratch RAG against Production RAG side by side.

![Capstone Studio Production Pipeline Controls, Abstention Cutoff, and A/B Pipeline Arena in Notebook 4](assets/screenshots/04-capstone-arena.png)

### 6. Modular & GraphRAG — `HyDE`, Knowledge Graph & Convex Fusion ([`05_advanced_modular_graph_rag.py`](notebooks/05_advanced_modular_graph_rag.py))
Compose pre-retrieval query expansion (`HyDE` / Multi-Query), Knowledge Graph traversal, SQL metadata filtering, and Stage-2 reranking.

![Modular RAG Composer with HyDE, Knowledge Graph Traversal, and Convex Blend in Notebook 5](assets/screenshots/05-modular-composer.png)

### 7. Evaluation & Guardrails — Abstention Cutoff Sweep ([`06_evaluation_and_guardrails.py`](notebooks/06_evaluation_and_guardrails.py))
Calibrate retrieval confidence thresholds on out-of-corpus traps to trigger clean abstentions and trace retention vs. refusal trade-offs across the 15-case benchmark.

![Abstention Cutoff Guardrail and Retention vs Refusal Sweep Curve in Notebook 6](assets/screenshots/06-abstention-guardrail.png)

### 8. Evaluation & Guardrails — IR Leaderboard & RAG Triad ([`06_evaluation_and_guardrails.py`](notebooks/06_evaluation_and_guardrails.py))
Benchmark your custom pipeline against four baselines on Recall@K, MRR, nDCG@K, Abstention Accuracy, and **The RAG Triad**.

![Pipeline Evaluation Leaderboard and RAG Triad Evaluation Scorecard in Notebook 6](assets/screenshots/06-evaluation-guardrails.png)

### 9. Stage-0 Ingestion — Naive vs. Layout-Aware Docling Parsing ([`07_document_ingestion.py`](notebooks/07_document_ingestion.py))
Compare interleaved raw PDF text dumps against local `docling-slim` layout analysis and **TableFormer** Markdown extraction.

![Naive Raw PDF Extraction vs Layout-Aware Docling Markdown in Notebook 7](assets/screenshots/07-docling-ingestion.png)

### 10. Stage-0 Ingestion — Structure-Aware Chunking Audit ([`07_document_ingestion.py`](notebooks/07_document_ingestion.py))
Audit Fixed-Window, Markdown Section-Aware, and Docling `HybridChunker` side by side on table integrity and heading provenance.

![Stage-0 Ingestion and 3-Way Structure-Aware Chunking Audit in Notebook 7](assets/screenshots/07-chunking-audit.png)

### 11. Stage-0 Ingestion — Downstream RAG Proof ([`07_document_ingestion.py`](notebooks/07_document_ingestion.py))
Query both indexes live in DuckDB with `Llama.app` to verify how preserving tables rescues exact metric lookups (`TABLE-SLICE-09` vs. `DOCLING-TF-94`).

![Downstream DuckDB RAG Comparison of Naive Index vs Docling Index in Notebook 7](assets/screenshots/07-rag-proof.png)

---

## 📁 Project Structure

```text
rag-tutor/
├── pyproject.toml                 # Astral uv project & dependencies
├── README.md                      # Quickstart & curriculum overview
├── assets/
│   ├── logo.png                   # RAG Tutor project logo
│   └── screenshots/               # Notebook UI & visualization screenshots
├── docs/
│   ├── architecture.md            # System architecture overview & Mermaid diagrams
│   └── RAG_REFERENCE_GUIDE.md     # Beginner-to-Production Markdown Reference Guide
├── data/
│   ├── ev-facts.txt               # 1-line-per-fact EV dataset for Notebook 1
│   ├── sample_docs/               # Multi-document Markdown corpus for Notebooks 2–6
│   └── sample_ingest/             # Multi-column PDF, messy HTML & offline Docling snapshots
├── src/
│   └── rag_tutor/
│       ├── llm_backend.py         # llama.cpp / Llama.app client (:9931/v1) + /v1/embeddings + local hash
│       ├── scratch_rag.py         # Pure-Python cosine similarity, text/vector helpers & guardrails
│       ├── ingestor.py            # Hardened Stage-0 ingestion (native + optional docling-slim & HybridChunker)
│       ├── chunker.py             # Fixed-window, Markdown chunkers & corpus loader
│       ├── duckdb_store.py        # DuckDB FLOAT[N] vector + Okapi BM25 + SQL filters
│       ├── hybrid_search.py       # RRF-K60 & Min-Max Convex Combination fusion engine
│       ├── reranker.py            # Stage-2 Cross-Encoder reranker with min_score cutoff
│       ├── agentic_rag.py         # Query planner, iterative retriever & verifier
│       ├── modular_graph_rag.py   # KnowledgeGraphStore, HyDE/Multi-Query & Modular RAG
│       ├── evaluator.py           # 15-case IR benchmark, abstention sweep & RAG Triad scorer
│       └── visualizations.py      # Interactive SVG, PCA map, Triad, Leaderboard & Mermaid builders
├── notebooks/
│   ├── 01_rag_fundamentals.py
│   ├── 02_chunking_and_duckdb.py
│   ├── 03_advanced_rag.py
│   ├── 04_final_project_studio.py
│   ├── 05_advanced_modular_graph_rag.py
│   ├── 06_evaluation_and_guardrails.py
│   └── 07_document_ingestion.py
└── tests/
    └── test_rag_tutor.py
```

---

## 📚 References & Inspiration

1. [Code a simple RAG from scratch — Xuan-Son Nguyen (`ngxson`), Hugging Face Blog](https://huggingface.co/blog/ngxson/make-your-own-rag)
2. [LLM RAG Tutorial — LaunchDarkly](https://launchdarkly.com/blog/llm-rag-tutorial/)
3. [RAG Solution Design and Evaluation Guide — Microsoft Azure Architecture Center](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/rag/rag-solution-design-and-evaluation-guide)
4. [Building Production RAG Systems from Zero to Hero — DEV Community](https://dev.to/gautamvhavle/building-production-rag-systems-from-zero-to-hero-2f1i)
5. [`ggml-org/Llama-macOS` — Native macOS Local LLM App (`llama.cpp`)](https://github.com/ggml-org/Llama-macOS)
6. [`ggml-org/llama.cpp` — LLM Inference in C/C++](https://github.com/ggml-org/llama.cpp)
7. [`docling-project/docling` — Open-Source Document Conversion for GenAI & RAG](https://github.com/docling-project/docling)
