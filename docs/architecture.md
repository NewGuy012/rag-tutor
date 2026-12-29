# RAG Tutor Architecture

**RAG Tutor** is a local-first Retrieval-Augmented Generation (RAG) toolkit built on Python (`>=3.15`), [Marimo](https://marimo.io/), embedded [DuckDB](https://duckdb.org/), optional [Docling](https://github.com/docling-project/docling) (`docling-slim`), and local [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (`Llama.app` / `llama-server`).

Every stage exposes its scores, rank shifts, SQL queries, graph paths, and prompts directly to the notebook UI—with deterministic offline fallbacks so all seven notebooks and tests run without a live LLM server or optional packages.

---

## 1. System Overview

The codebase separates interactive Marimo notebooks (`notebooks/`), reusable library modules (`src/rag_tutor/`), local datasets (`data/`), and local model/storage backends into four layers:

```mermaid
flowchart TB
    subgraph UI["Presentation (notebooks/01–07)"]
        NB["Interactive Notebooks (01–07)"]
        VIZ["visualizations.py\nSVG Charts & Mermaid"]
        NB --> VIZ
    end

    subgraph Orch["Pipelines & Evaluation"]
        SCRATCH["scratch_rag.py\nFirst-Principles RAG"]
        MOD["modular_graph_rag.py\nModular + GraphRAG"]
        AGENT["agentic_rag.py\nMulti-Hop + Verify"]
        EVAL["evaluator.py\nBenchmark & RAG Triad"]
    end

    subgraph Ret["Ingestion, Chunking & Ranking"]
        ING["ingestor.py\nStage-0 Parsing"]
        CHK["chunker.py\nFixed & Markdown"]
        HYB["hybrid_search.py\nRRF & Convex Fusion"]
        RERANK["reranker.py\nReranker & Claim Audit"]
    end

    subgraph Store["Storage, Models & Corpus"]
        DB["duckdb_store.py\nDuckDB Vectors + BM25"]
        LLM["llm_backend.py\nllama.cpp :9931 + Fallbacks"]
        DATA["data/\nev-facts, sample_docs, sample_ingest"]
    end

    UI --> Orch
    Orch --> Ret
    Ret --> Store
```

### Core Modules

| Module | Role | Key Entry Points |
| :--- | :--- | :--- |
| [`scratch_rag.py`](../src/rag_tutor/scratch_rag.py) | Pure-Python cosine search, prompt isolation, sanitization, Markdown helpers, and confidence scoring | `SimpleVectorDB`, `build_rag_prompt`, `escape_md_cell`, `quote_markdown` |
| [`llm_backend.py`](../src/rag_tutor/llm_backend.py) | Loopback OpenAI-compatible LLM/embedding client with cached model resolution, grounded gating, and offline fallbacks | `LlamaMacOSClient`, `LlamaMacOSClient.generate_grounded`, `LlamaEmbeddingEngine`, `LocalEmbeddingEngine` |
| [`ingestor.py`](../src/rag_tutor/ingestor.py) | Stage-0 file ingestion (native parsers, Docling routing, offline snapshots, fence-aware fallback) | `ingest_file`, `ingest_bytes`, `chunk_with_docling_hybrid` |
| [`chunker.py`](../src/rag_tutor/chunker.py) | Fixed-window, Markdown, Parent-Child, and Contextual chunkers with shared fence state and metadata inference | `Chunk`, `chunk_document`, `chunk_fixed_character`, `chunk_markdown_sections`, `build_parent_child_chunks`, `contextualize_chunks`, `update_fence_state` |
| [`duckdb_store.py`](../src/rag_tutor/duckdb_store.py) | Embedded DuckDB `FLOAT[N]` cosine search, `parent_text` persistence, cached Python Okapi BM25 tokens, and SQL sandbox | `DuckDBVectorStore`, `DuckDBVectorStore.get_chunks` |
| [`hybrid_search.py`](../src/rag_tutor/hybrid_search.py) | Stage-1 dense + sparse fusion via Weighted RRF or Min-Max Convex Combination | `HybridSearchEngine` |
| [`reranker.py`](../src/rag_tutor/reranker.py) | Deterministic lexical Cross-Encoder proxy and sentence-level claim grounding audit | `CrossEncoderReranker` |
| [`agentic_rag.py`](../src/rag_tutor/agentic_rag.py) | Sub-query planner, BM25-boosted retry loop, grounded gating, and claim verification | `AgenticRAGPipeline` |
| [`modular_graph_rag.py`](../src/rag_tutor/modular_graph_rag.py) | Composable HyDE/Multi-Query expansion, Local KG BFS & Global Community GraphRAG, Parent-Section expansion, and shared `retrieve()` core | `ModularRAGPipeline`, `ModularRetrievalResult`, `KnowledgeGraphStore`, `GraphCommunity`, `QueryExpander` |
| [`evaluator.py`](../src/rag_tutor/evaluator.py) | 15-case IR benchmark (reusing `ModularRAGPipeline.retrieve` with optional Contextual/GraphRAG/Expansion flags), RAG Triad scoring, and abstention sweeps | `evaluate_pipeline`, `sweep_abstention_thresholds` |
| [`visualizations.py`](../src/rag_tutor/visualizations.py) | Pure-Python SVG charts, chunk preview cards, & Mermaid builders | `render_*_svg`, `render_chunk_cards_html`, `build_*_mermaid*` |

> [`__init__.py`](../src/rag_tutor/__init__.py) re-exports the public API used across the notebooks and test suite.

---

## 2. Stage-0 Ingestion & Indexing

Documents pass through input validation and an in-memory SHA-256 cache before parsing, chunking, embedding, and transactional indexing in DuckDB:

```mermaid
flowchart LR
    Src["File or Upload\n(PDF, DOCX, HTML, MD, TXT)"] --> Guard["Input & Archive Checks\n(<=15 MiB · No URLs)"]
    Guard --> Route{"Format & Docling\nAvailable?"}

    Route -- "PDF / DOCX / HTML\n(--extra ingest)" --> Docling["Docling\n(Layout, TableFormer, Opt. OCR)"]
    Route -- "MD / TXT / HTML" --> Native["Native Python Parser\n(MD, TXT, HTML)"]
    Route -- "Bundled Sample\n(No Docling)" --> Snap["JSON Snapshot\n(Bundled Samples)"]

    Docling --> Split["Chunking\n(Fixed, Markdown, Hybrid)"]
    Native --> Split
    Snap --> Split

    Split --> Emb["Embedder\n(128-D Hash or /v1/embeddings)"]
    Emb --> DB[("DuckDB\nrag_chunks")]
```

- **Lightweight default (`uv sync`)**: Installs only `duckdb` and `marimo` (dev). Native `.md`/`.txt`/`.html` parsers and pre-computed snapshots in [`data/sample_ingest/snapshots/`](../data/sample_ingest/snapshots) let Notebooks 04 and 07 run without PyTorch or Docling.
- **Optional Docling (`--extra ingest` / `--extra ingest-ocr`)**: Adds `docling-slim` for layout analysis, TableFormer tables, `HybridChunker`, and optional `rapidocr` OCR (air-gapped weights configurable via `DOCLING_ARTIFACTS_PATH`).

---

## 3. Storage, Embeddings & Knowledge Graph

`DuckDBVectorStore` stores chunks, metadata, and `FLOAT[N]` vectors in `rag_chunks`, while `KnowledgeGraphStore` maintains a lightweight in-memory entity graph grounded to those chunk IDs:

```mermaid
erDiagram
    RAG_CHUNKS {
        INTEGER chunk_id PK
        VARCHAR doc_source
        VARCHAR section_title
        VARCHAR chunk_text
        INTEGER char_length
        VARCHAR department
        INTEGER updated_year
        VARCHAR parent_text "DEFAULT ''"
        FLOAT_N embedding "FLOAT[1..4096], default 128"
    }

    KNOWLEDGE_TRIPLE {
        VARCHAR subject
        VARCHAR predicate
        VARCHAR obj
        INTEGER source_chunk_id FK
        VARCHAR doc_source
    }

    RAG_CHUNKS ||--o{ KNOWLEDGE_TRIPLE : "grounds via source_chunk_id"
```

- **Locked-down DuckDB**: Connects with external access, persistent secrets, and extension auto-loading disabled, then locks configuration. `rag_chunks` persists `parent_text` (auto-migrated on legacy files via `ALTER TABLE ... ADD COLUMN IF NOT EXISTS`) so pipelines and evaluators can run from `store` alone via `get_chunks()`. Okapi BM25 runs in pure Python over an in-memory per-row token cache invalidated on `index_chunks()` and `clear()`.
- **Dual-mode embeddings (`llm_backend.py`)**: `LlamaEmbeddingEngine` calls local `/v1/embeddings` (default `:9932` in UI, caching up to 4,096 vectors and reusing its probed model ID) and falls back to `LocalEmbeddingEngine`—a deterministic 128-D vector combining semantic concept clusters, signed MD5 token hashes, and character 3-grams. `LlamaMacOSClient` caches `/v1/models` resolution for 10 seconds and centralizes abstention gating + `<context>` prompting in `generate_grounded()`.
- **In-memory Knowledge Graph (`modular_graph_rag.py`)**: Links curated triples and chunk-extracted `(Subject, predicate, Object)` patterns, supporting both **Local 1–3 hop BFS** (default 2) and **Global Community Summaries** (`detect_communities()` / `search_global()`, hub-seeded multi-source BFS partitioning)—both scoped to SQL-filtered chunks when `department` or `updated_year` filters are active.

---

## 4. Retrieval & Generation Pipelines

Two orchestration pipelines build on `HybridSearchEngine` and `CrossEncoderReranker`:

### Modular Graph/Hybrid RAG (`ModularRAGPipeline`)

```mermaid
flowchart LR
    Q["User Query"] --> Exp["Query Expansion\n(None, Multi-Query, or HyDE)"]
    Exp --> Search["Vector + Python BM25\n(+ Opt. SQL Filters)"]
    Q --> KG["GraphRAG\n(Local BFS or Global Communities)"]
    Search --> Fuse["Score Fusion\n(Weighted RRF or Convex)"]
    KG --> Fuse
    Fuse --> Rerank["Optional Stage-2\nLexical Reranker Proxy"]
    Rerank --> Parent["Opt. Parent-Section\nExpansion"]
    Parent --> Gate{"Confidence >=\nThreshold?"}
    Gate -- "No" --> Abstain["Abstain Cleanly"]
    Gate -- "Yes" --> LLM["Augmented Prompt +\nLocal llama.cpp / Fallback"]
```

### Agentic Multi-Hop RAG (`AgenticRAGPipeline`)

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Pipe as AgenticRAGPipeline
    participant Ret as Hybrid Search + Reranker
    participant LLM as Local LLM / Fallback

    User->>Pipe: Ask question
    Pipe->>Pipe: Decompose into 1–3 sub-queries
    loop Each sub-query
        Pipe->>Ret: Retrieve candidates & rerank
        Ret-->>Pipe: Top chunks + confidence score
    end
    opt Peak rerank score < 0.55
        Pipe->>Ret: Retry with BM25-weighted keyword boost
        Ret-->>Pipe: Updated chunks + score
    end
    alt Below abstention threshold
        Pipe-->>User: Clean refusal (Abstention guardrail)
    else Evidence sufficient
        Pipe->>LLM: Generate grounded, cited answer
        LLM-->>Pipe: Response text
        Pipe->>Ret: Verify answer claims against chunks
        Pipe-->>User: Answer, claim audit & execution trace
    end
```

- **Score Fusion (`hybrid_search.py`)**: Combines vector cosine similarity and in-process Python Okapi BM25 via rank-based **Weighted RRF** (`k=60` default) or Min-Max normalized **Convex Combination** weighted by `alpha`.
- **Reranking (`reranker.py`)**: `CrossEncoderReranker` is a **deterministic lexical proxy** simulating query-chunk pair reranking using keyword coverage, peak sentence focus, phrase bigrams, and numeric/code intent, then audits answer claims against retrieved chunks. (Production systems swap in a neural reranker such as `bge-reranker-v2-m3` or `Qwen3-Reranker` via `llama-server --reranking`.)

---

## 5. Security & Safety Boundaries

| Boundary | Enforcement | Module |
| :--- | :--- | :--- |
| **Loopback-Only LLM Calls** | Allows only `localhost` / `127.0.0.1` / `::1` over HTTP(S); blocks redirects, proxies, traversal, and responses `> 4 MiB` | [`llm_backend.py`](../src/rag_tutor/llm_backend.py) |
| **Read-Only SQL Sandbox** | Parses SQL via DuckDB to allow single `SELECT` queries on `rag_chunks` only; blocks file/pragma/system functions and locks external access | [`duckdb_store.py`](../src/rag_tutor/duckdb_store.py) |
| **Stage-0 Input Bounds** | Rejects remote URLs, path traversal, files `> 15 MiB`, invalid `%PDF-` headers, and oversized DOCX ZIP archives | [`ingestor.py`](../src/rag_tutor/ingestor.py) |
| **Prompt Isolation** | Wraps retrieved chunks in `<context>` tags treated as untrusted data and escapes embedded delimiter tags | [`scratch_rag.py`](../src/rag_tutor/scratch_rag.py) |
| **XSS-Safe UI Output** | Escapes raw HTML, blocks `javascript:` / `vbscript:` / `data:` links, and escapes SVG/Mermaid text nodes | [`scratch_rag.py`](../src/rag_tutor/scratch_rag.py), [`visualizations.py`](../src/rag_tutor/visualizations.py) |
| **Abstention Guardrail** | Refuses cleanly when retrieval confidence falls below `abstention_threshold` | [`scratch_rag.py`](../src/rag_tutor/scratch_rag.py), [`agentic_rag.py`](../src/rag_tutor/agentic_rag.py), [`modular_graph_rag.py`](../src/rag_tutor/modular_graph_rag.py) |

---

## 6. Evaluation & Notebook Map

[`evaluator.py`](../src/rag_tutor/evaluator.py) benchmarks pipelines across 15 labeled cases (exact code, semantic paraphrase, multi-hop, metadata-filtered, and unanswerable traps) by reusing `ModularRAGPipeline.retrieve()` and `LlamaMacOSClient.generate_grounded()`, with optional `EvalPipelineConfig` flags for Contextual Retrieval, Parent-Child chunking, HyDE/Multi-Query expansion, and GraphRAG. It reports **Recall@K**, **MRR**, **nDCG@K**, refusal rates, and **The RAG Triad** (*Context Relevance*, *Groundedness*, *Answer Relevance*). `sweep_abstention_thresholds()` evaluates cutoffs from `0.0` to `0.8` on cached results without re-querying DuckDB.

| Notebook | Focus | Primary Modules & Data |
| :--- | :--- | :--- |
| [`01_rag_fundamentals.py`](../notebooks/01_rag_fundamentals.py) | Vector math, PCA map, 128-D barcode, 50-line RAG | `scratch_rag`, `llm_backend`, `visualizations`, `ev-facts.txt` |
| [`02_chunking_and_duckdb.py`](../notebooks/02_chunking_and_duckdb.py) | Fixed vs. Markdown chunking, DuckDB vectors & SQL | `chunker`, `duckdb_store`, `visualizations`, `sample_docs/` |
| [`03_advanced_rag.py`](../notebooks/03_advanced_rag.py) | Hybrid BM25 + RRF, Cross-Encoder, Agentic multi-hop | `hybrid_search`, `reranker`, `agentic_rag`, `visualizations` |
| [`04_final_project_studio.py`](../notebooks/04_final_project_studio.py) | Interactive A/B arena, live uploads, neural embeddings | `ingestor`, `scratch_rag`, `modular_graph_rag`, `agentic_rag` |
| [`05_advanced_modular_graph_rag.py`](../notebooks/05_advanced_modular_graph_rag.py) | Local/Global GraphRAG, RRF vs. Convex, Contextual & Parent-Child, HyDE/Multi-Query | `modular_graph_rag`, `chunker`, `hybrid_search`, `duckdb_store` |
| [`06_evaluation_and_guardrails.py`](../notebooks/06_evaluation_and_guardrails.py) | 15-case leaderboard, RAG Triad, abstention sweeps | `evaluator`, `llm_backend`, `duckdb_store`, `visualizations` |
| [`07_document_ingestion.py`](../notebooks/07_document_ingestion.py) | Naive vs. Docling parsing, `HybridChunker`, DuckDB proof | `ingestor`, `chunker`, `duckdb_store`, `sample_ingest/` |
