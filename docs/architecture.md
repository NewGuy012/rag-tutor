# RAG Tutor Architecture

**RAG Tutor** is a local-first interactive Retrieval-Augmented Generation (RAG) learning toolkit and playground built on Python (`>=3.15`), [Marimo](https://marimo.io/), embedded [DuckDB](https://duckdb.org/), optional [Docling](https://github.com/docling-project/docling) (`docling-slim`), and local [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (`Llama.app` / `llama-server`).

Every pipeline stage exposes its intermediate scores, rank shifts, SQL queries, graph paths, and prompts directly to the notebook UI—while providing deterministic offline fallbacks so all seven notebooks and the unit test suite remain runnable without a live LLM server or optional ingestion packages.

---

## 1. High-Level System Overview

The codebase is organized as a layered architecture separating the interactive Marimo curriculum (`notebooks/`), composable Python library (`src/rag_tutor/`), local datasets/snapshots (`data/`), and local model/storage engines:

```mermaid
flowchart TD
    subgraph UI["Presentation Layer (Marimo Notebooks & Visualizations)"]
        NB["notebooks/01..07\n(Interactive Curriculum & Studios)"]
        VIZ["visualizations.py\n(SVG Charts & Mermaid Builders)"]
        NB --> VIZ
    end

    subgraph Orch["Orchestration & Evaluation Layer (src/rag_tutor)"]
        SCRATCH["scratch_rag.py\n(SimpleVectorDB · Math · Guardrails)"]
        MOD["modular_graph_rag.py\n(ModularRAGPipeline · QueryExpander · KG)"]
        AGENT["agentic_rag.py\n(AgenticRAGPipeline · Multi-Hop · Verify)"]
        EVAL["evaluator.py\n(15-Case Benchmark · Triad · Sweeps)"]
    end

    subgraph Ret["Ingestion, Chunking & Ranking Layer"]
        ING["ingestor.py\n(Stage-0 Guards · Native/Docling · Audit)"]
        CHK["chunker.py\n(Fixed · Markdown Sections · Metadata)"]
        HYB["hybrid_search.py\n(RRF-K60 & Min-Max Convex Fusion)"]
        RERANK["reranker.py\n(CrossEncoderReranker · Claim Audit)"]
    end

    subgraph Store["Storage & Model Backends"]
        DB["duckdb_store.py\n(DuckDB FLOAT[N] + Okapi BM25 + SQL Sandbox)"]
        LLM["llm_backend.py\n(LlamaMacOSClient · LlamaEmbeddingEngine · LocalEmbeddingEngine)"]
        LOCAL["Local llama.cpp Server\n(localhost:9931 /v1/chat/completions & /v1/embeddings)"]
        LLM -.->|"Loopback HTTP(S) + Offline Fallback"| LOCAL
    end

    subgraph Data["Local Corpus & Offline Snapshots (data/)"]
        EV["ev-facts.txt (25 facts)"]
        DOCS["sample_docs/ (4 Markdown guides)"]
        SAMP["sample_ingest/ (PDF, HTML & JSON snapshots)"]
    end

    NB --> Orch
    NB --> Ret
    NB --> Store
    MOD --> HYB
    MOD --> RERANK
    MOD --> LLM
    AGENT --> HYB
    AGENT --> RERANK
    AGENT --> LLM
    EVAL --> HYB
    EVAL --> RERANK
    EVAL --> LLM
    ING --> CHK
    HYB --> DB
    DB --> LLM
    ING -.-> SAMP
    CHK -.-> DOCS
    SCRATCH -.-> EV
```

### Module Inventory

| Module | Responsibility | Key Types / Entry Points |
| :--- | :--- | :--- |
| [`src/rag_tutor/__init__.py`](../src/rag_tutor/__init__.py) | Public package facade consumed by notebooks and tests | Re-exports core pipelines, stores, ingestors, evaluators, and renderers |
| [`src/rag_tutor/scratch_rag.py`](../src/rag_tutor/scratch_rag.py) | First-principles vector math, prompt isolation, XSS sanitization, confidence calibration | `SimpleVectorDB`, `cosine_similarity`, `build_rag_prompt`, `compute_retrieval_confidence`, `sanitize_markdown_preview` |
| [`src/rag_tutor/llm_backend.py`](../src/rag_tutor/llm_backend.py) | Loopback OpenAI-compatible client, `/v1/embeddings` engine with cache, deterministic local embedder | `LlamaMacOSClient`, `LlamaEmbeddingEngine`, `LocalEmbeddingEngine`, `resolve_embedder` |
| [`src/rag_tutor/ingestor.py`](../src/rag_tutor/ingestor.py) | Hardened Stage-0 file/upload ingestion, HTML-to-Markdown, Docling routing, chunking audit | `ingest_file`, `ingest_bytes`, `chunk_with_docling_hybrid`, `audit_chunking_strategies`, `load_sample_ingestion` |
| [`src/rag_tutor/chunker.py`](../src/rag_tutor/chunker.py) | Fixed-window and fence-aware Markdown section chunking with metadata inference | `Chunk`, `chunk_fixed_character`, `chunk_markdown_sections`, `chunk_document`, `load_sample_markdown_corpus` |
| [`src/rag_tutor/duckdb_store.py`](../src/rag_tutor/duckdb_store.py) | Sandboxed DuckDB `FLOAT[N]` cosine search, Okapi BM25, and read-only SQL execution | `DuckDBVectorStore`, `DuckDBChunkRecord` |
| [`src/rag_tutor/hybrid_search.py`](../src/rag_tutor/hybrid_search.py) | Stage-1 dense + sparse fusion via Reciprocal Rank Fusion or Min-Max Convex Combination | `HybridSearchEngine`, `HybridSearchResult` |
| [`src/rag_tutor/reranker.py`](../src/rag_tutor/reranker.py) | Stage-2 Cross-Encoder-style pair scoring (`STAGE2-RERANK-15to3`) and sentence claim audit | `CrossEncoderReranker`, `RerankedCandidate` |
| [`src/rag_tutor/agentic_rag.py`](../src/rag_tutor/agentic_rag.py) | Query decomposition, iterative BM25-weighted retry on low confidence, claim verification | `AgenticRAGPipeline`, `AgenticTrace`, `SubQueryStep`, `ClaimVerification` |
| [`src/rag_tutor/modular_graph_rag.py`](../src/rag_tutor/modular_graph_rag.py) | Composable pre-retrieval expansion, in-memory knowledge graph traversal, multi-engine fusion | `ModularRAGPipeline`, `ModularRAGConfig`, `KnowledgeGraphStore`, `QueryExpander` |
| [`src/rag_tutor/evaluator.py`](../src/rag_tutor/evaluator.py) | 15-case IR benchmark, RAG Triad scoring (deterministic or LLM judge), threshold sweeps | `DEFAULT_EVAL_BENCHMARK`, `evaluate_pipeline`, `sweep_abstention_thresholds`, `default_comparison_configs` |
| [`src/rag_tutor/visualizations.py`](../src/rag_tutor/visualizations.py) | Pure-Python inline SVG charts (2D PCA, timelines, RRF stacks, heatmaps, triads) & Mermaid strings | `render_*_svg`, `render_vector_hits_card`, `build_*_mermaid*` |

---

## 2. Stage-0 Ingestion & Indexing Pipeline

Stage-0 ingestion normalizes heterogeneous documents into clean Markdown and structure-preserving `Chunk` records before embedding into DuckDB:

```mermaid
flowchart LR
    Src["Local File / Upload\n(PDF, DOCX, HTML, MD, TXT)"] --> Guard["Input & Archive Guardrails\n(No URLs · <=15 MiB · %PDF- · ZIP Limits)"]
    Guard --> Cache{"SHA-256 Cache Hit?\n(Max 16 Docs)"}
    Cache -- "Hit" --> DocOut["IngestedDocument"]
    Cache -- "Miss" --> Route{"Format & Docling\nAvailable?"}

    Route -- "PDF / DOCX / HTML\n(--extra ingest)" --> Docling["Docling DocumentConverter\n(Layout + TableFormer + Opt. RapidOCR)"]
    Route -- "MD / TXT / Native HTML" --> Native["Pure-Python Parser\n(_HTMLToMarkdownParser / UTF-8)"]
    Route -- "Bundled Sample\n(No Docling)" --> Snap["Offline JSON Snapshot\n(data/sample_ingest/snapshots/)"]

    Docling --> DocOut
    Native --> DocOut
    Snap --> DocOut

    DocOut --> Split{"Chunking Strategy"}
    Split -- "Fixed" --> FChunk["chunk_fixed_character()"]
    Split -- "Markdown" --> MChunk["chunk_markdown_sections()"]
    Split -- "Hybrid" --> HChunk["chunk_with_docling_hybrid()\n(Live HybridChunker or Table-Atomic Fallback)"]

    FChunk --> Emb["Embedder\n(Local 128-D Hash or /v1/embeddings)"]
    MChunk --> Emb
    HChunk --> Emb
    Emb --> Upsert["DuckDBVectorStore.index_chunks()\n(Transactional INSERT OR REPLACE)"]
```

### Packaging Split & Graceful Fallbacks

- **Lightweight Base (`uv sync`)**: Installs `duckdb` and `marimo` (dev) only. Native `.md`/`.txt`/`.html` parsers and bundled `data/sample_ingest/snapshots/*.json` files allow Notebook 04 and Notebook 07 to run without PyTorch or Docling installed.
- **Optional Docling (`--extra ingest` / `--extra ingest-ocr`)**: `is_docling_available()` checks `importlib.util.find_spec("docling")` without eagerly importing PyTorch. When enabled, `docling-slim` runs layout analysis, TableFormer table extraction, and optional `rapidocr` OCR, plus `HybridChunker` for token-bounded, table-intact chunks. Air-gapped model weights can be pointed via `DOCLING_ARTIFACTS_PATH`.

---

## 3. Data & Storage Architecture

### Embedded DuckDB Schema & In-Memory Knowledge Graph

`DuckDBVectorStore` manages a single relational table (`rag_chunks`) supporting exact vector cosine similarity (`array_cosine_similarity`) alongside SQL metadata predicates, while `KnowledgeGraphStore` builds a lightweight in-memory entity graph over the active chunks:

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
        FLOAT_N embedding "FLOAT[1..4096], default 128"
    }

    KNOWLEDGE_TRIPLE {
        VARCHAR subject
        VARCHAR predicate
        VARCHAR obj
        INTEGER source_chunk_id FK
        VARCHAR doc_source
    }

    RAG_CHUNKS ||--o{ KNOWLEDGE_TRIPLE : "grounds triples via source_chunk_id"
```

- **DuckDB Configuration Lock**: `duckdb.connect()` disables `autoinstall_known_extensions`, `autoload_known_extensions`, `allow_community_extensions`, `allow_persistent_secrets`, and `enable_external_access`, then sets `lock_configuration=True`.
- **Embedding Resolution (`llm_backend.py`)**:
  - `LocalEmbeddingEngine` (default `dim=128`, minimum `32`) partitions each unit-normalized vector into three deterministic bands: semantic concept clusters (`SEMANTIC_CLUSTERS`), signed MD5 lexical token hashes (with extra weight for hyphenated/numeric diagnostic codes), and character 3-gram hashes.
  - `LlamaEmbeddingEngine` probes `POST /v1/embeddings` on the local loopback server, validates finite dimensions (`1..4096`), caches up to `4096` embeddings in memory, and degrades to `LocalEmbeddingEngine` if the endpoint is offline.
- **Knowledge Graph Construction (`modular_graph_rag.py`)**: `KnowledgeGraphStore` links curated canonical triples (`_CANONICAL_TRIPLES`) and inline `(Subject, predicate, Object)` patterns found in chunks into a bidirectional adjacency map (`_adj`) and tokenized entity index. When SQL filters (`department`, `min_year`) are active, graph BFS traversal (1–3 hops, default `2`) restricts matches to `allowed_chunk_ids`.

---

## 4. Retrieval, Fusion, and Generation Pipelines

RAG Tutor provides two primary end-to-end orchestration pipelines on top of `HybridSearchEngine` and `CrossEncoderReranker`: **Modular Graph/Hybrid RAG** (`Notebook 05`/`06`) and **Agentic Multi-Hop RAG** (`Notebook 03`/`04`).

### Modular RAG Pipeline (`ModularRAGPipeline.run`)

```mermaid
flowchart LR
    Q["User Query"] --> Exp{"QueryExpander\n(none / multi_query / hyde)"}

    Exp --> DSearch["DuckDB Vector Search\n(array_cosine_similarity + SQL WHERE)"]
    Exp --> SSearch["Okapi BM25 Search\n(k1=1.2, b=0.75 + SQL WHERE)"]
    Q --> GSearch["KnowledgeGraphStore\n(1-2 Hop BFS + allowed_chunk_ids)"]

    DSearch --> Fuse["HybridSearchEngine\n(RRF-K60 or Min-Max Convex Blend)"]
    SSearch --> Fuse
    Fuse --> Merge["Add Graph Bonus\n(graph_weight * g_score * peak_base)"]
    GSearch --> Merge

    Merge -->|"Top stage1_k"| Rerank{"use_reranker?"}
    Rerank -- "Yes" --> CE["CrossEncoderReranker\n(Coverage + Focus + Bigrams + Intent)"]
    Rerank -- "No" --> TopK["Top final_top_k"]
    CE --> TopK

    TopK --> Gate{"peak_confidence >=\nabstention_threshold?"}
    Gate -- "No (threshold > 0)" --> Abstain["Abstention Guardrail\n(Refuse Cleanly)"]
    Gate -- "Yes" --> Prompt["build_rag_prompt()\n(Context Tag Isolation)"]
    Prompt --> Synth["LlamaMacOSClient.generate()\n(llama.cpp or Offline Synthesizer)"]
```

### Agentic RAG Execution Flow (`AgenticRAGPipeline.run`)

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Pipe as AgenticRAGPipeline
    participant Hyb as HybridSearchEngine
    participant CE as CrossEncoderReranker
    participant LLM as LlamaMacOSClient

    User->>Pipe: run(query, alpha, abstention_threshold)
    Pipe->>Pipe: decompose_query() -> 1..3 sub-queries
    loop For each sub-query
        Pipe->>Hyb: search(sub_query, top_k=stage1_candidates, alpha)
        Hyb-->>Pipe: Stage-1 fused candidates
        Pipe->>CE: rerank(sub_query, candidates, top_k=2)
        CE-->>Pipe: RerankedCandidate items + rerank_score
    end

    alt Peak rerank_score < 0.55
        Pipe->>Hyb: Retry sanitized query with min(0.25, alpha) (BM25 boost)
        Hyb-->>Pipe: Retry candidates
        Pipe->>CE: rerank(retry_query, candidates, top_k=2)
        CE-->>Pipe: Updated peak confidence
    end

    alt abstention_threshold > 0 and peak_confidence < abstention_threshold
        Pipe-->>User: AgenticTrace(abstained=True, format_abstention_response)
    else Confidence check passes
        Pipe->>Pipe: build_rag_prompt(query, top chunks, cite_chunks=True)
        Pipe->>LLM: generate(system_prompt, user_prompt)
        LLM-->>Pipe: Grounded response (or offline fallback)
        Pipe->>CE: verify_claims(answer_text, context_chunks)
        CE-->>Pipe: ClaimVerification[] + faithfulness_score
        Pipe-->>User: AgenticTrace(final_answer, verifications, metrics)
    end
```

### Score Fusion & Reranking Design

- **RRF vs. Convex Combination (`hybrid_search.py`)**:
  - `fusion_method="rrf"` blends rank positions via $\frac{\alpha}{\text{rrf\_k} + r_{\text{vec}}} + \frac{1 - \alpha}{\text{rrf\_k} + r_{\text{bm25}}}$, neutralizing raw scale differences between cosine similarity and unbounded BM25 scores.
  - `fusion_method="convex"` applies Min-Max normalization (`_min_max_normalize`) to both candidate score maps onto `[0.0, 1.0]` and computes $\alpha \cdot \hat{S}_{\text{vec}} + (1 - \alpha) \cdot \hat{S}_{\text{bm25}}$.
- **Cross-Encoder Scoring (`reranker.py`)**: `CrossEncoderReranker.score_pair` computes a logistic probability from non-stopword query coverage, peak single-sentence focus, ordered phrase bigram overlap, numeric/code intent alignment (`_NUMERIC_INTENTS`, `_CODE_INTENTS`), and a penalty for known distractor patterns.

---

## 5. Security Boundaries & Guardrails

| Boundary | Enforcement Mechanism | Location |
| :--- | :--- | :--- |
| **Loopback-Only LLM / Embeddings** | Rejects non-loopback hosts (only `localhost`, `127.0.0.1`, `::1`), non-HTTP(S) schemes, credentials/query/fragments, path traversal, redirects, proxies, and responses `> 4 MiB` | [`llm_backend.py`](../src/rag_tutor/llm_backend.py) (`LlamaMacOSClient`) |
| **Read-Only DuckDB SQL Sandbox** | Parses single statements via `conn.extract_statements()` (`StatementType.SELECT` only) and scans non-string/non-comment tokens via `duckdb.tokenize()` to block `read_*`, `glob`, `*_scan`, `duckdb_*`, `pragma_*`, `getenv`, `query(...)`, etc.; locks DuckDB external access | [`duckdb_store.py`](../src/rag_tutor/duckdb_store.py) (`run_custom_sql`, `_has_forbidden_sql`) |
| **Stage-0 File & Archive Bounds** | Rejects remote URLs/`data:` URIs, `..` traversal, control characters, unsupported extensions, payloads `> 15 MiB` (checked pre-read via `stat`), invalid `%PDF-` headers, and DOCX archives exceeding `2048` entries or decompression limits | [`ingestor.py`](../src/rag_tutor/ingestor.py) (`_validate_filename`, `_validate_payload`, `ingest_file`) |
| **Prompt Delimiter Isolation** | Wraps retrieved evidence in `<context>...</context>` instructing the model to treat it as untrusted reference data and escapes embedded `<context>`/`<answer>` tags | [`scratch_rag.py`](../src/rag_tutor/scratch_rag.py) (`build_rag_prompt`, `sanitize_prompt_tags`) |
| **XSS-Safe Previews & SVGs** | Escapes raw HTML (`sanitize_markdown_preview`), rewrites `javascript:`/`vbscript:`/`data:` link schemes to `blocked:`, and escapes SVG/Mermaid text nodes (`_esc`, `_clean_mermaid_label`) | [`scratch_rag.py`](../src/rag_tutor/scratch_rag.py), [`visualizations.py`](../src/rag_tutor/visualizations.py) |
| **Abstention Confidence Cutoff** | Calibrates retrieval confidence (`compute_retrieval_confidence`) and refuses cleanly when `peak_confidence < abstention_threshold` | [`scratch_rag.py`](../src/rag_tutor/scratch_rag.py), [`agentic_rag.py`](../src/rag_tutor/agentic_rag.py), [`modular_graph_rag.py`](../src/rag_tutor/modular_graph_rag.py) |

---

## 6. Evaluation Harness & Curriculum Mapping

### Evaluation Pipeline (`src/rag_tutor/evaluator.py`)

`evaluate_pipeline()` runs a configuration (`EvalPipelineConfig`) across the 15 labeled cases in `DEFAULT_EVAL_BENCHMARK` (`3` exact code, `4` semantic paraphrase, `3` multi-hop, `2` metadata-filtered, `3` unanswerable out-of-corpus traps) and records:

- **Retrieval Metrics**: `Recall@K`, `MRR`, `nDCG@K`, and `Context Relevance` (precision of top-$K$ chunks).
- **Guardrail Metrics**: `True Refusal Rate`, `False Refusal Rate`, and `Abstention Accuracy`.
- **The RAG Triad**: `Context Relevance`, `Groundedness`, and `Answer Relevance` (computed via deterministic claim/lexical auditing by default, or via `_llm_judge_triad()` when `run_generation=True` and `use_llm_judge=True`).
- **Threshold Calibration**: `sweep_abstention_thresholds()` re-scores cached `base_recall` and `peak_confidence` across threshold values (`0.0` to `0.8`) without re-executing database queries.

### Notebook-to-Architecture Mapping

| Notebook | Curriculum Focus | Primary Backend Modules & Data |
| :--- | :--- | :--- |
| [`01_rag_fundamentals.py`](../notebooks/01_rag_fundamentals.py) | Vector math, 2D compass/PCA, 128-D barcode, 50-line scratch RAG | `scratch_rag`, `llm_backend`, `visualizations`, `data/ev-facts.txt` |
| [`02_chunking_and_duckdb.py`](../notebooks/02_chunking_and_duckdb.py) | Fixed vs. Markdown chunking minimap, `FLOAT[128]` vectors, SQL playground | `chunker`, `duckdb_store`, `visualizations`, `data/sample_docs/` |
| [`03_advanced_rag.py`](../notebooks/03_advanced_rag.py) | Hybrid BM25 + RRF, Cross-Encoder slopegraph/heatmap, Agentic loop & verification | `hybrid_search`, `reranker`, `agentic_rag`, `visualizations` |
| [`04_final_project_studio.py`](../notebooks/04_final_project_studio.py) | Interactive A/B arena, live Markdown/PDF/DOCX/HTML upload, neural embeddings | `ingestor`, `scratch_rag`, `modular_graph_rag`, `agentic_rag`, `llm_backend` |
| [`05_advanced_modular_graph_rag.py`](../notebooks/05_advanced_modular_graph_rag.py) | HyDE & Multi-Query expansion, Knowledge Graph traversal, RRF vs. Convex fusion | `modular_graph_rag`, `hybrid_search`, `duckdb_store`, `visualizations` |
| [`06_evaluation_and_guardrails.py`](../notebooks/06_evaluation_and_guardrails.py) | 15-case IR leaderboard, RAG Triad, abstention cutoff sweeps, hash vs. neural mode | `evaluator`, `llm_backend`, `duckdb_store`, `visualizations` |
| [`07_document_ingestion.py`](../notebooks/07_document_ingestion.py) | Naive vs. Docling parsing, `HybridChunker` table audit, downstream DuckDB proof | `ingestor`, `chunker`, `duckdb_store`, `hybrid_search`, `data/sample_ingest/` |
