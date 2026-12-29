# 🦉 The Complete Beginner-to-Production RAG Reference Guide

A friendly, step-by-step reference manual for **Retrieval-Augmented Generation (RAG)**—designed to accompany the interactive **RAG Tutor** Marimo notebooks.

---

## Table of Contents
1. [The Core Idea: Why Do We Need RAG?](#1-the-core-idea-why-do-we-need-rag)
2. [How Basic RAG Works (In 50 Lines of Python)](#2-how-basic-rag-works-in-50-lines-of-python)
3. [Intuition Behind Vector Embeddings & Cosine Similarity](#3-intuition-behind-vector-embeddings--cosine-similarity)
4. [Document Chunking Strategies & Rules of Thumb](#4-document-chunking-strategies--rules-of-thumb)
5. [Persistent Vector & Full-Text Storage with DuckDB](#5-persistent-vector--full-text-storage-with-duckdb)
6. [Common Improvements for Production RAG](#6-common-improvements-for-production-rag)
   - [6.1 Hybrid Search (BM25 + Vector + Reciprocal Rank Fusion)](#61-hybrid-search-bm25--vector--reciprocal-rank-fusion)
   - [6.2 Cross-Encoder Reranking](#62-cross-encoder-reranking)
   - [6.3 Agentic RAG Workflows](#63-agentic-rag-workflows)
7. [Running Local Models on macOS with `Llama.app`](#7-running-local-models-on-macos-with-llamaapp)
8. [Evaluating Your RAG System (The RAG Triad & Abstention Guardrails)](#8-evaluating-your-rag-system-the-rag-triad--abstention-guardrails)
9. [Advanced Graph, Hybrid & Modular RAG Architectures](#9-advanced-graph-hybrid--modular-rag-architectures)
   - [9.1 Stage 1: Parallel Retrieval Techniques](#91-stage-1-parallel-retrieval-techniques)
   - [9.2 Stage 2: Score Fusion Techniques (RRF vs. Convex Combination vs. DBSF)](#92-stage-2-score-fusion-techniques-rrf-vs-convex-combination-vs-dbsf)
   - [9.3 Stage 3: Pre- & Post-Retrieval Refinement (Query Expansion & Reranking)](#93-stage-3-pre--post-retrieval-refinement-query-expansion--reranking)
   - [9.4 Contextual Retrieval, Parent-Child ("Small-to-Big") & Late Chunking](#94-contextual-retrieval-parent-child-small-to-big--late-chunking)
   - [9.5 The GraphRAG Spectrum: Local KG vs. Community GraphRAG vs. LightRAG & HippoRAG](#95-the-graphrag-spectrum-local-kg-vs-community-graphrag-vs-lightrag--hipporag)
   - [9.6 Hybrid Vector Database Ecosystem & Weight Tuning](#96-hybrid-vector-database-ecosystem--weight-tuning)
10. [Stage-0 Document Ingestion & Layout-Aware Parsing with Docling](#10-stage-0-document-ingestion--layout-aware-parsing-with-docling)
11. [Further Reading & References](#11-further-reading--references)

---

## 1. The Core Idea: Why Do We Need RAG?

Think of a Large Language Model (LLM) as a brilliant student taking a **closed-book exam**. It can write clearly and reason well using what it memorized months ago during training (**parametric memory**), but it has three unavoidable blind spots:

1. **Private Data Blindness**: It has never read your private company runbooks, local notes, or proprietary code.
2. **Knowledge Cutoffs**: It cannot know about events, releases, or updates that happened after its training finished.
3. **Hallucinations**: When asked about a specific fact it doesn't know, a closed-book LLM will often guess a fluent, plausible-sounding—but completely fabricated—answer.

### Closed-Book LLM vs. Open-Book RAG

```mermaid
flowchart TD
    subgraph NoRAG["Without RAG (Closed-Book Exam)"]
        Q1["User Question"] --> LLM1["Local LLM (Weights Only)"]
        LLM1 --> H["Risk of Hallucination or Outdated Guess"]
    end

    subgraph WithRAG["With RAG (Open-Book Exam)"]
        Q2["User Question"] --> R["1. Retrieve Trusted Chunks"]
        KB[("Knowledge Base (ev-facts.txt / DuckDB)")] --> R
        R --> P["2. Augment Prompt with Evidence"]
        P --> LLM2["3. Local LLM (Llama.app)"]
        LLM2 --> G["Grounded, Cited Answer"]
    end
```

### The Two Phases of Every RAG System

**Retrieval-Augmented Generation (RAG)** operates in two simple phases:
1. **Phase 1 — Offline Indexing**: Split documents into chunks, compute an embedding vector for each chunk, and store them in a searchable index.
2. **Phase 2 — Online Retrieval & Generation**: Embed the user's question, retrieve the top-$K$ most relevant chunks, inject them into the prompt, and generate a grounded response.

```mermaid
flowchart LR
    subgraph Indexing["Phase 1: Offline Ingestion & Indexing"]
        D["Raw Documents (PDF / DOCX / HTML / MD)"] --> P["Stage-0 Ingest (Optional Docling -> MD)"]
        P --> C["Chunker (Markdown / HybridChunker)"]
        C --> E["Embedding Model (Text to Vector)"]
        E --> DB[("DuckDB Store (FLOAT[128] + BM25)")]
    end

    subgraph Querying["Phase 2: Online Retrieval & Generation"]
        Q["User Question"] --> QE["Embed Question"]
        QE --> R["Retrieve Top-K Chunks"]
        DB --> R
        R --> P["Augment Prompt (System + Context)"]
        P --> LLM["Local LLM (Llama.app :9931)"]
        LLM --> A["Grounded Answer with Citations"]
    end
```

---

## 2. How Basic RAG Works (In 50 Lines of Python)

As demonstrated in Xuan-Son Nguyen's Hugging Face guide ([*Code a simple RAG from scratch*](https://huggingface.co/blog/ngxson/make-your-own-rag)), you don't need a massive framework to understand RAG. A complete in-memory RAG pipeline needs just three functions:

```python
import math


# 1. Pure-Python Cosine Similarity
def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot_product = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot_product / (norm_a * norm_b)


# 2. In-Memory Vector Database: list of (chunk_text, embedding_vector)
VECTOR_DB: list[tuple[str, list[float]]] = []


def add_chunk_to_database(chunk: str, embed_fn) -> None:
    VECTOR_DB.append((chunk, embed_fn(chunk)))


# 3. Retrieve Top-N Most Similar Chunks
def retrieve(query: str, embed_fn, top_n: int = 3) -> list[tuple[str, float]]:
    query_vec = embed_fn(query)
    scores = [(chunk, cosine_similarity(query_vec, vec)) for chunk, vec in VECTOR_DB]
    scores.sort(key=lambda pair: pair[1], reverse=True)
    return scores[:top_n]
```

*(See [`src/rag_tutor/scratch_rag.py`](../src/rag_tutor/scratch_rag.py) and [`notebooks/01_rag_fundamentals.py`](../notebooks/01_rag_fundamentals.py) to interact with this code live!)*

---

## 3. Intuition Behind Vector Embeddings & Cosine Similarity

### What is an Embedding?
An **embedding** is a fixed-length list of floating-point numbers (for example, `128`, `384`, or `768` numbers) produced by an embedding model:

```text
"EVs convert 85% to 90% of battery energy into motion."  ──►  [ 0.41, -0.18,  0.73, ... ]
"How efficient are electric vehicle powertrains?"        ──►  [ 0.39, -0.21,  0.70, ... ]
"DuckDB SQL array syntax"                                ──►  [-0.52,  0.64, -0.11, ... ]
```

Texts with similar meanings activate similar coordinates in this high-dimensional space, even when they don't share the exact same words (*"battery energy into motion"* vs. *"electric vehicle powertrains"*).

### Why Cosine Similarity?
Given two vectors $A$ and $B$, **Cosine Similarity** measures the cosine of the angle $\theta$ between them:

$$\text{cosine\_similarity}(A, B) = \frac{A \cdot B}{\|A\| \cdot \|B\|} = \frac{\sum_{i=1}^{n} A_i B_i}{\sqrt{\sum_{i=1}^{n} A_i^2}\sqrt{\sum_{i=1}^{n} B_i^2}}$$

```text
        Vector B (Related Chunk)
          ↗
         /   Small angle θ ≈ 12°  ──►  cos(θ) ≈ +0.98 (High Match!)
        / ) θ
       +────────────► Vector A (User Query)
       |
       | 90°         Orthogonal θ = 90° ──► cos(θ) = 0.00 (Unrelated)
       ▼
     Vector C (Unrelated Topic)
```

| Score | Angle $\theta$ | Meaning |
| :--- | :--- | :--- |
| **`+1.0`** | $0^\circ$ | Identical direction — highly synonymous or directly related |
| **`0.0`** | $90^\circ$ | Orthogonal — completely unrelated topics |
| **`-1.0`** | $180^\circ$ | Opposite direction |

Because we divide by the vector lengths $\|A\|$ and $\|B\|$, a 1-sentence summary and a 4-sentence paragraph about the same topic still point in nearly the same direction!

> **Production Nuance (Unit-Normalized Vectors)**: Most modern neural embedding models—and RAG Tutor's own embedders—output **L2 unit-normalized vectors** ($\|A\| = \|B\| = 1$). On unit vectors, Cosine Similarity equals the Dot Product ($A \cdot B$) and produces the exact same top-$K$ ranking as Euclidean distance ($\|A - B\|^2 = 2 - 2 A \cdot B$).

---

## 4. Document Chunking Strategies & Rules of Thumb

Real documents aren't 1-line EV facts. Before indexing, you must split documents into **chunks** with a small **sliding overlap** so sentences near boundaries don't lose their context:

```text
Full Document:  [==================== Section 1 & Section 2 Text ====================]

Chunk #1:       [================ Chunk #1 (400 chars) ================]
                                                       |<-- Overlap -->|
Chunk #2:                                              [================ Chunk #2 (400 chars) ================]
```

| Strategy | How It Works | Best For | Pitfalls |
| :--- | :--- | :--- | :--- |
| **Line / Sentence Split** | 1 chunk per line or sentence | FAQs, CSV rows, `ev-facts.txt` | Loses multi-sentence explanations |
| **Fixed-Character Window + Overlap** | Slices every $N$ characters with $M$ characters of sliding overlap | Unstructured plain text, transcripts | Can cut tables or code blocks in half |
| **Markdown / Section-Aware** | Splits on `#`, `##`, `###` headings (ignoring `#` inside code fences) first; subdivides long sections with overlap | Technical docs, wikis, runbooks | Requires structured headings |

> **Beginner Rule of Thumb**: Start with **Markdown Section-Aware chunking**, a max chunk size of **300–500 characters (~75–125 tokens)** for tight educational demos (or **~256–512 tokens / ~1,000–2,000 characters**, or Parent-Child small-to-big windows, for production docs), and a **15%–20% sliding overlap** so context across boundaries is preserved.

---

## 5. Persistent Vector & Full-Text Storage with DuckDB

Instead of running a separate database server, **DuckDB** runs directly inside your Python process (`import duckdb`) and stores chunks, metadata, and fixed-size `FLOAT[N]` vector embeddings in a single file:

```sql
-- 1. Create a table with a fixed-size FLOAT[128] vector column
CREATE TABLE rag_chunks (
    chunk_id INTEGER PRIMARY KEY,
    doc_source VARCHAR,
    section_title VARCHAR,
    chunk_text VARCHAR,
    char_length INTEGER,
    department VARCHAR,
    updated_year INTEGER,
    parent_text VARCHAR DEFAULT '',
    embedding FLOAT[128]
);

-- 2. Compute exact Cosine Similarity directly in SQL
SELECT
    chunk_id,
    doc_source,
    section_title,
    chunk_text,
    array_cosine_similarity(embedding, $query_vec::FLOAT[128]) AS vector_score
FROM rag_chunks
ORDER BY vector_score DESC
LIMIT 5;
```

*(Explore this interactively in [`notebooks/02_chunking_and_duckdb.py`](../notebooks/02_chunking_and_duckdb.py). [`DuckDBVectorStore`](../src/rag_tutor/duckdb_store.py) locks DuckDB security flags at `connect()` time—disabling extension auto-install/autoload, community extensions, persistent secrets, and external access—runs `index_chunks` atomically in a transaction, and uses DuckDB's `extract_statements` and `tokenize` parser to enforce single read-only `SELECT` queries. Because extensions stay locked, Okapi BM25 runs in pure Python over DuckDB rows; standalone DuckDB can load the `fts` extension (`PRAGMA create_fts_index(...)` + `match_bm25`). For large disk-backed HNSW indexes via `vss`, set `hnsw_enable_experimental_persistence = true` and treat persistent HNSW indexes as rebuildable caches since WAL recovery for custom indexes is still incomplete.)*

---

## 6. Common Improvements for Production RAG

When graduating from a prototype to a production RAG system, three architectural upgrades deliver the largest gains in retrieval accuracy and answer reliability:

```mermaid
flowchart TD
    Q["User Query"] --> A{"Agentic Query Planner"}
    A -->|"1..N Sub-Queries"| VEC["Semantic Vector Search (Cosine)"]
    A -->|"1..N Sub-Queries"| BM25["Lexical Keyword Search (Okapi BM25)"]
    VEC --> RRF["Reciprocal Rank Fusion (RRF-K60): Top 15 Candidates"]
    BM25 --> RRF
    RRF --> CE["Stage 2: Cross-Encoder Reranker (Filter to Top 3)"]
    CE --> GEN["LLM Grounded Generation (Llama.app)"]
    GEN --> VER["Agentic Faithfulness Verifier (Audit Claims)"]
```

### 6.1 Hybrid Search (BM25 + Vector + Reciprocal Rank Fusion)
- **The Problem**: Vector embeddings are great at conceptual synonyms (*"EV kinetic energy recovery"* $\leftrightarrow$ *"regenerative braking recovers 70% of kinetic energy"*), but terrible at exact error codes, SKUs, or function names (like `ERR-VEC-768` or `INC-APOLLO-99`).
- **The Solution**: Run **Okapi BM25** (exact keyword frequency + inverse document frequency) alongside **Vector Cosine Similarity**, then merge their ranked lists using **Weighted Reciprocal Rank Fusion (RRF)** (extending canonical Cormack et al. 2009 unweighted RRF $\sum \frac{1}{k + \text{rank}_i}$ with weights $\alpha$ and $1 - \alpha$):

$$\text{RRF\_Score}(d) = \frac{\alpha}{k + \text{rank}_{\text{vector}}(d)} + \frac{1 - \alpha}{k + \text{rank}_{\text{bm25}}(d)}$$

where $k = 60$ (`RRF-K60`) smooths out rank differences and $\alpha \in [0, 1]$ controls the balance between semantic and keyword search.

```mermaid
flowchart LR
    Q["User Query"] --> V["Vector Retriever (Semantic Meaning)"]
    Q --> B["BM25 Retriever (Exact Keywords)"]
    V -->|"Vector Ranks #1, #2, ..."| RRF["Reciprocal Rank Fusion (RRF-K60)"]
    B -->|"BM25 Ranks #1, #2, ..."| RRF
    RRF --> Out["Unified Top Candidates"]
```

### 6.2 Cross-Encoder Reranking
- **The Problem**: Standard embedding models are **Bi-Encoders**—they compress the query and document chunk into separate vectors independently. Noisy "distractor" chunks that share general topic words often rank high without actually answering the question. Stuffing 20–50 noisy chunks into the prompt triggers the **"Lost in the Middle"** effect (Liu et al., 2023) and **"Context Rot"** in modern long-context models, eroding answer reliability and increasing prefill cost/latency.
- **The Solution (Two-Stage Retrieval, curriculum code `STAGE2-RERANK-15to3`)**:
  1. **Stage 1 (Fast Recall)**: Retrieve the top 15–25 candidates in milliseconds using Hybrid Search.
  2. **Stage 2 (High-Precision Rerank)**: Pass each `(query, chunk)` pair together through a **Cross-Encoder Reranker** (e.g., `BAAI/bge-reranker-v2-m3`, `Qwen3-Reranker`, `Jina Reranker v3`, or `llama-server --reranking`) that evaluates token-to-token cross-attention and phrase proximity, keeping only the top 3–5 passages for the LLM prompt. *(Note: RAG Tutor's offline `CrossEncoderReranker` is a deterministic lexical proxy simulating this step with zero model downloads.)*

```mermaid
flowchart LR
    All[("All Chunks in DuckDB")] -->|"Stage 1: Hybrid Search (~5 ms)"| C15["Top 15 Candidates (Broad Recall)"]
    C15 -->|"Stage 2: Cross-Encoder Reranker (~30 ms)"| C3["Top 3 High-Precision Chunks"]
    C3 --> LLM["Focused LLM Prompt"]
```

### 6.3 Agentic RAG Workflows
- **The Problem**: A static `Retrieve -> Generate` pipeline fails when a user asks a multi-part question spanning multiple documents (e.g., *"What causes DuckDB error `ERR-VEC-768` and how does `STAGE2-RERANK-15to3` improve precision?"*).
- **The Solution**: Give an agentic loop control over retrieval:
  1. **Query Decomposition**: Break multi-hop questions into targeted sub-queries.
  2. **Iterative Lookup & Sufficiency Check**: Retrieve evidence for each sub-query and automatically trigger a keyword-boosted retry if confidence is low.
  3. **Response Verification (Self-Reflection)**: Audit each sentence in the generated answer against the retrieved chunks to verify faithfulness before returning it to the user.

```mermaid
sequenceDiagram
    participant U as User
    participant P as Query Planner
    participant R as Hybrid + Reranker
    participant L as Local LLM (Llama.app)
    participant V as Faithfulness Verifier

    U->>P: Complex Multi-Hop Question
    P->>R: Sub-Query #1 + Sub-Query #2
    R-->>P: Ranked Context Chunks
    P->>P: Sufficiency Check (Retry if confidence < 0.55)
    P->>L: Augmented Prompt + Verified Context
    L-->>V: Draft Answer with Citations
    V->>U: Verified Answer + Groundedness Score
```

---

## 7. Running Local Models on macOS with `Llama.app`

**RAG Tutor** connects natively to [**`Llama.app` (`ggml-org/Llama-macOS`)**](https://github.com/ggml-org/Llama-macOS), which runs an OpenAI-compatible `llama.cpp` server on macOS at **`http://localhost:9931/v1`**:

- **Inspect Installed Models**:
  ```bash
  curl http://localhost:9931/v1/models
  ```
- **Fast Non-Thinking RAG Mode vs. Thinking Mode**:
  `src/rag_tutor/llm_backend.py` supports toggling `reasoning_effort="none"` and `chat_template_kwargs={"enable_thinking": False}` so standard RAG queries answer rapidly, while allowing full reasoning when desired.
- **Loopback-Only, Prompt Isolation & Graph Filtering**:
  `LlamaMacOSClient` restricts URLs and API paths to validated loopback hosts without redirects, traversal, or proxy env overrides; `sanitize_prompt_tags` neutralizes embedded `<context>` and `<answer>` tags in both `build_rag_prompt` and the LLM Triad judge to mitigate indirect prompt injection; `LlamaEmbeddingEngine` avoids caching transient fallback vectors; and `ModularRAGPipeline` applies SQL metadata filters to Knowledge Graph triples as well as vector/BM25 chunks.
- **Zero-Friction Offline Fallback**:
  If `Llama.app` is closed or loading weights, `RAG Tutor` automatically falls back to a built-in deterministic context synthesizer so every slider, SQL query, hybrid fusion, and reranking step in the Marimo notebooks continues working without interruption.
- **Optional Neural `/v1/embeddings` Engine (`:9932`)**:
  `LlamaEmbeddingEngine` probes `POST /v1/embeddings` on validated loopback servers, caches vectors in memory, dynamically adjusts `DuckDBVectorStore(embedding_dim=...)`, and seamlessly falls back to `LocalEmbeddingEngine` (`128-D`) when `/v1/embeddings` is unavailable.
  ```bash
  llama-server -hf ggml-org/Qwen3-Embedding-0.6B-GGUF --embedding --host 127.0.0.1 --port 9932
  ```
- **Optional Local Reranker Server (`:9933`, Reference)**:
  `llama.cpp` also supports cross-encoder GGUFs via `POST /v1/rerank` (while this curriculum uses a deterministic offline lexical proxy):
  ```bash
  llama-server -m ./bge-reranker-v2-m3-q8_0.gguf --reranking --host 127.0.0.1 --port 9933
  ```

---

## 8. Evaluating Your RAG System (The RAG Triad & Abstention Guardrails)

When tuning chunk sizes, $\alpha$ weights, or reranker cutoffs in Notebooks 4 and 6, evaluate your pipeline across retrieval ranking metrics, **The RAG Triad**, and **Abstention Accuracy** (implemented in [`src/rag_tutor/evaluator.py`](../src/rag_tutor/evaluator.py) and [`notebooks/06_evaluation_and_guardrails.py`](../notebooks/06_evaluation_and_guardrails.py)):

```mermaid
flowchart TD
    Q["User Question"] <-->|"1. Context Relevance (Did we retrieve the right chunks?)"| C["Retrieved Context Chunks"]
    C <-->|"2. Groundedness / Faithfulness (Are all claims supported by context?)"| A["Generated LLM Answer"]
    A <-->|"3. Answer Relevance (Did we answer the user's question?)"| Q
```

1. **Context Relevance (Precision & Recall)**: Did the retriever bring back the exact chunks needed to answer the question (**Recall@K**, **MRR**, **nDCG@K**), with minimal irrelevant noise?
2. **Groundedness (Faithfulness)**: Is every claim in the LLM's response verifiable from the retrieved chunks alone (zero hallucination)?
3. **Answer Relevance**: Did the final response directly address all parts of the user's original question (including refusing safely when out of corpus)?
4. **Confidence Cutoff & Abstention Guardrail**: Standard Top-$K$ search always returns $K$ chunks—even for unrelated questions. Using `compute_retrieval_confidence(...)` (Cross-Encoder probability when enabled, or normalized vector + content-aware BM25 confidence) against an `abstention_threshold` lets pipelines abstain cleanly instead of forcing the LLM to hallucinate from irrelevant distractors.

---

## 9. Advanced Graph, Hybrid & Modular RAG Architectures

Traditional "Naive RAG" follows a rigid linear chain (`Query -> Single Dense Vector Search -> Top-K Prompt`). **Modular RAG** replaces this single track with composable building blocks spanning **Pre-Retrieval Query Expansion**, **Parallel Retrieval**, **Score Fusion**, and **Post-Retrieval Refinement**—which you can explore interactively in [`notebooks/05_advanced_modular_graph_rag.py`](../notebooks/05_advanced_modular_graph_rag.py) and [`src/rag_tutor/modular_graph_rag.py`](../src/rag_tutor/modular_graph_rag.py).

```mermaid
flowchart LR
    subgraph Pre["Pre-Retrieval"]
        Q["User Query"] --> Exp["Query Expansion (Multi-Query / HyDE)"]
    end

    subgraph Stage1["Stage 1: Parallel Retrieval Engines"]
        Exp --> Dense["Dense Vectors (OpenAI / BGE / DuckDB)"]
        Exp --> Sparse["Sparse Search (BM25 / SPLADE)"]
        Exp --> Graph["Knowledge Graph Traversal (GraphRAG)"]
        Exp --> SQL["SQL / Metadata Filtering"]
    end

    subgraph Stage2["Stage 2: Score Fusion"]
        Dense --> Fuse{"RRF vs. Convex Combination"}
        Sparse --> Fuse
        Graph --> Fuse
        SQL --> Fuse
    end

    subgraph Stage3["Stage 3: Post-Retrieval Refinement"]
        Fuse -->|"Top 15–50 Candidates"| Rerank["Cross-Encoder Reranker (Top 3–5)"]
        Rerank --> LLM["Grounded LLM Synthesis"]
    end
```

### 9.1 Stage 1: Parallel Retrieval Techniques

At search time, a Hybrid / Modular RAG pipeline queries multiple specialized engines simultaneously so one engine covers another's blind spots:

- **Dense + Sparse Search**: The most common production pairing. **Dense retrieval** uses neural embeddings (such as `Qwen3-Embedding`, `BGE-M3`, `Nomic-Embed-v2`, or OpenAI `text-embedding-3`) to match semantic meaning, paraphrases, and synonyms. **Sparse retrieval** uses inverted-index keyword algorithms such as **Okapi BM25** or learned sparse models like **SPLADE** to match exact error codes, acronyms, part numbers, and serial numbers.
- **Vector + Knowledge Graph Search (`Local KG-RAG` & `Global GraphRAG`)**: Pairs unstructured passage similarity with **Knowledge Graph** traversal. In **Local mode**, the graph engine walks typed `(subject, predicate, object)` relationships across 1 to 2 hops from matched query entities; in **Global mode**, it clusters entities into hub-seeded thematic communities and scores their grounded summaries for corpus-wide questions (see Section 9.5).
- **Vector + SQL / Metadata Filtering**: Uses structured database predicates (such as `department`, `author`, `updated_year`, or access tier) to narrow the candidate pool before or alongside vector similarity search:

```sql
-- Vector + SQL Metadata Filtering in DuckDB
SELECT chunk_id, doc_source, section_title, department, updated_year,
       array_cosine_similarity(embedding, $query_vec::FLOAT[128]) AS vector_score
FROM rag_chunks
WHERE department = 'advanced-architecture' AND updated_year >= 2026
ORDER BY vector_score DESC
LIMIT 5;
```

### 9.2 Stage 2: Score Fusion Techniques (RRF vs. Convex Combination vs. DBSF)

Because lexical BM25 scores (unbounded positive floats like `4.85`), dense cosine scores (`[-1.0, 1.0]`), and graph hop weights live on incompatible mathematical scales, candidate lists must be fused carefully:

- **Reciprocal Rank Fusion (`RRF-K60`)**: The scale-invariant industry default. Canonical Cormack et al. (2009) RRF is unweighted ($\sum \frac{1}{k + \text{rank}_i}$), while **Weighted RRF** adds per-retriever weights $\alpha$ and $1 - \alpha$. Documents ranking strongly in both lists rise without requiring score calibration.
- **Weighted Linear Combination (Convex Combination)**: Normalizes each engine's scores onto a shared `[0.0, 1.0]` interval via **Min-Max normalization** and takes a weighted sum controlled by $\alpha \in [0, 1]$:

$$\text{Convex\_Score}(d) = \alpha \cdot \hat{S}_{\text{vector}}(d) + (1 - \alpha) \cdot \hat{S}_{\text{bm25}}(d)$$

For example, $\alpha = 0.7$ computes **70% Vector Score + 30% Keyword Score**.
- **Distribution-Based Score Fusion (`DBSF`)**: Uses mean and standard deviation to map $\mu \pm 3\sigma$ onto `[0.0, 1.0]` (clipping extremes), resisting single-query outliers better than raw Min-Max while preserving score gaps. *(Note: Plain **Z-score standardization**, $\frac{s - \mu}{\sigma}$, yields unbounded zero-mean unit-variance scores—not `[0, 1]`.)*

| Fusion Method | How It Blends | Strengths | Trade-offs |
| :--- | :--- | :--- | :--- |
| **Reciprocal Rank Fusion (`RRF`)** | Sums $\frac{\alpha}{k + r_{\text{vec}}} + \frac{1-\alpha}{k + r_{\text{bm25}}}$ *(canonical: unweighted)* | Immune to raw score outliers; zero calibration needed | Discards score magnitude gaps between Rank #1 and Rank #2 |
| **Convex Combination (Min-Max)** | Min-Max normalize to `[0, 1]`, then linear blend | Preserves sharp confidence spikes (e.g., exact ID match) | Sensitive to extreme outlier scores across queries |
| **DBSF ($\mu \pm 3\sigma$)** | Maps $[\mu - 3\sigma, \mu + 3\sigma]$ onto `[0, 1]`, then blends | Preserves score gaps while clipping extreme outliers | Assumes scores cluster reasonably around $\mu$ |

### 9.3 Stage 3: Pre- & Post-Retrieval Refinement (Query Expansion & Reranking)

- **Query Expansion (`Multi-Query` & `HyDE`)**:
  - **Multi-Query Expansion**: Before searching, an LLM rewrites an ambiguous prompt into 3–4 complementary search variations covering different technical phrasings and merges the resulting candidate pools.
  - **HyDE (Hypothetical Document Embeddings)**: Generates a plausible hypothetical answer passage first and embeds that passage instead of the raw question, bridging the vocabulary gap between short questions and longer answer paragraphs.
- **Cross-Encoder Reranking (`Top-50 -> Top-5`)**: Once parallel retrieval and score fusion surface a broad candidate pool (top 15–50 chunks), a specialized reranking model (such as `BAAI/bge-reranker-v2-m3`, `Qwen3-Reranker`, `Jina Reranker v3`, `mxbai-rerank-v2`, or **Cohere Rerank 3.5+**) evaluates every `(query, chunk)` pair with full cross-attention (or listwise attention), discarding false positives and keeping only the top 3–5 passages for the LLM prompt.

### 9.4 Contextual Retrieval, Parent-Child ("Small-to-Big") & Late Chunking

Standard chunking embeds passages in isolation, dropping document titles, headings, and pronoun antecedents. Three modern techniques close that gap:

```mermaid
flowchart LR
    Doc["Full Document"] --> C1["Contextual Retrieval\n(Prepend Doc/Section Prefix -> Embed + BM25)"]
    Doc --> C2["Parent-Child Small-to-Big\n(Index Small Child -> Synthesize Full Parent)"]
    Doc --> C3["Late Chunking\n(Full-Doc Transformer Pass -> Pool Per Chunk)"]
```

| Technique | How It Preserves Context | Indexing Cost | Best For |
| :--- | :--- | :--- | :--- |
| **Contextual Retrieval** (Anthropic, 2024) | Prepends a short doc/section context header to each chunk *before* dense + BM25 indexing | Medium (LLM prefix once) or Low (deterministic metadata) | Orphan metrics, dates, policy snippets |
| **Parent-Child ("Small-to-Big")** | Matches small child windows (~180–250 chars) for high precision, then sends the full parent section to the LLM | Low (zero LLM calls) | Long technical specs & runbooks |
| **Late Chunking** (Günther et al., 2024) | Encodes full long document first via transformer self-attention, then pools token vectors into chunks | Low–Medium (single long-context encode) | Pronoun-heavy prose & cross-paragraph references |

### 9.5 The GraphRAG Spectrum: Local KG vs. Community GraphRAG vs. LightRAG & HippoRAG

| Architecture | Query Strength | Indexing Cost | Retrieval Mechanism |
| :--- | :--- | :--- | :--- |
| **Local Triple KG-RAG** *(this app, Local)* | Targeted multi-hop entity facts | Low | 1–2 hop BFS over grounded `(s, p, o)` triples |
| **Microsoft GraphRAG** (Edge et al., 2024) | Corpus-wide *global sensemaking* | High (LLM summaries) | Hierarchical Leiden communities + map-reduce summaries |
| **LightRAG** (Guo et al., 2024) | Local + global thematic balance | Low–Medium | Dual-level entity + theme keys, incremental updates |
| **HippoRAG** (Gutiérrez et al., 2024) | Cheap multi-hop associative recall | Low–Medium | Personalized PageRank (PPR) over open-IE KG |

### 9.6 Hybrid Vector Database Ecosystem & Weight Tuning

When graduating from embedded **DuckDB** to production infrastructure, several databases support hybrid search and metadata filtering natively:

| Database | Native Hybrid Engines | Built-In Fusion | Filtering & Reranking |
| :--- | :--- | :--- | :--- |
| **DuckDB** *(this app)* | `FLOAT[N]` cosine + Python BM25 *(standalone: `fts`, experimental `vss` persistence)* | Custom SQL / Python (`RRF` or `Convex`) | Full SQL `WHERE` joins + Python reranker |
| **Qdrant** | Named Dense + Sparse (`SPLADE` / `BM25`) + multi-vector late interaction | Native `RRF` & **`DBSF`** (`Prefetch` API) | HNSW payload filtering + custom/multi-stage rerank |
| **Weaviate** *(v4 gRPC)* | Dense HNSW + Inverted BM25F | `rankedFusion` (`RRF`) & `relativeScoreFusion` | Filterable HNSW + reranker modules |
| **Pinecone** | Serverless + dedicated sparse + integrated inference | Alpha-weighted / managed merge | Metadata filters + managed Pinecone Inference rerankers |
| **Elasticsearch / OpenSearch** | Dense `knn` + Lucene BM25 | Native `rrf` & `linear` search pipelines | Inverted filter cache + Learning-to-Rank / rerank |
| **PostgreSQL (`pgvector` + `pg_search`)** | HNSW vectors + Tantivy BM25 | SQL `RRF` / CTEs | Full relational ACLs & ACID transactions |
| **LanceDB** | Columnar vectors + FTS | Native RRF / linear reranking | Embedded lakehouse & multimodal datasets |

> **Weight-Tuning Rule of Thumb**: Use $\alpha \in [0.25, 0.40]$ when queries frequently cite exact identifiers, codes, or SKUs; $\alpha \in [0.50, 0.70]$ for balanced technical documentation; and $\alpha \in [0.75, 0.90]$ for broad paraphrased conceptual queries—always pairing broad Stage-1 recall (`Top 25–50`) with a Stage-2 Cross-Encoder reranker (`Top 3–5`).

---

## 10. Stage-0 Document Ingestion & Layout-Aware Parsing with Docling

Real-world RAG pipelines rarely start with clean UTF-8 Markdown. Enterprise knowledge bases arrive as multi-column PDFs, DOCX specs, and navigation-heavy HTML exports. **Garbage-in ingestion breaks retrieval before embeddings or rerankers even run**:

- **Interleaved Columns**: Naive linear PDF text extraction merges left- and right-column lines into corrupted sentences.
- **Fractured Tables**: Borderless text dumps lose column-to-value alignment, and narrow fixed-character chunkers slice tables in half.
- **Boilerplate Chrome**: Repeated headers, page footers, `<nav>` menus, and legal footers pollute Chunk #1 and skew BM25 IDF weights.

```mermaid
flowchart LR
    In["Local File / Upload\n(PDF, DOCX, HTML, MD)"] --> Guard["Guardrails\n(No URLs · <=15 MiB · Magic Bytes · Zip Guard)"]
    Guard --> Docling["docling-slim\n(Layout + TableFormer + Opt. OCR)"]
    Docling --> MD["Structured Markdown\n(Headings + GFM Tables)"]
    MD --> Chunk["chunk_markdown_sections()\nor Docling HybridChunker"]
    Chunk --> DB[("DuckDB Store")]
```

| Approach | Layout & Reading Order | Table Integrity | Dependencies |
| :--- | :--- | :--- | :--- |
| **Naive Raw Text Extract** | Scrambles multi-column lines | Flattens/breaks rows | Minimal |
| **Pure-Python Native (`.md`/`.txt`/`.html`)** | Strips `<nav>`/`<footer>` in HTML | Emits GFM tables for HTML | Zero extra deps |
| **Docling (`export_to_markdown`)** | Visual layout model restores reading order | TableFormer extracts clean GFM tables | Optional `--extra ingest` (`docling-slim`) |
| **Docling `HybridChunker`** | Preserves hierarchical heading breadcrumbs | Serializes rows with column bindings intact | Optional `--extra ingest` (`docling-slim`) |

- **Opt-In Packaging**: `rag-tutor` keeps base `uv sync` lightweight (~24 packages). Enable live PDF/DOCX parsing via `uv run --extra ingest marimo edit notebooks/07_document_ingestion.py`, and add `--extra ingest-ocr` only when scanning image-only PDFs (`do_ocr=True`).
- **Local-First Security**: [`src/rag_tutor/ingestor.py`](../src/rag_tutor/ingestor.py) blocks remote URLs and path traversal, checks file sizes before reading, validates PDF `%PDF-` signatures and DOCX ZIP decompression budgets, defaults to `do_ocr=False`, and supports air-gapped weights via `DOCLING_ARTIFACTS_PATH`.

---

## 11. Further Reading & References

1. **Xuan-Son Nguyen (`ngxson`)** — [Code a simple RAG from scratch (Hugging Face Blog)](https://huggingface.co/blog/ngxson/make-your-own-rag)
2. **LaunchDarkly** — [LLM RAG Tutorial: Retrieval-Augmented Generation Explained](https://launchdarkly.com/blog/llm-rag-tutorial/)
3. **Microsoft Azure Architecture Center** — [Design and develop a RAG solution](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/rag/rag-solution-design-and-evaluation-guide)
4. **Gautam Vhavle (DEV Community)** — [Building Production RAG Systems from Zero to Hero](https://dev.to/gautamvhavle/building-production-rag-systems-from-zero-to-hero-2f1i)
5. **ggml-org** — [Llama-macOS (`Llama.app`) Native Local LLM Runner](https://github.com/ggml-org/Llama-macOS)
6. **Docling Project** — [Docling: Document Conversion for GenAI & RAG](https://github.com/docling-project/docling)
7. **Lewis et al. (2020)** — *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (`arXiv:2005.11401`)
8. **Cormack et al. (2009)** — *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods* (SIGIR 2009)
9. **Liu et al. (2023)** — *Lost in the Middle: How Language Models Use Long Contexts* (`arXiv:2307.03172`)
10. **Edge et al. (2024)** — *From Local to Global: A Graph RAG Approach to Query-Focused Summarization* (Microsoft GraphRAG, `arXiv:2404.16130`)
11. **Anthropic (2024)** — [Introducing Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval)
12. **Günther et al. (2024)** — *Late Chunking: Contextual Chunk Embeddings Using Long-Context Embedding Models* (`arXiv:2409.04701`)
13. **Guo et al. (2024)** — *LightRAG: Simple and Fast Retrieval-Augmented Generation* (`arXiv:2410.05779`)
14. **Gutiérrez et al. (2024)** — *HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models* (`arXiv:2405.14831`)
