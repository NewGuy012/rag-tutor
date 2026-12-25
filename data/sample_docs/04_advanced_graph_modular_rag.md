# Advanced Graph, Hybrid, and Modular RAG Architectures

## 1. Stage 1: Parallel Retrieval Techniques
Modern production **Modular RAG** systems go beyond a single dense vector index by querying multiple specialized retrieval engines in parallel:

- **Dense + Sparse Search**: Dense retrieval uses continuous vector embeddings (such as `Qwen3-Embedding`, `BGE-M3`, `Nomic-Embed-v2`, or OpenAI `text-embedding-3`) to capture broad semantic meaning, paraphrases, and synonyms. Sparse retrieval uses lexical algorithms such as **Okapi BM25** or learned sparse models like **SPLADE** to match exact words, acronyms, part numbers, and synthetic diagnostic codes (e.g., `ERR-VEC-768` or `CONVEX-ALPHA-70`).
- **Vector + Knowledge Graph Search (`Local Entity-Triple KG-RAG`)**: Combines unstructured chunk similarity with structured **Knowledge Graph** traversal. While the vector engine pulls narrative text passages, the graph engine follows typed entity-relationship triples such as `(GraphRAG, traverses, Knowledge Graph)` or `(Cross-Encoder, refines, Top-50 Candidates)` across 1 to 2 hops to surface multi-entity facts scattered across separate documents (see Section 5 for the full **GraphRAG Spectrum**).
- **Vector + SQL / Metadata Filtering**: Uses structured database predicates (filtering by `department`, `author`, `updated_year`, or access-control tier) before or alongside vector similarity search. In **DuckDB**, a SQL `WHERE` clause narrows `rag_chunks` to authorized or recent records while executing `array_cosine_similarity` in a single query.

## 2. Stage 2: Score Fusion Techniques (RRF vs. Convex Combination vs. DBSF)
Because lexical BM25 scores (unbounded positive floats like `4.85`), cosine similarities (bounded in `[-1.0, 1.0]`), and graph hop scores operate on incompatible mathematical scales, you must blend candidate lists carefully:

- **Reciprocal Rank Fusion (`RRF-K60`)**: The scale-invariant merging default. Canonical Cormack et al. (2009) RRF is unweighted (`sum(1 / (k + rank))`), while **Weighted RRF** introduces weight `alpha` per retriever. A chunk ranking near the top of both dense and sparse lists rises regardless of score distribution skew.
- **Weighted Linear Combination (Convex Combination `CONVEX-ALPHA-70`)**: Normalizes each retriever's scores onto a shared `[0.0, 1.0]` interval via **Min-Max normalization** and computes a convex sum controlled by weight `alpha`:
  `Convex_Score = alpha * norm_vector + (1 - alpha) * norm_bm25`
  For example, setting `alpha = 0.7` yields 70% Vector Score + 30% Keyword Score. Note the distinction between normalization methods: **Min-Max** maps onto `[0.0, 1.0]`, **Z-score standardization** (`(s - mean) / std`) yields unbounded zero-mean unit-variance scores (not `[0, 1]`), and **DBSF (Distribution-Based Score Fusion)** maps `mean ± 3 * std` onto `[0.0, 1.0]` to resist extreme score outliers.

## 3. Stage 3: Pre- and Post-Retrieval Refinement
Modular RAG pipelines wrap parallel retrieval and score fusion with intelligent query shaping and precision filtering:

- **Query Expansion (`Multi-Query` and `HyDE`)**: Before running hybrid search, an LLM rewrites an ambiguous user prompt into 3 or 4 distinct query variations (**Multi-Query Expansion**) to catch different phrasings, or generates a plausible hypothetical answer passage (**HyDE — Hypothetical Document Embeddings**). Embedding the hypothetical answer aligns query vectors directly with answer-style document chunks instead of short question phrasing.
- **Cross-Encoder Reranking (`Top-50 -> Top-5`)**: After fusion merges the top candidate pool (for example, the top 15 to 50 chunks), a Cross-Encoder or listwise reranker model (such as `BAAI/bge-reranker-v2-m3`, `Qwen3-Reranker`, `Jina Reranker v3`, `mxbai-rerank-v2`, or **Cohere Rerank 3.5+**) reads the user's question alongside every candidate chunk with full token-level cross-attention, discarding false positives and keeping only the top 3 to 5 passages for the LLM.

## 4. Contextual Retrieval, Parent-Child ("Small-to-Big") & Late Chunking
Standard fixed-size chunking embeds each passage in isolation, stripping away which document or section it came from and leaving pronouns or bare KPI numbers unanchored:

- **Contextual Retrieval** (Anthropic, 2024): Prepends a concise document/section context header to every chunk *before* both dense embedding and BM25 indexing (generated offline by an LLM or deterministic document/section metadata). Even short orphan snippets keep their subject, metric scope, and doc source retrievable.
- **Parent-Child ("Small-to-Big") Retrieval**: Indexes small, laser-focused **child chunks** (~180–250 chars) so retrieval scores stay sharp without topic dilution, then expands each winning child back to its complete **parent Markdown section** before sending context to the LLM.
- **Late Chunking** (Günther et al., 2024): Feeds an entire long document through a long-context embedding transformer *first* so every token attends across the full document, and pools token embeddings into chunk vectors *afterward*—preserving cross-sentence references without per-chunk LLM preprocessing cost.

## 5. The GraphRAG Spectrum: Local KG vs. Community GraphRAG vs. LightRAG & HippoRAG
Not all "GraphRAG" designs solve the same query class or carry the same indexing budget:

- **Local Entity-Triple KG-RAG** (implemented in `KnowledgeGraphStore` Local mode): Runs 1–2 hop BFS from matched query entities over grounded `(subject, predicate, object)` triples. Ideal for targeted multi-hop entity questions at minimal indexing cost.
- **Microsoft GraphRAG** (Edge et al., 2024): Uses an LLM to extract entities, relationships, and hierarchical **Leiden communities**, pre-computing **community summaries** for corpus-wide *global sensemaking* queries (e.g., *"What are the overarching themes across all documents?"*) at high LLM indexing cost.
- **LightRAG** (Guo et al., 2024): Pairs dual-level retrieval (low-level entity keys + high-level thematic keys) with incremental graph updates to cut indexing cost dramatically compared to full hierarchical summarization.
- **HippoRAG** (Gutiérrez et al., 2024): Inspired by hippocampal episodic indexing, runs **Personalized PageRank (PPR)** over a lightweight open-IE knowledge graph to link disparate multi-hop facts cheaply without community summary pre-computation.

## 6. Production Vector Databases & Tuning Guidelines
When scaling beyond embedded **DuckDB** (`FLOAT[N]` cosine + Python/FTS BM25, with experimental `vss` persistence caveats), several vector databases and search engines support hybrid retrieval natively:

- **Qdrant**: Named dense + sparse (`SPLADE` / `BM25`) vectors, multi-vector late interaction (ColBERT/ColPali), payload filtering, and native **RRF** and **DBSF** fusion via its `Prefetch` API.
- **Weaviate**: v4 gRPC client combining HNSW dense vectors with BM25F inverted indexes, supporting `rankedFusion` (RRF) and `relativeScoreFusion` (Min-Max Convex).
- **Pinecone**: Serverless architecture with integrated inference, dedicated sparse indexes, metadata filtering, and managed rerankers.
- **Elasticsearch / OpenSearch**: Mature Lucene BM25 inverted indexes paired with dense `knn` vector search and native `rrf` / linear search pipelines.
- **PostgreSQL (`pgvector` + `pg_search`)**: Keeps relational ACLs, transactions, HNSW vectors, and Tantivy-backed BM25 in a single Postgres database.
- **LanceDB**: Embedded serverless columnar lakehouse format supporting multimodal vectors, full-text search, and hybrid reranking locally or on object storage.

To tune the keyword-versus-vector weight `alpha`, evaluate queries containing exact identifiers (`alpha = 0.25` to `0.40`), balanced conceptual and technical questions (`alpha = 0.50` to `0.70`), and broad paraphrased questions (`alpha = 0.75` to `0.90`), always pairing broad Stage-1 recall with a Stage-2 Cross-Encoder reranker.
