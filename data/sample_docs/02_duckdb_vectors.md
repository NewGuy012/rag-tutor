# Vector & Full-Text Search with DuckDB

## 1. Why DuckDB for Local RAG?
When moving beyond a 50-line in-memory Python list (`VECTOR_DB = []`), many tutorials jump straight to heavy client-server vector databases or cloud services. **DuckDB** offers a zero-configuration, embedded SQL database that runs in-process inside Python (`import duckdb`) and stores your entire RAG corpus—text chunks, metadata JSON, vector embeddings, and full-text indexes—inside a single portable `.duckdb` file.

## 2. Storing Fixed-Size Embeddings in DuckDB
DuckDB natively supports fixed-size `FLOAT[N]` array columns. For example, if your embedding model produces 384-dimensional or 768-dimensional vectors, you define your table as:

```sql
CREATE TABLE rag_chunks (
    chunk_id INTEGER PRIMARY KEY,
    doc_source VARCHAR,
    section_title VARCHAR,
    chunk_text VARCHAR,
    embedding FLOAT[128]
);
```

To score chunks against a query vector, DuckDB provides the built-in `array_cosine_similarity(vec1, vec2)` function, which is vectorized and executes in milliseconds across tens of thousands of chunks without leaving SQL:

```sql
SELECT
    chunk_id,
    doc_source,
    chunk_text,
    array_cosine_similarity(embedding, $query_vec::FLOAT[128]) AS vector_score
FROM rag_chunks
ORDER BY vector_score DESC
LIMIT 5;
```

## 3. Troubleshooting Common Vector Pipeline Issues
When building a DuckDB vector pipeline, watch out for two common failure modes—labeled below with **synthetic runbook diagnostic codes** used by this curriculum to test exact-identifier retrieval (these are not built-in DuckDB error strings):
- **Diagnostic `ERR-VEC-768` (Dimension Mismatch, synthetic code)**: Occurs when you index documents using a 768-dimension embedding model (like `bge-base-en-v1.5`) but query the table with a 384-dimension model (like `all-MiniLM-L6-v2`). Always store the embedding model identifier in your table metadata and enforce a single embedding dimension across indexing and retrieval.
- **Diagnostic `ERR-CHUNK-004` (Empty or Zero Vector Norm, synthetic code)**: Occurs when whitespace-only chunks are embedded and produce a zero vector (`[0.0, 0.0, ...]`), causing `array_cosine_similarity` in DuckDB 2.x to return `NaN` because of division by zero. Always strip and filter chunks shorter than 15 characters before indexing.

## 4. DuckDB Full-Text Search (BM25) and the `vss` Extension
In addition to exact `array_cosine_similarity` scans, standalone DuckDB provides two extensions for scaling RAG:
1. **`fts` (Full-Text Search)**: Builds an inverted index over `chunk_text` (`PRAGMA create_fts_index('rag_chunks', 'chunk_id', 'chunk_text')`) and calculates Okapi **BM25** lexical relevance scores using `fts_main_rag_chunks.match_bm25(chunk_id, 'query terms')`. Default BM25 parameters in DuckDB are `k1 = 1.2` (term frequency saturation, curriculum code `BM25-K1-1.2`) and `b = 0.75` (document length normalization). *(Note: For local-first security with zero network extension downloads, RAG Tutor's `DuckDBVectorStore` disables DuckDB extension auto-loading and runs the same Okapi BM25 math in pure Python over DuckDB rows.)*
2. **`vss` (Vector Similarity Search)**: Adds Hierarchical Navigable Small World (**HNSW**) approximate nearest-neighbor indexes on `FLOAT[N]` columns for sub-millisecond retrieval on large tables. HNSW indexes are in-memory by default; disk-backed `.duckdb` files require `SET hnsw_enable_experimental_persistence = true`, and because WAL recovery for custom extension indexes is still incomplete, persistent HNSW indexes should be treated as rebuildable caches backed by source data.
