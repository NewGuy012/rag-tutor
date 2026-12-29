"""DuckDB Embedded Vector & Full-Text Search Store."""

from __future__ import annotations

import dataclasses
import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Self

import duckdb

from .chunker import MIN_CHUNK_CHARS, Chunk
from .llm_backend import get_default_embedder
from .scratch_rag import clamp, embed_texts_batch, resolve_batch_embedder, tokenize

_FORBIDDEN_SQL_RE = re.compile(
    r"^(?:read_\w+|glob|st_read|\w+_scan|duckdb_\w+|pragma_\w+|"
    r"current_setting|getenv|getvariable|which_secret|query_table|"
    r"sniff_\w+|from_substrait)$",
    re.IGNORECASE,
)


def _has_forbidden_sql(sql: str) -> bool:
    """Check non-string, non-comment SQL tokens via DuckDB's own lexer."""
    tokens = duckdb.tokenize(sql)
    cleaned: list[tuple[duckdb.token_type, str]] = []
    for idx, (pos, kind) in enumerate(tokens):
        if kind in (duckdb.token_type.comment, duckdb.token_type.string_const):
            continue
        end = tokens[idx + 1][0] if idx + 1 < len(tokens) else len(sql)
        text = sql[pos:end].strip()
        if (
            kind == duckdb.token_type.identifier
            and len(text) >= 2
            and text[0] == '"'
            and text[-1] == '"'
        ):
            text = text[1:-1].replace('""', '"')
        cleaned.append((kind, text))
    for idx, (kind, text) in enumerate(cleaned):
        if kind not in (duckdb.token_type.identifier, duckdb.token_type.keyword):
            continue
        if _FORBIDDEN_SQL_RE.match(text):
            return True
        if (
            text.lower() == "query"
            and idx + 1 < len(cleaned)
            and cleaned[idx + 1] == (duckdb.token_type.operator, "(")
        ):
            return True
    return False


@dataclass
class DuckDBChunkRecord:
    """A scored chunk record returned from DuckDB."""

    chunk_id: int
    doc_source: str
    section_title: str
    text: str
    score: float
    department: str = "general"
    updated_year: int = 2026
    parent_text: str = ""


class DuckDBVectorStore:
    """Embedded DuckDB vector (`FLOAT[dim]`) store with in-process Python Okapi BM25.

    Extension auto-loading is disabled for local-first security, so BM25 runs in
    pure Python over rows stored in DuckDB (standalone DuckDB can use the `fts` extension).
    """

    def __init__(
        self,
        db_path: str = ":memory:",
        embedding_dim: int = 128,
        embed_fn: Callable[[str], list[float]] | None = None,
        embed_batch_fn: Callable[[Sequence[str]], list[list[float]]] | None = None,
    ) -> None:
        self.db_path = db_path
        self.embedding_dim = int(embedding_dim)
        if not 1 <= self.embedding_dim <= 4096:
            raise ValueError(
                f"Invalid embedding_dim {self.embedding_dim}; must be in 1..4096."
            )
        self.embed_fn = embed_fn or get_default_embedder().embed
        self.embed_batch_fn = (
            embed_batch_fn
            if embed_batch_fn is not None
            else resolve_batch_embedder(self.embed_fn)
        )
        self.conn = duckdb.connect(
            db_path,
            config={
                "autoinstall_known_extensions": False,
                "autoload_known_extensions": False,
                "allow_community_extensions": False,
                "allow_persistent_secrets": False,
                "enable_external_access": False,
                "lock_configuration": True,
            },
        )
        self._bm25_cache: list[tuple[DuckDBChunkRecord, Counter[str], int]] | None = (
            None
        )
        try:
            self._init_schema()
        except Exception:
            self.conn.close()
            raise

    def _init_schema(self) -> None:
        self.conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS rag_chunks (
                chunk_id INTEGER PRIMARY KEY,
                doc_source VARCHAR,
                section_title VARCHAR,
                chunk_text VARCHAR,
                char_length INTEGER,
                department VARCHAR,
                updated_year INTEGER,
                parent_text VARCHAR DEFAULT '',
                embedding FLOAT[{self.embedding_dim}]
            );
            ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS parent_text VARCHAR DEFAULT '';
            """
        )

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def clear(self) -> None:
        """Remove all rows from `rag_chunks`."""
        self.conn.execute("DELETE FROM rag_chunks;")
        self._bm25_cache = None

    def _validate_vec(self, vec: list[float]) -> list[float]:
        if len(vec) != self.embedding_dim:
            raise ValueError(
                f"ERR-VEC-768: Expected {self.embedding_dim}-D embedding, got {len(vec)}-D"
            )
        return vec

    @staticmethod
    def _row_to_record(row: tuple[Any, ...], score: float) -> DuckDBChunkRecord:
        return DuckDBChunkRecord(
            chunk_id=int(row[0]),
            doc_source=str(row[1]),
            section_title=str(row[2]),
            text=str(row[3]),
            score=score,
            department=str(row[4]),
            updated_year=int(row[5]),
            parent_text=str(row[6] or ""),
        )

    def index_chunks(self, chunks: Sequence[Chunk], replace: bool = True) -> int:
        """Embed and atomically insert `Chunk` objects into DuckDB."""
        valid = [
            (ch, cleaned)
            for ch in chunks
            if len(cleaned := ch.text.strip()) >= MIN_CHUNK_CHARS
        ]

        rows: list[tuple[int, str, str, str, int, str, int, str, list[float]]] = []
        if valid:
            vectors = embed_texts_batch(
                [cleaned for _, cleaned in valid], self.embed_fn, self.embed_batch_fn
            )
            for (ch, cleaned), raw_vec in zip(valid, vectors):
                rows.append(
                    (
                        ch.chunk_id,
                        ch.doc_source,
                        ch.section_title,
                        cleaned,
                        len(cleaned),
                        ch.department,
                        int(ch.updated_year),
                        ch.parent_text or "",
                        self._validate_vec(raw_vec),
                    )
                )

        if replace or rows:
            self.conn.execute("BEGIN TRANSACTION;")
            try:
                if replace:
                    self.clear()
                if rows:
                    self.conn.executemany(
                        """
                        INSERT OR REPLACE INTO rag_chunks
                        (chunk_id, doc_source, section_title, chunk_text, char_length,
                         department, updated_year, parent_text, embedding)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        rows,
                    )
                self.conn.execute("COMMIT;")
                self._bm25_cache = None
            except Exception:
                self.conn.execute("ROLLBACK;")
                raise

        return len(rows) if replace else self.count()

    def count(self) -> int:
        """Return total number of indexed chunks in DuckDB."""
        row = self.conn.execute("SELECT COUNT(*) FROM rag_chunks;").fetchone()
        return int(row[0]) if row else 0

    @staticmethod
    def _build_metadata_where(
        department: str | None = None,
        min_year: int | None = None,
    ) -> tuple[str, list[Any]]:
        """Construct a parameterized SQL `WHERE` clause for chunk metadata filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if department and department != "all":
            clauses.append("department = ?")
            params.append(department)
        if min_year is not None:
            clauses.append("updated_year >= ?")
            params.append(int(min_year))
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return where_sql, params

    def list_metadata_values(self) -> dict[str, list[Any]]:
        """Return sorted distinct department and year metadata values."""
        depts = [
            r[0]
            for r in self.conn.execute(
                "SELECT DISTINCT department FROM rag_chunks ORDER BY 1;"
            ).fetchall()
        ]
        years = [
            int(r[0])
            for r in self.conn.execute(
                "SELECT DISTINCT updated_year FROM rag_chunks ORDER BY 1;"
            ).fetchall()
        ]
        return {"departments": depts, "years": years}

    def _get_bm25_cache(self) -> list[tuple[DuckDBChunkRecord, Counter[str], int]]:
        if self._bm25_cache is None:
            rows = self.conn.execute(
                """
                SELECT chunk_id, doc_source, section_title, chunk_text,
                       department, updated_year, parent_text
                FROM rag_chunks
                ORDER BY chunk_id ASC;
                """
            ).fetchall()
            self._bm25_cache = [
                (self._row_to_record(row, 0.0), cnt, sum(cnt.values()))
                for row in rows
                for cnt in (Counter(tokenize(str(row[3]), stem=False)),)
            ]
        return self._bm25_cache

    def get_chunks(self) -> list[Chunk]:
        """Return indexed rows reconstructed as `Chunk` objects (ordered by `chunk_id`)."""
        return [
            Chunk(
                chunk_id=rec.chunk_id,
                doc_source=rec.doc_source,
                section_title=rec.section_title,
                text=rec.text,
                start_char=0,
                end_char=len(rec.text),
                department=rec.department,
                updated_year=rec.updated_year,
                parent_text=rec.parent_text,
            )
            for rec, _, _ in self._get_bm25_cache()
        ]

    def build_filtered_vector_sql(
        self,
        department: str | None = None,
        min_year: int | None = None,
        limit: bool = True,
    ) -> tuple[str, list[Any]]:
        """Build a parameterized DuckDB SQL query with optional metadata `WHERE` filters."""
        where_sql, params = self._build_metadata_where(
            department=department,
            min_year=min_year,
        )
        limit_clause = "\nLIMIT ?;" if limit else ";"
        sql = (
            "SELECT chunk_id, doc_source, section_title, chunk_text,\n"
            "       department, updated_year, parent_text,\n"
            f"       array_cosine_similarity(embedding, ?::FLOAT[{self.embedding_dim}]) AS vector_score\n"
            "FROM rag_chunks\n"
            f"{where_sql}\n"
            "ORDER BY vector_score DESC NULLS LAST"
            f"{limit_clause}"
        )
        return sql, params

    def search_vector(
        self,
        query: str,
        top_k: int | None = 5,
        department: str | None = None,
        min_year: int | None = None,
        query_vec: list[float] | None = None,
    ) -> list[DuckDBChunkRecord]:
        """Run exact cosine similarity search in DuckDB with optional SQL metadata filters."""
        if query_vec is None and not query.strip():
            return []
        vec = self._validate_vec(
            query_vec if query_vec is not None else self.embed_fn(query)
        )
        sql, filter_params = self.build_filtered_vector_sql(
            department=department,
            min_year=min_year,
            limit=top_k is not None,
        )
        exec_params: list[Any] = [vec, *filter_params]
        if top_k is not None:
            exec_params.append(max(1, int(top_k)))
        rows = self.conn.execute(sql, exec_params).fetchall()
        return [
            self._row_to_record(
                r, float(r[7]) if r[7] is not None and math.isfinite(r[7]) else 0.0
            )
            for r in rows
        ]

    def search_bm25(
        self,
        query: str,
        top_k: int | None = 5,
        k1: float = 1.2,
        b: float = 0.75,
        department: str | None = None,
        min_year: int | None = None,
    ) -> list[DuckDBChunkRecord]:
        """Compute Okapi BM25 (`BM25-K1-1.2`, `b=0.75`) over cached DuckDB chunk tokens."""
        query_terms = list(dict.fromkeys(tokenize(query, stem=False)))
        if not query_terms:
            return []

        k1 = max(0.0, float(k1))
        b = clamp(float(b), 0.0, 1.0)
        limit = max(1, int(top_k)) if top_k is not None else None
        dept_active = bool(department and department != "all")
        year_floor = int(min_year) if min_year is not None else None
        entries = [
            entry
            for entry in self._get_bm25_cache()
            if (not dept_active or entry[0].department == department)
            and (year_floor is None or entry[0].updated_year >= year_floor)
        ]
        if not entries:
            return []

        total_docs = len(entries)
        avg_dl = max(1.0, sum(dl for _, _, dl in entries) / total_docs)
        idf_map = {
            qt: math.log(1.0 + (total_docs - n_q + 0.5) / (n_q + 0.5))
            for qt in query_terms
            for n_q in (sum(1 for _, c, _ in entries if qt in c),)
        }

        scored: list[DuckDBChunkRecord] = []
        for rec, tf_counter, dl in entries:
            dl_norm = k1 * (1.0 - b + b * (dl / avg_dl))
            bm25_val = sum(
                idf_map[qt] * ((f * (k1 + 1.0)) / (f + dl_norm))
                for qt in query_terms
                if (f := tf_counter.get(qt, 0)) > 0
            )
            scored.append(dataclasses.replace(rec, score=round(bm25_val, 5)))

        scored.sort(key=lambda item: (item.score, -item.chunk_id), reverse=True)
        return scored[:limit] if limit is not None else scored

    def run_custom_sql(
        self, sql_query: str, max_rows: int = 200
    ) -> list[dict[str, Any]]:
        """Execute a validated read-only SQL query against `rag_chunks` using DuckDB's parser."""
        try:
            stmts = self.conn.extract_statements(sql_query)
        except duckdb.Error as exc:
            raise ValueError(f"Invalid SQL query: {exc}") from exc

        if len(stmts) != 1:
            raise ValueError("Provide exactly one read-only SQL statement.")
        stmt = stmts[0]
        if stmt.type != duckdb.StatementType.SELECT or _has_forbidden_sql(stmt.query):
            raise ValueError(
                "Only read-only SELECT queries on rag_chunks are permitted."
            )

        try:
            rel = self.conn.execute(stmt)
        except duckdb.Error as exc:
            raise ValueError(f"SQL execution error: {exc}") from exc
        cols = [desc[0] for desc in (rel.description or ())]
        return [dict(zip(cols, row)) for row in rel.fetchmany(max(1, int(max_rows)))]
