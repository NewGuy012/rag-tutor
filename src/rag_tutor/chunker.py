"""Document Chunking Strategies & Corpus Loader."""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MIN_CHUNK_CHARS = 15
_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+)$")
_FENCE_RE = re.compile(r"^\s*(```+|~~~+)")

_DOC_METADATA_DEFAULTS: dict[str, tuple[str, int]] = {
    "01_rag_fundamentals.md": ("foundations", 2024),
    "02_duckdb_vectors.md": ("storage-engineering", 2025),
    "03_production_rag_patterns.md": ("ml-production", 2025),
    "04_advanced_graph_modular_rag.md": ("advanced-architecture", 2026),
    "custom_runbook.md": ("operations", 2026),
    "apollo_architecture_report.pdf": ("ingestion-lab", 2026),
    "rag_ops_brief.html": ("ingestion-lab", 2026),
}


def infer_doc_metadata(doc_source: str) -> tuple[str, int]:
    """Return `(department, updated_year)` metadata for a document source."""
    return _DOC_METADATA_DEFAULTS.get(Path(doc_source).name, ("general", 2026))


@dataclass
class Chunk:
    """A single document chunk with provenance and boundary metadata."""

    chunk_id: int
    doc_source: str
    section_title: str
    text: str
    start_char: int
    end_char: int
    overlap_chars: int = 0
    department: str = "general"
    updated_year: int = 2026
    parent_text: str = ""
    context_prefix: str = ""

    @property
    def char_length(self) -> int:
        return len(self.text)

    @property
    def word_count(self) -> int:
        return len(self.text.split())

    def matches_filter(
        self, department: str | None = None, min_year: int | None = None
    ) -> bool:
        """Return True when this chunk satisfies optional metadata filters."""
        dept_ok = not department or department == "all" or self.department == department
        year_ok = min_year is None or self.updated_year >= int(min_year)
        return dept_ok and year_ok


def extract_markdown_headings(text: str) -> list[tuple[int, str]]:
    """Return `(char_offset, heading_title)` for `#`..`###` headings outside code fences."""
    headings: list[tuple[int, str]] = []
    cursor = 0
    active_fence: str | None = None
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if fence_m := _FENCE_RE.match(line):
            marker = fence_m.group(1)
            if active_fence is None:
                active_fence = marker[0]
            elif marker[0] == active_fence:
                active_fence = None
        elif active_fence is None and (m := _HEADING_RE.match(stripped)):
            headings.append((cursor, m.group(2).strip()))
        cursor += len(line)
    return headings


def chunk_fixed_character(
    text: str,
    chunk_size: int = 320,
    chunk_overlap: int = 64,
    doc_source: str = "document.md",
) -> list[Chunk]:
    """Split text into fixed-character windows with configurable sliding overlap."""
    chunk_size = max(60, int(chunk_size))
    chunk_overlap = max(0, min(int(chunk_overlap), chunk_size - 20))
    if not text.strip():
        return []

    chunks: list[Chunk] = []
    start, n = 0, len(text)
    department, updated_year = infer_doc_metadata(doc_source)

    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            ws_pos = text.rfind(" ", start + int(chunk_size * 0.6), end)
            if ws_pos != -1:
                end = ws_pos

        raw_slice = text[start:end]
        snippet = raw_slice.strip()
        if len(snippet) >= MIN_CHUNK_CHARS:
            c_start = start + (len(raw_slice) - len(raw_slice.lstrip()))
            c_end = c_start + len(snippet)
            cid = len(chunks) + 1
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    doc_source=doc_source,
                    section_title=f"Window #{cid} ({c_start}..{c_end})",
                    text=snippet,
                    start_char=c_start,
                    end_char=c_end,
                    overlap_chars=max(0, chunks[-1].end_char - c_start)
                    if chunks
                    else 0,
                    department=department,
                    updated_year=updated_year,
                )
            )

        if end >= n:
            break
        start = end if not snippet else max(start + 1, end - chunk_overlap)

    return chunks


def iter_markdown_sections(text: str) -> list[tuple[str, int, int]]:
    """Return `(section_title, start_char, end_char)` spans split by `#`..`###` headings."""
    headings = extract_markdown_headings(text)
    if not headings:
        return [("Introduction", 0, len(text))]
    bounds: list[tuple[str, int, int]] = []
    if headings[0][0] > 0:
        bounds.append(("Introduction", 0, headings[0][0]))
    for idx, (pos, title) in enumerate(headings):
        end_pos = headings[idx + 1][0] if idx + 1 < len(headings) else len(text)
        bounds.append((title, pos, end_pos))
    return bounds


def chunk_markdown_sections(
    text: str,
    max_chunk_size: int = 550,
    chunk_overlap: int = 80,
    doc_source: str = "document.md",
) -> list[Chunk]:
    """Split Markdown by `#`..`###` headings and subdivide long sections."""
    if not text.strip():
        return []
    max_chunk_size = max(60, int(max_chunk_size))
    bounds = iter_markdown_sections(text)

    chunks: list[Chunk] = []
    department, updated_year = infer_doc_metadata(doc_source)
    for sec_title, raw_start, raw_end in bounds:
        raw_sec = text[raw_start:raw_end]
        sec_text = raw_sec.strip()
        if len(sec_text) < MIN_CHUNK_CHARS:
            continue
        s_start = raw_start + (len(raw_sec) - len(raw_sec.lstrip()))
        s_end = s_start + len(sec_text)
        if len(sec_text) <= max_chunk_size:
            chunks.append(
                Chunk(
                    chunk_id=len(chunks) + 1,
                    doc_source=doc_source,
                    section_title=sec_title,
                    text=sec_text,
                    start_char=s_start,
                    end_char=s_end,
                    department=department,
                    updated_year=updated_year,
                    parent_text=sec_text,
                )
            )
        else:
            for idx, sc in enumerate(
                chunk_fixed_character(
                    sec_text, max_chunk_size, chunk_overlap, doc_source
                )
            ):
                sc.chunk_id = len(chunks) + 1
                sc.section_title = f"{sec_title} (Part {idx + 1})"
                sc.start_char += s_start
                sc.end_char += s_start
                sc.parent_text = sec_text
                chunks.append(sc)

    return chunks


def build_parent_child_chunks(
    text: str,
    child_size: int = 220,
    child_overlap: int = 40,
    doc_source: str = "document.md",
) -> list[Chunk]:
    """Split Markdown into compact child chunks retaining full parent section text."""
    if not text.strip():
        return []
    child_size = max(60, int(child_size))
    chunks: list[Chunk] = []
    department, updated_year = infer_doc_metadata(doc_source)
    for sec_title, raw_start, raw_end in iter_markdown_sections(text):
        raw_sec = text[raw_start:raw_end]
        sec_text = raw_sec.strip()
        if len(sec_text) < MIN_CHUNK_CHARS:
            continue
        s_start = raw_start + (len(raw_sec) - len(raw_sec.lstrip()))
        s_end = s_start + len(sec_text)
        if len(sec_text) <= child_size:
            chunks.append(
                Chunk(
                    chunk_id=len(chunks) + 1,
                    doc_source=doc_source,
                    section_title=sec_title,
                    text=sec_text,
                    start_char=s_start,
                    end_char=s_end,
                    department=department,
                    updated_year=updated_year,
                    parent_text=sec_text,
                )
            )
        else:
            for idx, sc in enumerate(
                chunk_fixed_character(sec_text, child_size, child_overlap, doc_source)
            ):
                sc.chunk_id = len(chunks) + 1
                sc.section_title = f"{sec_title} (Child {idx + 1})"
                sc.start_char += s_start
                sc.end_char += s_start
                sc.parent_text = sec_text
                chunks.append(sc)
    return chunks


def contextualize_chunks(
    chunks: Sequence[Chunk],
    llm_client: Any | None = None,
    model: str | None = None,
) -> list[Chunk]:
    """Prepend document/section context to chunks (LLM when online, deterministic offline)."""
    if not chunks:
        return []
    doc_titles: dict[str, str] = {}
    for ch in chunks:
        if ch.doc_source in doc_titles:
            continue
        title = (
            ch.section_title.split(" (")[0]
            if ch.section_title
            and not ch.section_title.startswith(("Window #", "Introduction"))
            else Path(ch.doc_source).stem.replace("_", " ").title()
        )
        doc_titles[ch.doc_source] = title

    use_llm = llm_client is not None and bool(model) and model != "educational-fallback"
    out: list[Chunk] = []
    for ch in chunks:
        body = ch.text
        if ch.context_prefix and body.startswith(f"{ch.context_prefix}\n"):
            body = body[len(ch.context_prefix) + 1 :]

        prefix = ""
        if use_llm:
            parent_excerpt = (ch.parent_text or body)[:600]
            res = llm_client.generate(
                system_prompt=(
                    "Write one concise sentence (max 25 words) situating this chunk "
                    "within its document and section for search indexing. Return only that sentence."
                ),
                user_prompt=(
                    f"Document: {ch.doc_source}\nSection: {ch.section_title}\n"
                    f"Excerpt: {parent_excerpt}\nChunk: {body[:350]}"
                ),
                model=model,
                enable_thinking=False,
                max_tokens=60,
                retrieved_context=[],
            )
            if getattr(res, "backend", "") == "llama-macos" and res.content.strip():
                prefix = f"[Context: {res.content.strip()}]"

        if not prefix:
            doc_title = doc_titles[ch.doc_source]
            prefix = (
                f"[Context: {doc_title} ({ch.doc_source}) | "
                f"Section: {ch.section_title} | "
                f"Dept: {ch.department}, {ch.updated_year}]"
            )

        out.append(
            dataclasses.replace(
                ch,
                text=f"{prefix}\n{body}",
                context_prefix=prefix,
            )
        )
    return out


def chunk_document(
    text: str,
    strategy: str = "markdown",
    chunk_size: int = 480,
    chunk_overlap: int = 60,
    doc_source: str = "document.md",
) -> list[Chunk]:
    """Dispatch document chunking by strategy (`'markdown'` or `'fixed'`)."""
    if strategy == "fixed":
        return chunk_fixed_character(
            text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            doc_source=doc_source,
        )
    if strategy == "markdown":
        return chunk_markdown_sections(
            text,
            max_chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            doc_source=doc_source,
        )
    raise ValueError(
        f"Unsupported chunking strategy {strategy!r}; expected 'markdown' or 'fixed'."
    )


def load_sample_markdown_corpus(
    corpus_dir: str | Path | None = None,
    strategy: str = "markdown",
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[Chunk]:
    """Load and chunk all `.md` files in `data/sample_docs/`."""
    corpus_path = (
        Path(__file__).resolve().parents[2] / "data" / "sample_docs"
        if corpus_dir is None
        else Path(corpus_dir)
    )

    all_chunks: list[Chunk] = []
    for md_path in sorted(corpus_path.glob("*.md")):
        for ch in chunk_document(
            md_path.read_text(encoding="utf-8"),
            strategy=strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            doc_source=md_path.name,
        ):
            ch.chunk_id = len(all_chunks) + 1
            all_chunks.append(ch)
    return all_chunks
