"""Stage-0 document ingestion with pure-Python parsers and optional Docling."""

from __future__ import annotations

import functools
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
import re
import stat
import time
import zipfile
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from .chunker import (
    MIN_CHUNK_CHARS,
    Chunk,
    chunk_document,
    extract_markdown_headings,
    infer_doc_metadata,
)

DOCLING_INSTALL_HINT = "uv run --extra ingest marimo edit notebooks/07_document_ingestion.py"
OCR_INSTALL_HINT = "uv run --extra ingest --extra ingest-ocr marimo edit notebooks/07_document_ingestion.py"
DEFAULT_MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024
DEFAULT_MAX_PAGES = 50
_MAX_ZIP_MEMBERS = 2048
_MAX_ZIP_UNCOMPRESSED_BYTES = 64 * 1024 * 1024
_MAX_INGEST_CACHE = 16

NATIVE_EXTENSIONS = frozenset({".md", ".markdown", ".txt", ".html", ".htm"})
DOCLING_EXTENSIONS = frozenset({".pdf", ".docx", ".html", ".htm", ".md", ".markdown", ".txt"})

_URL_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://|^data:", re.IGNORECASE)
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")
_FENCE_RE = re.compile(r"^\s*(```+|~~~+)")
_WS_RE = re.compile(r"[ \t]+")
_BLANK_LINES_RE = re.compile(r"\n{3,}")
_HTML_TAG_RE = re.compile(r"<[^>]+>")


class DoclingNotInstalledError(RuntimeError):
    """Raised when a format or feature requires the optional `ingest` extra."""


class IngestionValidationError(ValueError):
    """Raised when an input fails local-only, magic-byte, or size guardrails."""


@dataclass(frozen=True)
class IngestionOptions:
    """Guardrails and parser knobs for Stage-0 document ingestion."""

    do_ocr: bool = False
    do_table_structure: bool = True
    max_pages: int = DEFAULT_MAX_PAGES
    max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES
    artifacts_path: str | None = None
    prefer_docling_for_html: bool = True


@dataclass
class IngestedDocument:
    """Normalized Markdown output and diagnostics from Stage-0 ingestion."""

    doc_source: str
    markdown: str
    engine: str
    source_format: str
    file_size_bytes: int
    page_count: int
    heading_count: int
    table_count: int
    code_block_count: int
    latency_ms: float
    ocr_enabled: bool = False
    table_structure_enabled: bool = True
    is_snapshot: bool = False
    naive_text: str = ""
    warnings: list[str] = field(default_factory=list)
    docling_document: Any = None
    prebuilt_hybrid_chunks: list[Chunk] = field(default_factory=list)

    @property
    def char_count(self) -> int:
        return len(self.markdown)

    @property
    def word_count(self) -> int:
        return len(self.markdown.split())


@dataclass(frozen=True)
class ChunkingStrategyAudit:
    """Side-by-side structural quality metrics for a chunking strategy."""

    strategy_name: str
    chunk_count: int
    avg_chars: float
    intact_tables: int
    split_tables: int
    chunks_with_headings: int
    chunks: tuple[Chunk, ...]


def is_docling_available() -> bool:
    """Return True if `docling` (via `docling-slim`) is importable without loading it."""
    return importlib.util.find_spec("docling") is not None


def is_ocr_available() -> bool:
    """Return True if the optional RapidOCR backend is installed."""
    return importlib.util.find_spec("rapidocr") is not None


def get_docling_version() -> str | None:
    """Return installed `docling-slim` / `docling` version string, or None."""
    for pkg in ("docling-slim", "docling"):
        try:
            return importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def _validate_filename(name: str) -> tuple[str, str]:
    raw = str(name or "").strip()
    if not raw or _URL_SCHEME_RE.match(raw):
        raise IngestionValidationError(
            f"Remote URLs are blocked; provide a local filename instead: {raw!r}"
        )
    if any(ord(c) < 32 for c in raw) or ".." in re.split(r"[/\\]", raw):
        raise IngestionValidationError(f"Unsafe filename rejected: {raw!r}")
    safe_name = Path(raw.replace("\\", "/")).name
    ext = Path(safe_name).suffix.lower()
    if ext not in DOCLING_EXTENSIONS:
        allowed = ", ".join(sorted(DOCLING_EXTENSIONS))
        raise IngestionValidationError(
            f"Unsupported extension {ext or '(none)'!r}; allowed: {allowed}."
        )
    return safe_name, ext


def _validate_payload(ext: str, data: bytes, max_bytes: int) -> None:
    if not data:
        raise IngestionValidationError("Uploaded file is empty.")
    if len(data) > max_bytes:
        raise IngestionValidationError(
            f"File size ({len(data):,} bytes) exceeds safety limit ({max_bytes:,} bytes)."
        )
    if ext == ".pdf" and b"%PDF-" not in data[:1024]:
        raise IngestionValidationError("Invalid PDF signature (missing `%PDF-` header).")
    if ext == ".docx":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                infos = zf.infolist()
                if len(infos) > _MAX_ZIP_MEMBERS:
                    raise IngestionValidationError("DOCX archive exceeds safe member limit.")
                total_uncompressed = sum(info.file_size for info in infos)
                limit = min(_MAX_ZIP_UNCOMPRESSED_BYTES, max_bytes * 4)
                if total_uncompressed > limit:
                    raise IngestionValidationError(
                        f"DOCX uncompressed size ({total_uncompressed:,} bytes) exceeds safety limit."
                    )
                names = {info.filename for info in infos}
                if "word/document.xml" not in names:
                    raise IngestionValidationError("Invalid DOCX archive (missing `word/document.xml`).")
        except zipfile.BadZipFile as exc:
            raise IngestionValidationError("Invalid DOCX file (corrupt ZIP container).") from exc


def _resolve_artifacts_path(artifacts_path: str | Path | None) -> Path | None:
    raw = str(artifacts_path).strip() if artifacts_path is not None else os.environ.get("DOCLING_ARTIFACTS_PATH", "").strip()
    if not raw:
        return None
    if _URL_SCHEME_RE.match(raw) or any(ord(c) < 32 for c in raw):
        raise IngestionValidationError(f"Invalid artifacts_path: {raw!r}")
    resolved = Path(raw).expanduser().resolve()
    if not resolved.is_dir():
        raise IngestionValidationError(f"artifacts_path does not exist or is not a directory: {raw!r}")
    return resolved


class _HTMLToMarkdownParser(HTMLParser):
    """Lightweight stdlib HTML-to-Markdown converter stripping boilerplate chrome."""

    _SKIP_TAGS = frozenset({"script", "style", "nav", "header", "footer", "noscript", "svg"})
    _HEADING_MAP = {"h1": "#", "h2": "##", "h3": "###", "h4": "###"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._blocks: list[str] = []
        self._buf: list[str] = []
        self._heading_prefix: str | None = None
        self._in_pre = False
        self._in_li = False
        self._in_table = False
        self._rows: list[list[str]] = []
        self._cur_row: list[str] | None = None
        self._cell_buf: list[str] | None = None

    def _flush_buf(self) -> None:
        text = "".join(self._buf)
        self._buf.clear()
        if self._in_pre:
            cleaned = text.strip("\n")
            if cleaned:
                self._blocks.append(f"```\n{cleaned}\n```")
            return
        cleaned = _WS_RE.sub(" ", text).strip()
        if not cleaned:
            return
        if self._heading_prefix:
            self._blocks.append(f"{self._heading_prefix} {cleaned}")
        elif self._in_li:
            self._blocks.append(f"- {cleaned}")
        else:
            self._blocks.append(cleaned)

    def _flush_table(self) -> None:
        rows = [r for r in self._rows if any(cell.strip() for cell in r)]
        self._rows.clear()
        if not rows:
            return
        width = max(len(r) for r in rows)
        norm = [r + [""] * (width - len(r)) for r in rows]
        lines = [
            "| " + " | ".join(norm[0]) + " |",
            "| " + " | ".join("---" for _ in range(width)) + " |",
            *("| " + " | ".join(r) + " |" for r in norm[1:]),
        ]
        self._blocks.append("\n".join(lines))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if t in self._HEADING_MAP:
            self._flush_buf()
            self._heading_prefix = self._HEADING_MAP[t]
        elif t == "pre":
            self._flush_buf()
            self._in_pre = True
        elif t == "li":
            self._flush_buf()
            self._in_li = True
        elif t == "table":
            self._flush_buf()
            self._in_table = True
            self._rows = []
        elif t == "tr" and self._in_table:
            self._cur_row = []
        elif t in ("th", "td") and self._cur_row is not None:
            self._cell_buf = []
        elif t in ("p", "div", "section", "article", "br"):
            self._flush_buf()

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth:
            return
        if t in self._HEADING_MAP:
            self._flush_buf()
            self._heading_prefix = None
        elif t == "pre":
            self._flush_buf()
            self._in_pre = False
        elif t == "li":
            self._flush_buf()
            self._in_li = False
        elif t in ("th", "td") and self._cell_buf is not None and self._cur_row is not None:
            cell = _WS_RE.sub(" ", "".join(self._cell_buf)).strip().replace("|", r"\|")
            self._cur_row.append(cell)
            self._cell_buf = None
        elif t == "tr" and self._cur_row is not None:
            self._rows.append(self._cur_row)
            self._cur_row = None
        elif t == "table" and self._in_table:
            self._flush_table()
            self._in_table = False
        elif t in ("p", "div", "section", "article"):
            self._flush_buf()

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._cell_buf is not None:
            self._cell_buf.append(data)
        else:
            self._buf.append(data)

    def to_markdown(self) -> str:
        self._flush_buf()
        if self._in_table:
            self._flush_table()
        return _BLANK_LINES_RE.sub("\n\n", "\n\n".join(self._blocks)).strip()


def _html_to_markdown(raw_html: str) -> str:
    parser = _HTMLToMarkdownParser()
    parser.feed(raw_html)
    parser.close()
    return parser.to_markdown()


def _strip_html_naive(raw_html: str) -> str:
    """Naive flat tag-stripping that preserves nav/footer boilerplate and breaks tables."""
    no_scripts = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", " ", raw_html, flags=re.IGNORECASE | re.DOTALL)
    return _WS_RE.sub(" ", _HTML_TAG_RE.sub(" ", no_scripts)).strip()


def extract_markdown_tables(text: str) -> list[str]:
    """Return all GFM Markdown table blocks outside fenced code blocks."""
    tables: list[str] = []
    lines = text.splitlines()
    active_fence: str | None = None
    idx, n = 0, len(lines)
    while idx < n:
        line = lines[idx]
        if m := _FENCE_RE.match(line):
            marker = m.group(1)[0]
            active_fence = None if active_fence == marker else (active_fence or marker)
            idx += 1
            continue
        if (
            active_fence is None
            and "|" in line
            and idx + 1 < n
            and _TABLE_SEP_RE.match(lines[idx + 1])
        ):
            start = idx
            idx += 2
            while idx < n and "|" in lines[idx] and lines[idx].strip():
                idx += 1
            tables.append("\n".join(lines[start:idx]).strip())
            continue
        idx += 1
    return tables


def _count_code_blocks(text: str) -> int:
    count, active = 0, None
    for line in text.splitlines():
        if m := _FENCE_RE.match(line):
            ch = m.group(1)[0]
            if active is None:
                active = ch
                count += 1
            elif active == ch:
                active = None
    return count


def extract_naive_text_from_bytes(filename: str, data: bytes) -> str:
    """Extract unformatted naive text (for side-by-side Naive vs. Docling comparison)."""
    _, ext = _validate_filename(filename)
    if ext in (".html", ".htm"):
        return _strip_html_naive(data.decode("utf-8", errors="replace"))
    if ext in (".md", ".markdown", ".txt"):
        return data.decode("utf-8", errors="replace").strip()
    if ext == ".pdf" and importlib.util.find_spec("pypdfium2") is not None:
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(data)
        try:
            pages: list[str] = []
            for p_idx in range(min(len(pdf), DEFAULT_MAX_PAGES)):
                page = pdf[p_idx]
                tp = page.get_textpage()
                try:
                    pages.append(tp.get_text_bounded())
                finally:
                    tp.close()
                    page.close()
            return "\n\n".join(p.strip() for p in pages if p.strip())
        finally:
            pdf.close()
    return ""


@functools.lru_cache(maxsize=4)
def _get_docling_converter(
    do_ocr: bool, do_table_structure: bool, artifacts_path_str: str | None
) -> Any:
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    pdf_opts = PdfPipelineOptions(
        artifacts_path=Path(artifacts_path_str) if artifacts_path_str else None,
        do_ocr=do_ocr,
        do_table_structure=do_table_structure,
    )
    return DocumentConverter(
        allowed_formats=[
            InputFormat.PDF,
            InputFormat.DOCX,
            InputFormat.HTML,
            InputFormat.MD,
        ],
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_opts)},
    )


_INGEST_CACHE: dict[tuple[Any, ...], IngestedDocument] = {}


def clear_ingestion_cache() -> None:
    """Clear bounded ingestion and converter caches."""
    _INGEST_CACHE.clear()
    _get_docling_converter.cache_clear()


def _cache_put(key: tuple[Any, ...], doc: IngestedDocument) -> None:
    if key not in _INGEST_CACHE and len(_INGEST_CACHE) >= _MAX_INGEST_CACHE:
        _INGEST_CACHE.pop(next(iter(_INGEST_CACHE)))
    _INGEST_CACHE[key] = doc


def _run_docling(
    safe_name: str, ext: str, data: bytes, opts: IngestionOptions, artifacts_path: Path | None
) -> IngestedDocument:
    if not is_docling_available():
        raise DoclingNotInstalledError(
            f"Converting `{ext}` files requires the optional `ingest` extra. Run: `{DOCLING_INSTALL_HINT}`"
        )
    if opts.do_ocr and ext == ".pdf" and not is_ocr_available():
        raise DoclingNotInstalledError(
            f"OCR requires the optional `ingest-ocr` extra. Run: `{OCR_INSTALL_HINT}`"
        )

    from docling.datamodel.base_models import DocumentStream

    t0 = time.perf_counter()
    converter = _get_docling_converter(
        opts.do_ocr,
        opts.do_table_structure,
        str(artifacts_path) if artifacts_path else None,
    )
    stream = DocumentStream(name=safe_name, stream=io.BytesIO(data))
    result = converter.convert(
        stream,
        max_num_pages=max(1, int(opts.max_pages)),
        max_file_size=max(1024, int(opts.max_file_size_bytes)),
    )
    dl_doc = result.document
    markdown = str(dl_doc.export_to_markdown() or "").strip()
    pages_attr = getattr(dl_doc, "pages", None)
    page_count = len(pages_attr) if isinstance(pages_attr, (dict, list, tuple)) and pages_attr else 1
    tables_attr = getattr(dl_doc, "tables", None)
    table_count = (
        len(tables_attr)
        if isinstance(tables_attr, (list, tuple))
        else len(extract_markdown_tables(markdown))
    )
    naive_text = extract_naive_text_from_bytes(safe_name, data)
    return IngestedDocument(
        doc_source=safe_name,
        markdown=markdown,
        engine="docling",
        source_format=ext,
        file_size_bytes=len(data),
        page_count=page_count,
        heading_count=len(extract_markdown_headings(markdown)),
        table_count=max(table_count, len(extract_markdown_tables(markdown))),
        code_block_count=_count_code_blocks(markdown),
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        ocr_enabled=opts.do_ocr,
        table_structure_enabled=opts.do_table_structure,
        naive_text=naive_text,
        docling_document=dl_doc,
    )


def ingest_bytes(
    filename: str,
    data: bytes,
    options: IngestionOptions | None = None,
) -> IngestedDocument:
    """Ingest local uploaded bytes into normalized Markdown + diagnostics."""
    opts = options or IngestionOptions()
    safe_name, ext = _validate_filename(filename)
    _validate_payload(ext, data, max(1024, int(opts.max_file_size_bytes)))
    artifacts_path = _resolve_artifacts_path(opts.artifacts_path)

    use_docling = (
        ext in (".pdf", ".docx")
        or (ext in (".html", ".htm") and opts.prefer_docling_for_html and is_docling_available())
    )
    digest = hashlib.sha256(data).hexdigest()
    cache_key = (
        safe_name,
        digest,
        use_docling,
        opts.do_ocr,
        opts.do_table_structure,
        opts.max_pages,
        str(artifacts_path) if artifacts_path else None,
    )
    if cached := _INGEST_CACHE.get(cache_key):
        return cached

    if use_docling:
        doc = _run_docling(safe_name, ext, data, opts, artifacts_path)
    else:
        t0 = time.perf_counter()
        raw_text = data.decode("utf-8", errors="replace").replace("\r\n", "\n").strip()
        if ext in (".html", ".htm"):
            markdown = _html_to_markdown(raw_text)
            naive_text = _strip_html_naive(raw_text)
            engine = "native-html"
        else:
            markdown = raw_text
            naive_text = raw_text
            engine = "native-markdown" if ext in (".md", ".markdown") else "native-text"
        doc = IngestedDocument(
            doc_source=safe_name,
            markdown=markdown,
            engine=engine,
            source_format=ext,
            file_size_bytes=len(data),
            page_count=1,
            heading_count=len(extract_markdown_headings(markdown)),
            table_count=len(extract_markdown_tables(markdown)),
            code_block_count=_count_code_blocks(markdown),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            ocr_enabled=False,
            table_structure_enabled=True,
            naive_text=naive_text,
        )

    _cache_put(cache_key, doc)
    return doc


def ingest_file(
    path: str | Path,
    options: IngestionOptions | None = None,
) -> IngestedDocument:
    """Validate and ingest a local regular file with pre-read size enforcement."""
    raw = str(path).strip()
    if not raw or _URL_SCHEME_RE.match(raw) or any(ord(c) < 32 for c in raw):
        raise IngestionValidationError(f"Only local file paths are permitted: {raw!r}")
    file_path = Path(raw).expanduser()
    try:
        st = file_path.stat()
    except OSError as exc:
        raise IngestionValidationError(f"File not found or unreadable: {raw!r}") from exc
    if not stat.S_ISREG(st.st_mode):
        raise IngestionValidationError(f"Path must be a regular file: {raw!r}")
    opts = options or IngestionOptions()
    max_bytes = max(1024, int(opts.max_file_size_bytes))
    if st.st_size > max_bytes:
        raise IngestionValidationError(
            f"File size ({st.st_size:,} bytes) exceeds safety limit ({max_bytes:,} bytes)."
        )
    return ingest_bytes(file_path.name, file_path.read_bytes(), options=opts)


def _locate_span(full_text: str, snippet: str, search_from: int = 0) -> tuple[int, int]:
    probe = snippet.strip()
    if not probe:
        return search_from, search_from
    idx = full_text.find(probe[:80], search_from)
    if idx == -1:
        idx = full_text.find(probe[:40])
    if idx == -1:
        end = min(len(full_text), search_from + len(probe))
        return min(search_from, end), end
    return idx, min(len(full_text), idx + len(probe))


def _chunk_structure_preserving_fallback(
    markdown: str, max_tokens: int, doc_source: str
) -> list[Chunk]:
    """Table-atomic, heading-contextualized fallback mirroring HybridChunker semantics."""
    if not markdown.strip():
        return []
    max_chars = max(180, int(max_tokens) * 4)
    dept, year = infer_doc_metadata(doc_source)
    headings = extract_markdown_headings(markdown)
    bounds: list[tuple[str, int, int]] = []
    if not headings:
        bounds.append(("Document", 0, len(markdown)))
    else:
        if headings[0][0] > 0:
            bounds.append(("Introduction", 0, headings[0][0]))
        for i, (pos, title) in enumerate(headings):
            end = headings[i + 1][0] if i + 1 < len(headings) else len(markdown)
            bounds.append((title, pos, end))

    chunks: list[Chunk] = []
    for title, raw_start, raw_end in bounds:
        section = markdown[raw_start:raw_end].strip()
        if len(section) < MIN_CHUNK_CHARS:
            continue
        blocks = [b.strip() for b in re.split(r"\n{2,}", section) if b.strip()]
        buf: list[str] = []
        buf_len = 0

        def _emit(parts: list[str]) -> None:
            body = "\n\n".join(parts).strip()
            if len(body) < MIN_CHUNK_CHARS:
                return
            text = body if body.startswith("#") else f"{title}\n{body}"
            s_pos, e_pos = _locate_span(markdown, body, raw_start)
            chunks.append(
                Chunk(
                    chunk_id=len(chunks) + 1,
                    doc_source=doc_source,
                    section_title=title,
                    text=text,
                    start_char=s_pos,
                    end_char=e_pos,
                    department=dept,
                    updated_year=year,
                )
            )

        for block in blocks:
            is_table = bool(extract_markdown_tables(block))
            if is_table:
                if buf:
                    _emit(buf)
                    buf, buf_len = [], 0
                _emit([block])
                continue
            if buf and buf_len + len(block) + 2 > max_chars:
                _emit(buf)
                buf, buf_len = [], 0
            buf.append(block)
            buf_len += len(block) + 2
        if buf:
            _emit(buf)
    return chunks


def chunk_with_docling_hybrid(
    doc: IngestedDocument, max_tokens: int = 320
) -> list[Chunk]:
    """Chunk an ingested document using Docling `HybridChunker` (or offline fallback)."""
    max_tokens = max(48, min(1024, int(max_tokens)))
    dept, year = infer_doc_metadata(doc.doc_source)

    if doc.docling_document is not None and is_docling_available():
        try:
            from docling.chunking import HybridChunker

            chunker = HybridChunker(max_tokens=max_tokens)
            cursor = 0
            out: list[Chunk] = []
            for raw_ch in chunker.chunk(dl_doc=doc.docling_document):
                text = chunker.contextualize(chunk=raw_ch).strip()
                if len(text) < MIN_CHUNK_CHARS:
                    continue
                meta = getattr(raw_ch, "meta", None)
                headings = getattr(meta, "headings", None) or []
                section_title = " > ".join(str(h) for h in headings if h) or f"Hybrid #{len(out) + 1}"
                s_pos, e_pos = _locate_span(doc.markdown, getattr(raw_ch, "text", text), cursor)
                cursor = max(cursor, s_pos)
                out.append(
                    Chunk(
                        chunk_id=len(out) + 1,
                        doc_source=doc.doc_source,
                        section_title=section_title,
                        text=text,
                        start_char=s_pos,
                        end_char=e_pos,
                        department=dept,
                        updated_year=year,
                    )
                )
            if out:
                return out
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            msg = f"HybridChunker offline fallback ({exc.__class__.__name__}); using table-atomic chunker."
            if msg not in doc.warnings:
                doc.warnings.append(msg)

    if doc.prebuilt_hybrid_chunks and max_tokens == 320:
        return [
            Chunk(
                chunk_id=i + 1,
                doc_source=c.doc_source,
                section_title=c.section_title,
                text=c.text,
                start_char=c.start_char,
                end_char=c.end_char,
                overlap_chars=c.overlap_chars,
                department=c.department,
                updated_year=c.updated_year,
            )
            for i, c in enumerate(doc.prebuilt_hybrid_chunks)
        ]
    return _chunk_structure_preserving_fallback(doc.markdown, max_tokens, doc.doc_source)


def audit_chunking_strategies(
    doc: IngestedDocument,
    chunk_size: int = 380,
    chunk_overlap: int = 50,
    max_tokens: int = 320,
) -> list[ChunkingStrategyAudit]:
    """Compare Fixed, Markdown Section-Aware, and Docling HybridChunker on structure preservation."""
    tables = extract_markdown_tables(doc.markdown)
    table_fingerprints = [
        [
            re.sub(r"\s+", " ", row).strip()
            for row in tbl.splitlines()
            if row.strip() and not _TABLE_SEP_RE.match(row)
        ]
        for tbl in tables
    ]
    strategies = (
        ("Fixed-Character Window", chunk_document(doc.markdown, "fixed", chunk_size, chunk_overlap, doc.doc_source)),
        ("Markdown Section-Aware", chunk_document(doc.markdown, "markdown", chunk_size, chunk_overlap, doc.doc_source)),
        ("Docling HybridChunker", chunk_with_docling_hybrid(doc, max_tokens=max_tokens)),
    )
    audits: list[ChunkingStrategyAudit] = []
    for name, chunks in strategies:
        norm_chunks = [re.sub(r"\s+", " ", c.text) for c in chunks]
        intact = 0
        for rows in table_fingerprints:
            if rows and any(all(r in nc for r in rows) for nc in norm_chunks):
                intact += 1
            elif len(rows) > 1:
                # Match Docling HybridChunker triplet-serialized tables (row subject + data cells).
                data_cells = [
                    cell.strip()
                    for row in rows[1:]
                    for cell in row.strip("|").split("|")
                    if len(cell.strip()) >= 3
                ]
                if data_cells and any(all(cell in nc for cell in data_cells) for nc in norm_chunks):
                    intact += 1
        split = max(0, len(table_fingerprints) - intact)
        with_headings = sum(
            1
            for c in chunks
            if c.section_title
            and not c.section_title.startswith(("Window #", "Introduction"))
        )
        avg_len = round(sum(c.char_length for c in chunks) / max(1, len(chunks)), 1)
        audits.append(
            ChunkingStrategyAudit(
                strategy_name=name,
                chunk_count=len(chunks),
                avg_chars=avg_len,
                intact_tables=intact,
                split_tables=split,
                chunks_with_headings=with_headings,
                chunks=tuple(chunks),
            )
        )
    return audits


def _sample_ingest_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "sample_ingest"


def list_sample_ingest_files() -> dict[str, Path]:
    """Return `{filename: Path}` for bundled ingestion sample documents."""
    base = _sample_ingest_dir()
    if not base.is_dir():
        return {}
    return {
        p.name: p
        for p in sorted(base.iterdir())
        if p.is_file() and p.suffix.lower() in DOCLING_EXTENSIONS
    }


def load_sample_ingestion(
    filename: str,
    *,
    use_live_docling: bool = True,
    options: IngestionOptions | None = None,
) -> IngestedDocument:
    """Load a bundled sample via live Docling when available, else its offline snapshot."""
    safe_name, ext = _validate_filename(filename)
    sample_dir = _sample_ingest_dir()
    file_path = sample_dir / safe_name
    snap_path = sample_dir / "snapshots" / f"{Path(safe_name).stem}.json"

    if use_live_docling and is_docling_available() and file_path.is_file():
        return ingest_file(file_path, options=options)

    if snap_path.is_file():
        raw = json.loads(snap_path.read_text(encoding="utf-8"))
        dept, year = infer_doc_metadata(safe_name)
        hybrid_chunks = [
            Chunk(
                chunk_id=i + 1,
                doc_source=safe_name,
                section_title=str(item.get("section_title", f"Hybrid #{i + 1}")),
                text=str(item["text"]),
                start_char=int(item.get("start_char", 0)),
                end_char=int(item.get("end_char", 0)),
                department=dept,
                updated_year=year,
            )
            for i, item in enumerate(raw.get("hybrid_chunks", []))
            if item.get("text")
        ]
        md = str(raw["docling_markdown"])
        return IngestedDocument(
            doc_source=safe_name,
            markdown=md,
            engine="docling-snapshot",
            source_format=ext,
            file_size_bytes=int(raw.get("file_size_bytes", file_path.stat().st_size if file_path.is_file() else len(md))),
            page_count=int(raw.get("page_count", 1)),
            heading_count=int(raw.get("heading_count", len(extract_markdown_headings(md)))),
            table_count=int(raw.get("table_count", len(extract_markdown_tables(md)))),
            code_block_count=int(raw.get("code_block_count", _count_code_blocks(md))),
            latency_ms=float(raw.get("latency_ms", 0.0)),
            ocr_enabled=bool(raw.get("ocr_enabled", False)),
            table_structure_enabled=bool(raw.get("table_structure_enabled", True)),
            is_snapshot=True,
            naive_text=str(raw.get("naive_text", "")),
            prebuilt_hybrid_chunks=hybrid_chunks,
        )

    if file_path.is_file() and ext in NATIVE_EXTENSIONS:
        return ingest_file(file_path, options=options)
    raise IngestionValidationError(f"Sample ingestion file or snapshot not found: {safe_name!r}")
