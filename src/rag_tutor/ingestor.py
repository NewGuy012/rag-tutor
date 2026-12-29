"""Stage-0 document ingestion with pure-Python parsers and optional Docling."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import importlib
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
from typing import Any, ClassVar

from .chunker import (
    MIN_CHUNK_CHARS,
    Chunk,
    chunk_document,
    extract_markdown_headings,
    infer_doc_metadata,
    iter_markdown_sections,
    update_fence_state,
)

DOCLING_INSTALL_HINT = (
    "uv run --extra ingest marimo edit notebooks/07_document_ingestion.py"
)
OCR_INSTALL_HINT = "uv run --extra ingest --extra ingest-ocr marimo edit notebooks/07_document_ingestion.py"
DEFAULT_MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024
DEFAULT_MAX_PAGES = 50
_MAX_ZIP_MEMBERS = 2048
_MAX_ZIP_UNCOMPRESSED_BYTES = 64 * 1024 * 1024
_MAX_INGEST_CACHE = 16

NATIVE_EXTENSIONS = frozenset({".md", ".markdown", ".txt", ".html", ".htm"})
DOCLING_EXTENSIONS = frozenset(
    {".pdf", ".docx", ".html", ".htm", ".md", ".markdown", ".txt"}
)

_URL_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://|^data:", re.IGNORECASE)
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")
_WS_RE = re.compile(r"[ \t]+")
_BLANK_LINES_RE = re.compile(r"\n{3,}")
_HTML_TAG_RE = re.compile(r"<[^>]+>")


class DoclingNotInstalledError(RuntimeError):
    """Raised when a format or OCR option requires an optional extra."""


class IngestionValidationError(ValueError):
    """Raised when input fails local-only, signature, archive, or size guardrails."""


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
    """Structural quality comparison metrics for a chunking strategy."""

    strategy_name: str
    chunk_count: int
    avg_chars: float
    intact_tables: int
    split_tables: int
    chunks_with_headings: int
    chunks: tuple[Chunk, ...]


def is_docling_available() -> bool:
    """Return True if `docling` is importable without loading PyTorch."""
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
            f"Remote URLs are blocked; use a local file: {raw!r}"
        )
    if any(ord(c) < 32 for c in raw) or ".." in re.split(r"[/\\]", raw):
        raise IngestionValidationError(f"Unsafe filename rejected: {raw!r}")
    safe_name = Path(raw.replace("\\", "/")).name
    ext = Path(safe_name).suffix.lower()
    if ext not in DOCLING_EXTENSIONS:
        raise IngestionValidationError(
            f"Unsupported extension {ext or '(none)'!r}; allowed: {', '.join(sorted(DOCLING_EXTENSIONS))}."
        )
    return safe_name, ext


def _validate_payload(ext: str, data: bytes, max_bytes: int) -> None:
    if not data:
        raise IngestionValidationError("Uploaded file is empty.")
    if len(data) > max_bytes:
        raise IngestionValidationError(
            f"File size ({len(data):,} bytes) exceeds limit ({max_bytes:,} bytes)."
        )
    if ext == ".pdf" and b"%PDF-" not in data[:1024]:
        raise IngestionValidationError("Invalid PDF signature (missing `%PDF-`).")
    if ext == ".docx":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                infos = zf.infolist()
                if len(infos) > _MAX_ZIP_MEMBERS:
                    raise IngestionValidationError("DOCX archive exceeds member limit.")
                total = sum(info.file_size for info in infos)
                if total > min(_MAX_ZIP_UNCOMPRESSED_BYTES, max_bytes * 4):
                    raise IngestionValidationError(
                        f"DOCX uncompressed size ({total:,} bytes) exceeds limit."
                    )
                if "word/document.xml" not in {info.filename for info in infos}:
                    raise IngestionValidationError(
                        "Invalid DOCX archive (missing `word/document.xml`)."
                    )
        except zipfile.BadZipFile as exc:
            raise IngestionValidationError(
                "Invalid DOCX file (corrupt ZIP container)."
            ) from exc


def _resolve_artifacts_path(artifacts_path: str | Path | None) -> Path | None:
    raw = (
        str(artifacts_path).strip()
        if artifacts_path is not None
        else os.environ.get("DOCLING_ARTIFACTS_PATH", "").strip()
    )
    if not raw:
        return None
    if _URL_SCHEME_RE.match(raw) or any(ord(c) < 32 for c in raw):
        raise IngestionValidationError(f"Invalid artifacts_path: {raw!r}")
    resolved = Path(raw).expanduser().resolve()
    if not resolved.is_dir():
        raise IngestionValidationError(
            f"artifacts_path is not an existing directory: {raw!r}"
        )
    return resolved


class _HTMLToMarkdownParser(HTMLParser):
    """Stdlib HTML-to-Markdown converter stripping nav/script/footer boilerplate."""

    _SKIP = frozenset({"script", "style", "nav", "header", "footer", "noscript", "svg"})
    _HEADINGS: ClassVar[dict[str, str]] = {
        "h1": "#",
        "h2": "##",
        "h3": "###",
        "h4": "###",
    }
    _BLOCKS = frozenset({"p", "div", "section", "article", "br"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip = 0
        self._out: list[str] = []
        self._buf: list[str] = []
        self._prefix = ""
        self._in_pre = False
        self._rows: list[list[str]] | None = None
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def _flush(self) -> None:
        raw = "".join(self._buf)
        self._buf.clear()
        if self._in_pre:
            if cleaned := raw.strip("\n"):
                self._out.append(f"```\n{cleaned}\n```")
            return
        if cleaned := _WS_RE.sub(" ", raw).strip():
            self._out.append(f"{self._prefix}{cleaned}")

    def _close_cell(self) -> None:
        if self._cell is not None and self._row is not None:
            self._row.append(
                _WS_RE.sub(" ", "".join(self._cell)).strip().replace("|", r"\|")
            )
        self._cell = None

    def _close_row(self) -> None:
        self._close_cell()
        if self._row is not None and self._rows is not None:
            self._rows.append(self._row)
        self._row = None

    def _flush_table(self) -> None:
        self._close_row()
        rows = [r for r in (self._rows or ()) if any(c.strip() for c in r)]
        self._rows = None
        if not rows:
            return
        w = max(len(r) for r in rows)
        norm = [r + [""] * (w - len(r)) for r in rows]
        self._out.append(
            "\n".join(
                [
                    "| " + " | ".join(norm[0]) + " |",
                    "| " + " | ".join("---" for _ in range(w)) + " |",
                    *("| " + " | ".join(r) + " |" for r in norm[1:]),
                ]
            )
        )

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP:
            self._skip += 1
            return
        if self._skip:
            return
        if t in self._HEADINGS:
            self._flush()
            self._prefix = f"{self._HEADINGS[t]} "
        elif t == "li":
            self._flush()
            self._prefix = "- "
        elif t == "pre":
            self._flush()
            self._in_pre = True
        elif t == "table":
            self._flush()
            self._rows = []
        elif t == "tr" and self._rows is not None:
            self._close_row()
            self._row = []
        elif t in ("th", "td") and self._row is not None:
            self._close_cell()
            self._cell = []
        elif t in self._BLOCKS:
            self._flush()

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP:
            self._skip = max(0, self._skip - 1)
            return
        if self._skip:
            return
        if t in self._HEADINGS or t == "li":
            self._flush()
            self._prefix = ""
        elif t == "pre":
            self._flush()
            self._in_pre = False
        elif t in ("th", "td") and self._cell is not None and self._row is not None:
            self._close_cell()
        elif t == "tr" and self._row is not None and self._rows is not None:
            self._close_row()
        elif t == "table" and self._rows is not None:
            self._flush_table()
        elif t in self._BLOCKS:
            self._flush()

    def handle_data(self, data: str) -> None:
        if not self._skip:
            (self._cell if self._cell is not None else self._buf).append(data)

    def to_markdown(self) -> str:
        self._flush()
        if self._rows is not None:
            self._flush_table()
        return _BLANK_LINES_RE.sub("\n\n", "\n\n".join(self._out)).strip()


def _html_to_markdown(raw_html: str) -> str:
    parser = _HTMLToMarkdownParser()
    parser.feed(raw_html)
    parser.close()
    return parser.to_markdown()


def _strip_html_naive(raw_html: str) -> str:
    no_scripts = re.sub(
        r"<(script|style)\b[^>]*>.*?</\1>",
        " ",
        raw_html,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return _WS_RE.sub(" ", _HTML_TAG_RE.sub(" ", no_scripts)).strip()


def extract_markdown_tables(text: str) -> list[str]:
    """Return all GFM Markdown table blocks outside fenced code blocks."""
    tables: list[str] = []
    lines = text.splitlines()
    fence: str | None = None
    i, n = 0, len(lines)
    while i < n:
        fence, is_fence = update_fence_state(lines[i], fence)
        if is_fence:
            i += 1
            continue
        if (
            fence is None
            and "|" in lines[i]
            and i + 1 < n
            and _TABLE_SEP_RE.match(lines[i + 1])
        ):
            start = i
            i += 2
            while i < n and "|" in lines[i] and lines[i].strip():
                i += 1
            tables.append("\n".join(lines[start:i]).strip())
            continue
        i += 1
    return tables


def extract_naive_text_from_bytes(
    filename: str, data: bytes, max_pages: int = DEFAULT_MAX_PAGES
) -> str:
    """Extract unformatted baseline text for Naive vs. Docling comparison."""
    _, ext = _validate_filename(filename)
    if ext in (".html", ".htm"):
        return _strip_html_naive(data.decode("utf-8", errors="replace"))
    if ext in (".md", ".markdown", ".txt"):
        return data.decode("utf-8", errors="replace").strip()
    if ext == ".pdf" and importlib.util.find_spec("pypdfium2") is not None:
        pdfium = importlib.import_module("pypdfium2")

        try:
            pdf = pdfium.PdfDocument(data)
        except pdfium.PdfiumError, OSError, RuntimeError, ValueError:
            return ""
        try:
            pages: list[str] = []
            for p_idx in range(min(len(pdf), max(1, int(max_pages)))):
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
    # Lazy-load optional `ingest` extra without static missing-import errors.
    base_models = importlib.import_module("docling.datamodel.base_models")
    pipeline_options = importlib.import_module("docling.datamodel.pipeline_options")
    doc_converter = importlib.import_module("docling.document_converter")

    pdf_opts = pipeline_options.PdfPipelineOptions(
        artifacts_path=Path(artifacts_path_str) if artifacts_path_str else None,
        do_ocr=do_ocr,
        do_table_structure=do_table_structure,
    )
    return doc_converter.DocumentConverter(
        allowed_formats=[
            base_models.InputFormat.PDF,
            base_models.InputFormat.DOCX,
            base_models.InputFormat.HTML,
            base_models.InputFormat.MD,
        ],
        format_options={
            base_models.InputFormat.PDF: doc_converter.PdfFormatOption(
                pipeline_options=pdf_opts
            )
        },
    )


@functools.lru_cache(maxsize=8)
def _get_hybrid_chunker(max_tokens: int) -> Any:
    chunking = importlib.import_module("docling.chunking")
    hf_tok = importlib.import_module(
        "docling_core.transforms.chunker.tokenizer.huggingface"
    )

    tokenizer = hf_tok.HuggingFaceTokenizer.from_pretrained(
        "sentence-transformers/all-MiniLM-L6-v2",
        max_tokens=max_tokens,
    )
    return chunking.HybridChunker(tokenizer=tokenizer)


_INGEST_CACHE: dict[tuple[Any, ...], IngestedDocument] = {}


def clear_ingestion_cache() -> None:
    """Clear bounded ingestion and converter caches."""
    _INGEST_CACHE.clear()
    _get_docling_converter.cache_clear()
    _get_hybrid_chunker.cache_clear()


def _build_ingested_doc(
    *,
    doc_source: str,
    markdown: str,
    engine: str,
    source_format: str,
    file_size_bytes: int,
    page_count: int = 1,
    latency_ms: float = 0.0,
    table_count: int | None = None,
    ocr_enabled: bool = False,
    table_structure_enabled: bool = True,
    is_snapshot: bool = False,
    naive_text: str = "",
    docling_document: Any = None,
    prebuilt_hybrid_chunks: list[Chunk] | None = None,
) -> IngestedDocument:
    md_tables = len(extract_markdown_tables(markdown))
    return IngestedDocument(
        doc_source=doc_source,
        markdown=markdown,
        engine=engine,
        source_format=source_format,
        file_size_bytes=file_size_bytes,
        page_count=max(1, int(page_count)),
        heading_count=len(extract_markdown_headings(markdown)),
        table_count=max(md_tables, int(table_count or 0)),
        latency_ms=round(float(latency_ms), 1),
        ocr_enabled=ocr_enabled,
        table_structure_enabled=table_structure_enabled,
        is_snapshot=is_snapshot,
        naive_text=naive_text,
        docling_document=docling_document,
        prebuilt_hybrid_chunks=list(prebuilt_hybrid_chunks or ()),
    )


def _run_docling(
    safe_name: str,
    ext: str,
    data: bytes,
    opts: IngestionOptions,
    artifacts_path: Path | None,
) -> IngestedDocument:
    if not is_docling_available():
        raise DoclingNotInstalledError(
            f"Converting `{ext}` files requires the optional `ingest` extra. Run: `{DOCLING_INSTALL_HINT}`"
        )
    if opts.do_ocr and ext == ".pdf" and not is_ocr_available():
        raise DoclingNotInstalledError(
            f"OCR requires the optional `ingest-ocr` extra. Run: `{OCR_INSTALL_HINT}`"
        )

    base_models = importlib.import_module("docling.datamodel.base_models")

    t0 = time.perf_counter()
    converter = _get_docling_converter(
        opts.do_ocr,
        opts.do_table_structure,
        str(artifacts_path) if artifacts_path else None,
    )
    result = converter.convert(
        base_models.DocumentStream(name=safe_name, stream=io.BytesIO(data)),
        max_num_pages=max(1, int(opts.max_pages)),
        max_file_size=max(1024, int(opts.max_file_size_bytes)),
    )
    dl_doc = result.document
    pages = getattr(dl_doc, "pages", None)
    tables = getattr(dl_doc, "tables", None)
    return _build_ingested_doc(
        doc_source=safe_name,
        markdown=str(dl_doc.export_to_markdown() or "").strip(),
        engine="docling",
        source_format=ext,
        file_size_bytes=len(data),
        page_count=len(pages)
        if isinstance(pages, (dict, list, tuple)) and pages
        else 1,
        table_count=len(tables) if isinstance(tables, (list, tuple)) else 0,
        latency_ms=(time.perf_counter() - t0) * 1000.0,
        ocr_enabled=opts.do_ocr,
        table_structure_enabled=opts.do_table_structure,
        naive_text=extract_naive_text_from_bytes(
            safe_name, data, max_pages=max(1, int(opts.max_pages))
        ),
        docling_document=dl_doc,
    )


def ingest_bytes(
    filename: str,
    data: bytes,
    options: IngestionOptions | None = None,
) -> IngestedDocument:
    """Ingest local uploaded bytes into normalized Markdown and diagnostics."""
    opts = options or IngestionOptions()
    safe_name, ext = _validate_filename(filename)
    _validate_payload(ext, data, max(1024, int(opts.max_file_size_bytes)))
    artifacts_path = _resolve_artifacts_path(opts.artifacts_path)

    use_docling = ext in (".pdf", ".docx") or (
        ext in (".html", ".htm")
        and opts.prefer_docling_for_html
        and is_docling_available()
    )
    cache_key = (
        safe_name,
        hashlib.sha256(data).hexdigest(),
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
        is_html = ext in (".html", ".htm")
        doc = _build_ingested_doc(
            doc_source=safe_name,
            markdown=_html_to_markdown(raw_text) if is_html else raw_text,
            engine="native-html"
            if is_html
            else ("native-markdown" if ext in (".md", ".markdown") else "native-text"),
            source_format=ext,
            file_size_bytes=len(data),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            naive_text=_strip_html_naive(raw_text) if is_html else raw_text,
        )

    if cache_key not in _INGEST_CACHE and len(_INGEST_CACHE) >= _MAX_INGEST_CACHE:
        _INGEST_CACHE.pop(next(iter(_INGEST_CACHE)))
    _INGEST_CACHE[cache_key] = doc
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
    safe_name, _ = _validate_filename(file_path.name)
    try:
        st = file_path.stat()
    except OSError as exc:
        raise IngestionValidationError(
            f"File not found or unreadable: {raw!r}"
        ) from exc
    if not stat.S_ISREG(st.st_mode):
        raise IngestionValidationError(f"Path must be a regular file: {raw!r}")
    opts = options or IngestionOptions()
    max_bytes = max(1024, int(opts.max_file_size_bytes))
    if st.st_size > max_bytes:
        raise IngestionValidationError(
            f"File size ({st.st_size:,} bytes) exceeds limit ({max_bytes:,} bytes)."
        )
    with file_path.open("rb") as fh:
        payload = fh.read(max_bytes + 1)
    return ingest_bytes(safe_name, payload, options=opts)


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


def _split_markdown_blocks(section: str) -> list[str]:
    """Split a Markdown section on blank lines without tearing fenced code blocks."""
    blocks: list[str] = []
    cur: list[str] = []
    fence: str | None = None
    for line in section.splitlines():
        fence, _ = update_fence_state(line, fence)
        if not line.strip() and fence is None:
            if block := "\n".join(cur).strip():
                blocks.append(block)
            cur.clear()
        else:
            cur.append(line)
    if block := "\n".join(cur).strip():
        blocks.append(block)
    return blocks


def _chunk_table_atomic_fallback(
    markdown: str, max_tokens: int, doc_source: str
) -> list[Chunk]:
    """Heading-contextualized, table-atomic fallback mirroring HybridChunker semantics."""
    if not markdown.strip():
        return []
    max_chars = max(180, int(max_tokens) * 4)
    dept, year = infer_doc_metadata(doc_source)
    chunks: list[Chunk] = []

    def _emit(parts: list[str], title: str, raw_start: int, parent_text: str) -> None:
        body = "\n\n".join(parts).strip()
        if len(body) < MIN_CHUNK_CHARS:
            return
        text = body if body.startswith("#") else f"{title}\n{body}"
        s_pos, e_pos = _locate_span(markdown, body, raw_start)
        chunks.append(
            Chunk(
                len(chunks) + 1,
                doc_source,
                title,
                text,
                s_pos,
                e_pos,
                0,
                dept,
                year,
                parent_text=parent_text,
            )
        )

    for title, raw_start, raw_end in iter_markdown_sections(markdown):
        section = markdown[raw_start:raw_end].strip()
        if len(section) < MIN_CHUNK_CHARS:
            continue
        buf: list[str] = []

        for block in _split_markdown_blocks(section):
            if extract_markdown_tables(block):
                if buf:
                    _emit(buf, title, raw_start, section)
                    buf = []
                _emit([block], title, raw_start, section)
                continue
            if buf and sum(len(p) + 2 for p in buf) + len(block) > max_chars:
                _emit(buf, title, raw_start, section)
                buf = []
            buf.append(block)
        if buf:
            _emit(buf, title, raw_start, section)
    return chunks


def chunk_with_docling_hybrid(
    doc: IngestedDocument, max_tokens: int = 320
) -> list[Chunk]:
    """Chunk via Docling `HybridChunker` when live, else snapshot or table-atomic fallback."""
    max_tokens = max(48, min(1024, int(max_tokens)))
    dept, year = infer_doc_metadata(doc.doc_source)

    if doc.docling_document is not None and is_docling_available():
        try:
            chunker = _get_hybrid_chunker(max_tokens)
            cursor, out = 0, []
            for raw_ch in chunker.chunk(dl_doc=doc.docling_document):
                text = chunker.contextualize(chunk=raw_ch).strip()
                if len(text) < MIN_CHUNK_CHARS:
                    continue
                headings = (
                    getattr(getattr(raw_ch, "meta", None), "headings", None) or []
                )
                section = (
                    " > ".join(str(h) for h in headings if h)
                    or f"Hybrid #{len(out) + 1}"
                )
                s_pos, e_pos = _locate_span(
                    doc.markdown, getattr(raw_ch, "text", text), cursor
                )
                cursor = max(cursor, s_pos)
                out.append(
                    Chunk(
                        len(out) + 1,
                        doc.doc_source,
                        section,
                        text,
                        s_pos,
                        e_pos,
                        0,
                        dept,
                        year,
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
            dataclasses.replace(c, chunk_id=i + 1)
            for i, c in enumerate(doc.prebuilt_hybrid_chunks)
        ]
    return _chunk_table_atomic_fallback(doc.markdown, max_tokens, doc.doc_source)


def audit_chunking_strategies(
    doc: IngestedDocument,
    chunk_size: int = 380,
    chunk_overlap: int = 50,
    max_tokens: int = 320,
) -> list[ChunkingStrategyAudit]:
    """Compare Fixed, Markdown Section-Aware, and Docling HybridChunker on structure preservation."""
    table_rows = [
        [
            re.sub(r"\s+", " ", row).strip()
            for row in tbl.splitlines()
            if row.strip() and not _TABLE_SEP_RE.match(row)
        ]
        for tbl in extract_markdown_tables(doc.markdown)
    ]
    strategies = (
        (
            "Fixed-Character Window",
            chunk_document(
                doc.markdown, "fixed", chunk_size, chunk_overlap, doc.doc_source
            ),
        ),
        (
            "Markdown Section-Aware",
            chunk_document(
                doc.markdown, "markdown", chunk_size, chunk_overlap, doc.doc_source
            ),
        ),
        (
            "Docling HybridChunker",
            chunk_with_docling_hybrid(doc, max_tokens=max_tokens),
        ),
    )
    audits: list[ChunkingStrategyAudit] = []
    for name, chunks in strategies:
        norm_chunks = [re.sub(r"\s+", " ", c.text) for c in chunks]
        intact = 0
        for rows in table_rows:
            if rows and any(all(r in nc for r in rows) for nc in norm_chunks):
                intact += 1
            elif len(rows) > 1:
                data_cells = [
                    cell.strip()
                    for row in rows[1:]
                    for cell in row.strip("|").split("|")
                    if len(cell.strip()) >= 3
                ]
                if data_cells and any(
                    all(cell in nc for cell in data_cells) for nc in norm_chunks
                ):
                    intact += 1
        with_headings = sum(
            1
            for c in chunks
            if c.section_title
            and not c.section_title.startswith(("Window #", "Introduction"))
        )
        audits.append(
            ChunkingStrategyAudit(
                strategy_name=name,
                chunk_count=len(chunks),
                avg_chars=round(
                    sum(c.char_length for c in chunks) / max(1, len(chunks)), 1
                ),
                intact_tables=intact,
                split_tables=max(0, len(table_rows) - intact),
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
        hybrid = [
            Chunk(
                i + 1,
                safe_name,
                str(item.get("section_title", f"Hybrid #{i + 1}")),
                str(item["text"]),
                int(item.get("start_char", 0)),
                int(item.get("end_char", 0)),
                0,
                dept,
                year,
            )
            for i, item in enumerate(raw.get("hybrid_chunks", []))
            if item.get("text")
        ]
        md = str(raw["docling_markdown"])
        return _build_ingested_doc(
            doc_source=safe_name,
            markdown=md,
            engine="docling-snapshot",
            source_format=ext,
            file_size_bytes=int(
                raw.get(
                    "file_size_bytes",
                    file_path.stat().st_size if file_path.is_file() else len(md),
                )
            ),
            page_count=int(raw.get("page_count", 1)),
            table_count=int(raw.get("table_count", 0)),
            latency_ms=float(raw.get("latency_ms", 0.0)),
            ocr_enabled=bool(raw.get("ocr_enabled", False)),
            table_structure_enabled=bool(raw.get("table_structure_enabled", True)),
            is_snapshot=True,
            naive_text=str(raw.get("naive_text", "")),
            prebuilt_hybrid_chunks=hybrid,
        )

    if file_path.is_file() and ext in NATIVE_EXTENSIONS:
        return ingest_file(file_path, options=options)
    raise IngestionValidationError(
        f"Sample ingestion file or snapshot not found: {safe_name!r}"
    )
