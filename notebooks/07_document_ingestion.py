import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="RAG Tutor 07: Document Ingestion & Docling")


@app.cell
def _():
    import html
    import sys
    from pathlib import Path

    import marimo as mo

    _src_dir = Path(__file__).resolve().parents[1] / "src"
    if str(_src_dir) not in sys.path:
        sys.path.insert(0, str(_src_dir))

    from rag_tutor import (
        DOCLING_INSTALL_HINT,
        OCR_INSTALL_HINT,
        CrossEncoderReranker,
        DoclingNotInstalledError,
        DuckDBVectorStore,
        HybridSearchEngine,
        IngestionOptions,
        IngestionValidationError,
        audit_chunking_strategies,
        build_ingestion_pipeline_mermaid,
        build_rag_prompt,
        chunk_document,
        extract_markdown_tables,
        get_default_client,
        get_default_embedder,
        get_docling_version,
        ingest_bytes,
        is_docling_available,
        is_ocr_available,
        list_sample_ingest_files,
        load_sample_ingestion,
        render_ab_arena_comparison_svg,
        render_chunk_timeline_svg,
        render_ingestion_audit_svg,
        sanitize_markdown_preview,
    )

    docling_ok = is_docling_available()
    ocr_ok = is_ocr_available()
    docling_ver = get_docling_version()
    sample_files = list_sample_ingest_files()
    llm_client = get_default_client()
    embedder = get_default_embedder()
    reranker = CrossEncoderReranker()
    return (
        DOCLING_INSTALL_HINT,
        OCR_INSTALL_HINT,
        DoclingNotInstalledError,
        DuckDBVectorStore,
        HybridSearchEngine,
        IngestionOptions,
        IngestionValidationError,
        audit_chunking_strategies,
        build_ingestion_pipeline_mermaid,
        build_rag_prompt,
        chunk_document,
        docling_ok,
        docling_ver,
        embedder,
        extract_markdown_tables,
        html,
        ingest_bytes,
        llm_client,
        load_sample_ingestion,
        mo,
        ocr_ok,
        render_ab_arena_comparison_svg,
        render_chunk_timeline_svg,
        render_ingestion_audit_svg,
        reranker,
        sample_files,
        sanitize_markdown_preview,
    )


@app.cell
def _(docling_ok, llm_client, mo, sample_files):
    is_online, _models, llm_status = llm_client.check_health()
    _opts = _models or ["educational-fallback"]
    model_dropdown = mo.ui.dropdown(
        options=_opts, value=_opts[0], label="Llama.app Model:"
    )
    thinking_toggle = mo.ui.switch(value=False, label="Enable Thinking")

    _sample_names = list(sample_files.keys()) or ["apollo_architecture_report.pdf"]
    sample_picker = mo.ui.dropdown(
        options=_sample_names,
        value=_sample_names[0],
        label="Bundled Messy Sample:",
    )
    upload_ctl = mo.ui.file(
        filetypes=[".pdf", ".docx", ".html", ".htm", ".md", ".txt"],
        multiple=False,
        kind="area",
        label="Or Upload a Local File (.md/.txt/.html natively; .pdf/.docx with `--extra ingest`)",
    )
    table_structure_ctl = mo.ui.switch(value=True, label="TableFormer Tables")
    ocr_ctl = mo.ui.switch(value=False, label="OCR (Scanned PDFs)")
    live_mode_ctl = mo.ui.switch(
        value=docling_ok,
        label="Live Docling (OFF = Offline Snapshot)",
    )
    return (
        is_online,
        live_mode_ctl,
        llm_status,
        model_dropdown,
        ocr_ctl,
        sample_picker,
        table_structure_ctl,
        thinking_toggle,
        upload_ctl,
    )


@app.cell
def _(
    DoclingNotInstalledError,
    IngestionOptions,
    IngestionValidationError,
    ingest_bytes,
    live_mode_ctl,
    load_sample_ingestion,
    ocr_ctl,
    sample_picker,
    table_structure_ctl,
    upload_ctl,
):
    _opts = IngestionOptions(
        do_ocr=ocr_ctl.value,
        do_table_structure=table_structure_ctl.value,
    )
    ingest_error = ""
    if upload_ctl.value:
        _up = upload_ctl.value[0]
        try:
            ingested_doc = ingest_bytes(_up.name, _up.contents, options=_opts)
        except (
            DoclingNotInstalledError,
            IngestionValidationError,
            RuntimeError,
        ) as _exc:
            ingest_error = str(_exc)
            ingested_doc = load_sample_ingestion(
                sample_picker.value, use_live_docling=False, options=_opts
            )
    else:
        try:
            ingested_doc = load_sample_ingestion(
                sample_picker.value,
                use_live_docling=live_mode_ctl.value,
                options=_opts,
            )
        except (
            DoclingNotInstalledError,
            IngestionValidationError,
            RuntimeError,
        ) as _exc:
            ingest_error = str(_exc)
            ingested_doc = load_sample_ingestion(
                sample_picker.value, use_live_docling=False, options=_opts
            )
    return ingest_error, ingested_doc


@app.cell
def _(ingested_doc, mo):
    chunk_size_ctl = mo.ui.slider(
        200, 700, step=20, value=380, label="Max Chunk Size (chars):"
    )
    chunk_overlap_ctl = mo.ui.slider(
        0, 120, step=10, value=50, label="Overlap (chars):"
    )
    hybrid_tokens_ctl = mo.ui.slider(
        96, 512, step=32, value=320, label="HybridChunker Max Tokens:"
    )
    rag_strategy_ctl = mo.ui.dropdown(
        options=["Docling HybridChunker", "Markdown Section-Aware"],
        value="Docling HybridChunker",
        label="Index B Chunking Strategy:",
    )
    _default_q = (
        "What is the target P95 latency and quality floor for SLO-RERANK-30MS?"
        if "rag_ops_brief" in ingested_doc.doc_source
        else "What is the Table F1 score and P95 latency for TABLE-SLICE-09 vs DOCLING-TF-94?"
    )
    query_input = mo.ui.text(
        value=_default_q,
        label="Ask Both Indexes (Naive Raw Extraction vs. Docling Structured Ingestion):",
        full_width=True,
    )
    return (
        chunk_overlap_ctl,
        chunk_size_ctl,
        hybrid_tokens_ctl,
        query_input,
        rag_strategy_ctl,
    )


@app.cell
def _(
    DOCLING_INSTALL_HINT,
    DuckDBVectorStore,
    HybridSearchEngine,
    OCR_INSTALL_HINT,
    audit_chunking_strategies,
    build_ingestion_pipeline_mermaid,
    build_rag_prompt,
    chunk_document,
    chunk_overlap_ctl,
    chunk_size_ctl,
    docling_ok,
    docling_ver,
    embedder,
    extract_markdown_tables,
    html,
    hybrid_tokens_ctl,
    ingest_error,
    ingested_doc,
    is_online,
    live_mode_ctl,
    llm_client,
    llm_status,
    mo,
    model_dropdown,
    ocr_ctl,
    ocr_ok,
    query_input,
    rag_strategy_ctl,
    render_ab_arena_comparison_svg,
    render_chunk_timeline_svg,
    render_ingestion_audit_svg,
    reranker,
    sample_picker,
    sanitize_markdown_preview,
    table_structure_ctl,
    thinking_toggle,
    upload_ctl,
):
    audits = audit_chunking_strategies(
        ingested_doc,
        chunk_size=chunk_size_ctl.value,
        chunk_overlap=chunk_overlap_ctl.value,
        max_tokens=hybrid_tokens_ctl.value,
    )
    _by_name = {a.strategy_name: a for a in audits}
    _active_audit = _by_name.get(rag_strategy_ctl.value, audits[-1])
    _md_audit = _by_name["Markdown Section-Aware"]

    # Section 3: End-to-end Naive vs. Docling DuckDB retrieval comparison
    _naive_src = ingested_doc.naive_text or ingested_doc.markdown
    _naive_chunks = chunk_document(
        _naive_src,
        strategy="fixed",
        chunk_size=chunk_size_ctl.value,
        chunk_overlap=chunk_overlap_ctl.value,
        doc_source=f"naive::{ingested_doc.doc_source}",
    )
    _docling_chunks = list(_active_audit.chunks)
    _q = query_input.value.strip()

    def _run_index(chunks):
        if not chunks or not _q:
            return [], "Enter a query to compare retrieval quality."
        with DuckDBVectorStore(
            embedding_dim=embedder.dim, embed_fn=embedder.embed
        ) as _st:
            _st.index_chunks(chunks, replace=True)
            _s1 = HybridSearchEngine(_st).search(_q, top_k=8, alpha=0.45)
            _reranked = reranker.rerank(_q, _s1, top_k=3)
        _ctx = [
            f"[Chunk #{c.chunk_id} | {c.section_title}]\n{c.text}" for c in _reranked
        ]
        _sys, _usr = build_rag_prompt(_q, _ctx, cite_chunks=True)
        _ans = llm_client.generate(
            system_prompt=_sys,
            user_prompt=_usr,
            model=model_dropdown.value,
            enable_thinking=thinking_toggle.value,
            retrieved_context=[c.text for c in _reranked],
        )
        return _reranked, _ans.content

    _naive_hits, _naive_ans = _run_index(_naive_chunks)
    _docling_hits, _docling_ans = _run_index(_docling_chunks)

    _ab_html = render_ab_arena_comparison_svg(
        baseline_hits=[(c.text, c.rerank_score) for c in _naive_hits],
        prod_chunks=[
            (f"Chunk #{c.chunk_id} ({c.section_title})", c.rerank_score, c.text)
            for c in _docling_hits
        ],
        left_title="📄 Index A: Naive Raw Text + Fixed Chunks",
        right_title=f"✨ Index B: Docling + {rag_strategy_ctl.value}",
    )

    def _render_chunk_cards(chunks):
        _borders = ("#f59e0b", "#38bdf8", "#2dd4bf", "#c084fc")
        return mo.Html(
            "".join(
                f'<div style="background:#0f172a;border-left:4px solid {_borders[i % 4]};'
                f'padding:9px 12px;margin-bottom:8px;border-radius:6px;color:#f1f5f9;font-size:12.5px;">'
                f'<div style="font-weight:700;color:{_borders[i % 4]};margin-bottom:4px;">'
                f"Chunk #{c.chunk_id} · {html.escape(c.section_title)} ({c.char_length} chars)</div>"
                f'<pre style="margin:0;white-space:pre-wrap;font-family:ui-monospace,monospace;font-size:12px;">'
                f"{html.escape(c.text)}</pre></div>"
                for i, c in enumerate(chunks)
            )
        )

    _tables = extract_markdown_tables(ingested_doc.markdown)
    _tables_md = (
        "\n\n---\n\n".join(
            f"### Extracted Table #{i + 1}\n\n{sanitize_markdown_preview(t)}"
            for i, t in enumerate(_tables)
        )
        if _tables
        else "*No Markdown tables detected in this document.*"
    )
    _docling_badge = (
        f"🟢 **docling-slim `{docling_ver}` Installed**"
        if docling_ok
        else f"🟡 **Offline Snapshot & Native Mode** *(run `{DOCLING_INSTALL_HINT}` for live PDF/DOCX)*"
    )
    _ocr_badge = (
        "🟢 RapidOCR Ready"
        if ocr_ok
        else f"⚪ OCR Off *(optional: `{OCR_INSTALL_HINT}`)*"
    )
    _llm_badge = (
        "🟢 **Llama.app Connected**" if is_online else "🟡 **Offline Fallback Active**"
    )

    _alerts = []
    if ingest_error:
        _alerts.append(
            mo.callout(
                mo.md(f"**Ingestion notice:** {html.escape(ingest_error)}"), kind="warn"
            )
        )
    for _w in ingested_doc.warnings:
        _alerts.append(
            mo.callout(mo.md(f"**Warning:** {html.escape(_w)}"), kind="warn")
        )

    _diff_tabs = mo.ui.tabs(
        {
            "🔍 Side-by-Side: Naive Raw vs. Docling Markdown": mo.hstack(
                [
                    mo.callout(
                        mo.Html(
                            '<div style="font-weight:700;margin-bottom:6px;">Naive Raw Extraction (Interleaved Columns / Chrome)</div>'
                            f'<pre style="white-space:pre-wrap;font-size:12px;max-height:360px;overflow:auto;">'
                            f"{html.escape(_naive_src)}</pre>"
                        ),
                        kind="warn",
                    ),
                    mo.callout(
                        mo.Html(
                            f'<div style="font-weight:700;margin-bottom:6px;">Structured Markdown ({html.escape(ingested_doc.engine)})</div>'
                            f'<pre style="white-space:pre-wrap;font-size:12px;max-height:360px;overflow:auto;">'
                            f"{html.escape(ingested_doc.markdown)}</pre>"
                        ),
                        kind="success",
                    ),
                ],
                widths="equal",
                gap=2,
            ),
            "📖 Rendered Markdown Preview": mo.md(
                sanitize_markdown_preview(ingested_doc.markdown)
            ),
            f"📊 Extracted Tables ({len(_tables)})": mo.md(_tables_md),
        }
    )

    _chunk_tabs = mo.ui.tabs(
        {
            f"✨ Docling HybridChunker ({len(_by_name['Docling HybridChunker'].chunks)})": _render_chunk_cards(
                _by_name["Docling HybridChunker"].chunks
            ),
            f"📑 Markdown Section-Aware ({len(_md_audit.chunks)})": _render_chunk_cards(
                _md_audit.chunks
            ),
            f"📏 Fixed-Character Window ({len(_by_name['Fixed-Character Window'].chunks)})": _render_chunk_cards(
                _by_name["Fixed-Character Window"].chunks
            ),
            "🗺️ Markdown Chunk Minimap": mo.Html(
                render_chunk_timeline_svg(
                    raw_text=ingested_doc.markdown,
                    chunks=list(_md_audit.chunks),
                    strategy_name="Markdown Section-Aware",
                    target_chunk_size=chunk_size_ctl.value,
                )
            ),
        }
    )

    _kpis = mo.hstack(
        [
            mo.stat(
                value=ingested_doc.engine,
                label="Active Ingestion Engine",
                caption="Pre-computed offline snapshot"
                if ingested_doc.is_snapshot
                else f"{ingested_doc.latency_ms:.1f} ms live",
                bordered=True,
            ),
            mo.stat(
                value=f"{ingested_doc.page_count}p · {ingested_doc.file_size_bytes:,} B",
                label="Document Size",
                caption=f"Source: {ingested_doc.doc_source}",
                bordered=True,
            ),
            mo.stat(
                value=f"{ingested_doc.heading_count} H · {ingested_doc.table_count} Tbl",
                label="Preserved Structure",
                caption=f"{ingested_doc.word_count} words · {ingested_doc.char_count:,} chars",
                bordered=True,
            ),
        ],
        widths="equal",
        gap=2,
    )

    mo.vstack(
        [
            mo.md(
                f"""
                # 📄 RAG Tutor — Notebook 7: Stage-0 Document Ingestion & Docling
                ### *Turning Multi-Column PDFs, Tables & Messy HTML into High-Signal RAG Chunks*

                Real-world RAG pipelines rarely start with clean Markdown. Naive PDF/HTML extractors scramble two-column
                reading order, flatten tables into ambiguous strings, and inject `<nav>`/`<footer>` noise into Chunk #1.
                **Docling** runs locally with layout models + **TableFormer** to export structured Markdown and
                table-preserving `HybridChunker` chunks.

                **Ingestion**: {_docling_badge} · {_ocr_badge}
                **LLM Backend**: {_llm_badge} — _{html.escape(llm_status)}_
                """
            ),
            mo.hstack(
                [sample_picker, model_dropdown, thinking_toggle], justify="start", gap=2
            ),
            mo.hstack(
                [live_mode_ctl, table_structure_ctl, ocr_ctl], justify="start", gap=3
            ),
            upload_ctl,
            *_alerts,
            mo.md("---\n## 1. Naive Extraction vs. Layout-Aware Docling Parsing"),
            mo.mermaid(
                build_ingestion_pipeline_mermaid(
                    ingested_doc,
                    chunk_strategy=rag_strategy_ctl.value,
                    total_chunks=len(_docling_chunks),
                )
            ),
            _kpis,
            _diff_tabs,
            mo.md(
                "---\n## 2. Structure-Aware Chunking Arena (Fixed vs. Markdown vs. HybridChunker)"
            ),
            mo.hstack(
                [chunk_size_ctl, chunk_overlap_ctl, hybrid_tokens_ctl],
                justify="start",
                gap=2,
            ),
            mo.Html(render_ingestion_audit_svg(ingested_doc, audits)),
            _chunk_tabs,
            mo.md(
                "---\n## 3. Downstream RAG Proof: Naive Index vs. Docling Index\n"
                "*(Uses DuckDB `FLOAT[128]` cosine + Python BM25 + deterministic lexical reranker proxy so this comparison runs reproducibly offline.)*"
            ),
            mo.hstack([rag_strategy_ctl], justify="start"),
            query_input,
            mo.Html(_ab_html),
            mo.hstack(
                [
                    mo.callout(
                        mo.vstack(
                            [
                                mo.md(
                                    "**📄 Index A Answer (Naive Raw Extraction + Fixed Chunks)**"
                                ),
                                mo.Html(
                                    f'<div style="white-space:pre-wrap;">{html.escape(_naive_ans)}</div>'
                                ),
                            ]
                        ),
                        kind="warn",
                    ),
                    mo.callout(
                        mo.vstack(
                            [
                                mo.md(
                                    f"**✨ Index B Answer (Docling + {html.escape(rag_strategy_ctl.value)})**"
                                ),
                                mo.Html(
                                    f'<div style="white-space:pre-wrap;">{html.escape(_docling_ans)}</div>'
                                ),
                            ]
                        ),
                        kind="success",
                    ),
                ],
                widths="equal",
                gap=2,
            ),
        ]
    )


if __name__ == "__main__":
    app.run()
