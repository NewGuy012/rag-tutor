import marimo

__generated_with = "0.10.0"
app = marimo.App(
    width="medium", app_title="RAG Tutor 05: Advanced Graph, Hybrid & Modular RAG"
)


@app.cell
def _():
    import html
    import sys
    from pathlib import Path

    import marimo as mo

    _repo_root = Path(__file__).resolve().parents[1]
    _src_dir = _repo_root / "src"
    if str(_src_dir) not in sys.path:
        sys.path.insert(0, str(_src_dir))

    from rag_tutor import (
        DuckDBVectorStore,
        HybridSearchEngine,
        KnowledgeGraphStore,
        ModularRAGConfig,
        ModularRAGPipeline,
        build_modular_rag_mermaid,
        build_parent_child_chunks,
        contextualize_chunks,
        get_default_client,
        load_sample_markdown_corpus,
        render_context_strategy_comparison_svg,
        render_fusion_comparison_svg,
        render_graph_communities_svg,
        render_subgraph_traversal_svg,
    )

    sample_docs_dir = _repo_root / "data" / "sample_docs"
    raw_sample_docs = {
        p.name: p.read_text(encoding="utf-8")
        for p in sorted(sample_docs_dir.glob("*.md"))
    }
    llm_client = get_default_client()
    corpus_chunks = load_sample_markdown_corpus(
        strategy="markdown", chunk_size=480, chunk_overlap=70
    )
    store = DuckDBVectorStore()
    store.index_chunks(corpus_chunks)
    hybrid_engine = HybridSearchEngine(store)
    graph_store = KnowledgeGraphStore(corpus_chunks)
    modular_pipeline = ModularRAGPipeline(
        store=store,
        chunks=corpus_chunks,
        hybrid_engine=hybrid_engine,
        graph_store=graph_store,
        llm_client=llm_client,
    )
    metadata_vals = store.list_metadata_values()
    return (
        DuckDBVectorStore,
        HybridSearchEngine,
        ModularRAGConfig,
        build_modular_rag_mermaid,
        build_parent_child_chunks,
        contextualize_chunks,
        corpus_chunks,
        graph_store,
        html,
        hybrid_engine,
        llm_client,
        metadata_vals,
        mo,
        modular_pipeline,
        raw_sample_docs,
        render_context_strategy_comparison_svg,
        render_fusion_comparison_svg,
        render_graph_communities_svg,
        render_subgraph_traversal_svg,
        store,
    )


@app.cell
def _(llm_client, mo):
    is_online, _models, status_msg = llm_client.check_health()
    _opts = _models or ["educational-fallback"]
    model_dropdown = mo.ui.dropdown(
        options=_opts,
        value=_opts[0],
        label="Llama.app Model (`/v1/models`):",
    )
    thinking_toggle = mo.ui.switch(value=False, label="Enable Thinking")
    return is_online, model_dropdown, status_msg, thinking_toggle


@app.cell
def _(
    corpus_chunks,
    graph_store,
    html,
    is_online,
    mo,
    model_dropdown,
    status_msg,
    thinking_toggle,
):
    _badge = (
        "🟢 **Llama.app Connected**"
        if is_online
        else "🟡 **Offline Educational Fallback Active**"
    )
    mo.vstack(
        [
            mo.md(
                """
                # 🕸️ RAG Tutor — Notebook 5: Advanced Graph, Hybrid & Modular RAG
                ### *Parallel Retrieval, Score Fusion (RRF vs. Convex), Query Expansion (`HyDE` & `Multi-Query`) & Knowledge Graphs*

                Modern production retrieval goes far beyond a single vector lookup. **Modular RAG** combines
                multiple specialized retrieval engines in parallel, normalizes and merges their rankings, and
                wraps retrieval in pre- and post-retrieval refinement stages:

                1. **Stage 1 — Parallel Retrieval & GraphRAG Spectrum**: **Dense + Sparse** (`BM25` / `SPLADE`), **Local Triple KG-RAG vs. Global Community GraphRAG**, and **Vector + SQL/Metadata Filtering**.
                2. **Stage 2 — Score Fusion**: **Weighted RRF (`RRF-K60`)** vs. **Min-Max Convex Combination** (`α * norm_vector + (1 - α) * norm_bm25`) and **DBSF** notes.
                3. **Stage 3 — Contextual Retrieval, Parent-Child ("Small-to-Big") & Late Chunking**: Fix isolated-chunk context loss at index and synthesis time.
                4. **Stage 4 — Full Modular Composer**: Wire **Query Expansion (`HyDE` & `Multi-Query`)**, **Local/Global GraphRAG**, **Parent-Section Expansion**, and the **Stage-2 Reranker Proxy**.
                """
            ),
            mo.md(
                f"---\n**Corpus Loaded**: `{len(corpus_chunks)}` chunks indexed in DuckDB (`FLOAT[128]` + Python BM25) · `{len(graph_store.triples)}` Knowledge Graph triples · `{len(graph_store.detect_communities())}` thematic communities\n\n"
                f"**Local LLM Backend**: {_badge} — _{html.escape(status_msg)}_"
            ),
            mo.hstack([model_dropdown, thinking_toggle], justify="start", gap=2),
        ]
    )


@app.cell
def _(metadata_vals, mo):
    parallel_query_input = mo.ui.text(
        value="How does DuckDB combine vector search with RRF-K60, GraphRAG triples, and Cross-Encoder reranking?",
        label="Stage 1 Parallel Retrieval Query:",
        full_width=True,
    )
    dept_options = {
        "All Departments": "all",
        **{d: d for d in metadata_vals["departments"]},
    }
    dept_filter = mo.ui.dropdown(
        options=dept_options,
        value="All Departments",
        label="SQL Metadata Filter (`department`):",
    )
    min_year_filter = mo.ui.slider(
        start=2024,
        stop=2026,
        step=1,
        value=2024,
        label="SQL Filter (`updated_year >=`):",
    )
    graph_mode_ctl = mo.ui.dropdown(
        options={
            "Local 1–2 Hop Entity BFS (Targeted)": "local",
            "Global Community Summaries (GraphRAG)": "global",
        },
        value="Local 1–2 Hop Entity BFS (Targeted)",
        label="GraphRAG Retrieval Mode:",
    )
    graph_hops_ctl = mo.ui.slider(
        start=1,
        stop=2,
        step=1,
        value=2,
        label="Local KG Max Hops:",
    )
    return (
        dept_filter,
        dept_options,
        graph_hops_ctl,
        graph_mode_ctl,
        min_year_filter,
        parallel_query_input,
    )


@app.cell
def _(
    dept_filter,
    graph_hops_ctl,
    graph_mode_ctl,
    graph_store,
    html,
    min_year_filter,
    mo,
    parallel_query_input,
    render_graph_communities_svg,
    render_subgraph_traversal_svg,
    store,
):
    def _rank_rows(hits, fmt: str) -> str:
        return (
            "\n".join(
                f"| **#{i + 1}** | Chunk #{r.chunk_id} | `{r.score:{fmt}}` | `{html.escape(r.doc_source)}` > **{html.escape(r.section_title).replace('|', '\\|')}** |"
                for i, r in enumerate(hits)
            )
            or "| — | — | — | _Enter a query to search_ |"
        )

    _q = parallel_query_input.value
    _dense_hits = store.search_vector(_q, top_k=5)
    _sparse_hits = store.search_bm25(_q, top_k=5)
    _filtered_hits = store.search_vector(
        _q,
        top_k=5,
        department=dept_filter.value,
        min_year=min_year_filter.value,
    )
    _sql_str, _sql_params = store.build_filtered_vector_sql(
        department=dept_filter.value,
        min_year=min_year_filter.value,
    )

    _dense_rows = _rank_rows(_dense_hits, ".4f")
    _sparse_rows = _rank_rows(_sparse_hits, ".3f")

    if graph_mode_ctl.value == "global":
        _comm_res = graph_store.search_global(_q, top_k_communities=4)
        _comm_rows = (
            "\n".join(
                f"| **#{c.community_id}** | `{html.escape(c.title).replace('|', '\\|')}` | {len(c.triples)} | {len(c.source_chunk_ids)} | `{sc:.2f}` | {html.escape(c.summary).replace('|', '\\|')} |"
                for c, sc in _comm_res
            )
            or "| — | _No communities matched_ | — | — | — | _Try a thematic query like 'Summarize the main themes across all documents'_ |"
        )
        _graph_tab = mo.vstack(
            [
                mo.md(
                    "**Global Community GraphRAG** partitions KG entities into hub-seeded thematic clusters and scores their summaries for corpus-wide questions "
                    "(try typing: *\"Summarize the main themes across all documents\"*)."
                ),
                mo.Html(render_graph_communities_svg(_comm_res)),
                mo.md(
                    "| ID | Community Theme | Triples | Chunks | Score | Grounded Summary |\n"
                    "| :--- | :--- | :--- | :--- | :--- | :--- |\n" + _comm_rows
                ),
            ]
        )
    else:
        _graph_res = graph_store.search(_q, max_hops=graph_hops_ctl.value)
        _graph_svg = render_subgraph_traversal_svg(_graph_res)
        _triple_rows = (
            "\n".join(
                f"| **{hop}-hop** | `{html.escape(t.subject).replace('|', '\\|')}` | `--[{html.escape(t.predicate).replace('|', '\\|')}]-->` | `{html.escape(t.obj).replace('|', '\\|')}` | Chunk #{t.source_chunk_id} (`{html.escape(t.doc_source)}`) |"
                for t, hop in _graph_res.matched_triples
            )
            or "| — | _No triples matched_ | — | — | — |"
        )
        _graph_tab = mo.vstack(
            [
                mo.md(
                    f"**Local Entity-Triple KG-RAG** — **Seed Entities Matched**: {', '.join(f'`{html.escape(s)}`' for s in _graph_res.seed_entities) or '_None_'}"
                ),
                mo.Html(_graph_svg),
                mo.md(
                    "| Hop | Subject | Predicate | Object | Grounded Source Chunk |\n"
                    "| :--- | :--- | :--- | :--- | :--- |\n" + _triple_rows
                ),
            ]
        )

    _sql_rows = (
        "\n".join(
            f"| **#{i + 1}** | Chunk #{r.chunk_id} | `{html.escape(r.department)}` | `{r.updated_year}` | `{r.score:.4f}` | `{html.escape(r.doc_source)}` > {html.escape(r.section_title).replace('|', '\\|')} |"
            for i, r in enumerate(_filtered_hits)
        )
        or "| — | — | _No rows matched SQL filter_ | — | — | — |"
    )

    _tabs = mo.ui.tabs(
        {
            "1️⃣ Dense + Sparse Search": mo.md(
                "**Dense Vector Search** (`DuckDB FLOAT[128]`) captures conceptual meaning and synonyms, "
                "while **Sparse Search** (`Okapi BM25` in Python over DuckDB rows) catches exact codes, identifiers, and acronyms.\n\n"
                "| Dense Rank | Chunk | Cosine Score | Source Section |\n"
                "| :--- | :--- | :--- | :--- |\n"
                f"{_dense_rows}\n\n"
                "| Sparse Rank | Chunk | BM25 Score | Source Section |\n"
                "| :--- | :--- | :--- | :--- |\n"
                f"{_sparse_rows}"
            ),
            "2️⃣ GraphRAG (Local BFS vs. Global Communities)": _graph_tab,
            "3️⃣ Vector + SQL / Metadata Filtering": mo.vstack(
                [
                    mo.md(
                        "Narrow the candidate space with structured DuckDB SQL predicates **alongside** `array_cosine_similarity`:"
                    ),
                    mo.Html(
                        '<pre style="background:#020617;color:#e2e8f0;padding:10px 12px;border-radius:8px;'
                        'border:1px solid #1e293b;white-space:pre-wrap;font-size:12px;">'
                        f"{html.escape(_sql_str)}\n-- Bound parameters: {html.escape(repr(_sql_params))}</pre>"
                    ),
                    mo.md(
                        "| Rank | Chunk | `department` | `updated_year` | Cosine Score | Source Section |\n"
                        "| :--- | :--- | :--- | :--- | :--- | :--- |\n" + _sql_rows
                    ),
                ]
            ),
        }
    )

    mo.vstack(
        [
            mo.md(
                """
                ## 1. Stage 1: Parallel Retrieval & GraphRAG Spectrum

                At the search stage, a Hybrid / Modular RAG system queries multiple specialized engines simultaneously.
                Switch **GraphRAG Retrieval Mode** between targeted **Local 1–2 Hop Entity BFS** and corpus-wide **Global Community Summaries** below:
                """
            ),
            parallel_query_input,
            mo.hstack(
                [dept_filter, min_year_filter, graph_mode_ctl, graph_hops_ctl],
                justify="start",
                gap=2,
            ),
            _tabs,
        ]
    )


@app.cell
def _(mo):
    fusion_query_preset = mo.ui.dropdown(
        options={
            "Exact Identifier + Concept: CONVEX-ALPHA-70 and linear score blending": "How does CONVEX-ALPHA-70 normalize and blend dense vector and BM25 scores?",
            "Diagnostic Code: ERR-VEC-768 and DuckDB array_cosine_similarity": "What triggers ERR-VEC-768 in DuckDB array_cosine_similarity?",
            "Scale-Free Merging: RRF-K60 vs Convex Combination": "Why use Reciprocal Rank Fusion RRF-K60 instead of raw score addition?",
        },
        value="Exact Identifier + Concept: CONVEX-ALPHA-70 and linear score blending",
        label="Fusion Comparison Query:",
    )
    fusion_alpha_slider = mo.ui.slider(
        start=0.0,
        stop=1.0,
        step=0.1,
        value=0.7,
        label="Weight α (0.7 = 70% Vector + 30% Keyword):",
    )
    fusion_rrf_k_slider = mo.ui.slider(
        start=10,
        stop=100,
        step=10,
        value=60,
        label="RRF Smoothing Constant k:",
    )
    return fusion_alpha_slider, fusion_query_preset, fusion_rrf_k_slider


@app.cell
def _(
    fusion_alpha_slider,
    fusion_query_preset,
    fusion_rrf_k_slider,
    html,
    hybrid_engine,
    mo,
    render_fusion_comparison_svg,
):
    _q = fusion_query_preset.value
    _alpha = fusion_alpha_slider.value
    _k = fusion_rrf_k_slider.value

    _rrf_res = hybrid_engine.search(
        _q, top_k=6, alpha=_alpha, rrf_k=_k, fusion_method="rrf"
    )
    _conv_res = hybrid_engine.search(
        _q, top_k=6, alpha=_alpha, rrf_k=_k, fusion_method="convex"
    )
    _fusion_svg = render_fusion_comparison_svg(
        _rrf_res, _conv_res, alpha=_alpha, rrf_k=_k
    )

    _conv_rows = "\n".join(
        f"| **#{r.final_rank}** | Chunk #{r.chunk_id} | `{r.vector_score:.3f}` → **`{r.norm_vector_score:.3f}`** | `{r.bm25_score:.2f}` → **`{r.norm_bm25_score:.3f}`** | **`{r.convex_score:.4f}`** | `{r.rrf_score:.5f}` | `{html.escape(r.doc_source)}` > {html.escape(r.section_title).replace('|', '\\|')} |"
        for r in _conv_res
    )

    mo.vstack(
        [
            mo.md(
                """
                ## 2. Stage 2: Score Fusion Arena — `RRF` vs. `Convex Combination`

                Because cosine similarity (`[-1, 1]`) and Okapi BM25 (`[0, ∞)`) sit on incompatible scales:
                - **Weighted RRF (`RRF-K60`)** extends canonical Cormack et al. (2009) unweighted RRF with weights $\\alpha$ and $1 - \\alpha$, blending **rank positions**: $\\frac{\\alpha}{k + \\text{rank}_{\\text{vec}}} + \\frac{1 - \\alpha}{k + \\text{rank}_{\\text{bm25}}}$
                - **Convex Combination** **Min-Max normalizes** both signals to $[0, 1]$, then computes $\\alpha \\cdot \\hat{S}_{\\text{vec}} + (1 - \\alpha) \\cdot \\hat{S}_{\\text{bm25}}$ (e.g., **70% Vector + 30% Keyword** at $\\alpha = 0.7$). *(Unlike **Z-score standardization**, which is unbounded zero-mean unit-variance, **DBSF** maps $\\mu \\pm 3\\sigma$ onto $[0, 1]$ to resist extreme score outliers.)*
                """
            ),
            fusion_query_preset,
            mo.hstack(
                [fusion_alpha_slider, fusion_rrf_k_slider], justify="start", gap=2
            ),
            mo.Html(_fusion_svg),
            mo.md(
                "| Convex Rank | Chunk | Raw → Norm Vector | Raw → Norm BM25 | Convex Score | RRF Score | Source Section |\n"
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n" + _conv_rows
            ),
        ]
    )


@app.cell
def _(mo):
    ctx_query_preset = mo.ui.dropdown(
        options={
            "Orphan Metric: NaN on whitespace-only chunks (02_duckdb_vectors.md)": (
                "Why does array_cosine_similarity return NaN for whitespace-only chunks and what minimum length prevents it?",
                "02_duckdb_vectors.md",
            ),
            "Orphan Params: Default BM25 k1 and b (02_duckdb_vectors.md)": (
                "What are the default k1 and b parameters for DuckDB full-text BM25 scoring?",
                "02_duckdb_vectors.md",
            ),
            "Outlier Fusion: DBSF mean +/- 3 std (04_advanced_graph_modular_rag.md)": (
                "How does DBSF map mean +/- 3 std onto [0, 1] to resist score outliers?",
                "04_advanced_graph_modular_rag.md",
            ),
        },
        value="Orphan Metric: NaN on whitespace-only chunks (02_duckdb_vectors.md)",
        label="Context-Sensitive Query Preset:",
    )
    ctx_child_size_ctl = mo.ui.slider(
        start=160,
        stop=340,
        step=20,
        value=220,
        label="Child Chunk Size (chars):",
    )
    return ctx_child_size_ctl, ctx_query_preset


@app.cell
def _(
    DuckDBVectorStore,
    HybridSearchEngine,
    build_parent_child_chunks,
    contextualize_chunks,
    ctx_child_size_ctl,
    ctx_query_preset,
    html,
    mo,
    raw_sample_docs,
    render_context_strategy_comparison_svg,
):
    _cq, _target_doc = ctx_query_preset.value
    _raw_children = []
    for _fname, _ftext in raw_sample_docs.items():
        for _ch in build_parent_child_chunks(
            _ftext,
            child_size=ctx_child_size_ctl.value,
            child_overlap=40,
            doc_source=_fname,
        ):
            _ch.chunk_id = len(_raw_children) + 1
            _raw_children.append(_ch)

    _ctx_children = contextualize_chunks(_raw_children)

    def _run_child_idx(chunks):
        with DuckDBVectorStore() as _st:
            _st.index_chunks(chunks, replace=True)
            return HybridSearchEngine(_st).search(
                _cq, top_k=3, alpha=0.5, fusion_method="convex"
            )

    _raw_hits = _run_child_idx(_raw_children)
    _ctx_hits = _run_child_idx(_ctx_children)
    _child_by_id = {c.chunk_id: c for c in _raw_children}

    def _first_rank(hits) -> int | None:
        return next(
            (i + 1 for i, h in enumerate(hits) if h.doc_source == _target_doc),
            None,
        )

    _parent_texts = list(
        dict.fromkeys(
            _child_by_id[h.chunk_id].parent_text or h.text
            for h in _raw_hits
            if h.chunk_id in _child_by_id
        )
    )
    _raw_ctx_len = sum(len(h.text) for h in _raw_hits)
    _ctx_ctx_len = sum(len(h.text) for h in _ctx_hits)
    _parent_ctx_len = sum(len(p) for p in _parent_texts)

    _cmp_html = render_context_strategy_comparison_svg(
        [
            {
                "strategy": "1. Raw Small Chunks (Baseline)",
                "top_score": _raw_hits[0].fusion_score if _raw_hits else 0.0,
                "target_rank": _first_rank(_raw_hits),
                "context_chars": _raw_ctx_len,
                "note": f"Indexed {len(_raw_children)} isolated child chunks with no document/section prefix.",
            },
            {
                "strategy": "2. Contextual Retrieval (Prefixed)",
                "top_score": _ctx_hits[0].fusion_score if _ctx_hits else 0.0,
                "target_rank": _first_rank(_ctx_hits),
                "context_chars": _ctx_ctx_len,
                "note": "Prepends document + section + metadata context before BOTH dense embedding and BM25.",
            },
            {
                "strategy": "3. Parent-Child (Small-to-Big)",
                "top_score": _raw_hits[0].fusion_score if _raw_hits else 0.0,
                "target_rank": _first_rank(_raw_hits),
                "context_chars": _parent_ctx_len,
                "note": f"Matches sharp child chunks, then expands to {len(_parent_texts)} deduplicated parent section(s) for synthesis.",
            },
        ]
    )

    _top_raw_txt = _raw_hits[0].text if _raw_hits else "_No match_"
    _top_ctx_txt = _ctx_hits[0].text if _ctx_hits else "_No match_"
    _top_parent_txt = _parent_texts[0] if _parent_texts else "_No match_"

    _ctx_tabs = mo.ui.tabs(
        {
            "1️⃣ Top-1 Raw Child": mo.Html(
                f'<pre style="background:#020617;color:#fde68a;padding:10px;border-radius:8px;white-space:pre-wrap;font-size:12px;">{html.escape(_top_raw_txt)}</pre>'
            ),
            "2️⃣ Top-1 Contextualized Child": mo.Html(
                f'<pre style="background:#020617;color:#bae6fd;padding:10px;border-radius:8px;white-space:pre-wrap;font-size:12px;">{html.escape(_top_ctx_txt)}</pre>'
            ),
            "3️⃣ Expanded Parent Section": mo.Html(
                f'<pre style="background:#020617;color:#99f6e4;padding:10px;border-radius:8px;white-space:pre-wrap;font-size:12px;">{html.escape(_top_parent_txt)}</pre>'
            ),
        }
    )

    mo.vstack(
        [
            mo.md(
                """
                ---
                ## 3. Contextual Retrieval, Parent-Child ("Small-to-Big") & Late Chunking

                Splitting documents into tiny windows sharpens retrieval matching, but strips away document titles,
                section headers, and surrounding sentences. Compare three modern remedies live across **DuckDB** (`convex` fusion):
                """
            ),
            ctx_query_preset,
            ctx_child_size_ctl,
            mo.Html(_cmp_html),
            _ctx_tabs,
            mo.callout(
                mo.md(
                    "**Concept Contrast — Late Chunking (Günther et al., 2024):** "
                    "Instead of prepending LLM-generated context prefixes per chunk, **Late Chunking** passes an entire long document "
                    "through a long-context embedding transformer *first* so every token attends across the full document, then pools "
                    "token embeddings into chunk vectors *afterward*—preserving pronoun references at zero per-chunk LLM cost."
                ),
                kind="info",
            ),
        ]
    )


@app.cell
def _(dept_options, mo):
    modular_query_input = mo.ui.text(
        value="What are the best practices for tuning keyword vs vector weights and adding a reranker with HyDE or GraphRAG?",
        label="End-to-End Modular RAG Query:",
        full_width=True,
    )
    expansion_mode_ctl = mo.ui.dropdown(
        options={
            "None (Direct Query)": "none",
            "Multi-Query Expansion (3–4 Variations)": "multi_query",
            "HyDE (Hypothetical Document Embedding)": "hyde",
        },
        value="HyDE (Hypothetical Document Embedding)",
        label="Pre-Retrieval Query Expansion:",
    )
    modular_fusion_ctl = mo.ui.dropdown(
        options={
            "Reciprocal Rank Fusion (RRF-K60)": "rrf",
            "Weighted Linear / Convex Combination": "convex",
        },
        value="Weighted Linear / Convex Combination",
        label="Score Fusion Strategy:",
    )
    modular_alpha_ctl = mo.ui.slider(
        0.0, 1.0, step=0.1, value=0.7, label="Dense ↔ Sparse α:"
    )
    modular_enable_graph_ctl = mo.ui.switch(
        value=True, label="Enable GraphRAG"
    )
    modular_graph_mode_ctl = mo.ui.dropdown(
        options={
            "Local Triple BFS": "local",
            "Global Communities": "global",
        },
        value="Local Triple BFS",
        label="Graph Mode:",
    )
    modular_parent_expand_ctl = mo.ui.switch(
        value=False, label="Expand to Parent Section"
    )
    modular_rerank_ctl = mo.ui.switch(
        value=True, label="Reranker Proxy (Stage-2)"
    )
    modular_dept_ctl = mo.ui.dropdown(
        options=dept_options,
        value="All Departments",
        label="SQL Metadata Department:",
    )
    return (
        expansion_mode_ctl,
        modular_alpha_ctl,
        modular_dept_ctl,
        modular_enable_graph_ctl,
        modular_fusion_ctl,
        modular_graph_mode_ctl,
        modular_parent_expand_ctl,
        modular_query_input,
        modular_rerank_ctl,
    )


@app.cell
def _(
    ModularRAGConfig,
    build_modular_rag_mermaid,
    expansion_mode_ctl,
    html,
    mo,
    model_dropdown,
    modular_alpha_ctl,
    modular_dept_ctl,
    modular_enable_graph_ctl,
    modular_fusion_ctl,
    modular_graph_mode_ctl,
    modular_parent_expand_ctl,
    modular_pipeline,
    modular_query_input,
    modular_rerank_ctl,
    thinking_toggle,
):
    _cfg = ModularRAGConfig(
        expansion_mode=expansion_mode_ctl.value,
        enable_dense_sparse=True,
        enable_graph=modular_enable_graph_ctl.value,
        graph_mode=modular_graph_mode_ctl.value,
        expand_to_parent=modular_parent_expand_ctl.value,
        department=modular_dept_ctl.value,
        fusion_method=modular_fusion_ctl.value,
        alpha=modular_alpha_ctl.value,
        use_reranker=modular_rerank_ctl.value,
        stage1_k=10,
        final_top_k=4,
    )
    _trace = modular_pipeline.run(
        query=modular_query_input.value,
        config=_cfg,
        model=model_dropdown.value,
        enable_thinking=thinking_toggle.value,
    )

    _mermaid = mo.mermaid(
        build_modular_rag_mermaid(
            config=_cfg,
            expansion=_trace.expansion,
            graph_result=_trace.graph_result,
        )
    )

    if _trace.expansion.mode == "multi_query":
        _exp_block = mo.callout(
            mo.md(
                "**Multi-Query Variations Executed**:\n"
                + "\n".join(
                    f"{i + 1}. `{html.escape(q)}`"
                    for i, q in enumerate(_trace.expansion.expanded_queries)
                )
            ),
            kind="info",
        )
    elif _trace.expansion.mode == "hyde":
        _exp_block = mo.callout(
            mo.vstack(
                [
                    mo.md("**HyDE Hypothetical Document Embedded for Dense Search**:"),
                    mo.Html(
                        f'<div style="white-space:pre-wrap;">{html.escape(_trace.expansion.hypothetical_doc)}</div>'
                    ),
                ]
            ),
            kind="info",
        )
    else:
        _exp_block = mo.md("_Direct query mode active (no query expansion applied)._")

    _cand_rows = (
        "\n".join(
            f"| **#{i + 1}** | Chunk #{c.chunk_id} | {', '.join(f'`{html.escape(s)}`' for s in c.sources)} | `{c.combined_score:.4f}` | {f'`{c.rerank_score:.4f}`' if c.rerank_score is not None else '_Bypassed_'} | `{html.escape(c.doc_source)}` > **{html.escape(c.section_title).replace('|', '\\|')}** |"
            for i, c in enumerate(_trace.final_candidates)
        )
        or "| — | — | — | — | — | _No candidates retrieved_ |"
    )

    mo.vstack(
        [
            mo.md(
                """
                ---
                ## 4. Full Modular RAG Composer (`HyDE`, `Multi-Query`, Local/Global GraphRAG & Parent Expansion)

                Toggle **Query Expansion**, **GraphRAG Mode**, **Parent-Section Expansion**, **Score Fusion**, **SQL Metadata Filtering**, and the **Stage-2 Reranker Proxy**
                below to watch the **Modular RAG Architecture** rewire and inspect the final grounded answer:
                """
            ),
            modular_query_input,
            mo.hstack(
                [expansion_mode_ctl, modular_fusion_ctl, modular_dept_ctl],
                justify="start",
                gap=2,
            ),
            mo.hstack(
                [
                    modular_alpha_ctl,
                    modular_enable_graph_ctl,
                    modular_graph_mode_ctl,
                ],
                justify="start",
                gap=2,
            ),
            mo.hstack(
                [modular_parent_expand_ctl, modular_rerank_ctl],
                justify="start",
                gap=3,
            ),
            mo.md("### Live Modular Pipeline Architecture (`mo.mermaid`)"),
            _mermaid,
            mo.md("### Pre-Retrieval Expansion Output"),
            _exp_block,
            mo.md(
                f"### Final Ranked Context Sent to LLM (`{len(_trace.final_candidates)}` Chunks"
                f"{' · expanded to deduplicated parent sections' if modular_parent_expand_ctl.value else ''})\n"
                "| Rank | Chunk | Active Retrieval Provenance | Stage-1/2 Fused Score | Proxy Rerank Score | Document & Section |\n"
                "| :--- | :--- | :--- | :--- | :--- | :--- |\n" + _cand_rows
            ),
            mo.md(
                f"### Grounded Answer (`{html.escape(_trace.llm_model_used)}` · `{_trace.latency_ms:.0f} ms`)"
            ),
            mo.callout(
                mo.Html(
                    f'<div style="white-space:pre-wrap;">{html.escape(_trace.final_answer)}</div>'
                ),
                kind="success",
            ),
        ]
    )


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## 5. 2026 Production Guide: GraphRAG Spectrum, Vector Databases & Models

    ### GraphRAG Spectrum
    | Architecture | Query Strength | Indexing Cost | Retrieval Mechanism |
    | :--- | :--- | :--- | :--- |
    | **Local Triple KG-RAG** *(this app)* | Targeted multi-hop entity facts | Low | 1–2 hop BFS over grounded `(s, p, o)` triples |
    | **Microsoft GraphRAG** | Corpus-wide *global sensemaking* | High (LLM summaries) | Hierarchical Leiden communities + map-reduce summaries |
    | **LightRAG** | Local + global thematic balance | Low–Medium | Dual-level entity + theme keys with incremental updates |
    | **HippoRAG** | Cheap multi-hop associative recall | Low–Medium | Personalized PageRank (PPR) over open-IE KG |

    ### Vector Database & Search Engine Landscape
    | Engine | Native Hybrid Retrieval | Built-In Fusion | Filtering & Best Fit |
    | :--- | :--- | :--- | :--- |
    | **DuckDB** *(this app)* | `FLOAT[N]` cosine + Python BM25 *(standalone: `fts`, experimental `vss` persistence)* | Custom SQL / Python (`RRF`, `Convex`) | Full SQL `WHERE` joins · Local RAG & analytics |
    | **Qdrant** | Named Dense + Sparse (`SPLADE`/`BM25`) + multi-vector late interaction | Native `RRF` & **`DBSF`** (`Prefetch` API) | HNSW payload indexes · Flexible open-source hybrid |
    | **Weaviate** *(v4 gRPC)* | Dense HNSW + Inverted BM25F | `rankedFusion` (`RRF`) & `relativeScoreFusion` | Filterable HNSW · Frictionless schema-driven RAG |
    | **Pinecone** | Serverless + dedicated sparse + integrated inference | Alpha-weighted / managed merge | Metadata filters + managed rerank · Zero-ops scale |
    | **Elasticsearch / OpenSearch** | Dense `knn` + Lucene BM25 | Native `rrf` & linear search pipelines | Inverted filter cache · Existing log/search stacks |
    | **PostgreSQL (`pgvector` + `pg_search`)** | HNSW vectors + Tantivy BM25 | SQL `RRF` / CTEs | Full relational ACLs & ACID transactions |
    | **LanceDB** | Columnar vectors + FTS | Native RRF / linear reranking | Embedded lakehouse & multimodal datasets |

    ### Practical Tuning & 2026 Model Cheat Sheet
    - **Tuning Keyword vs. Vector Weight ($\alpha$)**:
      - **Exact codes / SKUs / compliance IDs**: Start at $\alpha = 0.25\text{–}0.40$ (favor sparse BM25/SPLADE).
      - **Balanced technical docs & Q&A**: Start at $\alpha = 0.50\text{–}0.70$ (e.g., `CONVEX-ALPHA-70`: 70% vector + 30% keyword).
      - **Abstract conceptual / paraphrased queries**: Shift to $\alpha = 0.75\text{–}0.90$.
    - **Modern Embeddings & Rerankers**:
      - **Embeddings**: `Qwen3-Embedding` (0.6B/4B/8B, MRL), `BGE-M3` (dense+sparse+multi-vec), `EmbeddingGemma`, `Nomic-Embed-v2` (local), OpenAI `text-embedding-3`.
      - **Rerankers** (`Top 25–50 -> Top 3–5`): `BAAI/bge-reranker-v2-m3`, `Qwen3-Reranker`, `Jina Reranker v3` (listwise), `mxbai-rerank-v2`, **Cohere Rerank 3.5+**, or locally via `llama-server -m bge-reranker-v2-m3.gguf --reranking --port 9933` (`POST /v1/rerank`).
    """)


if __name__ == "__main__":
    app.run()
