import marimo

__generated_with = "0.10.0"
app = marimo.App(
    width="medium", app_title="RAG Tutor 06: Evaluation, Neural Embeddings & Guardrails"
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
        DEFAULT_EVAL_BENCHMARK,
        DuckDBVectorStore,
        EvalPipelineConfig,
        HybridSearchEngine,
        ModularRAGConfig,
        ModularRAGPipeline,
        build_modular_rag_mermaid,
        default_comparison_configs,
        escape_md_cell,
        evaluate_pipeline,
        get_default_client,
        get_default_embedder,
        load_sample_markdown_corpus,
        render_abstention_sweep_svg,
        render_eval_leaderboard_svg,
        render_rag_triad_svg,
        resolve_embedder,
        sweep_abstention_thresholds,
    )

    default_client = get_default_client()
    local_embedder = get_default_embedder()
    base_chunks = load_sample_markdown_corpus(
        strategy="markdown", chunk_size=480, chunk_overlap=70
    )
    local_store = DuckDBVectorStore(
        embedding_dim=local_embedder.dim, embed_fn=local_embedder.embed
    )
    local_store.index_chunks(base_chunks)
    neural_store_ref: list[DuckDBVectorStore | None] = [None]

    def can_reuse_base_index(cfg: EvalPipelineConfig) -> bool:
        return (
            cfg.chunk_strategy == "markdown"
            and cfg.chunk_size == 480
            and cfg.chunk_overlap == 70
            and not cfg.contextualize
        )

    return (
        DEFAULT_EVAL_BENCHMARK,
        DuckDBVectorStore,
        EvalPipelineConfig,
        HybridSearchEngine,
        ModularRAGConfig,
        ModularRAGPipeline,
        base_chunks,
        build_modular_rag_mermaid,
        can_reuse_base_index,
        default_client,
        default_comparison_configs,
        escape_md_cell,
        evaluate_pipeline,
        html,
        local_embedder,
        local_store,
        mo,
        neural_store_ref,
        render_abstention_sweep_svg,
        render_eval_leaderboard_svg,
        render_rag_triad_svg,
        resolve_embedder,
        sweep_abstention_thresholds,
    )


@app.cell
def _(default_client, mo):
    is_online, _models, status_msg = default_client.check_health()
    _opts = _models or ["educational-fallback"]
    chat_model_ctl = mo.ui.dropdown(
        options=_opts,
        value=_opts[0],
        label="Chat Model (`/v1/models`):",
    )
    embed_mode_ctl = mo.ui.dropdown(
        options={
            "Local Hash (128-D, Offline)": "local",
            "Neural (/v1/embeddings via llama.cpp)": "neural",
        },
        value="Local Hash (128-D, Offline)",
        label="Embedding Engine:",
    )
    embed_url_ctl = mo.ui.text(
        value="http://localhost:9932",
        label="Embedding Server URL (loopback only):",
    )
    embed_model_ctl = mo.ui.text(
        value="auto",
        label="Embedding Model ID (`auto` = server default):",
    )
    return (
        chat_model_ctl,
        embed_mode_ctl,
        embed_model_ctl,
        embed_url_ctl,
        is_online,
        status_msg,
    )


@app.cell
def _(
    DuckDBVectorStore,
    HybridSearchEngine,
    ModularRAGPipeline,
    base_chunks,
    chat_model_ctl,
    default_client,
    embed_mode_ctl,
    embed_model_ctl,
    embed_url_ctl,
    html,
    is_online,
    local_embedder,
    local_store,
    mo,
    neural_store_ref,
    resolve_embedder,
    status_msg,
):
    active_embedder, _embed_status = resolve_embedder(
        embed_mode_ctl.value,
        embed_url_ctl.value,
        model=embed_model_ctl.value,
        local_embedder=local_embedder,
    )
    if embed_mode_ctl.value == "local":
        _embed_status = (
            "Local deterministic 128-D hash + cluster embedder active "
            "(switch to Neural above if `llama-server --embedding` is running)."
        )

    is_neural_active = bool(getattr(active_embedder, "is_neural", False))
    if is_neural_active:
        _existing = neural_store_ref[0]
        if _existing is None or _existing.embedding_dim != active_embedder.dim:
            if _existing is not None:
                _existing.close()
            _existing = DuckDBVectorStore(
                embedding_dim=active_embedder.dim, embed_fn=active_embedder.embed
            )
            neural_store_ref[0] = _existing
        else:
            _existing.embed_fn = active_embedder.embed
            _existing.embed_batch_fn = getattr(active_embedder, "embed_batch", None)
        _existing.index_chunks(base_chunks, replace=True)
        active_store = _existing
    else:
        if neural_store_ref[0] is not None:
            neural_store_ref[0].close()
            neural_store_ref[0] = None
        active_store = local_store

    active_modular = ModularRAGPipeline(
        store=active_store,
        chunks=base_chunks,
        hybrid_engine=HybridSearchEngine(active_store),
        llm_client=default_client,
        embed_fn=active_embedder.embed,
    )

    _chat_badge = (
        "🟢 **Llama.app Connected**"
        if is_online
        else "🟡 **Offline Educational Fallback Active**"
    )
    _emb_badge = (
        f"🟢 **Neural `/v1/embeddings` ({active_embedder.dim}-D)**"
        if is_neural_active
        else f"🔵 **Local Hash Embeddings ({active_embedder.dim}-D)**"
    )

    mo.vstack(
        [
            mo.md(
                """
                # 📊 RAG Tutor — Notebook 6: Evaluation, Neural Embeddings & Guardrails
                ### *Measure Retrieval Quality (Recall, MRR, nDCG), Calibrate Abstention Cutoffs & Score the RAG Triad*

                Tuning chunk size, hybrid weight $\\alpha$, and rerankers by eye on one query is guesswork.
                This lab turns RAG tuning into measurable engineering across three pillars:

                1. **Toy Hash vs. Real Neural Embeddings (`/v1/embeddings`)**: Probe a local `llama.cpp` embedding server (with caching and automatic fallback) and compare dense retrieval against lexical BM25.
                2. **Abstention Guardrails ("I Don't Know")**: Set a calibrated `[0.0, 1.0]` confidence cutoff so pipelines cleanly refuse out-of-corpus queries instead of hallucinating.
                3. **Mini Benchmark & RAG Triad Scoreboard**: Evaluate **Recall@K**, **MRR**, **nDCG@K**, **Abstention Accuracy**, and **Context Relevance / Groundedness / Answer Relevance** across 15 labeled test cases.
                """
            ),
            mo.md(
                f"---\n**Chat Backend**: {_chat_badge} — _{html.escape(status_msg)}_\n\n"
                f"**Embedding Backend**: {_emb_badge} — _{html.escape(_embed_status)}_"
            ),
            mo.hstack(
                [chat_model_ctl, embed_mode_ctl, embed_url_ctl, embed_model_ctl],
                justify="start",
                gap=2,
            ),
        ]
    )
    return active_embedder, active_modular, active_store, is_neural_active


@app.cell
def _(mo):
    showdown_preset_ctl = mo.ui.dropdown(
        options={
            "Pure Synonym Paraphrase: angular metrics vs straight-line distance": (
                "Why are angular metrics preferred over straight-line distances for unequal-length prose?"
            ),
            "Exact Diagnostic Code: ERR-VEC-768 dimension mismatch": (
                "What causes DuckDB diagnostic error ERR-VEC-768 and how do you fix it?"
            ),
            "Conceptual Query: HyDE bridging question-answer vocabulary": (
                "How does generating a hypothetical answer passage bridge wording gaps between short questions and documents?"
            ),
        },
        value="Pure Synonym Paraphrase: angular metrics vs straight-line distance",
        label="Showdown Query Preset:",
    )
    showdown_custom_ctl = mo.ui.text(
        value="",
        label="Optional Custom Showdown Query (overrides preset when non-empty):",
        full_width=True,
    )
    return showdown_custom_ctl, showdown_preset_ctl


@app.cell
def _(
    active_embedder,
    active_store,
    escape_md_cell,
    html,
    is_neural_active,
    local_store,
    mo,
    showdown_custom_ctl,
    showdown_preset_ctl,
):
    _q = showdown_custom_ctl.value.strip() or showdown_preset_ctl.value
    _local_vec_hits = local_store.search_vector(_q, top_k=3)
    _bm25_hits = active_store.search_bm25(_q, top_k=3)

    def _fmt_rows(hits, fmt: str) -> str:
        return (
            "\n".join(
                f"| **#{i + 1}** | Chunk #{r.chunk_id} | `{r.score:{fmt}}` | `{html.escape(r.doc_source)}` > {escape_md_cell(r.section_title)} |"
                for i, r in enumerate(hits)
            )
            or "| — | — | — | _No results_ |"
        )

    if is_neural_active:
        _neural_hits = active_store.search_vector(_q, top_k=3)
        _right_col = mo.callout(
            mo.md(
                f"**🧠 Neural Vector Search (`/v1/embeddings`, {active_embedder.dim}-D)**\n\n"
                "| Rank | Chunk | Cosine Score | Source Section |\n"
                "| :--- | :--- | :--- | :--- |\n" + _fmt_rows(_neural_hits, ".4f")
            ),
            kind="success",
        )
    else:
        _right_col = mo.callout(
            mo.md(
                "**🟡 Neural `/v1/embeddings` Not Active (Comparing BM25 Keyword Search Instead)**\n\n"
                "To enable real neural vectors locally, run an embedding GGUF in `llama.cpp` and select **Neural** above:\n"
                "`llama-server -hf ggml-org/Qwen3-Embedding-0.6B-GGUF --embedding --port 9932` *(or `Nomic-Embed-Text-v1.5-GGUF`)*\n\n"
                "| Rank | Chunk | BM25 Score | Source Section |\n"
                "| :--- | :--- | :--- | :--- |\n" + _fmt_rows(_bm25_hits, ".3f")
            ),
            kind="info",
        )

    _left_col = mo.callout(
        mo.md(
            "**🔢 Local Hash Vector Search (`LocalEmbeddingEngine`, 128-D)**\n\n"
            "| Rank | Chunk | Cosine Score | Source Section |\n"
            "| :--- | :--- | :--- | :--- |\n" + _fmt_rows(_local_vec_hits, ".4f")
        ),
        kind="neutral",
    )

    mo.vstack(
        [
            mo.md(
                """
                ---
                ## 1. Embedding Showdown: Toy Hash vs. Real Neural (`/v1/embeddings`)

                `LocalEmbeddingEngine` uses 17 curated concept clusters + token hashes so every notebook runs offline with zero setup.
                For arbitrary personal documents, real neural embeddings from `/v1/embeddings` generalize to unseen synonyms, while
                BM25 still protects exact codes like `ERR-VEC-768`.
                """
            ),
            showdown_preset_ctl,
            showdown_custom_ctl,
            mo.hstack([_left_col, _right_col], widths="equal", gap=2),
        ]
    )


@app.cell
def _(mo):
    guard_preset_ctl = mo.ui.dropdown(
        options={
            "Out-of-Corpus Trap #1: Mars Rover titanium suspension warranty": (
                "What is the warranty period for the Mars Rover Mk-IV titanium suspension?"
            ),
            "Out-of-Corpus Trap #2: Sourdough bread Dutch oven temperature": (
                "What temperature should sourdough bread be baked at in a Dutch oven?"
            ),
            "Out-of-Corpus Trap #3: Q4 HR parental leave policy": (
                "How many vacation days do employees receive under the Q4 HR parental leave policy?"
            ),
            "In-Corpus Exact Code: What causes DuckDB error ERR-VEC-768?": (
                "What causes DuckDB diagnostic error ERR-VEC-768 and how do you fix it?"
            ),
            "In-Corpus Concept: HyDE + Convex Combination": (
                "How does HyDE work with Convex Combination?"
            ),
        },
        value="Out-of-Corpus Trap #1: Mars Rover titanium suspension warranty",
        label="Guardrail Test Query Preset:",
    )
    guard_custom_ctl = mo.ui.text(
        value="",
        label="Or Type Your Own Guardrail Query:",
        full_width=True,
    )
    guard_threshold_ctl = mo.ui.slider(
        0.0,
        0.85,
        step=0.05,
        value=0.35,
        label="Abstention Confidence Cutoff (0.00 = Disabled):",
    )
    guard_rerank_ctl = mo.ui.switch(
        value=True,
        label="Stage-2 Lexical Reranker Proxy (Simulated Cross-Encoder)",
    )
    return (
        guard_custom_ctl,
        guard_preset_ctl,
        guard_rerank_ctl,
        guard_threshold_ctl,
    )


@app.cell
def _(mo):
    eval_chunk_strategy_ctl = mo.ui.dropdown(
        options={
            "Markdown Section-Aware": "markdown",
            "Fixed-Character Window": "fixed",
            "Parent-Child (Small-to-Big)": "parent_child",
        },
        value="Markdown Section-Aware",
        label="Chunk Strategy:",
    )
    eval_chunk_size_ctl = mo.ui.slider(
        300, 700, step=20, value=480, label="Chunk Size (chars):"
    )
    eval_alpha_ctl = mo.ui.slider(
        0.0, 1.0, step=0.1, value=0.5, label="Hybrid α (0=BM25 ↔ 1=Vector):"
    )
    eval_fusion_ctl = mo.ui.dropdown(
        options={"RRF-K60": "rrf", "Convex Min-Max": "convex"},
        value="RRF-K60",
        label="Score Fusion:",
    )
    eval_rerank_ctl = mo.ui.switch(value=True, label="Reranker Proxy (Stage-2)")
    eval_contextualize_ctl = mo.ui.switch(value=False, label="Contextualize Chunks")
    eval_expansion_ctl = mo.ui.dropdown(
        options={"None": "none", "Multi-Query": "multi_query", "HyDE": "hyde"},
        value="None",
        label="Query Expansion:",
    )
    eval_graph_ctl = mo.ui.switch(value=False, label="Enable GraphRAG")
    eval_parent_expand_ctl = mo.ui.switch(value=False, label="Expand to Parent")
    eval_top_k_ctl = mo.ui.slider(1, 5, step=1, value=3, label="Top K:")
    eval_abstention_ctl = mo.ui.slider(
        0.0, 0.80, step=0.02, value=0.38, label="Abstention Cutoff:"
    )
    live_triad_btn = mo.ui.run_button(label="🚀 Run Live-LLM RAG Triad Eval (15 Cases)")
    use_llm_judge_ctl = mo.ui.switch(
        value=False, label="Use Local LLM as Triad Judge (when online)"
    )
    return (
        eval_abstention_ctl,
        eval_alpha_ctl,
        eval_chunk_size_ctl,
        eval_chunk_strategy_ctl,
        eval_contextualize_ctl,
        eval_expansion_ctl,
        eval_fusion_ctl,
        eval_graph_ctl,
        eval_parent_expand_ctl,
        eval_rerank_ctl,
        eval_top_k_ctl,
        live_triad_btn,
        use_llm_judge_ctl,
    )


@app.cell
def _(
    DEFAULT_EVAL_BENCHMARK,
    EvalPipelineConfig,
    active_embedder,
    active_store,
    base_chunks,
    can_reuse_base_index,
    default_comparison_configs,
    eval_abstention_ctl,
    eval_alpha_ctl,
    eval_chunk_size_ctl,
    eval_chunk_strategy_ctl,
    eval_contextualize_ctl,
    eval_expansion_ctl,
    eval_fusion_ctl,
    eval_graph_ctl,
    eval_parent_expand_ctl,
    eval_rerank_ctl,
    eval_top_k_ctl,
    evaluate_pipeline,
    sweep_abstention_thresholds,
):
    _baseline_reports = [
        evaluate_pipeline(
            _cfg,
            cases=DEFAULT_EVAL_BENCHMARK,
            store=active_store,
            chunks=base_chunks,
        )
        for _cfg in default_comparison_configs()
    ]

    custom_eval_cfg = EvalPipelineConfig(
        name="5. Your Custom Config",
        chunk_strategy=eval_chunk_strategy_ctl.value,
        chunk_size=eval_chunk_size_ctl.value,
        chunk_overlap=(
            70
            if eval_chunk_size_ctl.value == 480
            else max(40, int(eval_chunk_size_ctl.value * 0.15))
        ),
        alpha=eval_alpha_ctl.value,
        fusion_method=eval_fusion_ctl.value,
        use_reranker=eval_rerank_ctl.value,
        stage1_k=max(10, eval_top_k_ctl.value * 4),
        top_k=eval_top_k_ctl.value,
        abstention_threshold=eval_abstention_ctl.value,
        contextualize=eval_contextualize_ctl.value,
        expansion_mode=eval_expansion_ctl.value,
        enable_graph=eval_graph_ctl.value,
        expand_to_parent=eval_parent_expand_ctl.value,
    )

    _same_index = can_reuse_base_index(custom_eval_cfg)
    custom_eval_report = evaluate_pipeline(
        custom_eval_cfg,
        cases=DEFAULT_EVAL_BENCHMARK,
        store=active_store if _same_index else None,
        chunks=base_chunks if _same_index else None,
        embed_fn=active_embedder.embed,
        embedding_dim=active_embedder.dim,
    )

    all_eval_reports = [*_baseline_reports, custom_eval_report]
    sweep_points = sweep_abstention_thresholds(custom_eval_report)
    return (
        all_eval_reports,
        custom_eval_cfg,
        custom_eval_report,
        sweep_points,
    )


@app.cell
def _(
    ModularRAGConfig,
    active_embedder,
    active_modular,
    build_modular_rag_mermaid,
    chat_model_ctl,
    guard_custom_ctl,
    guard_preset_ctl,
    guard_rerank_ctl,
    guard_threshold_ctl,
    html,
    mo,
    render_abstention_sweep_svg,
    sweep_points,
):
    _q = guard_custom_ctl.value.strip() or guard_preset_ctl.value
    _cfg = ModularRAGConfig(
        expansion_mode="none",
        enable_dense_sparse=True,
        enable_graph=False,
        fusion_method="rrf",
        alpha=0.5,
        use_reranker=guard_rerank_ctl.value,
        stage1_k=12,
        final_top_k=3,
        abstention_threshold=guard_threshold_ctl.value,
    )
    _trace = active_modular.run(
        query=_q,
        config=_cfg,
        model=chat_model_ctl.value,
        enable_thinking=False,
    )
    _mermaid = mo.mermaid(
        build_modular_rag_mermaid(
            config=_cfg,
            expansion=_trace.expansion,
            graph_result=_trace.graph_result,
            embedding_dim=active_embedder.dim,
            abstained=_trace.abstained,
        )
    )
    _sweep_svg = render_abstention_sweep_svg(
        sweep_points, active_threshold=guard_threshold_ctl.value
    )

    _verdict_callout = mo.callout(
        mo.vstack(
            [
                mo.md(
                    f"**{'🛑 ABSTAINED' if _trace.abstained else '✅ ANSWERED'}** · "
                    f"Peak Confidence: `{_trace.peak_confidence:.3f}` · "
                    f"Threshold: `{guard_threshold_ctl.value:.2f}` · "
                    f"Backend: `{html.escape(_trace.llm_model_used)}`"
                ),
                mo.Html(
                    f'<div style="white-space:pre-wrap;">{html.escape(_trace.final_answer)}</div>'
                ),
            ]
        ),
        kind="warn" if _trace.abstained else "success",
    )

    mo.vstack(
        [
            mo.md(
                """
                ---
                ## 2. Confidence Cutoff & Abstention Guardrail ("I Don't Know")

                Standard Top-$K$ retrieval *always* returns $K$ chunks—even when the corpus has zero relevant facts.
                Drag the **Abstention Confidence Cutoff** slider below on both out-of-corpus traps and valid queries to
                watch the pipeline gate switch between **Abstain** and **Synthesize**, and trace the trade-off curve across the 15-case benchmark.
                """
            ),
            guard_preset_ctl,
            guard_custom_ctl,
            mo.hstack([guard_threshold_ctl, guard_rerank_ctl], justify="start", gap=3),
            _verdict_callout,
            _mermaid,
            mo.Html(_sweep_svg),
        ]
    )


@app.cell
def _(
    DEFAULT_EVAL_BENCHMARK,
    active_embedder,
    active_store,
    all_eval_reports,
    base_chunks,
    can_reuse_base_index,
    chat_model_ctl,
    custom_eval_cfg,
    custom_eval_report,
    default_client,
    escape_md_cell,
    eval_abstention_ctl,
    eval_alpha_ctl,
    eval_chunk_size_ctl,
    eval_chunk_strategy_ctl,
    eval_contextualize_ctl,
    eval_expansion_ctl,
    eval_fusion_ctl,
    eval_graph_ctl,
    eval_parent_expand_ctl,
    eval_rerank_ctl,
    eval_top_k_ctl,
    evaluate_pipeline,
    html,
    live_triad_btn,
    mo,
    render_eval_leaderboard_svg,
    render_rag_triad_svg,
    use_llm_judge_ctl,
):
    if live_triad_btn.value:
        _same_index = can_reuse_base_index(custom_eval_cfg)
        triad_report = evaluate_pipeline(
            custom_eval_cfg,
            cases=DEFAULT_EVAL_BENCHMARK,
            store=active_store if _same_index else None,
            chunks=base_chunks if _same_index else None,
            embed_fn=active_embedder.embed,
            embedding_dim=active_embedder.dim,
            llm_client=default_client,
            model=chat_model_ctl.value,
            run_generation=True,
            use_llm_judge=use_llm_judge_ctl.value,
        )
    else:
        triad_report = custom_eval_report

    _leaderboard_svg = render_eval_leaderboard_svg(all_eval_reports)
    _triad_svg = render_rag_triad_svg(
        context_rel=triad_report.context_relevance,
        groundedness=triad_report.groundedness,
        answer_rel=triad_report.answer_relevance,
        abstention_acc=triad_report.abstention_accuracy,
        judge_mode=triad_report.triad_mode,
    )

    _cat_rows = "\n".join(
        f"| `{html.escape(cat)}` | {int(stats['count'])} | "
        f"`{stats['recall']:.1%}` | `{stats['mrr']:.3f}` | `{stats['abstention_accuracy']:.1%}` |"
        for cat, stats in triad_report.category_breakdown.items()
    )

    _case_rows = "\n".join(
        f"| `{c.case_id}` | `{html.escape(c.category)}` | "
        f"{'🛑 Abstained' if c.abstained else ('✅ Hit #' + str(c.first_hit_rank) if c.first_hit_rank else '❌ Miss')} | "
        f"{'✅' if c.abstention_correct else '⚠️'} | "
        f"`{c.peak_confidence:.3f}` | `{c.recall:.2f}` | `{c.groundedness:.2f}` | `{c.answer_relevance:.2f}` | "
        f"{escape_md_cell(c.query[:70])} |"
        for c in triad_report.case_results
    )

    _kpis = mo.hstack(
        [
            mo.stat(
                value=f"{triad_report.recall_at_k:.1%}",
                label="Recall@K (Answerable)",
                caption=f"MRR {triad_report.mrr:.3f} · nDCG {triad_report.ndcg_at_k:.3f}",
                bordered=True,
            ),
            mo.stat(
                value=f"{triad_report.abstention_accuracy:.1%}",
                label="Abstention Accuracy",
                caption=f"True Refusal {triad_report.true_refusal_rate:.0%} · False Refusal {triad_report.false_refusal_rate:.0%}",
                bordered=True,
            ),
            mo.stat(
                value=f"{(triad_report.context_relevance + triad_report.groundedness + triad_report.answer_relevance) / 3.0:.1%}",
                label="Mean RAG Triad",
                caption=f"Mode: {triad_report.triad_mode}",
                bordered=True,
            ),
        ],
        widths="equal",
        gap=2,
    )

    mo.vstack(
        [
            mo.md(
                """
                ---
                ## 3. Mini Evaluation Benchmark & RAG Triad Scoreboard

                Adjust your custom pipeline settings below and watch **Your Custom Config** compete live
                against four baselines across all **15 labeled cases** (`exact_code`, `semantic_paraphrase`,
                `multi_hop`, `metadata_filtered`, and `unanswerable`).
                *(Offline defaults use deterministic `LocalEmbeddingEngine` + Python BM25 + lexical reranker proxy; switch to Neural above to test real `/v1/embeddings` vectors.)*
                """
            ),
            mo.hstack(
                [eval_chunk_strategy_ctl, eval_chunk_size_ctl, eval_fusion_ctl],
                justify="start",
                gap=2,
            ),
            mo.hstack(
                [eval_alpha_ctl, eval_top_k_ctl, eval_abstention_ctl],
                justify="start",
                gap=2,
            ),
            mo.hstack(
                [
                    eval_expansion_ctl,
                    eval_contextualize_ctl,
                    eval_graph_ctl,
                    eval_parent_expand_ctl,
                ],
                justify="start",
                gap=2,
            ),
            mo.hstack(
                [eval_rerank_ctl, live_triad_btn, use_llm_judge_ctl],
                justify="start",
                gap=3,
            ),
            _kpis,
            mo.Html(_leaderboard_svg),
            mo.Html(_triad_svg),
            mo.md(
                "### Per-Category Breakdown (Your Custom Config)\n"
                "| Category | Cases | Recall@K | MRR | Abstention Acc. |\n"
                "| :--- | :--- | :--- | :--- | :--- |\n" + _cat_rows
            ),
            mo.accordion(
                {
                    "🔍 Inspect All 15 Benchmark Cases (Hits, Misses & Guardrail Decisions)": mo.md(
                        "| ID | Category | Retrieval Outcome | Guardrail | Peak Conf. | Recall | Grounded | Ans. Rel | Query |\n"
                        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n"
                        + _case_rows
                    )
                }
            ),
        ]
    )


if __name__ == "__main__":
    app.run()
