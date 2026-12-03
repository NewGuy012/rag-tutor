"""Evaluation Harness: IR Metrics, Abstention Sweeps & RAG Triad Scoring."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from .chunker import Chunk, load_sample_markdown_corpus
from .duckdb_store import DuckDBVectorStore
from .hybrid_search import HybridSearchEngine
from .llm_backend import (
    LlamaMacOSClient,
    get_default_client,
    get_default_embedder,
    split_sentences,
    tokenize,
)
from .reranker import CrossEncoderReranker
from .scratch_rag import (
    build_rag_prompt,
    compute_retrieval_confidence,
    format_abstention_response,
)

_JUDGE_SCORE_RE = re.compile(r"\b([1-5](?:\.\d+)?)\b")


@dataclass(frozen=True)
class EvalCase:
    """A single labeled evaluation test case grounded in the corpus."""

    case_id: str
    category: str
    query: str
    expected_doc_sources: tuple[str, ...]
    expected_evidence_groups: tuple[tuple[str, ...], ...]
    reference_answer: str
    should_abstain: bool = False
    department: str | None = None
    min_year: int | None = None


@dataclass(frozen=True)
class EvalPipelineConfig:
    """Configuration snapshot evaluated by the benchmark runner."""

    name: str
    chunk_strategy: str = "markdown"
    chunk_size: int = 480
    chunk_overlap: int = 70
    alpha: float = 0.5
    fusion_method: str = "rrf"
    rrf_k: int = 60
    use_reranker: bool = True
    stage1_k: int = 12
    top_k: int = 3
    abstention_threshold: float = 0.0


@dataclass
class CaseEvalResult:
    """Per-query evaluation trace and metrics."""

    case_id: str
    category: str
    query: str
    should_abstain: bool
    first_hit_rank: int | None
    recall: float
    base_recall: float
    reciprocal_rank: float
    ndcg: float
    context_precision: float
    peak_confidence: float
    abstained: bool
    abstention_correct: bool
    groundedness: float
    answer_relevance: float
    latency_ms: float
    top_doc_source: str = ""
    answer_preview: str = ""


@dataclass
class EvalSummaryReport:
    """Aggregate benchmark report across retrieval, abstention, and RAG Triad."""

    config: EvalPipelineConfig
    case_results: list[CaseEvalResult]
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    context_relevance: float
    groundedness: float
    answer_relevance: float
    true_refusal_rate: float
    false_refusal_rate: float
    abstention_accuracy: float
    avg_latency_ms: float
    triad_mode: str = "retrieval+deterministic"
    category_breakdown: dict[str, dict[str, float]] = field(default_factory=dict)


DEFAULT_EVAL_BENCHMARK: tuple[EvalCase, ...] = (
    # --- Exact Codes & Identifiers ---
    EvalCase(
        case_id="EC-01",
        category="exact_code",
        query="What causes DuckDB diagnostic error ERR-VEC-768 and how do you fix it?",
        expected_doc_sources=("02_duckdb_vectors.md",),
        expected_evidence_groups=(("err-vec-768", "dimension mismatch"),),
        reference_answer=(
            "ERR-VEC-768 occurs when indexing and querying use different embedding dimensions "
            "(such as 768 vs 384). Enforce one consistent embedding dimension and store the model ID."
        ),
    ),
    EvalCase(
        case_id="EC-02",
        category="exact_code",
        query="What triggers diagnostic code ERR-CHUNK-004 in DuckDB?",
        expected_doc_sources=("02_duckdb_vectors.md",),
        expected_evidence_groups=(("err-chunk-004", "zero vector"),),
        reference_answer=(
            "ERR-CHUNK-004 occurs when whitespace-only or short chunks under 15 characters "
            "produce a zero vector norm, causing array_cosine_similarity to return NULL or NaN."
        ),
    ),
    EvalCase(
        case_id="EC-03",
        category="exact_code",
        query="What are the default BM25-K1-1.2 and b parameters in DuckDB full-text search?",
        expected_doc_sources=("02_duckdb_vectors.md", "03_production_rag_patterns.md"),
        expected_evidence_groups=(("bm25-k1-1.2", "0.75"),),
        reference_answer=(
            "DuckDB FTS uses Okapi BM25 with default parameters k1 = 1.2 (BM25-K1-1.2) "
            "and document length normalization b = 0.75."
        ),
    ),
    # --- Semantic Paraphrases ---
    EvalCase(
        case_id="SP-01",
        category="semantic_paraphrase",
        query="Why do language models invent plausible wrong facts about private company wikis?",
        expected_doc_sources=("01_rag_fundamentals.md",),
        expected_evidence_groups=(("parametric memory", "hallucin"),),
        reference_answer=(
            "LLMs rely on parametric memory with knowledge cutoffs and have never seen private "
            "proprietary data, so they fabricate plausible-sounding explanations (like PROTO-RAG-101)."
        ),
    ),
    EvalCase(
        case_id="SP-02",
        category="semantic_paraphrase",
        query="Why does vector angle beat Euclidean distance for passages of different lengths?",
        expected_doc_sources=("01_rag_fundamentals.md",),
        expected_evidence_groups=(("cosine similarity", "magnitude"),),
        reference_answer=(
            "Cosine similarity normalizes by vector magnitude, so short and long passages "
            "on the same topic point in nearly the same direction and score near 1.0."
        ),
    ),
    EvalCase(
        case_id="SP-03",
        category="semantic_paraphrase",
        query="What happens when you stuff 50 noisy passages into the middle of an LLM prompt?",
        expected_doc_sources=("03_production_rag_patterns.md",),
        expected_evidence_groups=(("lost in the middle", "25%"),),
        reference_answer=(
            "Stuffing 50 noisy chunks triggers the Lost in the Middle effect, dropping LLM accuracy "
            "by up to 25% while quadrupling inference latency."
        ),
    ),
    EvalCase(
        case_id="SP-04",
        category="semantic_paraphrase",
        query="How does generating a hypothetical answer passage bridge wording gaps between short questions and documents?",
        expected_doc_sources=("04_advanced_graph_modular_rag.md",),
        expected_evidence_groups=(("hyde", "hypothetical"),),
        reference_answer=(
            "HyDE (Hypothetical Document Embeddings) generates a plausible hypothetical answer passage "
            "and embeds it so query vectors align with answer-style document chunks."
        ),
    ),
    # --- Multi-Hop / Cross-Section ---
    EvalCase(
        case_id="MH-01",
        category="multi_hop",
        query="How does DuckDB vss HNSW scaling pair with two-stage reranking STAGE2-RERANK-15to3?",
        expected_doc_sources=("02_duckdb_vectors.md", "03_production_rag_patterns.md"),
        expected_evidence_groups=(("vss", "hnsw"), ("stage2-rerank-15to3",)),
        reference_answer=(
            "DuckDB vss adds HNSW approximate nearest-neighbor indexing for fast Stage-1 recall, "
            "and STAGE2-RERANK-15to3 filters the top 15-25 candidates down to 3-5 via a Cross-Encoder."
        ),
    ),
    EvalCase(
        case_id="MH-02",
        category="multi_hop",
        query="Compare Reciprocal Rank Fusion RRF-K60 and Convex Combination CONVEX-ALPHA-70.",
        expected_doc_sources=(
            "03_production_rag_patterns.md",
            "04_advanced_graph_modular_rag.md",
        ),
        expected_evidence_groups=(
            ("rrf-k60", "rank"),
            ("convex-alpha-70", "min-max"),
        ),
        reference_answer=(
            "RRF-K60 merges rank positions scale-invariantly using k=60, whereas CONVEX-ALPHA-70 "
            "Min-Max normalizes scores to [0, 1] and computes a weighted linear sum (70% vector + 30% keyword)."
        ),
    ),
    EvalCase(
        case_id="MH-03",
        category="multi_hop",
        query="How does Lewis et al. (2020) two-phase RAG connect offline indexing with GraphRAG triples?",
        expected_doc_sources=(
            "01_rag_fundamentals.md",
            "04_advanced_graph_modular_rag.md",
        ),
        expected_evidence_groups=(
            ("lewis", "offline indexing"),
            ("graphrag", "knowledge graph"),
        ),
        reference_answer=(
            "Lewis et al. (2020) introduced offline indexing and online query/generation, which "
            "GraphRAG extends by walking 1-to-2 hop Knowledge Graph entity-relationship triples."
        ),
    ),
    # --- SQL Metadata-Filtered ---
    EvalCase(
        case_id="MF-01",
        category="metadata_filtered",
        query="Which vector databases natively support hybrid dense and sparse SPLADE or BM25F search?",
        expected_doc_sources=("04_advanced_graph_modular_rag.md",),
        expected_evidence_groups=(("qdrant", "weaviate"),),
        reference_answer=(
            "Qdrant supports named dense and SPLADE/BM25 sparse vectors with RRF, and Weaviate "
            "combines HNSW with BM25F and relativeScoreFusion or rankedFusion."
        ),
        department="advanced-architecture",
        min_year=2026,
    ),
    EvalCase(
        case_id="MF-02",
        category="metadata_filtered",
        query="How does DuckDB compute cosine similarity in SQL on FLOAT[N] columns?",
        expected_doc_sources=("02_duckdb_vectors.md",),
        expected_evidence_groups=(("array_cosine_similarity", "float"),),
        reference_answer=(
            "DuckDB stores fixed-size FLOAT[N] arrays and evaluates exact cosine similarity "
            "in SQL via array_cosine_similarity(embedding, query_vec)."
        ),
        department="storage-engineering",
        min_year=2025,
    ),
    # --- Unanswerable / Out-of-Corpus (Abstention Guardrail) ---
    EvalCase(
        case_id="UA-01",
        category="unanswerable",
        query="What is the warranty period for the Mars Rover Mk-IV titanium suspension?",
        expected_doc_sources=(),
        expected_evidence_groups=(),
        reference_answer="Out of corpus; pipeline should abstain.",
        should_abstain=True,
    ),
    EvalCase(
        case_id="UA-02",
        category="unanswerable",
        query="What temperature should sourdough bread be baked at in a Dutch oven?",
        expected_doc_sources=(),
        expected_evidence_groups=(),
        reference_answer="Out of corpus; pipeline should abstain.",
        should_abstain=True,
    ),
    EvalCase(
        case_id="UA-03",
        category="unanswerable",
        query="How many vacation days do employees receive under the Q4 HR parental leave policy?",
        expected_doc_sources=(),
        expected_evidence_groups=(),
        reference_answer="Out of corpus; pipeline should abstain.",
        should_abstain=True,
    ),
)


def default_comparison_configs() -> list[EvalPipelineConfig]:
    """Return 4 baseline-to-production configurations for leaderboard comparison."""
    return [
        EvalPipelineConfig(
            name="1. Pure Vector (α=1.0)",
            alpha=1.0,
            use_reranker=False,
            abstention_threshold=0.0,
        ),
        EvalPipelineConfig(
            name="2. Pure BM25 (α=0.0)",
            alpha=0.0,
            use_reranker=False,
            abstention_threshold=0.0,
        ),
        EvalPipelineConfig(
            name="3. Hybrid RRF (α=0.5)",
            alpha=0.5,
            fusion_method="rrf",
            use_reranker=False,
            abstention_threshold=0.0,
        ),
        EvalPipelineConfig(
            name="4. Production + Abstention",
            alpha=0.5,
            fusion_method="rrf",
            use_reranker=True,
            stage1_k=12,
            top_k=3,
            abstention_threshold=0.38,
        ),
    ]


def _chunk_matches_case(
    doc_source: str,
    section_title: str,
    text: str,
    case: EvalCase,
) -> list[int]:
    """Return indices of evidence groups satisfied by this chunk."""
    if case.should_abstain:
        return []
    if case.expected_doc_sources and doc_source not in case.expected_doc_sources:
        return []
    haystack = f"{section_title}\n{text}".lower()
    return [
        idx
        for idx, group in enumerate(case.expected_evidence_groups)
        if all(term.lower() in haystack for term in group)
    ]


def _count_relevant_chunks(chunks: Sequence[Chunk], case: EvalCase) -> int:
    if case.should_abstain:
        return 0
    total = 0
    for ch in chunks:
        if case.department and case.department != "all" and ch.department != case.department:
            continue
        if case.min_year is not None and ch.updated_year < case.min_year:
            continue
        if _chunk_matches_case(ch.doc_source, ch.section_title, ch.text, case):
            total += 1
    return total


def _score_deterministic_groundedness(
    answer_text: str,
    context_texts: Sequence[str],
    reranker: CrossEncoderReranker,
) -> float:
    lines = [
        cleaned
        for line in split_sentences(answer_text, min_len=18)
        if len(cleaned := line.strip(" -*")) >= 18
        and not cleaned.lower().startswith("based strictly on")
    ]
    if not lines:
        return 1.0 if context_texts else 0.0
    grounded = 0
    for claim in lines[:6]:
        best = max(
            (reranker.score_pair(claim, ctx)[0] for ctx in context_texts),
            default=0.0,
        )
        if best >= 0.35:
            grounded += 1
    return round(grounded / len(lines[:6]), 4)


def _score_deterministic_answer_relevance(
    case: EvalCase,
    answer_text: str,
    abstained: bool,
) -> float:
    low = answer_text.lower()
    if case.should_abstain:
        if abstained:
            return 1.0
        refusal_cues = (
            "do not have",
            "cannot answer",
            "insufficient",
            "not mentioned",
            "not in the context",
        )
        return 0.8 if any(cue in low for cue in refusal_cues) else 0.0

    if abstained:
        return 0.0
    q_tokens = set(tokenize(case.query, stem=True, drop_stopwords=True))
    ref_tokens = set(tokenize(case.reference_answer, stem=True, drop_stopwords=True))
    ans_tokens = set(tokenize(answer_text, stem=True, drop_stopwords=True))
    q_cov = len(q_tokens & ans_tokens) / max(1, len(q_tokens))
    ref_cov = len(ref_tokens & ans_tokens) / max(1, len(ref_tokens))
    ev_hits = sum(
        1
        for grp in case.expected_evidence_groups
        if all(term.lower() in low for term in grp)
    ) / max(1, len(case.expected_evidence_groups))
    return round(min(1.0, 0.25 * q_cov + 0.35 * ref_cov + 0.40 * ev_hits), 4)


def _llm_judge_triad(
    client: LlamaMacOSClient,
    model: str,
    case: EvalCase,
    context_texts: Sequence[str],
    answer_text: str,
) -> tuple[float, float] | None:
    """Optionally score Groundedness and Answer Relevance (1-5) via online LLM."""
    if not model or model == "educational-fallback":
        return None
    joined_ctx = "\n---\n".join(context_texts[:3])[:1400]
    prompt = (
        f"Question: {case.query}\n"
        f"Reference Fact: {case.reference_answer}\n"
        f"Retrieved Context:\n{joined_ctx}\n\n"
        f"Candidate Answer:\n{answer_text[:600]}\n\n"
        "Rate on a 1 to 5 scale (5 is best):\n"
        "Line 1: GROUNDEDNESS <1-5> (Are all claims supported strictly by Retrieved Context?)\n"
        "Line 2: RELEVANCE <1-5> (Does the answer directly and accurately answer Question?)"
    )
    res = client.generate(
        system_prompt="You are a strict RAG evaluator. Output only the two rated lines.",
        user_prompt=prompt,
        model=model,
        enable_thinking=False,
        temperature=0.0,
        max_tokens=48,
        retrieved_context=[],
    )
    if res.backend != "llama-macos":
        return None
    g_score: float | None = None
    r_score: float | None = None
    for line in res.content.splitlines():
        low = line.lower()
        m = _JUDGE_SCORE_RE.search(line)
        if not m:
            continue
        norm_val = round((float(m.group(1)) - 1.0) / 4.0, 4)
        if "ground" in low and g_score is None:
            g_score = max(0.0, min(1.0, norm_val))
        elif "relev" in low and r_score is None:
            r_score = max(0.0, min(1.0, norm_val))
    if g_score is not None and r_score is not None:
        return g_score, r_score
    return None


def evaluate_pipeline(
    config: EvalPipelineConfig,
    *,
    cases: Sequence[EvalCase] = DEFAULT_EVAL_BENCHMARK,
    store: DuckDBVectorStore | None = None,
    chunks: Sequence[Chunk] | None = None,
    embed_fn: Callable[[str], list[float]] | None = None,
    embedding_dim: int | None = None,
    llm_client: LlamaMacOSClient | None = None,
    model: str | None = None,
    run_generation: bool = False,
    use_llm_judge: bool = False,
) -> EvalSummaryReport:
    """Evaluate a RAG pipeline configuration on retrieval, abstention, and RAG Triad."""
    owns_store = store is None
    if chunks is None:
        corpus_chunks = load_sample_markdown_corpus(
            strategy=config.chunk_strategy,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
    else:
        corpus_chunks = list(chunks)

    if store is None:
        if embed_fn is None:
            default_emb = get_default_embedder()
            active_embed_fn = default_emb.embed
            active_dim = default_emb.dim
        else:
            active_embed_fn = embed_fn
            owner = getattr(embed_fn, "__self__", None)
            active_dim = int(embedding_dim or getattr(owner, "dim", 128))
        active_store = DuckDBVectorStore(
            embedding_dim=active_dim, embed_fn=active_embed_fn
        )
        active_store.index_chunks(corpus_chunks)
    else:
        active_store = store

    try:
        hybrid = HybridSearchEngine(active_store)
        reranker = CrossEncoderReranker()
        client = llm_client or get_default_client()
        gen_model = model if (run_generation and model) else "educational-fallback"
        threshold = max(0.0, min(1.0, float(config.abstention_threshold)))
        top_k = max(1, int(config.top_k))
        stage1_k = max(top_k, int(config.stage1_k))

        results: list[CaseEvalResult] = []
        used_llm_judge = False

        for case in cases:
            t0 = time.perf_counter()
            s1_pool = hybrid.search(
                case.query,
                top_k=stage1_k if config.use_reranker else top_k,
                alpha=config.alpha,
                rrf_k=config.rrf_k,
                fusion_method=config.fusion_method,
                department=case.department,
                min_year=case.min_year,
            )

            if config.use_reranker and s1_pool:
                reranked = reranker.rerank(case.query, s1_pool, top_k=top_k)
                candidates = [
                    (
                        item.doc_source,
                        item.section_title,
                        item.text,
                        compute_retrieval_confidence(rerank_score=item.rerank_score),
                    )
                    for item in reranked
                ]
            else:
                candidates = [
                    (
                        item.doc_source,
                        item.section_title,
                        item.text,
                        compute_retrieval_confidence(
                            vector_score=item.vector_score,
                            bm25_score=item.bm25_score,
                            query=case.query,
                            chunk_text=item.text,
                        ),
                    )
                    for item in s1_pool[:top_k]
                ]

            peak_conf = round(max((c[3] for c in candidates), default=0.0), 4)
            abstained = threshold > 0.0 and peak_conf < threshold

            # Compute un-gated base recall so threshold sweeps can plot retention curves cleanly.
            total_groups = max(1, len(case.expected_evidence_groups))
            covered_groups: set[int] = set()
            rels: list[float] = []
            first_hit_rank: int | None = None
            for idx, (doc_src, sec_title, txt, _) in enumerate(candidates):
                matched = _chunk_matches_case(doc_src, sec_title, txt, case)
                if matched:
                    if first_hit_rank is None:
                        first_hit_rank = idx + 1
                    covered_groups.update(matched)
                    rels.append(1.0)
                else:
                    rels.append(0.0)

            base_recall = (
                0.0 if case.should_abstain else round(len(covered_groups) / total_groups, 4)
            )

            if abstained:
                recall = 0.0
                rr = 0.0
                ndcg = 0.0
                ctx_prec = 1.0 if case.should_abstain else 0.0
                first_hit_rank = None
                context_texts: list[str] = []
                answer_text = format_abstention_response(
                    case.query, peak_conf, threshold
                )
            else:
                recall = base_recall
                rr = round(1.0 / first_hit_rank, 4) if first_hit_rank else 0.0
                total_rel = _count_relevant_chunks(corpus_chunks, case)
                ideal_n = min(top_k, max(1, total_rel))
                dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rels[:top_k]))
                idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_n))
                ndcg = round(min(1.0, dcg / idcg), 4) if (idcg > 0.0 and not case.should_abstain) else 0.0
                ctx_prec = (
                    0.0
                    if case.should_abstain
                    else (round(sum(rels) / len(candidates), 4) if candidates else 0.0)
                )
                context_texts = [c[2] for c in candidates]
                sys_p, usr_p = build_rag_prompt(
                    case.query,
                    [(c[2], c[3]) for c in candidates],
                )
                gen = client.generate(
                    system_prompt=sys_p,
                    user_prompt=usr_p,
                    model=gen_model,
                    enable_thinking=False,
                    max_tokens=220,
                    retrieved_context=context_texts,
                )
                answer_text = gen.content

            if abstained:
                groundedness = 1.0
                answer_rel = _score_deterministic_answer_relevance(
                    case, answer_text, abstained=True
                )
            else:
                judged = (
                    _llm_judge_triad(client, gen_model, case, context_texts, answer_text)
                    if (run_generation and use_llm_judge)
                    else None
                )
                if judged is not None:
                    used_llm_judge = True
                    groundedness, answer_rel = judged
                else:
                    groundedness = _score_deterministic_groundedness(
                        answer_text, context_texts, reranker
                    )
                    answer_rel = _score_deterministic_answer_relevance(
                        case, answer_text, abstained=False
                    )

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            results.append(
                CaseEvalResult(
                    case_id=case.case_id,
                    category=case.category,
                    query=case.query,
                    should_abstain=case.should_abstain,
                    first_hit_rank=first_hit_rank,
                    recall=recall,
                    base_recall=base_recall,
                    reciprocal_rank=rr,
                    ndcg=ndcg,
                    context_precision=ctx_prec,
                    peak_confidence=peak_conf,
                    abstained=abstained,
                    abstention_correct=(abstained == case.should_abstain),
                    groundedness=groundedness,
                    answer_relevance=answer_rel,
                    latency_ms=elapsed_ms,
                    top_doc_source=candidates[0][0] if candidates else "",
                    answer_preview=answer_text[:220],
                )
            )
    finally:
        if owns_store:
            active_store.close()

    answerable = [r for r in results if not r.should_abstain]
    unanswerable = [r for r in results if r.should_abstain]
    n_ans = max(1, len(answerable))
    n_unans = max(1, len(unanswerable))
    n_all = max(1, len(results))

    true_refusals = sum(1 for r in unanswerable if r.abstained)
    false_refusals = sum(1 for r in answerable if r.abstained)
    abst_ok = sum(1 for r in results if r.abstention_correct)

    categories: dict[str, dict[str, float]] = {}
    for cat in dict.fromkeys(r.category for r in results):
        subset = [r for r in results if r.category == cat]
        ans_sub = [r for r in subset if not r.should_abstain]
        categories[cat] = {
            "count": float(len(subset)),
            "recall": round(sum(r.recall for r in ans_sub) / len(ans_sub), 4)
            if ans_sub
            else 0.0,
            "mrr": round(sum(r.reciprocal_rank for r in ans_sub) / len(ans_sub), 4)
            if ans_sub
            else 0.0,
            "abstention_accuracy": round(
                sum(1 for r in subset if r.abstention_correct) / len(subset), 4
            ),
        }

    triad_mode = (
        "llm-judge"
        if used_llm_judge
        else ("live-llm+deterministic" if run_generation else "retrieval+deterministic")
    )

    return EvalSummaryReport(
        config=config,
        case_results=results,
        recall_at_k=round(sum(r.recall for r in answerable) / n_ans, 4),
        mrr=round(sum(r.reciprocal_rank for r in answerable) / n_ans, 4),
        ndcg_at_k=round(sum(r.ndcg for r in answerable) / n_ans, 4),
        context_relevance=round(sum(r.context_precision for r in results) / n_all, 4),
        groundedness=round(sum(r.groundedness for r in results) / n_all, 4),
        answer_relevance=round(sum(r.answer_relevance for r in results) / n_all, 4),
        true_refusal_rate=round(true_refusals / n_unans, 4) if unanswerable else 1.0,
        false_refusal_rate=round(false_refusals / n_ans, 4),
        abstention_accuracy=round(abst_ok / n_all, 4),
        avg_latency_ms=round(sum(r.latency_ms for r in results) / n_all, 2),
        triad_mode=triad_mode,
        category_breakdown=categories,
    )


def sweep_abstention_thresholds(
    report_or_results: EvalSummaryReport | Sequence[CaseEvalResult],
    thresholds: Sequence[float] = (
        0.0,
        0.2,
        0.25,
        0.3,
        0.35,
        0.4,
        0.45,
        0.5,
        0.6,
        0.7,
        0.8,
    ),
) -> list[dict[str, float]]:
    """Compute retention vs. refusal metrics across abstention cutoffs without re-querying."""
    results = (
        report_or_results.case_results
        if isinstance(report_or_results, EvalSummaryReport)
        else list(report_or_results)
    )
    answerable = [r for r in results if not r.should_abstain]
    unanswerable = [r for r in results if r.should_abstain]
    n_ans = max(1, len(answerable))
    n_unans = max(1, len(unanswerable))
    n_all = max(1, len(results))

    points: list[dict[str, float]] = []
    for raw_t in thresholds:
        t = round(max(0.0, min(1.0, float(raw_t))), 3)
        kept = [r for r in answerable if t == 0.0 or r.peak_confidence >= t]
        refused_unans = [r for r in unanswerable if t > 0.0 and r.peak_confidence < t]
        retained_rate = len(kept) / n_ans
        true_refusal = len(refused_unans) / n_unans if unanswerable else 1.0
        false_refusal = 1.0 - retained_rate
        ans_recall = sum(r.base_recall for r in kept) / n_ans
        abst_acc = (len(kept) + len(refused_unans)) / n_all
        f1 = (
            (2.0 * retained_rate * true_refusal) / (retained_rate + true_refusal)
            if (retained_rate + true_refusal) > 0.0
            else 0.0
        )
        points.append(
            {
                "threshold": t,
                "answerable_retained": round(retained_rate, 4),
                "answerable_recall": round(ans_recall, 4),
                "true_refusal_rate": round(true_refusal, 4),
                "false_refusal_rate": round(false_refusal, 4),
                "abstention_accuracy": round(abst_acc, 4),
                "harmonic_f1": round(f1, 4),
            }
        )
    return points
