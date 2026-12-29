"""Local LLM & Embedding Backend for Llama.app (ggml-org/Llama-macOS)."""

from __future__ import annotations

import functools
import hashlib
import http.client
import json
import math
import re
import time
import urllib.parse
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .scratch_rag import (
    STOPWORDS,
    build_rag_prompt,
    clamp,
    format_abstention_response,
    normalize_vector,
    split_sentences,
    tokenize,
)

DEFAULT_LLAMA_MACOS_URL = "http://localhost:9931"
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_MAX_RESPONSE_BYTES = 4_194_304
_MAX_CACHE_SIZE = 4096
_MODELS_CACHE_TTL_SECONDS = 10.0
_WS_COLLAPSE_RE = re.compile(r"\s+")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}),
    _NoRedirectHandler,
)

SEMANTIC_CLUSTERS: tuple[tuple[str, frozenset[str]], ...] = tuple(
    (name, frozenset(words.split()))
    for name, words in (
        (
            "ev_efficiency_mpge",
            "efficiency efficient mpge gallon gasoline combustion energy 85% 90% 33.7 135 kwh miles consumption aerodynamic drag highway velocity emissions carbon",
        ),
        (
            "ev_regen_braking_driving",
            "regenerative braking brake brakes deceleration kinetic generator 70% friction pedal one-pedal rotors pads 100000 150000 slowing stop",
        ),
        (
            "ev_battery_chemistry",
            "battery batteries chemistry lfp phosphate iron nmc nca nickel cobalt manganese solid-state solid electrolyte anode density wh kg degradation cycles",
        ),
        (
            "ev_charging_800v_nacs",
            "charging charge charger fast dc 800-volt 800v 400-volt 350 kw nacs j3400 connector soc 80% taper plating preconditioning bidirectional v2h v2g blackout household grid",
        ),
        (
            "ev_motors_torque_powertrain",
            "motor motors torque rpm instantaneous transmission pmsm permanent magnet neodymium synchronous induction electromagnetic freewheel cogging wheel wheels",
        ),
        (
            "ev_thermal_winter_heatpump",
            "cold winter freezing weather temperature range heat pump pumps cabin heating heater ptc resistive viscosity ambient thermal",
        ),
        (
            "ev_history_space_lunar",
            "history 1899 jamais contente jenatzy belgian 100 105.88 first apollo lunar roving moon 1971 1972 silver-zinc",
        ),
        (
            "ev_safety_bms_electrical",
            "bms management isolation chassis contactor contactors pyrotechnic collision orange high-voltage 12-volt auxiliary dc-to-dc converter",
        ),
        (
            "rag_hallucination_grounding",
            "rag retrieval augmented generation hallucinate hallucination cutoff private grounding grounded context prompt parametric proto-rag-101 lewis",
        ),
        (
            "vectors_cosine_embeddings",
            "vector vectors embedding embeddings cosine similarity dot product norm magnitude angle euclidean bge dimension 768 384 128 err-vec-768 err-chunk-004",
        ),
        (
            "duckdb_sql_storage",
            "duckdb sql database table array_cosine_similarity float vss hnsw fts index persistent memory",
        ),
        (
            "hybrid_bm25_rrf",
            "hybrid bm25 keyword lexical semantic rrf reciprocal rank fusion rrf-k60 bm25-k1-1.2 k1 exact code identifier",
        ),
        (
            "reranking_cross_encoder",
            "rerank reranker reranking cross-encoder bi-encoder ms-marco qwen3 jina mxbai stage stage2-rerank-15to3 noise distractor precision lost middle context-rot rot attention",
        ),
        (
            "agentic_rag_workflow",
            "agent agentic multi-hop multi-step decompose decomposition planner sub-query iterative verify verification verifier faithfulness audit citation",
        ),
        (
            "chunking_splitting",
            "chunk chunks chunking split splitting overlap boundary window token tokens section markdown character paragraph contextual contextualize parent-child small-to-big parent child late-chunking",
        ),
        (
            "graph_rag_knowledge",
            "graph graphrag lightrag hipporag leiden community communities global sensemaking knowledge entity entities triple triples relation relationship relationships hop hops traverse traversal subgraph node edge",
        ),
        (
            "modular_query_expansion",
            "modular hyde hypothetical multi-query expansion expand convex linear dbsf normalization splade dense sparse metadata filter filtering qdrant weaviate pinecone elasticsearch pgvector lancedb cohere convex-alpha-70",
        ),
    )
)


def embedding_band_bounds(dim: int) -> tuple[int, int]:
    """Return `(num_clusters, lex_end)` boundaries partitioning a `dim`-D vector."""
    num_clusters = min(len(SEMANTIC_CLUSTERS), dim // 3)
    lex_end = max(num_clusters, min(dim - max(1, dim // 4), int(dim * 0.6)))
    return num_clusters, lex_end


class LocalEmbeddingEngine:
    """Deterministic local embedding engine (concept clusters + token hashes + 3-grams)."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = int(dim)
        if self.dim < 32:
            raise ValueError("Embedding dimension must be at least 32.")

    def embed(self, text: str) -> list[float]:
        """Compute a unit-normalized float vector of length `self.dim`."""
        cleaned = text.strip()
        if not cleaned:
            return [0.0] * self.dim

        vec = [0.0] * self.dim
        tokens = tokenize(cleaned)
        num_clusters, lex_end = embedding_band_bounds(self.dim)

        for idx in range(num_clusters):
            _, cluster_words = SEMANTIC_CLUSTERS[idx]
            matches = sum(1 for t in tokens if t in cluster_words)
            if matches > 0:
                vec[idx] = 1.8 * (1.0 + math.log1p(matches))

        lex_start = num_clusters
        lex_span = lex_end - lex_start
        if lex_span > 0:
            for tok in tokens:
                if tok in STOPWORDS:
                    continue
                digest = hashlib.md5(
                    tok.encode("utf-8"), usedforsecurity=False
                ).digest()
                slot1 = lex_start + (int.from_bytes(digest[0:2], "little") % lex_span)
                sign1 = 1.0 if (digest[2] & 1) == 0 else -1.0
                slot2 = lex_start + (int.from_bytes(digest[4:6], "little") % lex_span)
                sign2 = 1.0 if (digest[6] & 1) == 0 else -1.0
                weight = 1.6 if ("-" in tok or any(c.isdigit() for c in tok)) else 1.0
                vec[slot1] += sign1 * weight
                vec[slot2] += sign2 * (0.5 * weight)

        ngram_start = lex_end
        ngram_span = self.dim - ngram_start
        if ngram_span > 0:
            compact = _WS_COLLAPSE_RE.sub(" ", cleaned.lower())
            for i in range(max(0, len(compact) - 2)):
                h = int.from_bytes(
                    hashlib.md5(
                        compact[i : i + 3].encode("utf-8"), usedforsecurity=False
                    ).digest()[:2],
                    "little",
                )
                vec[ngram_start + (h % ngram_span)] += 0.25

        return normalize_vector(vec)


@dataclass
class LLMGenerationResult:
    """Result from Llama.app or the offline fallback synthesizer."""

    content: str
    model: str
    backend: str
    latency_ms: float


def _has_unsafe_path(raw: str, path_part: str) -> bool:
    unquoted = urllib.parse.unquote(path_part)
    return (
        any(c.isspace() or ord(c) < 32 or c == "\\" for c in raw)
        or ".." in unquoted.split("/")
        or "\\" in unquoted
    )


class LlamaMacOSClient:
    """Client for the local ggml-org/Llama-macOS server."""

    def __init__(
        self,
        base_url: str = DEFAULT_LLAMA_MACOS_URL,
        timeout_seconds: float = 45.0,
    ) -> None:
        cleaned_url = base_url.rstrip("/")
        parsed = urllib.parse.urlparse(cleaned_url)
        port = parsed.port
        if (
            _has_unsafe_path(base_url, parsed.path)
            or parsed.scheme not in ("http", "https")
            or not parsed.netloc
            or parsed.hostname not in _LOOPBACK_HOSTS
            or (port is not None and not (1 <= port <= 65535))
            or any(
                (
                    parsed.username,
                    parsed.password,
                    parsed.params,
                    parsed.query,
                    parsed.fragment,
                )
            )
        ):
            raise ValueError(f"Invalid loopback HTTP(S) base_url: {base_url!r}")
        self.base_url = cleaned_url
        self.timeout_seconds = max(0.5, float(timeout_seconds))
        self._models_cache: tuple[float, list[str]] | None = None

    def _request_json(
        self,
        path: str,
        timeout: float,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not path.startswith("/") or _has_unsafe_path(path, path):
            raise ValueError(f"Invalid API path: {path!r}")
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers=headers,
            method="POST" if payload is not None else "GET",
        )
        with _NO_REDIRECT_OPENER.open(req, timeout=timeout) as resp:
            raw = resp.read(_MAX_RESPONSE_BYTES + 1)
        if len(raw) > _MAX_RESPONSE_BYTES:
            raise ValueError("Response exceeded 4 MiB safety limit.")
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise TypeError("Expected JSON object response.")
        return parsed

    def check_health(self) -> tuple[bool, list[str], str]:
        """Query `GET /v1/models` to verify Llama.app availability."""
        try:
            payload = self._request_json("/v1/models", timeout=2.5)
            models = sorted(
                {
                    str(item["id"])
                    for item in payload.get("data", [])
                    if isinstance(item, dict) and item.get("id")
                }
            )
            self._models_cache = (time.monotonic(), models)
            return (
                True,
                models,
                f"Connected to Llama.app at {self.base_url} ({len(models)} model(s) found)",
            )
        except (OSError, http.client.HTTPException, TypeError, ValueError) as exc:
            self._models_cache = None
            return (
                False,
                [],
                (
                    f"Llama.app server not detected at {self.base_url} ({exc.__class__.__name__}). "
                    "Using built-in educational fallback mode so all interactive demos remain runnable."
                ),
            )

    def _resolve_model(self, model: str | None) -> str | None:
        if model == "educational-fallback":
            return None
        if model and model != "auto":
            return model
        if self._models_cache is not None:
            ts, cached_models = self._models_cache
            if time.monotonic() - ts <= _MODELS_CACHE_TTL_SECONDS:
                return cached_models[0] if cached_models else None
        online, models, _ = self.check_health()
        return models[0] if (online and models) else None

    @staticmethod
    def _normalize_embedding(raw_vec: Any) -> list[float]:
        if not isinstance(raw_vec, list) or not (1 <= len(raw_vec) <= 4096):
            raise ValueError("Invalid embedding vector dimensions in response.")
        floats: list[float] = []
        for val in raw_vec:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise TypeError("Embedding vector contains non-numeric entries.")
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError("Embedding vector contains non-finite values.")
            floats.append(fval)
        return normalize_vector(floats)

    def _embed_with_selected_model(
        self,
        texts: Sequence[str],
        selected_model: str | None,
        batch_size: int = 16,
    ) -> list[list[float]]:
        if not texts:
            return []

        cleaned = [t.strip() for t in texts]
        non_empty_indices = [idx for idx, txt in enumerate(cleaned) if txt]
        if not non_empty_indices:
            raise ValueError(
                "Cannot embed blank-only inputs without a known dimension."
            )

        step = max(1, min(32, int(batch_size)))
        vectors_by_idx: dict[int, list[float]] = {}
        expected_dim: int | None = None

        for offset in range(0, len(non_empty_indices), step):
            batch_indices = non_empty_indices[offset : offset + step]
            batch_inputs = [cleaned[i] for i in batch_indices]
            body: dict[str, Any] = {"input": batch_inputs}
            if selected_model:
                body["model"] = selected_model
            resp_json = self._request_json(
                "/v1/embeddings",
                timeout=self.timeout_seconds,
                payload=body,
            )
            data = resp_json.get("data")
            if not isinstance(data, list) or len(data) != len(batch_inputs):
                raise ValueError("Unexpected /v1/embeddings response payload length.")

            if any(isinstance(item, dict) and "index" in item for item in data):
                entries: list[dict[str, Any] | None] = [None] * len(batch_inputs)
                for item in data:
                    if not isinstance(item, dict):
                        raise TypeError("Expected object entry in /v1/embeddings data.")
                    idx = item.get("index")
                    if (
                        isinstance(idx, bool)
                        or not isinstance(idx, int)
                        or not (0 <= idx < len(batch_inputs))
                    ):
                        raise ValueError(
                            "Invalid embedding index in /v1/embeddings data."
                        )
                    if entries[idx] is not None:
                        raise ValueError(
                            "Duplicate embedding index in /v1/embeddings data."
                        )
                    entries[idx] = item
                ordered_entries = [item for item in entries if item is not None]
            else:
                if not all(isinstance(item, dict) for item in data):
                    raise TypeError("Expected object entry in /v1/embeddings data.")
                ordered_entries = list(data)

            for pos, item in enumerate(ordered_entries):
                norm_vec = self._normalize_embedding(item.get("embedding"))
                if expected_dim is None:
                    expected_dim = len(norm_vec)
                elif len(norm_vec) != expected_dim:
                    raise ValueError(
                        f"Inconsistent embedding dimensions: {expected_dim} vs {len(norm_vec)}"
                    )
                vectors_by_idx[batch_indices[pos]] = norm_vec

        if expected_dim is None:
            raise ValueError("No embedding vectors returned by /v1/embeddings.")
        zero_vec = [0.0] * expected_dim
        return [
            vectors_by_idx[i] if i in vectors_by_idx else list(zero_vec)
            for i in range(len(cleaned))
        ]

    def embed_texts(
        self,
        texts: Sequence[str],
        model: str | None = None,
        batch_size: int = 16,
    ) -> list[list[float]]:
        """Query `POST /v1/embeddings` on the local OpenAI-compatible server."""
        if model == "educational-fallback":
            raise ValueError(
                "Cannot query /v1/embeddings in educational-fallback mode."
            )
        if not texts:
            return []
        return self._embed_with_selected_model(
            texts, self._resolve_model(model), batch_size=batch_size
        )

    def _probe_embeddings(
        self, model: str | None = None
    ) -> tuple[bool, int, str, str | None]:
        """Probe `POST /v1/embeddings` and return `(ok, dim, status_msg, resolved_model)`."""
        if model == "educational-fallback":
            return (
                False,
                0,
                "Offline educational mode selected; using 128-D local hash embeddings.",
                None,
            )
        online, models, health_msg = self.check_health()
        if not online:
            return False, 0, f"Neural embeddings unavailable ({health_msg})", None
        probe_model = (
            model if (model and model != "auto") else (models[0] if models else None)
        )
        try:
            vecs = self._embed_with_selected_model(
                ["RAG Tutor embedding dimension probe"], probe_model
            )
            dim = len(vecs[0])
            return (
                True,
                dim,
                f"Connected to {self.base_url}/v1/embeddings ({dim}-D neural vectors)",
                probe_model,
            )
        except (OSError, http.client.HTTPException, TypeError, ValueError) as exc:
            return (
                False,
                0,
                (
                    f"/v1/embeddings unavailable at {self.base_url} ({exc.__class__.__name__}: {exc}). "
                    "Start llama-server with `--embedding` (or load an embedding GGUF) for neural vectors; "
                    "using 128-D local hash fallback."
                ),
                None,
            )

    def check_embeddings(self, model: str | None = None) -> tuple[bool, int, str]:
        """Probe `POST /v1/embeddings` to check availability and vector dimension."""
        ok, dim, msg, _ = self._probe_embeddings(model=model)
        return ok, dim, msg

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str | None = None,
        enable_thinking: bool = False,
        temperature: float = 0.2,
        max_tokens: int = 512,
        retrieved_context: list[str] | None = None,
    ) -> LLMGenerationResult:
        """Send a chat completion request to Llama.app with offline fallback."""
        t0 = time.perf_counter()
        selected_model = self._resolve_model(model)

        if selected_model:
            body: dict[str, Any] = {
                "model": selected_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": max(0.0, float(temperature)),
                "max_tokens": max(1, int(max_tokens)),
                "stream": False,
            }
            if not enable_thinking:
                body["reasoning_effort"] = "none"
                body["chat_template_kwargs"] = {"enable_thinking": False}
            try:
                resp_json = self._request_json(
                    "/v1/chat/completions",
                    timeout=self.timeout_seconds,
                    payload=body,
                )
                choices = resp_json.get("choices")
                if (
                    isinstance(choices, list)
                    and choices
                    and isinstance(choices[0], dict)
                ):
                    msg = choices[0].get("message")
                    content = (
                        str(msg.get("content") or "").strip()
                        if isinstance(msg, dict)
                        else ""
                    )
                    return LLMGenerationResult(
                        content=content,
                        model=selected_model,
                        backend="llama-macos",
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                    )
            except OSError, http.client.HTTPException, TypeError, ValueError:
                pass

        fallback_text = self._synthesize_educational_response(
            user_prompt=user_prompt,
            retrieved_context=retrieved_context,
        )
        return LLMGenerationResult(
            content=fallback_text,
            model="educational-fallback (local deterministic synthesizer)",
            backend="educational-fallback",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        )

    def generate_grounded(
        self,
        query: str,
        context_blocks: Sequence[tuple[str, float] | str],
        retrieved_context: Sequence[str],
        *,
        peak_confidence: float,
        abstention_threshold: float = 0.0,
        cite_chunks: bool = False,
        model: str | None = None,
        enable_thinking: bool = False,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> tuple[LLMGenerationResult, bool]:
        """Apply optional abstention cutoff, build `<context>` prompt, and generate."""
        threshold = clamp(float(abstention_threshold))
        if threshold > 0.0 and peak_confidence < threshold:
            return (
                LLMGenerationResult(
                    content=format_abstention_response(
                        query, peak_confidence, threshold
                    ),
                    model="abstention-guardrail",
                    backend="abstention-guardrail",
                    latency_ms=0.0,
                ),
                True,
            )
        system_prompt, user_prompt = build_rag_prompt(
            query, context_blocks, cite_chunks=cite_chunks
        )
        return (
            self.generate(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                model=model,
                enable_thinking=enable_thinking,
                temperature=temperature,
                max_tokens=max_tokens,
                retrieved_context=list(retrieved_context),
            ),
            False,
        )

    @staticmethod
    def _synthesize_educational_response(
        user_prompt: str,
        retrieved_context: list[str] | None = None,
    ) -> str:
        """Synthesize a grounded response from retrieved context when offline."""
        chunks = [c.strip() for c in (retrieved_context or ()) if c.strip()]
        if not chunks:
            return (
                "I do not have verified external context in my prompt for this question. "
                "Without Retrieval-Augmented Generation (RAG), a language model must guess "
                "from parametric memory—which risks hallucinating private codes (like "
                "`PROTO-RAG-101` or `ERR-VEC-768`) or specific numerical facts."
            )

        q_tokens = set(tokenize(user_prompt))
        scored_sentences: list[tuple[float, int, str]] = []
        for c_idx, chunk in enumerate(chunks):
            for s_clean in split_sentences(chunk, min_len=12):
                if s_clean.startswith("#"):
                    continue
                overlap = len(q_tokens & set(tokenize(s_clean)))
                scored_sentences.append(
                    (overlap + (0.25 if c_idx == 0 else 0.0), c_idx + 1, s_clean)
                )

        scored_sentences.sort(key=lambda item: item[0], reverse=True)
        top_picks = scored_sentences[:3] if scored_sentences else [(1.0, 1, chunks[0])]
        bullet_lines = [
            f"- {sent} *(Source: Retrieved Context #{src_idx})*"
            for _, src_idx, sent in top_picks
        ]
        return (
            "Based strictly on the retrieved context provided in the prompt:\n\n"
            + "\n".join(bullet_lines)
        )


class LlamaEmbeddingEngine:
    """OpenAI-compatible `/v1/embeddings` engine with caching and local fallback."""

    def __init__(
        self,
        client: LlamaMacOSClient | None = None,
        model: str | None = None,
        fallback_dim: int = 128,
    ) -> None:
        self.client = client or get_default_client()
        self.model = model
        self._fallback = LocalEmbeddingEngine(dim=fallback_dim)
        self._cache: dict[str, list[float]] = {}
        ok, detected_dim, msg, resolved_model = self.client._probe_embeddings(
            model=model
        )
        self.is_neural = ok
        self.dim = detected_dim if ok else self._fallback.dim
        self.status_message = msg
        self._resolved_model = resolved_model
        self._fallback_for_dim = (
            LocalEmbeddingEngine(dim=self.dim)
            if self.dim >= 32 and self.dim != self._fallback.dim
            else self._fallback
        )

    @property
    def backend_name(self) -> str:
        return "neural" if self.is_neural else "local-hash"

    def _cache_put(self, key: str, vec: list[float]) -> None:
        if key not in self._cache and len(self._cache) >= _MAX_CACHE_SIZE:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = vec

    def _fallback_embed(self, text: str) -> list[float]:
        if self.dim >= 32:
            return self._fallback_for_dim.embed(text)
        return normalize_vector(self._fallback.embed(text)[: self.dim])

    def embed(self, text: str) -> list[float]:
        """Compute or retrieve from cache a unit-normalized vector of length `self.dim`."""
        cleaned = text.strip()
        return self.embed_batch([cleaned])[0] if cleaned else [0.0] * self.dim

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed multiple texts in batches, caching every unique non-empty input."""
        cleaned = [t.strip() for t in texts]
        missing = list(
            dict.fromkeys(txt for txt in cleaned if txt and txt not in self._cache)
        )
        transient: dict[str, list[float]] = {}
        if missing:
            if self.is_neural:
                try:
                    vecs = self.client._embed_with_selected_model(
                        missing, self._resolved_model
                    )
                    if any(len(vec) != self.dim for vec in vecs):
                        raise ValueError(
                            f"Neural embedding dimension mismatch: expected {self.dim}-D."
                        )
                    for txt, vec in zip(missing, vecs):
                        self._cache_put(txt, vec)
                except (
                    OSError,
                    http.client.HTTPException,
                    TypeError,
                    ValueError,
                ) as exc:
                    self.status_message = f"Neural /v1/embeddings runtime fallback ({exc.__class__.__name__}: {exc})."
                    for txt in missing:
                        transient[txt] = self._fallback_embed(txt)
            else:
                for txt in missing:
                    self._cache_put(txt, self._fallback_embed(txt))

        zero_vec = [0.0] * self.dim
        return [
            self._cache[txt]
            if txt in self._cache
            else (transient[txt] if txt else list(zero_vec))
            for txt in cleaned
        ]


def resolve_embedder(
    mode: str = "local",
    base_url: str = DEFAULT_LLAMA_MACOS_URL,
    model: str | None = None,
    local_embedder: LocalEmbeddingEngine | None = None,
) -> tuple[LocalEmbeddingEngine | LlamaEmbeddingEngine, str]:
    """Return `(embedder, status_message)` for `'local'` or `'neural'` backend mode."""
    fallback = local_embedder or get_default_embedder()
    if mode == "neural":
        try:
            client = LlamaMacOSClient(base_url=base_url)
            engine = LlamaEmbeddingEngine(
                client=client,
                model=(model.strip() or "auto") if model is not None else None,
                fallback_dim=fallback.dim,
            )
            return engine, engine.status_message
        except ValueError as exc:
            return (
                fallback,
                f"Invalid loopback URL ({exc}); using {fallback.dim}-D local hash fallback.",
            )
    return (
        fallback,
        f"Local deterministic {fallback.dim}-D hash + cluster embedder active.",
    )


@functools.lru_cache(maxsize=1)
def get_default_client() -> LlamaMacOSClient:
    return LlamaMacOSClient()


@functools.lru_cache(maxsize=1)
def get_default_embedder() -> LocalEmbeddingEngine:
    return LocalEmbeddingEngine(dim=128)
