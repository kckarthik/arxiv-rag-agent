"""
ArXiv RAG — FastAPI Agent
Hand-written ReAct loop (no LangChain/LangGraph)
Designed for qwen2.5:1.5b — robust to malformed LLM output

Endpoints:
  POST /chat       ReAct agent — describe your project, get technique advice
  GET  /digest     Recent daily digests
  GET  /trending   Top papers by novelty + recency
  GET  /quality    Answer quality scores (LLM-as-judge aggregates)
  GET  /stats      Pipeline stats
  GET  /health     Service health

ReAct loop:
  1. Detect user level (beginner / intermediate / advanced)
  2. Loop MAX_REACT_STEPS times:
       LLM decides tool → 5-case validator → execute → accumulate evidence
  3. Synthesise answer adapted to user level
  4. Hallucination guard — every technique claim traced to a source
  5. LLM-as-judge scores the answer silently

Tools (6):
  recommend_techniques    PRIMARY — techniques for your exact problem
  find_similar_problems   semantic search on methodology + results only
  compare_approaches      structured comparison of two approaches
  semantic_search         general hybrid kNN + BM25 fallback
  search_by_section       targeted: methodology | results | code | conclusion
  get_paper_detail        full paper info by arxiv_id
"""

import json
import logging
import os
import re
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import psycopg2
import psycopg2.pool
import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from opensearchpy import OpenSearch
from pydantic import BaseModel
from sentence_transformers import CrossEncoder, SentenceTransformer

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────
OPENSEARCH_HOST = os.getenv("OPENSEARCH_HOST", "opensearch")
OPENSEARCH_PORT = int(os.getenv("OPENSEARCH_PORT", "9200"))
OPENSEARCH_INDEX = os.getenv("OPENSEARCH_INDEX", "arxiv_papers")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "ollama")
OLLAMA_PORT = os.getenv("OLLAMA_PORT", "11434")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen2.5:1.5b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-ai/nomic-embed-text-v1")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
OLLAMA_URL = f"http://{OLLAMA_HOST}:{OLLAMA_PORT}"
MAX_REACT_STEPS = int(os.getenv("MAX_REACT_STEPS", "5"))
MIN_REACT_STEPS = int(os.getenv("MIN_REACT_STEPS", "2"))
RECALL_TOP_K = int(os.getenv("RECALL_TOP_K", "20"))
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "8"))

# ─────────────────────────────────────────────────────────────────
# App + models (loaded once at startup)
# ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="ArXiv RAG Agent",
    description="Describe your ML project — get technique recommendations from research papers",
    version="1.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

embed_model: Optional[SentenceTransformer] = None
rerank_model: Optional[CrossEncoder] = None
os_client: Optional[OpenSearch] = None
db_pool: Optional[psycopg2.pool.SimpleConnectionPool] = None


@app.on_event("startup")
async def startup():
    global embed_model, rerank_model, os_client, db_pool

    log.info("Loading embedding model...")
    embed_model = SentenceTransformer(EMBED_MODEL, trust_remote_code=True)

    log.info("Loading reranker...")
    try:
        rerank_model = CrossEncoder(RERANK_MODEL)
        log.info("Reranker loaded.")
    except Exception as e:
        log.warning(f"Reranker unavailable: {e}")

    os_client = OpenSearch(
        hosts=[{"host": OPENSEARCH_HOST, "port": OPENSEARCH_PORT}],
        http_compress=True,
        use_ssl=False,
        verify_certs=False,
        timeout=30,
    )

    db_pool = psycopg2.pool.SimpleConnectionPool(
        1,
        10,
        host=os.getenv("POSTGRES_HOST"),
        port=os.getenv("POSTGRES_PORT"),
        dbname=os.getenv("POSTGRES_DB"),
        user=os.getenv("POSTGRES_USER"),
        password=os.getenv("POSTGRES_PASSWORD"),
    )
    log.info("Agent API ready.")


# ─────────────────────────────────────────────────────────────────
# Request / Response
# ─────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    question: str
    session_id: Optional[str] = None


class ChatResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]
    react_trace: List[Dict[str, Any]]
    user_level: str
    session_id: str
    response_time_seconds: float


# ─────────────────────────────────────────────────────────────────
# Tool definitions (plain dict — no framework needed)
# ─────────────────────────────────────────────────────────────────
TOOLS = {
    "recommend_techniques": "Find specific techniques from papers that solve the user's exact problem. PRIMARY tool.",
    "find_similar_problems": "Find papers where researchers faced a similar problem. Searches methodology + results sections.",
    "compare_approaches": "Compare two approaches or techniques head-to-head using paper evidence.",
    "semantic_search": "General semantic search across all papers. Fallback when other tools don't apply.",
    "search_by_section": "Search within a specific section: methodology, results, code, or conclusion.",
    "get_paper_detail": "Get full details of a paper by arxiv_id. Use when user asks about a specific paper.",
    "CONCLUDE": "Stop reasoning and synthesise the final answer. Use after MIN 2 tool calls.",
}


# ─────────────────────────────────────────────────────────────────
# Main chat endpoint
# ─────────────────────────────────────────────────────────────────
@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    if not req.question.strip():
        raise HTTPException(400, "Question cannot be empty")

    session_id = req.session_id or str(uuid.uuid4())
    start = time.time()

    # Detect user level from question
    user_level = _detect_level(req.question)

    # Run ReAct loop
    evidence, trace = _react_loop(req.question)

    # Synthesise answer adapted to user level
    answer, sources = _synthesise(req.question, evidence, user_level)

    # Hallucination guard
    answer = _hallucination_guard(answer, evidence)

    elapsed = round(time.time() - start, 2)

    # Save chat + run LLM judge in background thread (fire-and-forget)
    _save_chat(session_id, req.question, answer, sources, trace, user_level)
    threading.Thread(
        target=_run_judge_async,
        args=(session_id, req.question, answer, sources),
        daemon=True,
    ).start()

    return ChatResponse(
        answer=answer,
        sources=sources,
        react_trace=trace,
        user_level=user_level,
        session_id=session_id,
        response_time_seconds=elapsed,
    )


# ─────────────────────────────────────────────────────────────────
# ReAct Loop — hand-written, robust to 1.5b model quirks
# ─────────────────────────────────────────────────────────────────


def _react_loop(question: str) -> Tuple[List[Dict], List[Dict]]:
    evidence: List[Dict] = []
    trace: List[Dict] = []
    used: set = set()

    for step in range(MAX_REACT_STEPS):
        # LLM decides next action
        raw_action = _decide_action(question, evidence, step, used)

        # 5-case validator — never crashes on bad 1.5b output
        action = _validate_action(raw_action, step, used)

        trace.append({"step": step, "raw": raw_action, "action": action})

        if action == "CONCLUDE":
            break

        # Execute tool
        result, ms = _execute_tool(action, question)
        evidence.append({"step": step, "tool": action, "result": result, "ms": ms})
        trace[-1]["ms"] = ms
        used.add(action)

    return evidence, trace


def _decide_action(
    question: str,
    evidence: List[Dict],
    step: int,
    used: set,
) -> str:
    """Ask qwen2.5:1.5b which tool to use next. Keep prompt SHORT."""

    tools_list = "\n".join(
        [f"- {name}: {desc}" for name, desc in TOOLS.items() if name != "CONCLUDE" or step >= MIN_REACT_STEPS]
    )

    evidence_summary = ""
    if evidence:
        evidence_summary = "What I found so far:\n" + "\n".join(
            [f"  Step {e['step']}: used {e['tool']}" for e in evidence]
        )

    prompt = f"""You are deciding which research tool to call next.

User question: {question}

{evidence_summary}

Available tools:
{tools_list}

Already used: {", ".join(used) if used else "none"}
Step: {step + 1} of {MAX_REACT_STEPS}

Reply with ONLY the tool name. Nothing else."""

    return _llm(prompt, temperature=0.1, max_tokens=20).strip()


def _validate_action(raw: str, step: int, used: set) -> str:
    """
    5-case validator — handles all ways qwen2.5:1.5b can go wrong.

    Case 1: exact match                       → use it
    Case 2: partial / fuzzy match             → map to closest tool
    Case 3: too-early CONCLUDE (< MIN steps)  → override
    Case 4: repeated tool                     → pick next unused
    Case 5: garbage output                    → pick best unused tool
    """
    valid = list(TOOLS.keys())
    cleaned = raw.strip().lower().replace("-", "_").replace(" ", "_")

    # Case 1: exact match
    for t in valid:
        if t.lower() == cleaned:
            if t == "CONCLUDE" and step < MIN_REACT_STEPS:
                return _next_unused(used)  # Case 3
            if t in used and t != "CONCLUDE":
                return _next_unused(used)  # Case 4
            return t

    # Case 2: partial match
    for t in valid:
        if t.lower() in cleaned or cleaned in t.lower():
            if t == "CONCLUDE" and step < MIN_REACT_STEPS:
                return _next_unused(used)
            if t in used and t != "CONCLUDE":
                return _next_unused(used)
            return t

    # Case 3: "conclude" mentioned too early
    if "conclude" in cleaned and step < MIN_REACT_STEPS:
        return _next_unused(used)

    # Case 5: fallback
    return _next_unused(used)


def _next_unused(used: set) -> str:
    """Pick highest-priority tool not yet used."""
    priority = [
        "recommend_techniques",
        "find_similar_problems",
        "compare_approaches",
        "semantic_search",
        "search_by_section",
        "get_paper_detail",
    ]
    for t in priority:
        if t not in used:
            return t
    return "CONCLUDE"


# ─────────────────────────────────────────────────────────────────
# Tool implementations
# ─────────────────────────────────────────────────────────────────


def _execute_tool(tool: str, question: str) -> Tuple[Any, int]:
    start = time.time()
    try:
        if tool == "recommend_techniques":
            result = _recommend_techniques(question)
        elif tool == "find_similar_problems":
            result = _find_similar_problems(question)
        elif tool == "compare_approaches":
            result = _compare_approaches(question)
        elif tool == "semantic_search":
            result = _semantic_search(question)
        elif tool == "search_by_section":
            section = _detect_section(question)
            result = _search_by_section(question, section)
        elif tool == "get_paper_detail":
            arxiv_id = _extract_arxiv_id(question)
            result = _get_paper_detail(arxiv_id) if arxiv_id else []
        else:
            result = []
    except Exception as e:
        log.error(f"Tool {tool} failed: {e}")
        result = []
    return result, int((time.time() - start) * 1000)


def _recommend_techniques(query: str) -> List[Dict]:
    """
    Hybrid search biased toward methodology + results sections.
    This is the primary tool — finds "what technique solves this".
    """
    vec = _embed(query)
    resp = os_client.search(
        index=OPENSEARCH_INDEX,
        body={
            "size": RECALL_TOP_K,
            "query": {
                "hybrid": {
                    "queries": [
                        {
                            "multi_match": {
                                "query": query,
                                "fields": ["chunk_text^3", "key_techniques^3", "title^2", "topics^2"],
                            }
                        },
                        {"knn": {"embedding": {"vector": vec, "k": RECALL_TOP_K}}},
                    ],
                }
            },
            "post_filter": {"terms": {"section": ["methodology", "results", "conclusion"]}},
        },
        params={"search_pipeline": "hybrid-rrf-pipeline"},
    )
    results = _format(resp)
    return _rerank(query, results)


def _find_similar_problems(query: str) -> List[Dict]:
    """Search methodology + results for papers with similar problem setups."""
    vec = _embed(query)
    resp = os_client.search(
        index=OPENSEARCH_INDEX,
        body={
            "size": RECALL_TOP_K,
            "query": {
                "hybrid": {
                    "queries": [
                        {"multi_match": {"query": query, "fields": ["chunk_text^2", "title^2"]}},
                        {"knn": {"embedding": {"vector": vec, "k": RECALL_TOP_K}}},
                    ],
                }
            },
            "post_filter": {"terms": {"section": ["methodology", "results", "experiments"]}},
        },
        params={"search_pipeline": "hybrid-rrf-pipeline"},
    )
    return _rerank(query, _format(resp))


def _compare_approaches(query: str) -> List[Dict]:
    """Find papers comparing or ablating different approaches."""
    vec = _embed(query)
    resp = os_client.search(
        index=OPENSEARCH_INDEX,
        body={
            "size": RECALL_TOP_K,
            "query": {
                "hybrid": {
                    "queries": [
                        {"multi_match": {"query": query, "fields": ["chunk_text^2", "title^2"]}},
                        {"knn": {"embedding": {"vector": vec, "k": RECALL_TOP_K}}},
                    ],
                }
            },
            "post_filter": {"terms": {"section": ["results", "discussion", "experiments"]}},
        },
        params={"search_pipeline": "hybrid-rrf-pipeline"},
    )
    return _rerank(query, _format(resp))


def _semantic_search(query: str) -> List[Dict]:
    """General hybrid kNN + BM25 across all sections."""
    vec = _embed(query)
    resp = os_client.search(
        index=OPENSEARCH_INDEX,
        body={
            "size": RECALL_TOP_K,
            "query": {
                "hybrid": {
                    "queries": [
                        {
                            "multi_match": {
                                "query": query,
                                "fields": ["chunk_text^3", "title^2", "abstract", "topics", "key_techniques^2"],
                            }
                        },
                        {"knn": {"embedding": {"vector": vec, "k": RECALL_TOP_K}}},
                    ],
                }
            },
        },
        params={"search_pipeline": "hybrid-rrf-pipeline"},
    )
    return _rerank(query, _format(resp))


def _search_by_section(query: str, section: str) -> List[Dict]:
    """Targeted search within a specific section type."""
    vec = _embed(query)
    resp = os_client.search(
        index=OPENSEARCH_INDEX,
        body={
            "size": RECALL_TOP_K,
            "query": {
                "hybrid": {
                    "queries": [
                        {"multi_match": {"query": query, "fields": ["chunk_text^3", "title"]}},
                        {"knn": {"embedding": {"vector": vec, "k": RECALL_TOP_K}}},
                    ],
                }
            },
            "post_filter": {"term": {"section": section}},
        },
        params={"search_pipeline": "hybrid-rrf-pipeline"},
    )
    return _rerank(query, _format(resp))


def _get_paper_detail(arxiv_id: str) -> List[Dict]:
    resp = os_client.search(
        index=OPENSEARCH_INDEX,
        body={
            "size": 20,
            "query": {"term": {"arxiv_id": arxiv_id}},
            "sort": [{"chunk_index": "asc"}],
        },
    )
    return _format(resp)


# ─────────────────────────────────────────────────────────────────
# Two-stage retrieval: embed → OpenSearch → reranker
# ─────────────────────────────────────────────────────────────────


def _embed(text: str) -> List[float]:
    """Embed query with MiniLM."""
    return embed_model.encode(
        text,
        normalize_embeddings=True,
    ).tolist()


def _rerank(query: str, results: List[Dict]) -> List[Dict]:
    """
    Cross-encoder reranking.
    Stage 1 (OpenSearch) = recall — cast wide net
    Stage 2 (cross-encoder) = precision — pick the actually useful ones

    Falls back to original order if reranker unavailable.
    """
    if rerank_model is None or not results:
        return results[:RERANK_TOP_K]

    try:
        pairs = [(query, r.get("chunk_text", "")) for r in results]
        scores = rerank_model.predict(pairs)
        ranked = sorted(zip(scores, results), key=lambda x: x[0], reverse=True)
        return [r for _, r in ranked[:RERANK_TOP_K]]
    except Exception as e:
        log.warning(f"Reranker failed: {e}")
        return results[:RERANK_TOP_K]


# ─────────────────────────────────────────────────────────────────
# Synthesis — level-aware answer generation
# ─────────────────────────────────────────────────────────────────


def _detect_level(question: str) -> str:
    """
    Detect user expertise from question text.
    No LLM call — simple heuristics, fast.
    """
    q = question.lower()

    advanced_signals = [
        "ndcg",
        "mrr",
        "precision@",
        "recall@",
        "f1",
        "bleu",
        "rouge",
        "ablation",
        "hyperparameter",
        "fine-tun",
        "lora",
        "qlora",
        "hnsw",
        "ivf",
        "faiss",
        "opensearch",
        "bm25",
        "cross-encoder",
        "bi-encoder",
        "sentence-transformer",
        "react",
        "chain-of-thought",
        "cot",
        "rag",
        "latency p99",
        "throughput",
        "vllm",
        "quantiz",
        "int8",
        "fp16",
    ]
    beginner_signals = [
        "what is",
        "how do i",
        "i'm new",
        "just started",
        "simple",
        "explain",
        "beginner",
        "i built my first",
        "doesn't work",
        "not sure why",
        "help me understand",
    ]

    adv_count = sum(1 for s in advanced_signals if s in q)
    beg_count = sum(1 for s in beginner_signals if s in q)

    if adv_count >= 2:
        return "advanced"
    if beg_count >= 1 and adv_count == 0:
        return "beginner"
    return "intermediate"


def _synthesise(
    question: str,
    evidence: List[Dict],
    user_level: str,
) -> Tuple[str, List[Dict]]:
    """Generate final answer adapted to user level."""

    # Collect and deduplicate chunks across all tool results
    all_chunks: List[Dict] = []
    seen_keys: set = set()
    for e in evidence:
        result = e.get("result", [])
        if isinstance(result, list):
            for chunk in result:
                key = f"{chunk.get('arxiv_id')}_{chunk.get('section')}_{chunk.get('chunk_index')}"
                if key not in seen_keys:
                    seen_keys.add(key)
                    all_chunks.append(chunk)

    top_chunks = all_chunks[:RERANK_TOP_K]

    # Build context block
    context_block = "\n\n---\n\n".join(
        [
            f"[Source {i + 1}] {c.get('title', 'Unknown')} ({c.get('arxiv_id', '')})\n"
            f"Section: {c.get('section', '')}\n"
            f"Techniques: {', '.join(c.get('key_techniques', []))}\n"
            f"{c.get('chunk_text', '')[:600]}"
            for i, c in enumerate(top_chunks)
        ]
    )

    # Level-specific instructions
    level_instructions = {
        "beginner": (
            "The user is a beginner. Use simple language. "
            "Explain what each technique IS before saying to use it. "
            "Give a concrete 'try this first' recommendation. "
            "Include a simple code snippet if available. "
            "Avoid jargon without explanation."
        ),
        "intermediate": (
            "The user has some ML experience. "
            "Name techniques clearly, explain the key insight. "
            "Give implementation guidance. "
            "Mention trade-offs briefly."
        ),
        "advanced": (
            "The user is an expert. Be precise and technical. "
            "Cite specific paper findings and numbers. "
            "Discuss trade-offs, failure cases, and when NOT to use each technique. "
            "Include specific hyperparameters or implementation details if available."
        ),
    }

    prompt = f"""You are a research-to-practice advisor helping engineers build better RAG systems and AI agents.
The user has described a real problem or scenario. Find the most relevant techniques from the research and give practical advice.

User question: {question}

Research sources:
{context_block}

{level_instructions[user_level]}

Answer structure:
1. Identify the core problem in 1 sentence
2. Most relevant technique(s) from the papers — what, why, result
3. How to implement / try it (be specific)
4. Cite sources as [Source N]

Answer:"""

    answer = _llm(prompt, temperature=0.3, max_tokens=800)

    # Format sources
    sources = [
        {
            "arxiv_id": c.get("arxiv_id"),
            "title": c.get("title"),
            "authors": c.get("authors", [])[:3],
            "section": c.get("section"),
            "chunk_type": c.get("chunk_type"),
            "key_techniques": c.get("key_techniques", []),
            "published_date": c.get("published_date"),
            "pdf_url": c.get("pdf_url"),
        }
        for c in top_chunks
    ]

    return answer, sources


# ─────────────────────────────────────────────────────────────────
# Hallucination guard
# ─────────────────────────────────────────────────────────────────


def _hallucination_guard(answer: str, evidence: List[Dict]) -> str:
    """
    Check every technique name mentioned in the answer
    appears in at least one source chunk.
    If not → add a caveat note.
    """
    all_chunk_text = " ".join(
        [
            str(c.get("chunk_text", "")) + " " + " ".join(c.get("key_techniques", []))
            for e in evidence
            for c in (e.get("result", []) if isinstance(e.get("result"), list) else [])
        ]
    ).lower()

    if not all_chunk_text.strip():
        return answer

    # Simple heuristic: look for technique-like phrases in bold or quotes
    # that don't appear in source text
    ungrounded = []
    bold_terms = re.findall(r"\*\*([^*]+)\*\*", answer)
    for term in bold_terms:
        if len(term) > 3 and term.lower() not in all_chunk_text:
            ungrounded.append(term)

    if ungrounded:
        answer += (
            f"\n\n> ⚠️ Note: The following terms could not be directly "
            f"verified in the retrieved sources: {', '.join(ungrounded[:3])}. "
            f"Please verify independently."
        )

    return answer


# ─────────────────────────────────────────────────────────────────
# LLM-as-judge (runs after response, saves score to DB)
# ─────────────────────────────────────────────────────────────────


def _run_judge_async(
    session_id: str,
    question: str,
    answer: str,
    sources: List[Dict],
) -> None:
    """
    Score the answer on 4 dimensions.
    Runs synchronously but is called after response is returned.
    Saves to chat_messages.judge_scores.
    """
    try:
        source_titles = [s.get("title", "") for s in sources[:5]]

        prompt = f"""Rate this AI research assistant answer. Reply with JSON only.

Question: {question}

Answer: {answer[:600]}

Sources used: {", ".join(source_titles)}

JSON:
{{
  "faithfulness": <1-5>,
  "relevance": <1-5>,
  "completeness": <1-5>,
  "actionability": <1-5>,
  "notes": "one sentence"
}}

faithfulness: are all claims grounded in the sources?
relevance: does it answer the actual question?
completeness: did it miss important techniques from the sources?
actionability: can any user act on this answer?
JSON only."""

        raw = _llm(prompt, temperature=0.1, max_tokens=150)
        clean = raw.strip()
        if clean.startswith("```json"):
            clean = clean[7:]
        elif clean.startswith("```"):
            clean = clean[3:]
        if clean.endswith("```"):
            clean = clean[:-3]
        clean = clean.strip()
        scores = json.loads(clean)

        # Update last assistant message with judge scores
        conn = db_pool.getconn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE chat_messages SET judge_scores = %s
                    WHERE id = (
                        SELECT id FROM chat_messages
                        WHERE session_id = %s AND role = 'assistant'
                        ORDER BY created_at DESC LIMIT 1
                    )
                """,
                    (json.dumps(scores), session_id),
                )
            conn.commit()
        finally:
            db_pool.putconn(conn)

    except Exception as e:
        log.warning(f"Judge scoring failed: {e}")


# ─────────────────────────────────────────────────────────────────
# Other endpoints
# ─────────────────────────────────────────────────────────────────


@app.get("/digest")
async def get_digest(limit: int = 7):
    conn = db_pool.getconn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT digest_date, content, paper_count,
                       top_topics, top_techniques
                FROM daily_digests
                ORDER BY digest_date DESC LIMIT %s
            """,
                (limit,),
            )
            return [
                {"date": str(r[0]), "content": r[1], "paper_count": r[2], "top_topics": r[3], "top_techniques": r[4]}
                for r in cur.fetchall()
            ]
    finally:
        db_pool.putconn(conn)


@app.get("/trending")
async def trending(days: int = 7, top_k: int = 20):
    from datetime import datetime, timedelta

    date_from = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    resp = os_client.search(
        index=OPENSEARCH_INDEX,
        body={
            "size": top_k,
            "query": {
                "bool": {
                    "must": [{"match_all": {}}],
                    "filter": [
                        {"range": {"published_date": {"gte": date_from}}},
                        {"term": {"chunk_type": "abstract"}},
                    ],
                }
            },
            "sort": [
                {"novelty_score": "desc"},
                {"practical_score": "desc"},
                {"published_date": "desc"},
            ],
        },
    )
    return [
        {
            "arxiv_id": h["_source"].get("arxiv_id"),
            "title": h["_source"].get("title"),
            "novelty_score": h["_source"].get("novelty_score"),
            "practical_score": h["_source"].get("practical_score"),
            "key_techniques": h["_source"].get("key_techniques", []),
            "published_date": h["_source"].get("published_date"),
            "summary": h["_source"].get("summary"),
        }
        for h in resp["hits"]["hits"]
    ]


@app.get("/quality")
async def quality_scores(days: int = 7):
    """Aggregate LLM-as-judge scores for the last N days."""
    conn = db_pool.getconn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT judge_scores FROM chat_messages
                WHERE role = 'assistant'
                  AND judge_scores IS NOT NULL
                  AND created_at > NOW() - %s * INTERVAL '1 day'
            """,
                (days,),
            )
            rows = cur.fetchall()

        if not rows:
            return {"message": "No scored answers yet", "days": days}

        scores = [r[0] for r in rows if r[0]]
        dims = ["faithfulness", "relevance", "completeness", "actionability"]
        averages = {}
        for dim in dims:
            vals = [s.get(dim) for s in scores if s.get(dim)]
            averages[dim] = round(sum(vals) / len(vals), 2) if vals else None

        return {
            "days": days,
            "total_answers_scored": len(scores),
            "averages": averages,
        }
    finally:
        db_pool.putconn(conn)


@app.get("/stats")
async def stats():
    conn = db_pool.getconn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM papers")
            total_papers = cur.fetchone()[0]
            cur.execute("""
                SELECT run_date, papers_fetched, chunks_indexed,
                       eval_scores, status
                FROM ingestion_runs ORDER BY run_date DESC LIMIT 5
            """)
            runs = [
                {"date": str(r[0]), "papers": r[1], "chunks": r[2], "eval": r[3], "status": r[4]}
                for r in cur.fetchall()
            ]
        index_stats = os_client.indices.stats(index=OPENSEARCH_INDEX)
        chunk_count = index_stats["indices"].get(OPENSEARCH_INDEX, {}).get("total", {}).get("docs", {}).get("count", 0)
        return {
            "total_papers": total_papers,
            "total_chunks": chunk_count,
            "recent_runs": runs,
        }
    finally:
        db_pool.putconn(conn)


@app.get("/health")
async def health():
    checks = {}
    try:
        os_client.cluster.health()
        checks["opensearch"] = "ok"
    except Exception as e:
        checks["opensearch"] = f"error: {e}"
    try:
        requests.get(f"{OLLAMA_URL}/api/tags", timeout=5).raise_for_status()
        checks["ollama"] = "ok"
    except Exception as e:
        checks["ollama"] = f"error: {e}"
    try:
        conn = db_pool.getconn()
        db_pool.putconn(conn)
        checks["postgres"] = "ok"
    except Exception as e:
        checks["postgres"] = f"error: {e}"
    checks["embed_model"] = "loaded" if embed_model else "not loaded"
    checks["rerank_model"] = "loaded" if rerank_model else "not loaded"
    mandatory = {k: v for k, v in checks.items() if k != "rerank_model"}
    status = "healthy" if all(v in ("ok", "loaded") for v in mandatory.values()) else "degraded"
    return {"status": status, "checks": checks}


# ─────────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────────


def _llm(prompt: str, temperature: float = 0.3, max_tokens: int = 500) -> str:
    resp = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": CHAT_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        },
        timeout=180,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def _format(resp: Dict) -> List[Dict]:
    return [
        {
            "arxiv_id": h["_source"].get("arxiv_id"),
            "title": h["_source"].get("title"),
            "authors": h["_source"].get("authors", []),
            "chunk_text": h["_source"].get("chunk_text", ""),
            "chunk_type": h["_source"].get("chunk_type"),
            "section": h["_source"].get("section"),
            "chunk_index": h["_source"].get("chunk_index"),
            "key_techniques": h["_source"].get("key_techniques", []),
            "topics": h["_source"].get("topics", []),
            "published_date": h["_source"].get("published_date"),
            "pdf_url": h["_source"].get("pdf_url"),
            "novelty_score": h["_source"].get("novelty_score"),
            "score": h.get("_score", 0),
        }
        for h in resp["hits"]["hits"]
    ]


def _detect_section(question: str) -> str:
    q = question.lower()
    if any(w in q for w in ["code", "implement", "algorithm", "snippet", "library"]):
        return "code"
    if any(w in q for w in ["result", "benchmark", "accuracy", "performance", "table", "number"]):
        return "results"
    if any(w in q for w in ["limitation", "when not", "downside", "fail", "recommend"]):
        return "conclusion"
    if any(w in q for w in ["related", "prior", "existing", "survey"]):
        return "related_work"
    return "methodology"


def _extract_arxiv_id(text: str) -> Optional[str]:
    m = re.search(r"\d{4}\.\d{4,5}", text)
    return m.group() if m else None


def _save_chat(session_id: str, question: str, answer: str, sources: List, trace: List, user_level: str) -> None:
    conn = db_pool.getconn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO chat_sessions (session_id)
                VALUES (%s) ON CONFLICT DO NOTHING
            """,
                (session_id,),
            )
            cur.execute(
                """
                INSERT INTO chat_messages
                  (session_id, role, content, created_at)
                VALUES (%s, 'user', %s, NOW())
            """,
                (session_id, question),
            )
            cur.execute(
                """
                INSERT INTO chat_messages
                  (session_id, role, content, sources,
                   react_trace, user_level, created_at)
                VALUES (%s, 'assistant', %s, %s, %s, %s, NOW())
            """,
                (session_id, answer, json.dumps(sources), json.dumps(trace), user_level),
            )
        conn.commit()
    except Exception as e:
        log.error(f"Save chat failed: {e}")
    finally:
        db_pool.putconn(conn)
