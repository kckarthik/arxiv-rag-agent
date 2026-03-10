"""
Task 6 — evaluate.py
Daily retrieval quality check — runs after embed_and_index.

Two checks:
  1. Retrieval eval: 5 fixed queries → checks expected topics in top 5
     Saves pass/fail scores to ingestion_runs.eval_scores
     Alerts you if ingestion quality degrades over time

  2. Nothing more here — LLM-as-judge runs per chat response in agent
     (see agent/main.py _judge_answer)
"""

import json
import logging
import os
from typing import Any, Dict, List

import psycopg2
import requests
from opensearchpy import OpenSearch
from sentence_transformers import SentenceTransformer

log = logging.getLogger(__name__)

OPENSEARCH_HOST = os.getenv("OPENSEARCH_HOST", "opensearch")
OPENSEARCH_PORT = int(os.getenv("OPENSEARCH_PORT", "9200"))
OPENSEARCH_INDEX = os.getenv("OPENSEARCH_INDEX", "arxiv_papers")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-ai/nomic-embed-text-v1")
PG_CONN = dict(
    host=os.getenv("POSTGRES_HOST", "postgres"),
    port=os.getenv("POSTGRES_PORT", "5432"),
    dbname=os.getenv("POSTGRES_DB", "arxivdb"),
    user=os.getenv("POSTGRES_USER", "arxiv"),
    password=os.getenv("POSTGRES_PASSWORD", "arxiv123"),
)

# Fixed test queries for daily retrieval quality check
# These cover the RAG + agents focus area
EVAL_QUERIES = [
    {
        "query": "how to improve retrieval quality in RAG systems",
        "expected_topics": ["reranking", "hybrid search", "retrieval", "embedding", "BM25"],
        "expected_sections": ["methodology", "results"],
    },
    {
        "query": "reducing hallucination in LLM outputs",
        "expected_topics": ["hallucination", "grounding", "faithfulness", "retrieval augmented"],
        "expected_sections": ["methodology", "results"],
    },
    {
        "query": "tool use and function calling in language model agents",
        "expected_topics": ["agent", "tool", "ReAct", "function calling", "planning"],
        "expected_sections": ["methodology"],
    },
    {
        "query": "chunking strategies for document indexing",
        "expected_topics": ["chunk", "indexing", "document", "embedding", "retrieval"],
        "expected_sections": ["methodology", "experiments"],
    },
    {
        "query": "efficient inference and latency reduction for LLMs",
        "expected_topics": ["inference", "latency", "quantization", "efficient", "deployment"],
        "expected_sections": ["results", "methodology"],
    },
]


def run_daily_eval(run_date: str = None, **context) -> Dict:
    """
    Run retrieval quality check and save scores to PostgreSQL.
    Called as last task in Airflow DAG.
    """
    run_date = run_date or context.get("ds", "")

    model = SentenceTransformer(EMBED_MODEL, trust_remote_code=True)
    client = OpenSearch(
        hosts=[{"host": OPENSEARCH_HOST, "port": OPENSEARCH_PORT}],
        use_ssl=False,
        verify_certs=False,
        timeout=30,
    )

    results = []
    for test in EVAL_QUERIES:
        score = _eval_single(test, model, client)
        results.append(score)
        log.info(f"  [{score['pass']}] {test['query'][:50]}...")

    pass_count = sum(1 for r in results if r["pass"])
    overall = round(pass_count / len(results), 2)

    eval_scores = {
        "overall": overall,
        "pass_count": pass_count,
        "total": len(results),
        "details": results,
    }

    log.info(f"Eval complete: {pass_count}/{len(results)} passed (score={overall})")

    # Save to ingestion_runs
    _save_eval_scores(run_date, eval_scores)

    return eval_scores


def _eval_single(test: Dict, model: SentenceTransformer, client: OpenSearch) -> Dict:
    """Run one test query and check if expected topics appear in top 5."""
    query = test["query"]

    vec = model.encode(query, normalize_embeddings=True).tolist()

    # Hybrid search with normalized score fusion
    resp = client.search(
        index=OPENSEARCH_INDEX,
        body={
            "size": 5,
            "query": {
                "hybrid": {
                    "queries": [
                        {
                            "multi_match": {
                                "query": query,
                                "fields": ["chunk_text^3", "title^2", "topics", "key_techniques^2"],
                            }
                        },
                        {"knn": {"embedding": {"vector": vec, "k": 5}}},
                    ]
                }
            },
        },
        params={"search_pipeline": "hybrid-rrf-pipeline"},
    )

    hits = resp["hits"]["hits"]
    if not hits:
        return {"query": query, "pass": False, "reason": "no results"}

    # Collect all text from top 5
    combined_text = " ".join(
        [
            (
                h["_source"].get("chunk_text", "")
                + " ".join(h["_source"].get("topics", []))
                + " ".join(h["_source"].get("key_techniques", []))
            )
            for h in hits
        ]
    ).lower()

    # Check if any expected topic appears
    found_topics = [t for t in test["expected_topics"] if t.lower() in combined_text]
    passed = len(found_topics) >= 2  # at least 2 expected topics must appear

    return {
        "query": query,
        "pass": passed,
        "found_topics": found_topics,
        "expected_topics": test["expected_topics"],
        "top_result_title": hits[0]["_source"].get("title", "") if hits else "",
    }


def _save_eval_scores(run_date: str, scores: Dict) -> None:
    if not run_date:
        return
    conn = psycopg2.connect(**PG_CONN)
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE ingestion_runs
                SET eval_scores = %s
                WHERE run_date = %s
            """,
                (json.dumps(scores), run_date),
            )
        conn.commit()
    except Exception as e:
        log.error(f"Failed to save eval scores: {e}")
    finally:
        conn.close()
