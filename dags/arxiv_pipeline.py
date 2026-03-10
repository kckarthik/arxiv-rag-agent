"""
ArXiv RAG Pipeline — Daily Airflow DAG
Runs: 07:00 UTC every day
Categories: cs.LG, cs.CL, cs.AI, cs.IR
Papers: 30 per category = 120 total per day

Pipeline:
  fetch_papers
      ↓
  download_parse_pdfs     (Docling → PyMuPDF+EasyOCR fallback)
      ↓
  enrich_papers           (qwen2.5:1.5b → techniques, topics, scores)
      ↓
  chunk_papers            (section/code/table aware, methodology first)
      ↓
  embed_and_index         (sentence-transformers → OpenSearch)
      ↓
  update_registry         (PostgreSQL paper count + stats)
      ↓
  generate_digest         (daily briefing saved to PostgreSQL)
      ↓
  run_eval                (retrieval quality check, saves scores)
"""

import json
import logging
import os
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

log = logging.getLogger(__name__)

default_args = {
    "owner": "arxiv-rag",
    "depends_on_past": False,
    "email_on_failure": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "execution_timeout": timedelta(hours=3),
}

with DAG(
    dag_id="arxiv_rag_pipeline",
    default_args=default_args,
    description="Daily ArXiv ingestion for RAG + agent research",
    schedule_interval="0 7 * * *",  # 07:00 UTC daily
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["arxiv", "rag", "nlp"],
) as dag:
    # ── Task 1: Fetch ─────────────────────────────────────────────
    def t_fetch(**ctx):
        from tasks.fetch import fetch_papers

        papers = fetch_papers(**ctx)
        ctx["ti"].xcom_push(key="papers", value=papers)
        return len(papers)

    # ── Task 2: Parse PDFs ────────────────────────────────────────
    def t_parse(**ctx):
        from tasks.parse_pdf import download_and_parse

        papers = ctx["ti"].xcom_pull(task_ids="fetch_papers", key="papers") or []
        if not papers:
            ctx["ti"].xcom_push(key="parsed", value=[])
            return 0
        parsed = download_and_parse(papers, **ctx)
        ctx["ti"].xcom_push(key="parsed", value=parsed)
        return len(parsed)

    # ── Task 3: Enrich ────────────────────────────────────────────
    def t_enrich(**ctx):
        from tasks.enrich import enrich_papers

        papers = ctx["ti"].xcom_pull(task_ids="parse_pdfs", key="parsed") or []
        if not papers:
            ctx["ti"].xcom_push(key="enriched", value=[])
            return 0
        enriched = enrich_papers(papers, **ctx)
        ctx["ti"].xcom_push(key="enriched", value=enriched)
        return len(enriched)

    # ── Task 4: Chunk ─────────────────────────────────────────────
    def t_chunk(**ctx):
        from tasks.chunk import chunk_papers

        papers = ctx["ti"].xcom_pull(task_ids="enrich_papers", key="enriched") or []
        if not papers:
            ctx["ti"].xcom_push(key="chunks", value=[])
            return 0
        chunks = chunk_papers(papers, **ctx)
        ctx["ti"].xcom_push(key="chunks", value=chunks)
        return len(chunks)

    # ── Task 5: Embed + Index ─────────────────────────────────────
    def t_embed_index(**ctx):
        from tasks.embed_index import embed_and_index

        chunks = ctx["ti"].xcom_pull(task_ids="chunk_papers", key="chunks") or []
        if not chunks:
            return 0
        stats = embed_and_index(chunks, **ctx)
        ctx["ti"].xcom_push(key="index_stats", value=stats)
        return stats.get("indexed", 0)

    # ── Task 6: Update registry ───────────────────────────────────
    def t_update_registry(**ctx):
        import psycopg2

        papers = ctx["ti"].xcom_pull(task_ids="enrich_papers", key="enriched") or []
        stats = ctx["ti"].xcom_pull(task_ids="embed_and_index", key="index_stats") or {}
        run_date = ctx.get("ds")

        conn = psycopg2.connect(
            host=os.getenv("POSTGRES_HOST"),
            port=os.getenv("POSTGRES_PORT"),
            dbname=os.getenv("POSTGRES_DB"),
            user=os.getenv("POSTGRES_USER"),
            password=os.getenv("POSTGRES_PASSWORD"),
        )
        try:
            with conn.cursor() as cur:
                for p in papers:
                    cur.execute(
                        """
                        UPDATE papers SET
                            has_full_pdf = %s,
                            chunk_count  = %s,
                            key_techniques = %s
                        WHERE arxiv_id = %s
                    """,
                        (
                            p.get("has_full_pdf", False),
                            0,  # chunk count tracked in OpenSearch
                            p.get("key_techniques", []),
                            p["arxiv_id"],
                        ),
                    )
                cur.execute(
                    """
                    INSERT INTO ingestion_runs
                      (run_date, papers_fetched, pdfs_parsed, chunks_indexed, status, completed_at)
                    VALUES (%s, %s, %s, %s, 'completed', NOW())
                    ON CONFLICT (run_date) DO UPDATE SET
                      papers_fetched = EXCLUDED.papers_fetched,
                      pdfs_parsed = EXCLUDED.pdfs_parsed,
                      chunks_indexed = EXCLUDED.chunks_indexed,
                      status = EXCLUDED.status,
                      completed_at = EXCLUDED.completed_at
                """,
                    (
                        run_date,
                        len(papers),
                        sum(1 for p in papers if p.get("has_full_pdf")),
                        stats.get("indexed", 0),
                    ),
                )
            conn.commit()
        finally:
            conn.close()
        return len(papers)

    # ── Task 7: Generate digest ───────────────────────────────────
    def t_digest(**ctx):
        import psycopg2
        import requests as req

        papers = ctx["ti"].xcom_pull(task_ids="enrich_papers", key="enriched") or []
        run_date = ctx.get("ds")
        if not papers:
            return

        # Top 8 by novelty + practical
        top = sorted(papers, key=lambda p: p.get("novelty_score", 0) + p.get("practical_score", 0), reverse=True)[:8]

        # Collect all techniques mentioned today
        all_techniques = []
        for p in papers:
            all_techniques.extend(p.get("key_techniques", []))
        from collections import Counter

        top_techniques = [t for t, _ in Counter(all_techniques).most_common(8)]

        summaries = "\n\n".join(
            [
                f"• {p['title']}\n"
                f"  Techniques: {', '.join(p.get('key_techniques', []))}\n"
                f"  {p.get('summary', p.get('abstract', ''))[:200]}"
                for p in top
            ]
        )

        prompt = f"""You are summarising today's ML research for practitioners building RAG systems and AI agents.

Date: {run_date}
Total papers: {len(papers)}
Hot techniques today: {", ".join(top_techniques)}

Top papers:
{summaries}

Write a 250-word digest:
1. Key themes today (2-3 sentences)
2. Most useful papers for RAG/agent builders and why
3. One specific technique to try this week

Be direct and practical. No fluff."""

        ollama_url = f"http://{os.getenv('OLLAMA_HOST')}:{os.getenv('OLLAMA_PORT')}"
        resp = req.post(
            f"{ollama_url}/api/chat",
            json={
                "model": os.getenv("CHAT_MODEL"),
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": {"temperature": 0.7, "num_predict": 400},
            },
            timeout=180,
        )
        resp.raise_for_status()
        content = resp.json()["message"]["content"]

        conn = psycopg2.connect(
            host=os.getenv("POSTGRES_HOST"),
            port=os.getenv("POSTGRES_PORT"),
            dbname=os.getenv("POSTGRES_DB"),
            user=os.getenv("POSTGRES_USER"),
            password=os.getenv("POSTGRES_PASSWORD"),
        )
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO daily_digests
                      (digest_date, content, paper_count, top_topics, top_techniques)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (digest_date) DO UPDATE SET
                        content = EXCLUDED.content
                """,
                    (
                        run_date,
                        content,
                        len(papers),
                        [(p.get("categories") or [""])[0] for p in top[:5]],
                        top_techniques,
                    ),
                )
            conn.commit()
        finally:
            conn.close()

    # ── Task 8: Daily eval ────────────────────────────────────────
    def t_eval(**ctx):
        from tasks.evaluate import run_daily_eval

        return run_daily_eval(**ctx)

    # ── Wire up operators ─────────────────────────────────────────
    fetch_task = PythonOperator(task_id="fetch_papers", python_callable=t_fetch, provide_context=True)
    parse_task = PythonOperator(
        task_id="parse_pdfs", python_callable=t_parse, provide_context=True, execution_timeout=timedelta(hours=2)
    )
    enrich_task = PythonOperator(
        task_id="enrich_papers", python_callable=t_enrich, provide_context=True, execution_timeout=timedelta(hours=1)
    )
    chunk_task = PythonOperator(task_id="chunk_papers", python_callable=t_chunk, provide_context=True)
    embed_task = PythonOperator(
        task_id="embed_and_index",
        python_callable=t_embed_index,
        provide_context=True,
        execution_timeout=timedelta(hours=1),
    )
    registry_task = PythonOperator(task_id="update_registry", python_callable=t_update_registry, provide_context=True)
    digest_task = PythonOperator(task_id="generate_digest", python_callable=t_digest, provide_context=True)
    eval_task = PythonOperator(task_id="run_eval", python_callable=t_eval, provide_context=True)

    (fetch_task >> parse_task >> enrich_task >> chunk_task >> embed_task >> registry_task >> digest_task >> eval_task)
