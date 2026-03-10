"""
Task 1 — fetch.py
Fetch paper metadata from ArXiv for all configured categories.
Saves raw records to PostgreSQL papers table.
Returns list of paper dicts for next task.
"""

import logging
import os
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List

import arxiv
import psycopg2

log = logging.getLogger(__name__)

CATEGORIES = os.getenv("ARXIV_CATEGORIES", "cs.LG,cs.CL,cs.AI,cs.IR").split(",")
MAX_RESULTS = int(os.getenv("ARXIV_MAX_RESULTS", "30"))
PG_CONN = dict(
    host=os.getenv("POSTGRES_HOST", "postgres"),
    port=os.getenv("POSTGRES_PORT", "5432"),
    dbname=os.getenv("POSTGRES_DB", "arxivdb"),
    user=os.getenv("POSTGRES_USER", "arxiv"),
    password=os.getenv("POSTGRES_PASSWORD", "arxiv123"),
)


def fetch_papers(**context) -> List[Dict[str, Any]]:
    run_date = context.get("ds", datetime.now().strftime("%Y-%m-%d"))
    yesterday = (datetime.strptime(run_date, "%Y-%m-%d") - timedelta(days=1)).strftime("%Y%m%d")
    today = datetime.strptime(run_date, "%Y-%m-%d").strftime("%Y%m%d")

    log.info(f"Fetching {CATEGORIES} | {yesterday} → {today} | max {MAX_RESULTS}/cat")

    seen: Dict[str, Dict] = {}  # dedup by arxiv_id

    for cat in CATEGORIES:
        try:
            papers = _fetch_category(cat, yesterday, today)
            for p in papers:
                seen.setdefault(p["arxiv_id"], p)
            log.info(f"  {cat}: {len(papers)} papers")
        except Exception as e:
            log.error(f"  {cat} failed: {e}")
        time.sleep(3)  # ArXiv rate limit

    all_papers = list(seen.values())
    log.info(f"Total unique papers: {len(all_papers)}")

    _upsert_papers(all_papers)
    return all_papers


def _fetch_category(cat: str, date_from: str, date_to: str) -> List[Dict]:
    search = arxiv.Search(
        query=f"cat:{cat} AND submittedDate:[{date_from} TO {date_to}]",
        max_results=MAX_RESULTS,
        sort_by=arxiv.SortCriterion.SubmittedDate,
        sort_order=arxiv.SortOrder.Descending,
    )
    client = arxiv.Client(page_size=50, delay_seconds=3, num_retries=3)
    out = []
    for r in client.results(search):
        out.append(
            {
                "arxiv_id": r.entry_id.split("/")[-1],
                "title": r.title,
                "abstract": r.summary,
                "authors": [str(a) for a in r.authors],
                "categories": r.categories,
                "published_date": r.published.strftime("%Y-%m-%d"),
                "pdf_url": r.pdf_url,
                "fetched_at": datetime.now().isoformat(),
            }
        )
    return out


def _upsert_papers(papers: List[Dict]) -> None:
    if not papers:
        return
    conn = psycopg2.connect(**PG_CONN)
    try:
        with conn.cursor() as cur:
            for p in papers:
                cur.execute(
                    """
                    INSERT INTO papers
                      (arxiv_id, title, authors, abstract, categories,
                       published_date, pdf_url, ingested_at)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,NOW())
                    ON CONFLICT (arxiv_id) DO NOTHING
                """,
                    (
                        p["arxiv_id"],
                        p["title"],
                        p["authors"],
                        p["abstract"],
                        p["categories"],
                        p["published_date"],
                        p["pdf_url"],
                    ),
                )
        conn.commit()
        log.info(f"Upserted {len(papers)} papers to PostgreSQL")
    finally:
        conn.close()
