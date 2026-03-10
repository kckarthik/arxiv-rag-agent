"""
Task 5 — embed_index.py
Embed all chunks with sentence-transformers and upsert into OpenSearch.

Two-stage retrieval design:
  Stage 1 (this file): embed with nomic-embed-text-v1 → OpenSearch kNN + BM25
  Stage 2 (agent):     cross-encoder reranker re-scores top 20 → keeps top 8

Embedding:
  Model: all-MiniLM-L6-v2 (sentence-transformers, 384-dim)
  Batch size: 32 chunks per encode call
  Model loaded ONCE and reused — not reloaded per paper

Indexing:
  Upsert by deterministic doc_id (arxiv_id + chunk_type + chunk_index)
  Safe to re-run — idempotent
"""

import os
import logging
from typing import List, Dict, Any, Tuple

from opensearchpy import OpenSearch, helpers
from sentence_transformers import SentenceTransformer

log = logging.getLogger(__name__)

OPENSEARCH_HOST  = os.getenv("OPENSEARCH_HOST", "opensearch")
OPENSEARCH_PORT  = int(os.getenv("OPENSEARCH_PORT", "9200"))
OPENSEARCH_INDEX = os.getenv("OPENSEARCH_INDEX", "arxiv_papers")
EMBED_MODEL      = os.getenv("EMBED_MODEL", "nomic-ai/nomic-embed-text-v1")
BATCH_SIZE       = 32

# Load once — reused across all batches in this task run
_embed_model: SentenceTransformer = None


def _get_model() -> SentenceTransformer:
    global _embed_model
    if _embed_model is None:
        log.info(f"Loading embedding model: {EMBED_MODEL}")
        _embed_model = SentenceTransformer(EMBED_MODEL, trust_remote_code=True)
        log.info("Embedding model loaded.")
    return _embed_model


def _os_client() -> OpenSearch:
    return OpenSearch(
        hosts=[{"host": OPENSEARCH_HOST, "port": OPENSEARCH_PORT}],
        http_compress=True,
        use_ssl=False,
        verify_certs=False,
        timeout=30,
    )


def embed_and_index(chunks: List[Dict], **context) -> Dict[str, int]:
    if not chunks:
        log.warning("No chunks to embed.")
        return {"indexed": 0, "failed": 0}

    model  = _get_model()
    client = _os_client()

    log.info(f"Embedding {len(chunks)} chunks in batches of {BATCH_SIZE}...")
    embedded = _batch_embed(chunks, model)

    log.info("Indexing into OpenSearch...")
    indexed, failed = _bulk_upsert(client, embedded)

    log.info(f"Done — indexed: {indexed}, failed: {failed}")
    return {"indexed": indexed, "failed": failed}


def _batch_embed(chunks: List[Dict], model: SentenceTransformer) -> List[Dict]:
    """
    Batch encode all chunk texts.
    nomic-embed-text-v1 requires a task prefix for best quality:
      "search_document: <text>" for indexing
      "search_query: <text>"    for queries (used in agent)
    """
    embedded = []

    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i : i + BATCH_SIZE]
        texts = [
            c['chunk_text'][:2048]
            for c in batch
        ]

        try:
            vectors = model.encode(
                texts,
                batch_size=BATCH_SIZE,
                show_progress_bar=False,
                normalize_embeddings=True,   # cosine sim needs normalised vectors
            )
            for chunk, vec in zip(batch, vectors):
                embedded.append({**chunk, "embedding": vec.tolist()})

        except Exception as e:
            log.error(f"Embedding batch {i//BATCH_SIZE + 1} failed: {e}")
            for chunk in batch:
                embedded.append({**chunk, "embedding": None})

        log.info(f"  Embedded batch {i//BATCH_SIZE + 1}/{(len(chunks)-1)//BATCH_SIZE + 1}")

    return embedded


def _bulk_upsert(
    client: OpenSearch, chunks: List[Dict]
) -> Tuple[int, int]:
    """
    Bulk upsert into OpenSearch.
    doc_id is deterministic → re-running is safe (idempotent).
    """
    actions = []
    for c in chunks:
        if c.get("embedding") is None:
            continue

        doc_id = f"{c['arxiv_id']}_{c['chunk_type']}_{c['chunk_index']}"

        actions.append({
            "_op_type": "index",
            "_index":   OPENSEARCH_INDEX,
            "_id":      doc_id,
            "_source":  {
                # Paper identity (on every chunk for citation)
                "arxiv_id":          c.get("arxiv_id", ""),
                "title":             c.get("title", ""),
                "authors":           c.get("authors", []),
                "abstract":          c.get("abstract", ""),
                "categories":        c.get("categories", []),
                "published_date":    c.get("published_date", ""),
                "pdf_url":           c.get("pdf_url", ""),
                # Chunk fields
                "chunk_text":        c.get("chunk_text", ""),
                "chunk_type":        c.get("chunk_type", ""),
                "section":           c.get("section", ""),
                "chunk_index":       c.get("chunk_index", 0),
                "code_language":     c.get("code_language", ""),
                # Enrichment
                "has_full_pdf":      c.get("has_full_pdf", False),
                "topics":            c.get("topics", []),
                "key_techniques":    c.get("key_techniques", []),
                "summary":           c.get("summary", ""),
                "novelty_score":     c.get("novelty_score", 0),
                "practical_score":   c.get("practical_score", 0),
                "contribution_type": c.get("contribution_type", ""),
                "code_available":    c.get("code_available", False),
                "ingested_at":       c.get("ingested_at", ""),
                # Vector
                "embedding":         c["embedding"],
            },
        })

    if not actions:
        return 0, len(chunks)

    success, errors = helpers.bulk(
        client, actions,
        chunk_size=100,
        request_timeout=60,
        raise_on_error=False,
    )
    if errors:
        for e in errors[:3]:
            log.error(f"Index error: {e}")

    return success, len(errors)
