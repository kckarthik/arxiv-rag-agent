# ArXiv RAG Pipeline

A fully self-hosted research assistant that ingests ML papers from arXiv daily, builds a searchable knowledge base, and answers technique-focused questions using a ReAct agent — all running on a single machine with no external API dependencies.

## Architecture

```
                    ┌──────────────────────────────────────────────┐
                    │              Airflow (daily DAG)             │
                    │                                              │
                    │  fetch → parse → enrich → chunk → embed     │
                    │                    │                  │      │
                    │                    ▼                  ▼      │
                    │               Ollama             OpenSearch  │
                    │            (qwen2.5:1.5b)      (hybrid kNN  │
                    │                                  + BM25)     │
                    │                                              │
                    │  → update_registry → digest → eval           │
                    └──────────────────────────────────────────────┘

                    ┌──────────────────────────────────────────────┐
                    │              FastAPI Agent                    │
                    │                                              │
                    │  Question → ReAct loop (2-5 steps)          │
                    │    → hybrid search (normalized score fusion) │
                    │    → cross-encoder reranking                 │
                    │    → level-aware synthesis                   │
                    │    → hallucination guard                     │
                    │    → LLM-as-judge scoring                   │
                    └──────────────────────────────────────────────┘
```

## Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Orchestration | Apache Airflow 2.8 | Daily ingestion pipeline (8 tasks) |
| LLM | Ollama + qwen2.5:1.5b | Paper enrichment, digest generation, ReAct reasoning |
| Embeddings | all-MiniLM-L6-v2 (384-dim) | Chunk embedding for semantic search |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 | Two-stage retrieval precision |
| Vector + Text Search | OpenSearch 2.11 | Hybrid kNN + BM25 with normalized score fusion |
| Metadata Store | PostgreSQL 15 | Papers, ingestion runs, chat history, eval scores |
| Agent API | FastAPI + Uvicorn | ReAct agent with 6 research tools |
| Dashboards | OpenSearch Dashboards | Index exploration and monitoring |

## Features

### Ingestion Pipeline (8 tasks, daily at 07:00 UTC)

1. **fetch_papers** — Queries arXiv API across 4 categories (cs.LG, cs.CL, cs.AI, cs.IR), 30 papers each
2. **parse_pdfs** — Downloads and parses PDFs with Docling (fallback: PyMuPDF + EasyOCR), extracts sections
3. **enrich_papers** — LLM extracts: summary, topics, key_techniques, novelty/practical scores, contribution type
4. **chunk_papers** — Section-aware chunking (512 tokens, 80 overlap) preserving methodology, results, code blocks
5. **embed_and_index** — Batch embedding with MiniLM, bulk upsert to OpenSearch with deterministic doc IDs
6. **update_registry** — Updates PostgreSQL paper metadata and ingestion run stats
7. **generate_digest** — LLM generates a 250-word daily research briefing from top papers
8. **run_eval** — Automated retrieval quality check (5 fixed queries, topic coverage scoring)

### ReAct Agent (6 tools)

| Tool | Purpose |
|------|---------|
| `recommend_techniques` | PRIMARY — find techniques that solve the user's exact problem |
| `find_similar_problems` | Find papers with similar problem setups |
| `compare_approaches` | Head-to-head comparison using paper evidence |
| `semantic_search` | General hybrid search across all sections |
| `search_by_section` | Targeted search within methodology, results, code, or conclusion |
| `get_paper_detail` | Full paper info by arXiv ID |

### Retrieval

- **Hybrid search** using OpenSearch's `hybrid` query type with a search pipeline
- **Normalized score fusion** — min-max normalization + weighted arithmetic mean (0.4 BM25, 0.6 kNN)
- **Cross-encoder reranking** — Stage 1 (OpenSearch) recalls top 20, Stage 2 (cross-encoder) keeps top 8
- **Section filtering** — searches scoped to relevant sections (methodology, results, etc.)

### Quality & Safety

- **Hallucination guard** — every technique claim in the answer is traced back to source chunks
- **LLM-as-judge** — scores each answer on faithfulness, relevance, completeness, actionability (1-5)
- **Level-aware responses** — detects beginner/intermediate/advanced from question text, adapts tone
- **Daily eval** — 5 fixed retrieval quality queries run after each ingestion

## Quick Start

### Prerequisites

- Docker Desktop with at least 4GB RAM allocated
- ~5GB disk space for models and data

### Start

```bash
cd arxiv-rag
docker compose up -d
```

This starts all 7 services. First run takes ~10 minutes (model downloads, DB init, Airflow setup).

### Verify

| Service | URL | Check |
|---------|-----|-------|
| Airflow UI | http://localhost:8082 | Login: admin / admin |
| Agent API | http://localhost:8000/docs | Swagger UI |
| Agent Health | http://localhost:8000/health | All checks green |
| OpenSearch | http://localhost:9200 | Cluster health |
| Dashboards | http://localhost:5601 | Index exploration |

### Ask a Question

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "How can I improve retrieval quality in my RAG system?"}'
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/chat` | ReAct agent — describe your project, get technique advice |
| GET | `/digest?limit=7` | Recent daily research digests |
| GET | `/trending?days=7&top_k=20` | Top papers by novelty + recency |
| GET | `/quality?days=7` | Aggregated LLM-as-judge scores |
| GET | `/stats` | Pipeline stats (papers, chunks, recent runs) |
| GET | `/health` | Service health checks |

## Project Structure

```
arxiv-rag/
├── docker-compose.yml          # All services
├── airflow.Dockerfile          # Airflow image with ML dependencies
├── dags/
│   └── arxiv_pipeline.py       # 8-task DAG definition
├── tasks/
│   ├── fetch.py                # arXiv API fetching
│   ├── parse_pdf.py            # PDF parsing (Docling + fallback)
│   ├── enrich.py               # LLM metadata extraction
│   ├── chunk.py                # Section-aware chunking
│   ├── embed_index.py          # Embedding + OpenSearch indexing
│   └── evaluate.py             # Daily retrieval quality check
├── agent/
│   ├── Dockerfile
│   └── main.py                 # FastAPI ReAct agent (6 tools)
└── infra/
    ├── opensearch/
    │   └── create_index.sh     # Index mapping + hybrid search pipeline
    └── postgres/
        └── init.sql            # Schema: papers, runs, digests, chat
```

## Configuration

Key environment variables in `docker-compose.yml`:

| Variable | Default | Description |
|----------|---------|-------------|
| `ARXIV_CATEGORIES` | cs.LG,cs.CL,cs.AI,cs.IR | arXiv categories to fetch |
| `ARXIV_MAX_RESULTS` | 30 | Papers per category per day |
| `CHAT_MODEL` | qwen2.5:1.5b | Ollama model for enrichment + agent |
| `EMBED_MODEL` | all-MiniLM-L6-v2 | Sentence-transformers embedding model |
| `CHUNK_SIZE` | 512 | Tokens per chunk |
| `CHUNK_OVERLAP` | 80 | Overlap between chunks |
| `MAX_REACT_STEPS` | 5 | Maximum ReAct reasoning steps |
| `RECALL_TOP_K` | 20 | Stage 1 retrieval count |
| `RERANK_TOP_K` | 8 | Stage 2 reranked results |

## Resource Requirements

Running all services on a single machine:

| Container | Typical RAM | Notes |
|-----------|------------|-------|
| Ollama | ~1.2 GB | qwen2.5:1.5b model in memory |
| OpenSearch | ~600 MB | 512MB JVM heap + overhead |
| Agent | ~400 MB | Embedding + reranker models |
| Airflow Scheduler | ~250 MB | Spikes during embed task |
| Airflow Webserver | ~500 MB | Capped at 512MB |
| Dashboards | ~70 MB | |
| PostgreSQL | ~40 MB | |
| **Total** | **~3.1 GB** | Fits in 4GB with headroom |
