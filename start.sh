#!/bin/bash
set -e

echo "╔══════════════════════════════════════════════╗"
echo "║        ArXiv RAG Pipeline — Starting         ║"
echo "╚══════════════════════════════════════════════╝"

if ! docker info > /dev/null 2>&1; then
  echo "ERROR: Docker is not running."
  exit 1
fi

# ── Helper: wait for a health endpoint ────────────────────────
wait_for() {
  local name=$1 url=$2 max=$3
  echo -n "  Waiting for $name"
  for i in $(seq 1 "$max"); do
    if curl -sf "$url" > /dev/null 2>&1; then
      echo " ready"
      return 0
    fi
    echo -n "."
    sleep 5
  done
  echo " TIMEOUT"
  return 1
}

# ── 1. Core infrastructure ────────────────────────────────────
echo ""
echo ">> Starting core services (postgres, opensearch, ollama)..."
docker compose up -d postgres opensearch ollama

wait_for "PostgreSQL" "http://localhost:5432" 12 2>/dev/null || \
  docker compose exec -T postgres pg_isready -U arxiv -d arxivdb > /dev/null 2>&1 || true
wait_for "OpenSearch" "http://localhost:9200/_cluster/health" 40
wait_for "Ollama"     "http://localhost:11434"                 30

# ── 2. Init jobs (index + model pull) ─────────────────────────
echo ""
echo ">> Creating OpenSearch index + hybrid search pipeline..."
docker compose up opensearch-init --exit-code-from opensearch-init 2>/dev/null || true

echo ""
echo ">> Pulling qwen2.5:1.5b (first run only, ~1GB)..."
docker compose up ollama-init --exit-code-from ollama-init 2>/dev/null || true

# ── 3. Airflow ────────────────────────────────────────────────
echo ""
echo ">> Initialising Airflow (DB migration + admin user)..."
docker compose up airflow-init --exit-code-from airflow-init 2>/dev/null || true

echo ""
echo ">> Starting Airflow scheduler + webserver..."
docker compose up -d airflow-webserver airflow-scheduler
wait_for "Airflow UI" "http://localhost:8082/health" 30

# ── 4. Agent + Dashboards ─────────────────────────────────────
echo ""
echo ">> Starting Agent API + Dashboards..."
docker compose up -d agent opensearch-dashboards
wait_for "Agent API" "http://localhost:8000/health" 30

# ── 5. Verify ─────────────────────────────────────────────────
echo ""
echo ">> Running health checks..."
AGENT_STATUS=$(curl -sf http://localhost:8000/health | grep -o '"status":"[^"]*"' | head -1)
echo "  Agent:      ${AGENT_STATUS:-not responding}"

OS_STATUS=$(curl -sf http://localhost:9200/_cluster/health | grep -o '"status":"[^"]*"' | head -1)
echo "  OpenSearch:  ${OS_STATUS:-not responding}"

AIRFLOW_STATUS=$(curl -sf http://localhost:8082/health | grep -o '"status":[^,]*' | head -1)
echo "  Airflow:     ${AIRFLOW_STATUS:-not responding}"

echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║               ArXiv RAG Pipeline Ready!                  ║"
echo "╠══════════════════════════════════════════════════════════╣"
echo "║  Agent API       ->  http://localhost:8000               ║"
echo "║  API Docs        ->  http://localhost:8000/docs          ║"
echo "║  Airflow         ->  http://localhost:8082  (admin/admin)║"
echo "║  OpenSearch UI   ->  http://localhost:5601               ║"
echo "╠══════════════════════════════════════════════════════════╣"
echo "║  Pipeline: daily 07:00 UTC  |  120 papers/day           ║"
echo "║  Model: qwen2.5:1.5b  |  Embeddings: all-MiniLM-L6-v2  ║"
echo "║  Search: hybrid (BM25 + kNN) + cross-encoder reranking  ║"
echo "╠══════════════════════════════════════════════════════════╣"
echo "║  To run now: Airflow UI -> Trigger arxiv_rag_pipeline   ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""
echo "Quick test:"
echo ""
echo "  curl -X POST http://localhost:8000/chat \\"
echo "    -H 'Content-Type: application/json' \\"
echo "    -d '{\"question\": \"What techniques improve retrieval quality in RAG systems?\"}'"
echo ""
