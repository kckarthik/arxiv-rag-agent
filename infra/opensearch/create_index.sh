#!/bin/sh
# Creates arxiv_papers index with hybrid search support
# kNN (768-dim cosine) + BM25 on chunk_text, title, abstract

OS="http://opensearch:9200"
IDX="arxiv_papers"

echo "Waiting for OpenSearch..."
until curl -sf "$OS/_cluster/health" | grep -qE '"status":"(yellow|green)"'; do
  sleep 5
done
echo "OpenSearch ready."

# Skip if index already exists
if curl -sf "$OS/$IDX" -o /dev/null; then
  echo "Index $IDX already exists — skipping."
  exit 0
fi

echo "Creating index: $IDX"

curl -sf -X PUT "$OS/$IDX" \
  -H "Content-Type: application/json" \
  -d '{
  "settings": {
    "index": {
      "knn": true,
      "knn.algo_param.ef_search": 100,
      "number_of_shards": 1,
      "number_of_replicas": 0
    },
    "analysis": {
      "analyzer": {
        "research_analyzer": {
          "type": "custom",
          "tokenizer": "standard",
          "filter": ["lowercase", "stop", "snowball"]
        }
      }
    }
  },
  "mappings": {
    "properties": {

      "arxiv_id":         { "type": "keyword" },
      "title":            { "type": "text", "analyzer": "research_analyzer" },
      "authors":          { "type": "keyword" },
      "abstract":         { "type": "text", "analyzer": "research_analyzer" },
      "categories":       { "type": "keyword" },
      "published_date":   { "type": "date", "format": "yyyy-MM-dd" },
      "pdf_url":          { "type": "keyword" },

      "chunk_text":       { "type": "text", "analyzer": "research_analyzer" },
      "chunk_type":       { "type": "keyword" },
      "section":          { "type": "keyword" },
      "chunk_index":      { "type": "integer" },
      "code_language":    { "type": "keyword" },

      "has_full_pdf":         { "type": "boolean" },
      "topics":               { "type": "keyword" },
      "summary":              { "type": "text" },
      "novelty_score":        { "type": "integer" },
      "practical_score":      { "type": "integer" },
      "contribution_type":    { "type": "keyword" },
      "code_available":       { "type": "boolean" },
      "key_techniques":       { "type": "keyword" },
      "ingested_at":          { "type": "date" },

      "embedding": {
        "type": "knn_vector",
        "dimension": 384,
        "method": {
          "name": "hnsw",
          "space_type": "cosinesimil",
          "engine": "lucene",
          "parameters": { "ef_construction": 128, "m": 24 }
        }
      }
    }
  }
}'

echo ""
echo "Index $IDX created successfully."

# Create RRF hybrid search pipeline
echo "Creating hybrid search pipeline..."
curl -sf -X PUT "$OS/_search/pipeline/hybrid-rrf-pipeline" \
  -H "Content-Type: application/json" \
  -d '{
  "description": "Hybrid search pipeline with normalized score fusion",
  "phase_results_processors": [
    {
      "normalization-processor": {
        "normalization": { "technique": "min_max" },
        "combination": {
          "technique": "arithmetic_mean",
          "parameters": { "weights": [0.4, 0.6] }
        }
      }
    }
  ]
}'

echo ""
echo "Hybrid search pipeline created."
