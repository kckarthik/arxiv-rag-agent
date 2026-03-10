"""
Task 3 — enrich.py
Use qwen2.5:1.5b to extract structured metadata from each paper.

Extracts:
  summary           2-3 sentence plain English summary
  topics            keyword list
  key_techniques    e.g. ["cross-encoder reranking", "HyDE", "BM25"]
                    ← critical for your use case (technique search)
  novelty_score     1-5
  practical_score   1-5
  contribution_type theoretical|empirical|system|survey|benchmark
  code_available    bool

Prompt is minimal — 1.5b models hallucinate with long prompts.
JSON-only output enforced with strict parsing + fallback.
"""

import os
import json
import time
import logging
import requests
from typing import List, Dict, Any

log = logging.getLogger(__name__)

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "ollama")
OLLAMA_PORT = os.getenv("OLLAMA_PORT", "11434")
CHAT_MODEL  = os.getenv("CHAT_MODEL", "qwen2.5:1.5b")
OLLAMA_URL  = f"http://{OLLAMA_HOST}:{OLLAMA_PORT}"


def enrich_papers(papers: List[Dict], **context) -> List[Dict]:
    enriched = []
    for i, paper in enumerate(papers):
        log.info(f"[{i+1}/{len(papers)}] Enriching {paper['arxiv_id']}")
        try:
            meta = _enrich_single(paper)
            enriched.append({**paper, **meta})
        except Exception as e:
            log.error(f"  Enrichment failed {paper['arxiv_id']}: {e}")
            enriched.append({**paper, **_fallback(paper)})
    return enriched


def _enrich_single(paper: Dict) -> Dict:
    # Use abstract + first 500 chars of methodology (if available)
    method_excerpt = paper.get("sections", {}).get("methodology", "")[:500]
    context_text = (
        f"Title: {paper.get('title', '')}\n"
        f"Abstract: {paper.get('abstract', '')}\n"
        f"Methodology excerpt: {method_excerpt}"
    )

    # Minimal prompt — 1.5b models need short, clear instructions
    prompt = f"""Analyze this ML research paper. Reply ONLY with JSON, no other text.

{context_text}

JSON format:
{{
  "summary": "2 sentence plain English summary",
  "topics": ["topic1", "topic2", "topic3"],
  "key_techniques": ["technique1", "technique2"],
  "novelty_score": 3,
  "practical_score": 3,
  "contribution_type": "empirical",
  "code_available": false
}}

Rules:
- key_techniques: specific method names (e.g. "LoRA", "cross-encoder reranking", "RLHF")
- novelty_score: 1=incremental 3=solid advance 5=breakthrough
- practical_score: 1=pure theory 3=implementable 5=production-ready today
- contribution_type: one of theoretical|empirical|system|survey|benchmark
- JSON only. No markdown. No explanation."""

    raw = _call_ollama(prompt)
    return _parse_response(raw, paper)


def _call_ollama(prompt: str, retries: int = 3) -> str:
    payload = {
        "model": CHAT_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": 300},
    }
    for attempt in range(retries):
        try:
            r = requests.post(f"{OLLAMA_URL}/api/chat",
                              json=payload, timeout=120)
            r.raise_for_status()
            return r.json()["message"]["content"]
        except Exception as e:
            if attempt == 2:
                raise
            log.warning(f"Ollama attempt {attempt+1} failed: {e}")
            time.sleep(10)
    return "{}"


def _parse_response(raw: str, paper: Dict) -> Dict:
    # Strip markdown fences if 1.5b added them despite instructions
    clean = raw.strip()
    if "```" in clean:
        parts = clean.split("```")
        for part in parts:
            part = part.strip()
            if part.startswith("json"):
                part = part[4:].strip()
            if part.startswith("{"):
                clean = part
                break

    try:
        data = json.loads(clean)
        return {
            "summary":           str(data.get("summary", ""))[:800],
            "topics":            [str(t) for t in data.get("topics", [])][:8],
            "key_techniques":    [str(t) for t in data.get("key_techniques", [])][:8],
            "novelty_score":     _clamp(data.get("novelty_score", 3)),
            "practical_score":   _clamp(data.get("practical_score", 3)),
            "contribution_type": str(data.get("contribution_type", "empirical")),
            "code_available":    bool(data.get("code_available", False))
                                 or bool(paper.get("code_blocks")),
        }
    except json.JSONDecodeError:
        log.warning(f"JSON parse failed for {paper.get('arxiv_id')} — using fallback")
        return _fallback(paper)


def _fallback(paper: Dict) -> Dict:
    return {
        "summary":           paper.get("abstract", "")[:400],
        "topics":            paper.get("categories", []),
        "key_techniques":    [],
        "novelty_score":     3,
        "practical_score":   3,
        "contribution_type": "empirical",
        "code_available":    bool(paper.get("code_blocks")),
    }


def _clamp(val: Any, lo: int = 1, hi: int = 5) -> int:
    try:
        return max(lo, min(hi, int(val)))
    except (TypeError, ValueError):
        return 3
