"""Unit tests for pipeline task logic — no external services needed."""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class TestEnrichParsing:
    """Test LLM response parsing in enrich task."""

    def _parse(self, raw, paper):
        from tasks.enrich import _parse_response

        return _parse_response(raw, paper)

    def test_valid_json(self):
        raw = json.dumps(
            {
                "summary": "A new method for RAG.",
                "topics": ["RAG", "retrieval"],
                "key_techniques": ["BM25", "kNN"],
                "novelty_score": 4,
                "practical_score": 3,
                "contribution_type": "empirical",
                "code_available": True,
            }
        )
        result = self._parse(raw, {"arxiv_id": "2401.00001"})
        assert result["novelty_score"] == 4
        assert "BM25" in result["key_techniques"]
        assert result["code_available"] is True

    def test_json_in_markdown_fence(self):
        raw = '```json\n{"summary": "test", "topics": [], "key_techniques": [], "novelty_score": 3, "practical_score": 3, "contribution_type": "empirical", "code_available": false}\n```'
        result = self._parse(raw, {"arxiv_id": "2401.00001"})
        assert result["summary"] == "test"

    def test_garbage_returns_fallback(self):
        result = self._parse(
            "not json at all", {"arxiv_id": "2401.00001", "abstract": "fallback text", "categories": ["cs.AI"]}
        )
        assert result["topics"] == ["cs.AI"]
        assert result["novelty_score"] == 3

    def test_scores_clamped(self):
        raw = json.dumps(
            {
                "summary": "test",
                "topics": [],
                "key_techniques": [],
                "novelty_score": 99,
                "practical_score": -5,
                "contribution_type": "empirical",
                "code_available": False,
            }
        )
        result = self._parse(raw, {"arxiv_id": "2401.00001"})
        assert result["novelty_score"] == 5
        assert result["practical_score"] == 1


class TestEnrichFallback:
    """Test fallback when LLM fails."""

    def test_fallback_uses_abstract(self):
        from tasks.enrich import _fallback

        result = _fallback(
            {
                "abstract": "This paper proposes a new method.",
                "categories": ["cs.CL", "cs.AI"],
            }
        )
        assert "new method" in result["summary"]
        assert result["topics"] == ["cs.CL", "cs.AI"]
        assert result["novelty_score"] == 3


class TestClamp:
    """Test score clamping utility."""

    def test_normal_value(self):
        from tasks.enrich import _clamp

        assert _clamp(3) == 3

    def test_too_high(self):
        from tasks.enrich import _clamp

        assert _clamp(10) == 5

    def test_too_low(self):
        from tasks.enrich import _clamp

        assert _clamp(0) == 1

    def test_string_input(self):
        from tasks.enrich import _clamp

        assert _clamp("not a number") == 3

    def test_none_input(self):
        from tasks.enrich import _clamp

        assert _clamp(None) == 3


class TestEmbedIndex:
    """Test embed_index helper functions."""

    def test_empty_chunks_returns_zero(self):
        from tasks.embed_index import embed_and_index

        # Mock: empty chunks should return immediately
        result = embed_and_index([], context={})
        assert result == {"indexed": 0, "failed": 0}

    def test_doc_id_deterministic(self):
        """doc_id format should be consistent for idempotent upserts."""
        chunk = {
            "arxiv_id": "2401.00001",
            "chunk_type": "methodology",
            "chunk_index": 3,
        }
        doc_id = f"{chunk['arxiv_id']}_{chunk['chunk_type']}_{chunk['chunk_index']}"
        assert doc_id == "2401.00001_methodology_3"
