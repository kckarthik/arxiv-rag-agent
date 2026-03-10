"""Unit tests for agent logic — no external services needed."""

import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "agent"))


class TestDetectLevel:
    """Test user level detection heuristics."""

    def _detect_level(self, question):
        from main import _detect_level

        return _detect_level(question)

    def test_beginner_detected(self):
        assert self._detect_level("What is RAG? I'm new to this") == "beginner"

    def test_beginner_simple_question(self):
        assert self._detect_level("How do I build a simple chatbot?") == "beginner"

    def test_advanced_detected(self):
        assert (
            self._detect_level("How do I tune HNSW ef_search and compare ndcg@10 with cross-encoder reranking?")
            == "advanced"
        )

    def test_intermediate_default(self):
        assert self._detect_level("I want to add semantic search to my document pipeline") == "intermediate"


class TestValidateAction:
    """Test the 5-case action validator."""

    def _validate(self, raw, step, used):
        from main import _validate_action

        return _validate_action(raw, step, used)

    def test_exact_match(self):
        assert self._validate("recommend_techniques", 0, set()) == "recommend_techniques"

    def test_partial_match(self):
        result = self._validate("recommend", 0, set())
        assert result == "recommend_techniques"

    def test_conclude_blocked_early(self):
        result = self._validate("CONCLUDE", 0, set())
        assert result != "CONCLUDE"

    def test_conclude_allowed_after_min_steps(self):
        result = self._validate("CONCLUDE", 3, {"recommend_techniques", "semantic_search"})
        assert result == "CONCLUDE"

    def test_repeated_tool_skipped(self):
        result = self._validate("recommend_techniques", 1, {"recommend_techniques"})
        assert result != "recommend_techniques"

    def test_garbage_input_fallback(self):
        result = self._validate("asdfghjkl", 0, set())
        assert result in [
            "recommend_techniques",
            "find_similar_problems",
            "compare_approaches",
            "semantic_search",
            "search_by_section",
            "get_paper_detail",
        ]


class TestDetectSection:
    """Test section detection heuristics."""

    def _detect_section(self, question):
        from main import _detect_section

        return _detect_section(question)

    def test_code_section(self):
        assert self._detect_section("show me the implementation code") == "code"

    def test_results_section(self):
        assert self._detect_section("what are the benchmark results?") == "results"

    def test_conclusion_section(self):
        assert self._detect_section("what are the limitations?") == "conclusion"

    def test_methodology_default(self):
        assert self._detect_section("how does the model work?") == "methodology"


class TestExtractArxivId:
    """Test arxiv ID extraction from text."""

    def _extract(self, text):
        from main import _extract_arxiv_id

        return _extract_arxiv_id(text)

    def test_standard_id(self):
        assert self._extract("paper 2401.12345 is interesting") == "2401.12345"

    def test_no_id(self):
        assert self._extract("no arxiv id here") is None

    def test_id_in_url(self):
        assert self._extract("https://arxiv.org/abs/2312.1234") == "2312.1234"


class TestHallucinationGuard:
    """Test hallucination guard logic."""

    def _guard(self, answer, evidence):
        from main import _hallucination_guard

        return _hallucination_guard(answer, evidence)

    def test_grounded_answer_unchanged(self):
        evidence = [{"result": [{"chunk_text": "LoRA is a technique", "key_techniques": ["LoRA"]}]}]
        answer = "You should try **LoRA** for fine-tuning."
        result = self._guard(answer, evidence)
        assert "Note:" not in result

    def test_ungrounded_term_flagged(self):
        evidence = [{"result": [{"chunk_text": "basic retrieval", "key_techniques": []}]}]
        answer = "Use **HyperQuantumSearch** for best results."
        result = self._guard(answer, evidence)
        assert "Note:" in result or "verify" in result.lower()

    def test_empty_evidence_no_crash(self):
        result = self._guard("Some answer with **bold terms**.", [])
        assert isinstance(result, str)
