"""
Task 4 — chunk.py
Convert parsed papers into typed, indexable chunks.

Chunk types and split rules:
  abstract     always 1 chunk (title prepended)           never split
  methodology  paragraph split, 80-token overlap           PRIMARY
  results      paragraph split, keep tables whole          KEY for "does it work"
  conclusion   always 1 chunk                             "should I use this"
  code         1 per fenced block, [CODE:LANG] prefix     never split
  table        1 per table, markdown preserved            never split
  introduction paragraph split                            lowest priority
  other        paragraph split                            catch-all

Every chunk carries full paper metadata so any chunk can be cited.
80-token overlap chosen because research sentences are long.
"""

import os
import re
import logging
from typing import List, Dict, Any

log = logging.getLogger(__name__)

CHUNK_SIZE    = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "80"))

# Section processing order — methodology first for your use case
SECTION_ORDER = [
    "methodology",
    "results",
    "abstract",
    "conclusion",
    "discussion",
    "experiments",
    "related_work",
    "introduction",
    "appendix",
    "other",
]


def chunk_papers(papers: List[Dict], **context) -> List[Dict]:
    all_chunks = []
    for paper in papers:
        try:
            chunks = _chunk_paper(paper)
            all_chunks.extend(chunks)
            log.info(f"  {paper['arxiv_id']}: {len(chunks)} chunks")
        except Exception as e:
            log.error(f"  Chunk failed {paper['arxiv_id']}: {e}")
            all_chunks.append(_abstract_chunk(paper, 0))

    log.info(f"Total chunks: {len(all_chunks)}")
    return all_chunks


def _chunk_paper(paper: Dict) -> List[Dict]:
    chunks = []
    idx = 0

    # ── 1. Abstract (always present, always first) ───────────────
    chunks.append(_abstract_chunk(paper, idx))
    idx += 1

    if not paper.get("has_full_pdf"):
        return chunks

    # ── 2. Named sections (in priority order) ────────────────────
    sections = paper.get("sections", {})
    for section_name in SECTION_ORDER:
        if section_name == "abstract":
            continue   # already done above
        text = sections.get(section_name, "").strip()
        if len(text) < 100:
            continue
        section_chunks = _split_section(text, section_name, paper, idx)
        chunks.extend(section_chunks)
        idx += len(section_chunks)

    # ── 3. Tables (1 chunk per table, never split) ────────────────
    for i, table in enumerate(paper.get("tables", [])):
        md = table.get("markdown", "").strip()
        if len(md) < 20:
            continue
        chunks.append({
            **_meta(paper),
            "chunk_text":  f"[TABLE]\n{md}",
            "chunk_type":  "table",
            "section":     "table",
            "chunk_index": idx,
        })
        idx += 1

    # ── 4. Code blocks (1 chunk per block, never split) ───────────
    for block in paper.get("code_blocks", []):
        text = block.get("chunk_text", "")
        if len(text) < 30:
            continue
        chunks.append({
            **_meta(paper),
            "chunk_text":    text,
            "chunk_type":    "code",
            "section":       "code",
            "chunk_index":   idx,
            "code_language": block.get("language", "unknown"),
        })
        idx += 1

    # ── 5. Figure captions (batched into one chunk) ───────────────
    captions = paper.get("figure_captions", [])
    if captions:
        chunks.append({
            **_meta(paper),
            "chunk_text":  "[FIGURES]\n" + "\n".join(captions),
            "chunk_type":  "figure",
            "section":     "figures",
            "chunk_index": idx,
        })
        idx += 1

    # ── 6. Full text sliding window (safety net) ──────────────────
    # Guarantees zero content loss.
    # Runs always — deduplication ensures no double-indexing.
    #
    # Why needed:
    #   - Text between sections (no header) → not in any bucket
    #   - Headers Docling garbled → went to "other" or dropped
    #   - Papers with no standard structure → all text in one bucket
    #   - Appendix / implementation details under custom headers
    #
    # Dedup: compare first 120 chars of each full_text chunk
    # against existing chunks → skip if already indexed.
    full_text = paper.get("full_text", "")
    if full_text and len(full_text) > 200:
        existing_fingerprints = {c["chunk_text"][:120] for c in chunks}
        full_text_chunks = _split_section(full_text, "full_text", paper, idx)
        added = 0
        for fc in full_text_chunks:
            fingerprint = fc["chunk_text"][:120]
            if fingerprint not in existing_fingerprints:
                fc["chunk_type"] = "full_text"
                chunks.append(fc)
                existing_fingerprints.add(fingerprint)
                idx += 1
                added += 1
        if added:
            log.info(f"  full_text fallback: +{added} new chunks")

    return chunks


def _split_section(
    text: str, section: str, paper: Dict, start_idx: int
) -> List[Dict]:
    """
    Split section text into chunks.
    Respects paragraph boundaries — never splits mid-sentence.
    Uses 80-token overlap to preserve context at boundaries.
    """
    if _tokens(text) <= CHUNK_SIZE:
        return [{
            **_meta(paper),
            "chunk_text":  text,
            "chunk_type":  "section",
            "section":     section,
            "chunk_index": start_idx,
        }]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks = []
    buf: List[str] = []
    buf_tokens = 0
    offset = 0

    for para in paragraphs:
        pt = _tokens(para)

        # Single paragraph exceeds limit — split by sentences
        if pt > CHUNK_SIZE:
            sentences = re.split(r"(?<=[.!?])\s+", para)
            for sent in sentences:
                st = _tokens(sent)
                if buf_tokens + st > CHUNK_SIZE and buf:
                    chunks.append(_section_chunk(
                        paper, section, start_idx + offset, " ".join(buf)
                    ))
                    offset += 1
                    buf = _overlap(buf, CHUNK_OVERLAP) + [sent]
                    buf_tokens = sum(_tokens(p) for p in buf)
                else:
                    buf.append(sent)
                    buf_tokens += st
            continue

        if buf_tokens + pt > CHUNK_SIZE and buf:
            chunks.append(_section_chunk(
                paper, section, start_idx + offset, "\n\n".join(buf)
            ))
            offset += 1
            buf = _overlap(buf, CHUNK_OVERLAP) + [para]
            buf_tokens = sum(_tokens(p) for p in buf)
        else:
            buf.append(para)
            buf_tokens += pt

    if buf:
        chunks.append(_section_chunk(
            paper, section, start_idx + offset, "\n\n".join(buf)
        ))

    return chunks


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────

def _abstract_chunk(paper: Dict, idx: int) -> Dict:
    text = (
        f"Title: {paper.get('title', '')}\n\n"
        f"Abstract: {paper.get('abstract', '')}"
    )
    return {
        **_meta(paper),
        "chunk_text":  text,
        "chunk_type":  "abstract",
        "section":     "abstract",
        "chunk_index": idx,
    }


def _section_chunk(paper: Dict, section: str, idx: int, text: str) -> Dict:
    return {
        **_meta(paper),
        "chunk_text":  text.strip(),
        "chunk_type":  "section",
        "section":     section,
        "chunk_index": idx,
    }


def _meta(paper: Dict) -> Dict:
    """Shared metadata on every chunk — enables citation."""
    return {
        "arxiv_id":          paper.get("arxiv_id", ""),
        "title":             paper.get("title", ""),
        "authors":           paper.get("authors", []),
        "abstract":          paper.get("abstract", ""),
        "categories":        paper.get("categories", []),
        "published_date":    paper.get("published_date", ""),
        "pdf_url":           paper.get("pdf_url", ""),
        "has_full_pdf":      paper.get("has_full_pdf", False),
        "topics":            paper.get("topics", []),
        "key_techniques":    paper.get("key_techniques", []),
        "summary":           paper.get("summary", ""),
        "novelty_score":     paper.get("novelty_score", 0),
        "practical_score":   paper.get("practical_score", 0),
        "contribution_type": paper.get("contribution_type", ""),
        "code_available":    paper.get("code_available", False),
        "ingested_at":       paper.get("fetched_at", ""),
    }


def _tokens(text: str) -> int:
    """Fast token estimate: 1 token ≈ 4 chars."""
    return len(text) // 4


def _overlap(parts: List[str], max_tokens: int) -> List[str]:
    """Return tail of parts list up to max_tokens for chunk overlap."""
    out, count = [], 0
    for part in reversed(parts):
        t = _tokens(part)
        if count + t > max_tokens:
            break
        out.insert(0, part)
        count += t
    return out
