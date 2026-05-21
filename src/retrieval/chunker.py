"""
Chunker — splits parsed sections into embedding-friendly chunks.

STRATEGY:
- Group paragraphs together until we hit max_chars
- If a single paragraph is too long, split on sentences
- Overlap consecutive chunks by `overlap_chars` so context isn't lost at boundaries
- Each chunk gets a stable ID: TICKER_FORM_YEAR_section_chunk_N
  (used downstream for citations — same ID always points to same chunk)

We use char-based limits (not tokens) because:
- No tokenizer dependency
- ~4 chars ≈ 1 token, so 2000 chars ≈ 500 tokens (a sensible chunk size)
- Easier to debug
"""
from __future__ import annotations
import re
from dataclasses import dataclass, asdict
from typing import Iterable

from src.ingestion.filing_parser import Section


@dataclass
class Chunk:
    chunk_id: str
    ticker: str
    fiscal_year: int
    form_type: str
    section_id: str
    chunk_index: int
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


_SENT_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def _split_sentences(text: str) -> list[str]:
    """Light sentence splitter — good enough for 10-K prose."""
    return [s.strip() for s in _SENT_BOUNDARY.split(text) if s.strip()]


def chunk_section(
    section: Section,
    max_chars: int = 2000,
    overlap_chars: int = 200,
) -> list[Chunk]:
    """Split one Section into Chunks. Preserves paragraph and sentence boundaries."""
    paragraphs = [p.strip() for p in section.text.split("\n\n") if p.strip()]

    # Build raw chunks by accumulating paragraphs
    raw_chunks: list[str] = []
    current = ""
    for para in paragraphs:
        # If a single paragraph is bigger than max_chars, sentence-split it
        if len(para) > max_chars:
            sents = _split_sentences(para)
            for sent in sents:
                if len(current) + len(sent) + 1 > max_chars and current:
                    raw_chunks.append(current.strip())
                    # Start new chunk with overlap from previous
                    current = current[-overlap_chars:] if overlap_chars else ""
                current += " " + sent if current else sent
        else:
            if len(current) + len(para) + 2 > max_chars and current:
                raw_chunks.append(current.strip())
                current = current[-overlap_chars:] if overlap_chars else ""
            current += "\n\n" + para if current else para

    if current.strip():
        raw_chunks.append(current.strip())

    # Drop tiny chunks (< 100 chars) — usually just headers
    raw_chunks = [c for c in raw_chunks if len(c) >= 100]

    return [
        Chunk(
            chunk_id=f"{section.ticker}_{section.form_type.replace('-', '')}_{section.fiscal_year}_{section.section_id}_chunk_{i}",
            ticker=section.ticker,
            fiscal_year=section.fiscal_year,
            form_type=section.form_type,
            section_id=section.section_id,
            chunk_index=i,
            text=text,
        )
        for i, text in enumerate(raw_chunks)
    ]


def chunk_sections(sections: Iterable[Section], **kwargs) -> list[Chunk]:
    """Convenience: chunk many sections."""
    out: list[Chunk] = []
    for s in sections:
        out.extend(chunk_section(s, **kwargs))
    return out
