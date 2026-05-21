from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from src.retrieval.search import INDEX_DIR

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


@dataclass
class RiskDiffResult:
    ticker: str
    current_year: int
    previous_year: int | None
    added: list[str]
    removed: list[str]


def split_sentences(text: str) -> list[str]:
    sentences = []
    for s in _SENTENCE_RE.split(" ".join(text.split())):
        s = s.strip()
        if len(s) >= 60:
            sentences.append(s)
    return sentences


def _load_risk_text_by_year(ticker: str, index_dir: Path = INDEX_DIR) -> dict[int, str]:
    chunks_path = Path(index_dir) / "chunks.jsonl"
    if not chunks_path.exists():
        return {}
    out: dict[int, list[str]] = {}
    with open(chunks_path, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            if obj.get("ticker", "").upper() != ticker.upper():
                continue
            if obj.get("section_id") != "item_1a_risk_factors":
                continue
            year = int(obj["fiscal_year"])
            out.setdefault(year, []).append(obj.get("text", ""))
    return {year: "\n".join(parts) for year, parts in out.items()}


def diff_risk_factors(ticker: str, fiscal_year: int | None = None, max_items: int = 5) -> RiskDiffResult:
    """Sentence-level YoY diff for Item 1A Risk Factors from the search index."""
    by_year = _load_risk_text_by_year(ticker)
    if not by_year:
        return RiskDiffResult(ticker=ticker.upper(), current_year=fiscal_year or 0, previous_year=None, added=[], removed=[])

    years = sorted(by_year)
    current_year = fiscal_year if fiscal_year in by_year else years[-1]
    prev_candidates = [y for y in years if y < current_year]
    if not prev_candidates:
        return RiskDiffResult(ticker=ticker.upper(), current_year=current_year, previous_year=None, added=[], removed=[])
    previous_year = prev_candidates[-1]

    cur_sentences = split_sentences(by_year[current_year])
    prev_sentences = split_sentences(by_year[previous_year])
    diff = list(difflib.ndiff(prev_sentences, cur_sentences))
    added = [d[2:].strip() for d in diff if d.startswith("+ ")][:max_items]
    removed = [d[2:].strip() for d in diff if d.startswith("- ")][:max_items]
    return RiskDiffResult(
        ticker=ticker.upper(),
        current_year=current_year,
        previous_year=previous_year,
        added=added,
        removed=removed,
    )
