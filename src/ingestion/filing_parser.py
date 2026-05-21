"""
10-K filing parser.

10-K filings have a standard structure of "Items":
- Item 1: Business
- Item 1A: Risk Factors
- Item 2: Properties
- Item 3: Legal Proceedings
- Item 5: Market for Registrant's Common Equity
- Item 7: Management's Discussion and Analysis (MD&A)
- Item 7A: Quantitative and Qualitative Disclosures About Market Risk
- Item 8: Financial Statements and Supplementary Data
- Item 9A: Controls and Procedures

This parser extracts each section as a separate chunk so we can search
and cite them precisely.

Caveat: Real 10-Ks vary in formatting. This parser handles the common
cases but you'll find edge cases — that's normal. We track citation
metadata (ticker, fiscal year, section) so downstream code can cite back.
"""
from __future__ import annotations
import re
from dataclasses import dataclass, asdict
from pathlib import Path

from bs4 import BeautifulSoup


SECTION_PATTERNS = [
    ("item_1_business", r"item\s*1\b(?!a)[\.\s]+business"),
    ("item_1a_risk_factors", r"item\s*1a[\.\s]+risk\s*factors"),
    ("item_2_properties", r"item\s*2[\.\s]+properties"),
    ("item_3_legal", r"item\s*3[\.\s]+legal\s*proceedings"),
    ("item_7_mdna", r"item\s*7\b(?!a)[\.\s]+management"),
    ("item_7a_market_risk", r"item\s*7a[\.\s]+quantitative"),
    ("item_8_financials", r"item\s*8[\.\s]+financial\s*statements"),
    ("item_9a_controls", r"item\s*9a[\.\s]+controls"),
]


@dataclass
class Section:
    ticker: str
    fiscal_year: int
    form_type: str   # "10-K" or "10-Q"
    section_id: str  # e.g. "item_1a_risk_factors"
    text: str
    char_count: int

    def to_dict(self) -> dict:
        return asdict(self)


def html_to_text(html_path: Path) -> str:
    """Strip HTML, preserve paragraph structure."""
    html = html_path.read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(html, "lxml")

    # Remove tables, scripts, styles
    for tag in soup(["script", "style", "head"]):
        tag.decompose()

    text = soup.get_text(separator="\n")
    # Collapse runs of whitespace
    text = re.sub(r"\n\s*\n", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def split_into_sections(text: str, ticker: str, fiscal_year: int, form_type: str = "10-K") -> list[Section]:
    """
    Find each section header and slice the text into named sections.
    Returns a list of Section objects.
    """
    text_lower = text.lower()
    # Find first occurrence of each section header
    matches = []
    for section_id, pattern in SECTION_PATTERNS:
        m = re.search(pattern, text_lower)
        if m:
            matches.append((m.start(), section_id))
    matches.sort()

    sections = []
    for i, (start, section_id) in enumerate(matches):
        end = matches[i + 1][0] if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        sections.append(Section(
            ticker=ticker,
            fiscal_year=fiscal_year,
            form_type=form_type,
            section_id=section_id,
            text=body,
            char_count=len(body),
        ))
    return sections


def parse_filing(html_path: Path, ticker: str, fiscal_year: int, form_type: str = "10-K") -> list[Section]:
    """End-to-end: HTML file → list of Section objects."""
    text = html_to_text(html_path)
    return split_into_sections(text, ticker, fiscal_year, form_type)
