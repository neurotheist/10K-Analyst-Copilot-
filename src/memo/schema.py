"""
Memo schema.

Using Pydantic schemas with structured-output APIs (Claude, OpenAI) forces
the LLM to fill specific fields rather than write freeform prose. This:

1. Prevents the model from skipping sections
2. Makes citations enforceable (every claim must reference a source_id)
3. Lets you parse the output reliably
4. Means downstream code can render the memo in any format

Each Claim has a `source_ids` field — the LLM MUST link claims to citations
returned by the retrieval tools, or post-generation verification will reject it.
"""
from __future__ import annotations
from pydantic import BaseModel, Field
from typing import Literal


class Citation(BaseModel):
    """A pointer back to source material that supports a claim."""
    source_id: str = Field(..., description="Unique ID, e.g. 'NVDA_10K_2024_item_1a_p47'")
    ticker: str
    fiscal_year: int
    section: str               # e.g. 'item_1a_risk_factors', 'xbrl', 'computed'
    excerpt: str = Field(..., description="Direct quote or computed value backing the claim")


class Claim(BaseModel):
    """A single factual statement with required citations."""
    statement: str
    source_ids: list[str] = Field(..., min_length=1)


class FinancialSnapshot(BaseModel):
    """Key numbers — comes from XBRL, not the LLM."""
    fiscal_year: int
    revenue_usd: float | None = None
    net_income_usd: float | None = None
    gross_margin: float | None = None
    operating_margin: float | None = None
    roe: float | None = None
    cash_conversion: float | None = None
    debt_to_equity: float | None = None


class DuPontInsight(BaseModel):
    """ROE attribution — comes from the dupont tool."""
    fiscal_year: int
    roe: float
    primary_driver: Literal["margin", "turnover", "leverage", "unknown"]
    commentary: str


class Memo(BaseModel):
    """The full investment memo."""
    ticker: str
    company_name: str
    as_of_date: str
    recommendation: Literal["BUY", "HOLD", "SELL"]
    conviction: Literal["high", "medium", "low"]

    # Required sections — LLM must fill each
    business_summary: list[Claim] = Field(..., min_length=2)
    financial_health: list[Claim] = Field(..., min_length=3)
    key_risks: list[Claim] = Field(..., min_length=2)
    what_changed_yoy: list[Claim]
    open_questions: list[str]

    # Structured numeric inserts — from tools, NOT generated
    snapshot: list[FinancialSnapshot]
    dupont: list[DuPontInsight]

    # All citations referenced above
    citations: list[Citation]

    def verify_citations(self) -> list[str]:
        """Check that every claim's source_ids exist in citations."""
        cite_ids = {c.source_id for c in self.citations}
        problems = []
        for section_name in ["business_summary", "financial_health", "key_risks", "what_changed_yoy"]:
            for claim in getattr(self, section_name):
                for sid in claim.source_ids:
                    if sid not in cite_ids:
                        problems.append(f"{section_name}: claim '{claim.statement[:60]}...' references missing source {sid}")
        return problems
