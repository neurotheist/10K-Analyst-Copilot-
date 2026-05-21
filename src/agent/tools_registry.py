"""
Tool registry.

Two things live here together because they MUST stay in sync:

1. JSON Schemas — what the LLM sees. Tells it what tools exist, what arguments
   they take, and when to use each one.
2. Python implementations — what actually runs when the LLM calls a tool.

Adding a new tool = add one TOOL_SCHEMAS entry + one function in TOOL_IMPLEMENTATIONS.

DESIGN PRINCIPLE: tool descriptions ARE the prompt. The model decides when to
call a tool based purely on the description. Be specific about WHEN to use it,
not just WHAT it does.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Callable

import pandas as pd

from src.data import get_data_store
from src.tools import ratios, dupont, earnings_quality, trend, peer_comparison, bank_metrics


# Convenience accessors (always route through the factory so tests / overrides work)
def _get_df(ticker: str):
    return get_data_store().get_company_df(ticker)

def _list_companies():
    return get_data_store().list_companies()


# Lazy-loaded search engine (loading embeddings model is slow; do it once)
_searcher = None

def _get_searcher():
    global _searcher
    if _searcher is None:
        from src.retrieval.search import HybridSearcher, INDEX_DIR
        if not (INDEX_DIR / "chunks.jsonl").exists():
            return None
        _searcher = HybridSearcher()
    return _searcher


# ---------------------------------------------------------------------------
# Tool implementations — wrap our Python functions with JSON-safe outputs
# ---------------------------------------------------------------------------

def _tool_list_companies() -> dict:
    return {"companies": _list_companies()}


def _tool_get_financial_snapshot(ticker: str, fiscal_year: int) -> dict:
    df = _get_df(ticker)
    if fiscal_year not in df.index:
        return {"error": f"No data for {ticker} in FY{fiscal_year}. "
                         f"Available: {[int(y) for y in df.index]}"}
    ratios_df = ratios.compute_all_ratios(df)
    snapshot = {
        "ticker": ticker.upper(),
        "fiscal_year": fiscal_year,
        "revenue_usd_millions": float(df.loc[fiscal_year, "revenue"]) if "revenue" in df.columns and pd.notna(df.loc[fiscal_year, "revenue"]) else None,
        "net_income_usd_millions": float(df.loc[fiscal_year, "net_income"]) if pd.notna(df.loc[fiscal_year, "net_income"]) else None,
        "ratios": {
            k: (float(v) if pd.notna(v) else None)
            for k, v in ratios_df.loc[fiscal_year].items()
        },
    }
    # If this is a bank, attach bank-specific metrics too
    if bank_metrics.is_bank(df):
        bank_df = bank_metrics.compute_bank_metrics(df)
        snapshot["is_bank"] = True
        snapshot["bank_metrics"] = {
            k: (float(v) if pd.notna(v) else None)
            for k, v in bank_df.loc[fiscal_year].items()
        }
    return snapshot


def _tool_get_trend(ticker: str, metric: str) -> dict:
    df = _get_df(ticker)
    # Allow either a raw line item (e.g. "revenue") or a ratio (e.g. "gross_margin")
    if metric in df.columns:
        ts = trend.trend_summary(df, metric)
    else:
        ratios_df = ratios.compute_all_ratios(df)
        if metric in ratios_df.columns:
            ts = trend.trend_summary(ratios_df, metric)
        else:
            # Try bank metrics
            if bank_metrics.is_bank(df):
                bank_df = bank_metrics.compute_bank_metrics(df)
                if metric in bank_df.columns:
                    ts = trend.trend_summary(bank_df, metric)
                else:
                    return {"error": f"Metric '{metric}' not available. Try: revenue, "
                                     f"net_income, net_interest_margin, efficiency_ratio, "
                                     f"loan_to_deposit_ratio, provision_rate, rotce."}
            else:
                return {"error": f"Metric '{metric}' not available. "
                                 f"Try: revenue, net_income, gross_margin, operating_margin, "
                                 f"roe, cash_conversion, debt_to_equity."}
    return ts


def _tool_analyze_dupont(ticker: str) -> dict:
    df = _get_df(ticker)
    series = dupont.dupont_series(df).reset_index().to_dict(orient="records")
    attribution = dupont.attribute_roe_change(df).reset_index().to_dict(orient="records")
    return {
        "ticker": ticker.upper(),
        "by_year": series,
        "yoy_attribution": attribution,
        "interpretation_hint": (
            "Margin-driven ROE changes are highest quality (better unit economics). "
            "Leverage-driven changes are lowest quality (just borrowing more)."
        ),
    }


def _tool_assess_earnings_quality(ticker: str) -> dict:
    df = _get_df(ticker)
    return {
        "ticker": ticker.upper(),
        **earnings_quality.full_quality_assessment(df),
    }


def _tool_compare_peers(tickers: list[str], fiscal_year: int) -> dict:
    company_dfs = {t.upper(): _get_df(t) for t in tickers}
    table = peer_comparison.peer_table(company_dfs, fiscal_year=fiscal_year)
    return {
        "fiscal_year": fiscal_year,
        "comparison": table.reset_index().to_dict(orient="records"),
    }


def _tool_bank_metrics(ticker: str) -> dict:
    """Bank-specific metrics: NIM, efficiency ratio, loan-to-deposit, provision rate."""
    df = _get_df(ticker)
    if not bank_metrics.is_bank(df):
        return {"error": f"{ticker} doesn't appear to be a bank. "
                         f"Use get_financial_snapshot for standard analysis instead."}
    bm = bank_metrics.compute_bank_metrics(df)
    by_year = []
    for year in bm.index:
        row = bm.loc[year]
        by_year.append({
            "fiscal_year": int(year),
            **{k: (float(v) if pd.notna(v) else None) for k, v in row.items()},
        })
    return {
        "ticker": ticker.upper(),
        "by_year": by_year,
        "interpretation_hints": {
            "net_interest_margin": "Typical big bank: 2-4%. Below 2% = margin pressure.",
            "efficiency_ratio": "Lower is better. <55% = best in class, >70% = concerning.",
            "loan_to_deposit_ratio": "60-90% typical. >90% = aggressive deployment.",
            "provision_rate": "Normal: 0.2-0.5%. Spike to 1%+ = expecting credit losses.",
            "rotce": "Best banks: 17-20%. Typical: 10-15%.",
        },
    }


def _tool_search_filings(
    query: str,
    ticker: str | None = None,
    fiscal_year: int | None = None,
    section_id: str | None = None,
    top_k: int = 5,
) -> dict:
    """
    Hybrid text search over 10-K filing sections.
    Returns top matching chunks with their citations (chunk_id used for source tracking).
    """
    searcher = _get_searcher()
    if searcher is None:
        return {
            "error": "Search index not built yet. Run: python scripts/build_search_index.py",
        }
    results = searcher.search(
        query=query,
        ticker=ticker,
        fiscal_year=fiscal_year,
        section_id=section_id,
        top_k=top_k,
    )
    return {
        "query": query,
        "filters": {"ticker": ticker, "fiscal_year": fiscal_year, "section_id": section_id},
        "results": [
            {
                "chunk_id": r.chunk.chunk_id,
                "ticker": r.chunk.ticker,
                "fiscal_year": r.chunk.fiscal_year,
                "section_id": r.chunk.section_id,
                "score": r.score,
                # Truncate to keep context tight — full text is in the index if needed
                "excerpt": r.chunk.text[:1200] + ("..." if len(r.chunk.text) > 1200 else ""),
            }
            for r in results
        ],
    }


# ---------------------------------------------------------------------------
# JSON Schemas — what the LLM sees
# ---------------------------------------------------------------------------

TOOL_SCHEMAS = [
    {
        "name": "list_companies",
        "description": (
            "List all companies available in this system, with the fiscal years "
            "covered. ALWAYS call this first if the user mentions a company you're "
            "not sure is available."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_financial_snapshot",
        "description": (
            "Get a complete financial snapshot for ONE company in ONE fiscal year: "
            "revenue, net income, and all key ratios (gross/operating/net margin, "
            "ROE, ROA, current ratio, debt-to-equity, cash conversion, etc.). "
            "Use this when the user asks about a company's overall financial health "
            "in a specific year."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string", "description": "e.g. 'NVDA'"},
                "fiscal_year": {"type": "integer", "description": "e.g. 2024"},
            },
            "required": ["ticker", "fiscal_year"],
        },
    },
    {
        "name": "get_trend",
        "description": (
            "Get a time series and trend summary (CAGR, latest YoY, direction) for "
            "a specific metric. Use when the user asks about growth, trajectory, or "
            "how something has changed over time. Metric can be a line item "
            "('revenue', 'net_income') or a ratio ('gross_margin', 'roe', 'cash_conversion')."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string"},
                "metric": {"type": "string"},
            },
            "required": ["ticker", "metric"],
        },
    },
    {
        "name": "analyze_dupont",
        "description": (
            "Run DuPont decomposition: breaks ROE into margin × asset_turnover × "
            "leverage for each year, and attributes year-over-year ROE changes to "
            "the primary driver. Use this when the user asks WHY ROE or returns "
            "changed — DuPont tells you whether it was profitability, efficiency, "
            "or leverage."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"ticker": {"type": "string"}},
            "required": ["ticker"],
        },
    },
    {
        "name": "assess_earnings_quality",
        "description": (
            "Check earnings quality: cash conversion ratio (OCF/NI), Sloan accruals, "
            "and working capital trends (DSO, inventory days). Flags signs that "
            "reported profits are inflated by accruals or that channel stuffing / "
            "demand softness may be occurring. Use this when the user asks about "
            "earnings quality, the trustworthiness of reported profits, or "
            "accounting concerns."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"ticker": {"type": "string"}},
            "required": ["ticker"],
        },
    },
    {
        "name": "compare_peers",
        "description": (
            "Compare multiple companies side-by-side on key metrics for one fiscal "
            "year. Use when the user wants to compare or rank companies, or asks "
            "how one company stacks up against competitors."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "tickers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of tickers, e.g. ['NVDA', 'AMD']",
                },
                "fiscal_year": {"type": "integer"},
            },
            "required": ["tickers", "fiscal_year"],
        },
    },
    {
        "name": "get_bank_metrics",
        "description": (
            "BANK-SPECIFIC analysis: Net Interest Margin (NIM), Efficiency Ratio, "
            "Loan-to-Deposit Ratio, Provision Rate, and ROTCE. Banks have a "
            "fundamentally different P&L structure than industrials/tech — they "
            "earn a spread on interest, not a gross margin on sales. Use this "
            "tool ONLY for banks (JPM, BAC, WFC, C, GS, MS, USB, PNC, TFC, COF, etc.). "
            "For non-banks, get_financial_snapshot is correct."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"ticker": {"type": "string"}},
            "required": ["ticker"],
        },
    },
    {
        "name": "search_filings",
        "description": (
            "Hybrid text search (BM25 + dense embeddings + cross-encoder rerank) over "
            "the actual TEXT of 10-K filings. Use this when the user asks about what "
            "a company SAYS — narrative content like risk factors, MD&A discussion, "
            "regulatory commentary, business description, competitive positioning, "
            "or any qualitative topic that wouldn't be in structured financial data. "
            "Always pass `ticker` to scope the search to one company. Optionally pass "
            "`fiscal_year` and `section_id` to narrow further. Returns chunks with "
            "chunk_id that should be cited in your final answer. "
            "Available section_ids: item_1_business, item_1a_risk_factors, item_2_properties, "
            "item_3_legal, item_7_mdna, item_7a_market_risk, item_8_financials, item_9a_controls."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "natural-language query"},
                "ticker": {"type": "string", "description": "REQUIRED in practice — scope to one company"},
                "fiscal_year": {"type": "integer"},
                "section_id": {"type": "string"},
                "top_k": {"type": "integer", "description": "how many chunks (default 5)"},
            },
            "required": ["query"],
        },
    },
]


TOOL_IMPLEMENTATIONS: dict[str, Callable] = {
    "list_companies": _tool_list_companies,
    "get_financial_snapshot": _tool_get_financial_snapshot,
    "get_trend": _tool_get_trend,
    "analyze_dupont": _tool_analyze_dupont,
    "assess_earnings_quality": _tool_assess_earnings_quality,
    "compare_peers": _tool_compare_peers,
    "get_bank_metrics": _tool_bank_metrics,
    "search_filings": _tool_search_filings,
}


def run_tool(name: str, arguments: dict) -> str:
    """Execute a tool by name and return JSON-stringified result."""
    if name not in TOOL_IMPLEMENTATIONS:
        return json.dumps({"error": f"Unknown tool: {name}"})
    try:
        result = TOOL_IMPLEMENTATIONS[name](**arguments)
        return json.dumps(result, default=str)
    except Exception as e:
        return json.dumps({"error": f"{type(e).__name__}: {e}"})
