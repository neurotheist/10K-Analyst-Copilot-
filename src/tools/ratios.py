"""
Financial ratios.

Every ratio here takes a row from the XBRL DataFrame (a single fiscal year)
and returns a number. We use Python's math, never the LLM, so these are
always deterministic and auditable.

Categories:
- Profitability: gross margin, operating margin, net margin, ROA, ROE
- Liquidity: current ratio, quick ratio, cash ratio
- Leverage: debt-to-equity, debt-to-assets, interest coverage (when available)
- Efficiency: asset turnover, inventory turnover, receivables turnover, DSO
- Cash flow: operating cash flow margin, free cash flow

Each function tolerates missing data and returns None if it can't compute.
"""
from __future__ import annotations
import pandas as pd


def _safe_div(a, b):
    """Divide, returning None if denominator is zero/missing or any input missing."""
    if a is None or b is None or pd.isna(a) or pd.isna(b) or b == 0:
        return None
    return a / b


# ---------------------------------------------------------------------------
# Profitability
# ---------------------------------------------------------------------------
def gross_margin(row) -> float | None:
    """Gross profit / Revenue. Measures pricing power and product economics."""
    # Some companies don't report gross_profit directly; compute it
    gp = row.get("gross_profit")
    if pd.isna(gp) and not pd.isna(row.get("revenue")) and not pd.isna(row.get("cost_of_revenue")):
        gp = row["revenue"] - row["cost_of_revenue"]
    return _safe_div(gp, row.get("revenue"))


def operating_margin(row) -> float | None:
    """Operating income / Revenue. Profit from core operations."""
    return _safe_div(row.get("operating_income"), row.get("revenue"))


def net_margin(row) -> float | None:
    """Net income / Revenue. Bottom-line profitability."""
    return _safe_div(row.get("net_income"), row.get("revenue"))


def return_on_assets(row) -> float | None:
    """ROA = Net income / Total assets. How efficiently assets generate profit."""
    return _safe_div(row.get("net_income"), row.get("total_assets"))


def return_on_equity(row) -> float | None:
    """ROE = Net income / Shareholders equity. Return to shareholders."""
    return _safe_div(row.get("net_income"), row.get("stockholders_equity"))


# ---------------------------------------------------------------------------
# Liquidity
# ---------------------------------------------------------------------------
def current_ratio(row) -> float | None:
    """Current assets / Current liabilities. Can they pay short-term bills?"""
    return _safe_div(row.get("current_assets"), row.get("current_liabilities"))


def quick_ratio(row) -> float | None:
    """(Current assets - Inventory) / Current liabilities. Stricter than current ratio."""
    ca = row.get("current_assets")
    inv = row.get("inventory") or 0
    if pd.isna(ca):
        return None
    return _safe_div(ca - inv, row.get("current_liabilities"))


def cash_ratio(row) -> float | None:
    """Cash / Current liabilities. The strictest liquidity test."""
    return _safe_div(row.get("cash"), row.get("current_liabilities"))


# ---------------------------------------------------------------------------
# Leverage
# ---------------------------------------------------------------------------
def debt_to_equity(row) -> float | None:
    """(Long-term + short-term debt) / Equity. How much leverage?"""
    ltd = row.get("long_term_debt") or 0
    std = row.get("short_term_debt") or 0
    total_debt = ltd + std if (ltd or std) else None
    return _safe_div(total_debt, row.get("stockholders_equity"))


def debt_to_assets(row) -> float | None:
    """Total liabilities / Total assets. What % of assets is creditor-financed?"""
    return _safe_div(row.get("total_liabilities"), row.get("total_assets"))


def equity_multiplier(row) -> float | None:
    """Assets / Equity. Used in DuPont decomposition. Higher = more leverage."""
    return _safe_div(row.get("total_assets"), row.get("stockholders_equity"))


# ---------------------------------------------------------------------------
# Efficiency
# ---------------------------------------------------------------------------
def asset_turnover(row) -> float | None:
    """Revenue / Assets. How much revenue does each dollar of assets generate?"""
    return _safe_div(row.get("revenue"), row.get("total_assets"))


def days_sales_outstanding(row) -> float | None:
    """(AR / Revenue) * 365. How long to collect cash from customers?"""
    ratio = _safe_div(row.get("accounts_receivable"), row.get("revenue"))
    return ratio * 365 if ratio is not None else None


def days_inventory_outstanding(row) -> float | None:
    """(Inventory / COGS) * 365. How long does inventory sit?"""
    ratio = _safe_div(row.get("inventory"), row.get("cost_of_revenue"))
    return ratio * 365 if ratio is not None else None


# ---------------------------------------------------------------------------
# Cash flow quality
# ---------------------------------------------------------------------------
def operating_cf_margin(row) -> float | None:
    """OCF / Revenue. How much revenue becomes cash?"""
    return _safe_div(row.get("operating_cash_flow"), row.get("revenue"))


def free_cash_flow(row) -> float | None:
    """OCF - CapEx. Cash available after maintenance investment."""
    ocf = row.get("operating_cash_flow")
    capex = row.get("capex") or 0
    if pd.isna(ocf):
        return None
    return ocf - capex


def cash_conversion(row) -> float | None:
    """
    OCF / Net Income. THE earnings quality red flag.
    If a company reports profits but cash flow is much lower, accruals are
    inflating reported earnings. Sustainable businesses convert ~1.0 over time.
    """
    return _safe_div(row.get("operating_cash_flow"), row.get("net_income"))


# ---------------------------------------------------------------------------
# Convenience: compute all ratios for a DataFrame of years
# ---------------------------------------------------------------------------
ALL_RATIOS = {
    "gross_margin": gross_margin,
    "operating_margin": operating_margin,
    "net_margin": net_margin,
    "roa": return_on_assets,
    "roe": return_on_equity,
    "current_ratio": current_ratio,
    "quick_ratio": quick_ratio,
    "cash_ratio": cash_ratio,
    "debt_to_equity": debt_to_equity,
    "debt_to_assets": debt_to_assets,
    "equity_multiplier": equity_multiplier,
    "asset_turnover": asset_turnover,
    "days_sales_outstanding": days_sales_outstanding,
    "days_inventory_outstanding": days_inventory_outstanding,
    "operating_cf_margin": operating_cf_margin,
    "free_cash_flow": free_cash_flow,
    "cash_conversion": cash_conversion,
}


def compute_all_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Compute every ratio for every year in the DataFrame."""
    out = {}
    for name, fn in ALL_RATIOS.items():
        out[name] = df.apply(fn, axis=1)
    return pd.DataFrame(out, index=df.index)
