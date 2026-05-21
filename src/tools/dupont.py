"""
DuPont decomposition.

The DuPont identity breaks Return on Equity (ROE) into three drivers:

    ROE = Net Margin × Asset Turnover × Equity Multiplier
        = (NI/Revenue) × (Revenue/Assets) × (Assets/Equity)
        = profitability × efficiency × leverage

WHY THIS MATTERS:
Two companies can have the same ROE for completely different reasons.
- Walmart: thin margins, high turnover, modest leverage → "operational excellence"
- Apple: fat margins, modest turnover, modest leverage → "pricing power"
- A bank: thin margins, low turnover, high leverage → "leverage-driven"

If ROE rose YoY, which lever drove it? Margin improvement is the highest-
quality source. Leverage-driven ROE growth is the lowest quality — it
means the company is taking on more debt, not getting better at business.

This is exactly the kind of analysis Bloomberg/FactSet users do, and what
separates a real finance project from "I built a chatbot."
"""
from __future__ import annotations
from dataclasses import dataclass

import pandas as pd

from . import ratios


@dataclass
class DuPontResult:
    fiscal_year: int
    net_margin: float | None
    asset_turnover: float | None
    equity_multiplier: float | None
    roe: float | None         # the computed product
    roe_reported: float | None  # NI/Equity directly (sanity check)

    def to_dict(self) -> dict:
        return {
            "fiscal_year": self.fiscal_year,
            "net_margin": self.net_margin,
            "asset_turnover": self.asset_turnover,
            "equity_multiplier": self.equity_multiplier,
            "roe_decomposed": self.roe,
            "roe_reported": self.roe_reported,
        }


def dupont(row) -> DuPontResult:
    """Compute DuPont for a single fiscal year row."""
    nm = ratios.net_margin(row)
    at = ratios.asset_turnover(row)
    em = ratios.equity_multiplier(row)
    roe_calc = nm * at * em if (nm and at and em) else None
    roe_rep = ratios.return_on_equity(row)
    return DuPontResult(
        fiscal_year=int(row.name),
        net_margin=nm,
        asset_turnover=at,
        equity_multiplier=em,
        roe=roe_calc,
        roe_reported=roe_rep,
    )


def dupont_series(df: pd.DataFrame) -> pd.DataFrame:
    """Compute DuPont for every year. Returns a DataFrame."""
    rows = [dupont(df.loc[y]).to_dict() for y in df.index]
    return pd.DataFrame(rows).set_index("fiscal_year")


def attribute_roe_change(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each year, attribute the YoY change in ROE to the three drivers.

    This uses a simple multiplicative decomposition:
        ΔROE ≈ ΔNM/NM * ROE_prev + ΔAT/AT * ROE_prev + ΔEM/EM * ROE_prev

    Returns a DataFrame showing how much of the ROE change came from
    margin improvement vs. turnover vs. leverage. This is the answer
    to "WHY did returns change?" — the question analysts actually care about.
    """
    dp = dupont_series(df)
    out = []
    years = list(dp.index)
    for i in range(1, len(years)):
        cur = dp.loc[years[i]]
        prev = dp.loc[years[i - 1]]
        if any(pd.isna([cur["roe_decomposed"], prev["roe_decomposed"]])):
            continue

        # Pct change in each driver
        nm_change = (cur["net_margin"] - prev["net_margin"]) / prev["net_margin"] if prev["net_margin"] else None
        at_change = (cur["asset_turnover"] - prev["asset_turnover"]) / prev["asset_turnover"] if prev["asset_turnover"] else None
        em_change = (cur["equity_multiplier"] - prev["equity_multiplier"]) / prev["equity_multiplier"] if prev["equity_multiplier"] else None

        roe_change = cur["roe_decomposed"] - prev["roe_decomposed"]

        # Contribution of each driver (approximation; works well for small changes)
        margin_contrib = nm_change * prev["roe_decomposed"] if nm_change is not None else None
        turnover_contrib = at_change * prev["roe_decomposed"] if at_change is not None else None
        leverage_contrib = em_change * prev["roe_decomposed"] if em_change is not None else None

        out.append({
            "fiscal_year": years[i],
            "roe_prev": prev["roe_decomposed"],
            "roe_curr": cur["roe_decomposed"],
            "roe_change": roe_change,
            "margin_contribution": margin_contrib,
            "turnover_contribution": turnover_contrib,
            "leverage_contribution": leverage_contrib,
            "primary_driver": _primary_driver(margin_contrib, turnover_contrib, leverage_contrib),
        })
    return pd.DataFrame(out).set_index("fiscal_year") if out else pd.DataFrame()


def _primary_driver(margin, turnover, leverage) -> str:
    """Identify which driver contributed most to the ROE change."""
    candidates = [
        ("margin", margin),
        ("turnover", turnover),
        ("leverage", leverage),
    ]
    candidates = [(n, abs(v)) for n, v in candidates if v is not None]
    if not candidates:
        return "unknown"
    return max(candidates, key=lambda x: x[1])[0]
