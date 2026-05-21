"""
Peer comparison tool.

Given multiple companies' XBRL data, compare them on key metrics for a
given fiscal year. Returns a ranked DataFrame.
"""
from __future__ import annotations
import pandas as pd

from .ratios import compute_all_ratios


def peer_table(
    company_dfs: dict[str, pd.DataFrame],
    fiscal_year: int,
    metrics: list[str] | None = None,
) -> pd.DataFrame:
    """
    Build a peer-comparison table.

    Args:
        company_dfs: {ticker: annual_facts_df}
        fiscal_year: which year to compare
        metrics: ratio names to include (default: profitability + leverage)

    Returns:
        DataFrame indexed by ticker, columns are metrics, sorted by first metric.
    """
    if metrics is None:
        metrics = [
            "gross_margin",
            "operating_margin",
            "net_margin",
            "roe",
            "debt_to_equity",
            "cash_conversion",
        ]

    rows = []
    for ticker, df in company_dfs.items():
        if fiscal_year not in df.index:
            continue
        ratios_df = compute_all_ratios(df)
        if fiscal_year not in ratios_df.index:
            continue
        row = {"ticker": ticker}
        for m in metrics:
            row[m] = ratios_df.loc[fiscal_year, m] if m in ratios_df.columns else None
        rows.append(row)

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index("ticker").sort_values(metrics[0], ascending=False)
