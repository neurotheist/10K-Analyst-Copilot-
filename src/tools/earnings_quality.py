"""
Earnings quality analysis.

Reported net income can diverge from economic reality for years. Two of the
most common reasons:

1. ACCRUALS — recognizing revenue before cash arrives, or capitalizing costs
   that should be expensed. Net income goes up, cash flow doesn't.

2. WORKING CAPITAL GAMES — stuffing the channel (booking sales to
   distributors who can't sell through), or stretching payables, etc.

This module computes a few well-known earnings-quality indicators:

- Cash conversion ratio (OCF / NI): sustained < 0.8 is a yellow flag
- Sloan accruals: (NI - OCF) / Avg Assets. Higher = lower quality
- DSO trend: rising days-sales-outstanding can signal channel stuffing
- DIO trend: rising days-inventory-outstanding can signal demand softening

These are textbook quality-of-earnings checks. Showing this on your resume
signals you understand what a real analyst looks at.
"""
from __future__ import annotations
from dataclasses import dataclass

import pandas as pd

from . import ratios


@dataclass
class QualityFlag:
    metric: str
    value: float | None
    severity: str  # "green" | "yellow" | "red"
    explanation: str


def cash_conversion_flags(df: pd.DataFrame) -> list[QualityFlag]:
    """Flag if OCF is meaningfully below NI for two or more recent years."""
    flags = []
    for year in df.index:
        cc = ratios.cash_conversion(df.loc[year])
        if cc is None:
            continue
        if cc < 0.5:
            sev = "red"
            exp = f"OCF is only {cc:.1%} of net income — strong accrual signal."
        elif cc < 0.8:
            sev = "yellow"
            exp = f"OCF is {cc:.1%} of net income — worth watching."
        else:
            sev = "green"
            exp = f"OCF is {cc:.1%} of net income — healthy conversion."
        flags.append(QualityFlag("cash_conversion", cc, sev, f"FY{year}: {exp}"))
    return flags


def sloan_accruals(df: pd.DataFrame) -> pd.Series:
    """
    Sloan's accruals measure: (NI - OCF) / Avg Total Assets.
    Higher values = more of earnings is non-cash = lower quality.
    """
    out = {}
    years = list(df.index)
    for i, year in enumerate(years):
        row = df.loc[year]
        ni = row.get("net_income")
        ocf = row.get("operating_cash_flow")
        if pd.isna(ni) or pd.isna(ocf):
            continue
        # Use average assets if we have a prior year, else current
        if i > 0:
            avg_assets = (row.get("total_assets") + df.loc[years[i-1]].get("total_assets")) / 2
        else:
            avg_assets = row.get("total_assets")
        if pd.isna(avg_assets) or avg_assets == 0:
            continue
        out[year] = (ni - ocf) / avg_assets
    return pd.Series(out, name="sloan_accruals")


def working_capital_flags(df: pd.DataFrame) -> list[QualityFlag]:
    """
    Flag if DSO or DIO is trending upward — possible channel stuffing
    or demand softness.
    """
    flags = []
    if len(df) < 2:
        return flags

    dso_series = df.apply(ratios.days_sales_outstanding, axis=1).dropna()
    dio_series = df.apply(ratios.days_inventory_outstanding, axis=1).dropna()

    if len(dso_series) >= 2:
        change = dso_series.iloc[-1] - dso_series.iloc[0]
        pct_change = change / dso_series.iloc[0] if dso_series.iloc[0] else 0
        if pct_change > 0.20:
            flags.append(QualityFlag(
                "dso_trend",
                dso_series.iloc[-1],
                "yellow",
                f"DSO rose from {dso_series.iloc[0]:.0f} to {dso_series.iloc[-1]:.0f} days "
                f"(+{pct_change:.0%}) — collections are slowing.",
            ))

    if len(dio_series) >= 2:
        change = dio_series.iloc[-1] - dio_series.iloc[0]
        pct_change = change / dio_series.iloc[0] if dio_series.iloc[0] else 0
        if pct_change > 0.20:
            flags.append(QualityFlag(
                "dio_trend",
                dio_series.iloc[-1],
                "yellow",
                f"Inventory days rose from {dio_series.iloc[0]:.0f} to "
                f"{dio_series.iloc[-1]:.0f} (+{pct_change:.0%}) — possible demand softness.",
            ))

    return flags


def full_quality_assessment(df: pd.DataFrame) -> dict:
    """Run all quality checks and return a structured report."""
    return {
        "cash_conversion": [f.__dict__ for f in cash_conversion_flags(df)],
        "sloan_accruals": sloan_accruals(df).to_dict(),
        "working_capital": [f.__dict__ for f in working_capital_flags(df)],
    }
