"""
Trend analysis tool.

Year-over-year changes, CAGR, and trend direction for any metric.
"""
from __future__ import annotations
import pandas as pd
import numpy as np


def yoy_change(series: pd.Series) -> pd.Series:
    """Year-over-year percent change."""
    return series.pct_change()


def cagr(series: pd.Series) -> float | None:
    """Compound annual growth rate over the full series."""
    series = series.dropna()
    if len(series) < 2:
        return None
    start, end = series.iloc[0], series.iloc[-1]
    n_years = len(series) - 1
    if start <= 0:
        return None
    return (end / start) ** (1 / n_years) - 1


def trend_summary(df: pd.DataFrame, metric: str) -> dict:
    """
    Full trend report for one metric. Returns CAGR, latest YoY, and a
    qualitative direction.
    """
    series = df[metric].dropna() if metric in df.columns else pd.Series()
    if series.empty:
        return {"metric": metric, "error": "no data"}

    yoy = yoy_change(series)
    return {
        "metric": metric,
        "first_year": int(series.index[0]),
        "last_year": int(series.index[-1]),
        "first_value": float(series.iloc[0]),
        "last_value": float(series.iloc[-1]),
        "cagr": cagr(series),
        "latest_yoy": float(yoy.iloc[-1]) if len(yoy.dropna()) > 0 else None,
        "direction": _direction(series),
    }


def _direction(series: pd.Series) -> str:
    """Categorize the trend."""
    if len(series) < 2:
        return "insufficient_data"
    diffs = series.diff().dropna()
    if (diffs > 0).all():
        return "monotonic_up"
    if (diffs < 0).all():
        return "monotonic_down"
    if series.iloc[-1] > series.iloc[0]:
        return "net_up"
    if series.iloc[-1] < series.iloc[0]:
        return "net_down"
    return "flat"
