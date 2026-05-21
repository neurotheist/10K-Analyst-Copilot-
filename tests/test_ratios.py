"""Sanity tests for financial tools."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import pytest

from src.tools import ratios, dupont, earnings_quality


@pytest.fixture
def sample():
    return pd.DataFrame({
        "revenue":             {2022: 100, 2023: 120},
        "cost_of_revenue":     {2022:  60, 2023:  72},
        "gross_profit":        {2022:  40, 2023:  48},
        "operating_income":    {2022:  20, 2023:  25},
        "net_income":          {2022:  15, 2023:  18},
        "total_assets":        {2022: 200, 2023: 220},
        "current_assets":      {2022:  80, 2023:  90},
        "current_liabilities": {2022:  40, 2023:  45},
        "total_liabilities":   {2022: 120, 2023: 130},
        "stockholders_equity": {2022:  80, 2023:  90},
        "inventory":           {2022:  20, 2023:  25},
        "accounts_receivable": {2022:  15, 2023:  18},
        "cash":                {2022:  30, 2023:  35},
        "long_term_debt":      {2022:  50, 2023:  55},
        "operating_cash_flow": {2022:  18, 2023:  20},
        "capex":               {2022:   5, 2023:   6},
    })


def test_gross_margin(sample):
    assert ratios.gross_margin(sample.loc[2022]) == pytest.approx(0.40)
    assert ratios.gross_margin(sample.loc[2023]) == pytest.approx(0.40)


def test_net_margin(sample):
    assert ratios.net_margin(sample.loc[2022]) == pytest.approx(0.15)


def test_roe(sample):
    assert ratios.return_on_equity(sample.loc[2022]) == pytest.approx(15 / 80)


def test_current_ratio(sample):
    assert ratios.current_ratio(sample.loc[2022]) == pytest.approx(2.0)


def test_dupont_identity(sample):
    """ROE from DuPont should equal direct ROE."""
    d = dupont.dupont(sample.loc[2022])
    assert d.roe == pytest.approx(d.roe_reported, rel=1e-6)


def test_cash_conversion(sample):
    cc = ratios.cash_conversion(sample.loc[2022])
    assert cc == pytest.approx(18 / 15)


def test_compute_all_ratios(sample):
    df = ratios.compute_all_ratios(sample)
    assert "roe" in df.columns
    assert len(df) == 2
    assert not df["roe"].isna().any()


def test_missing_data_returns_none():
    row = pd.Series({"revenue": 100})  # missing everything else
    assert ratios.return_on_equity(row) is None
    assert ratios.cash_conversion(row) is None


def test_quality_assessment_runs(sample):
    report = earnings_quality.full_quality_assessment(sample)
    assert "cash_conversion" in report
    assert isinstance(report["cash_conversion"], list)
