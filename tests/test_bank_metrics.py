"""Tests for bank-specific financial metrics."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import pytest

from src.tools import bank_metrics


@pytest.fixture
def bank_sample():
    """JPMorgan-shaped figures (in millions USD, FY2022-FY2024 roughly)."""
    df = pd.DataFrame({
        "revenue":                    {2022: 128695, 2023: 158104, 2024: 177421},
        "net_income":                 {2022:  37676, 2023:  49552, 2024:  58471},
        "total_assets":               {2022: 3665743, 2023: 3875393, 2024: 4002814},
        "stockholders_equity":        {2022: 292332, 2023: 327878, 2024: 344758},
        # Bank-specific
        "interest_income":            {2022:  92807, 2023: 178317, 2024: 219378},
        "interest_expense":           {2022:  26086, 2023:  81348, 2024: 102983},
        "net_interest_income":        {2022:  66721, 2023:  96969, 2024: 116395},
        "noninterest_income":         {2022:  61974, 2023:  61135, 2024:  61026},
        "noninterest_expense":        {2022:  76140, 2023:  87172, 2024:  91758},
        "provision_for_credit_losses":{2022:   6389, 2023:   9320, 2024:  10719},
        "loans":                      {2022:1135647, 2023:1323706, 2024:1347000},
        "deposits":                   {2022:2340179, 2023:2400688, 2024:2406000},
    })
    df.index.name = "fiscal_year"
    return df


def test_is_bank_detection(bank_sample):
    assert bank_metrics.is_bank(bank_sample) is True


def test_non_bank_detection():
    # Tech company shape - no deposits, no big interest income
    df = pd.DataFrame({
        "revenue": {2024: 60922},
        "net_income": {2024: 29760},
    })
    assert bank_metrics.is_bank(df) is False


def test_nim_in_reasonable_range(bank_sample):
    """JPM's NIM should be in the 1.7-3.5% range."""
    nim = bank_metrics.net_interest_margin(bank_sample.loc[2024])
    assert nim is not None
    assert 0.015 < nim < 0.04, f"NIM {nim:.4f} outside expected range"


def test_efficiency_ratio_in_reasonable_range(bank_sample):
    """JPM's efficiency ratio should be 50-65%."""
    er = bank_metrics.efficiency_ratio(bank_sample.loc[2024])
    assert er is not None
    assert 0.45 < er < 0.70, f"Efficiency ratio {er:.4f} outside expected range"


def test_loan_to_deposit_in_reasonable_range(bank_sample):
    """JPM's L/D should be 45-65% (they have huge deposit base)."""
    ltd = bank_metrics.loan_to_deposit_ratio(bank_sample.loc[2024])
    assert ltd is not None
    assert 0.40 < ltd < 0.70


def test_provision_rate_normal_range(bank_sample):
    """Provision rate normal: 0.2-1.5%."""
    pr = bank_metrics.provision_rate(bank_sample.loc[2024])
    assert pr is not None
    assert 0.001 < pr < 0.025


def test_compute_all_bank_metrics(bank_sample):
    df = bank_metrics.compute_bank_metrics(bank_sample)
    assert "net_interest_margin" in df.columns
    assert "efficiency_ratio" in df.columns
    assert len(df) == 3
    # All metrics should be non-null for our well-formed bank data
    for col in df.columns:
        assert not df[col].isna().all(), f"{col} is all NaN"


def test_missing_bank_data_returns_none():
    """When bank-specific fields are missing, return None gracefully."""
    row = pd.Series({"revenue": 100, "net_income": 10})
    assert bank_metrics.net_interest_margin(row) is None
    assert bank_metrics.efficiency_ratio(row) is None
    assert bank_metrics.loan_to_deposit_ratio(row) is None
