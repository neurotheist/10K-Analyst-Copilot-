"""
Bank-specific financial metrics.

Banks are a fundamentally different kind of business than industrials/tech.
Their P&L doesn't have "gross margin" or "operating margin" in the usual
sense. Instead the key metrics are:

- **Net Interest Margin (NIM)**: how much spread the bank earns on its
  assets. The single most important profitability metric for a bank.
- **Efficiency Ratio**: noninterest expense / total revenue. Lower is
  better. Big US banks run 55-70%. JPMorgan ~55% is considered efficient.
- **Loan-to-Deposit Ratio**: how much of customer deposits has been lent
  out. Higher = more income but less liquidity. Typical range 60-90%.
- **Provision Rate**: provision for credit losses / loans. Spikes during
  recessions (e.g., COVID 2020) — leading indicator of credit stress.
- **Return on Tangible Common Equity (ROTCE)**: the ROE banks actually
  use; we approximate with ROE here (we'd need tangible equity tag).

Putting these tools alongside the general ratios means the agent can
reach for the right tool depending on whether it's analyzing JPM or NVDA.
"""
from __future__ import annotations
import pandas as pd

from . import ratios


def net_interest_margin(row) -> float | None:
    """
    NIM = Net Interest Income / Average Earning Assets.
    We approximate Average Earning Assets with Total Assets (close enough
    for a bank holding company at this level of aggregation).

    Typical range: 2-4% for big US banks. Below 2% signals margin pressure.
    """
    nii = row.get("net_interest_income")
    if pd.isna(nii) or nii is None:
        # Compute from components if not reported directly
        ii = row.get("interest_income")
        ie = row.get("interest_expense")
        if pd.notna(ii) and pd.notna(ie):
            nii = ii - ie
        else:
            return None
    return ratios._safe_div(nii, row.get("total_assets"))


def efficiency_ratio(row) -> float | None:
    """
    Efficiency Ratio = Noninterest Expense / (Net Interest Income + Noninterest Income).
    LOWER is better — it's a cost ratio.

    Best-in-class: ~50% (JPM consumer bank).
    Typical: 55-65%.
    Concerning: > 70% (often seen at struggling banks).
    """
    nie = row.get("noninterest_expense")
    nii = row.get("net_interest_income")
    if pd.isna(nii) or nii is None:
        # Reconstruct
        ii = row.get("interest_income")
        ie = row.get("interest_expense")
        nii = ii - ie if (pd.notna(ii) and pd.notna(ie)) else None
    non_ii = row.get("noninterest_income")
    if any(x is None or pd.isna(x) for x in [nie, nii, non_ii]):
        return None
    total_revenue = nii + non_ii
    return ratios._safe_div(nie, total_revenue)


def loan_to_deposit_ratio(row) -> float | None:
    """
    Loan-to-Deposit = Loans / Deposits.
    Measures how aggressively the bank is deploying deposits as loans.

    < 70%: conservative; lots of liquidity sitting around
    70-90%: typical
    > 90%: aggressive; may need wholesale funding to support more growth
    """
    return ratios._safe_div(row.get("loans"), row.get("deposits"))


def provision_rate(row) -> float | None:
    """
    Provision Rate = Provision for Credit Losses / Loans.
    Reserve building rate. Annualized.

    Normal cycle: 0.2 - 0.5%.
    Stress (recession): 1.0 - 2.0%+.
    A sudden spike is a red flag — bank is expecting losses.
    """
    return ratios._safe_div(row.get("provision_for_credit_losses"), row.get("loans"))


def return_on_tangible_common_equity(row) -> float | None:
    """
    ROTCE ≈ Net Income / Stockholders Equity.

    True ROTCE removes goodwill from the denominator, but we don't have
    that tag broken out. This is the standard "ROE" — banks just talk
    about it as ROTCE because they emphasize tangible book.

    Best-in-class US banks: 17-20%.
    Typical: 10-15%.
    """
    return ratios.return_on_equity(row)


ALL_BANK_METRICS = {
    "net_interest_margin": net_interest_margin,
    "efficiency_ratio": efficiency_ratio,
    "loan_to_deposit_ratio": loan_to_deposit_ratio,
    "provision_rate": provision_rate,
    "rotce": return_on_tangible_common_equity,
}


def compute_bank_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute every bank metric for every year. Returns a DataFrame."""
    out = {}
    for name, fn in ALL_BANK_METRICS.items():
        out[name] = df.apply(fn, axis=1)
    return pd.DataFrame(out, index=df.index)


def is_bank(df: pd.DataFrame) -> bool:
    """
    Heuristic: if the DataFrame has bank-specific columns with meaningful
    data, treat it as a bank.
    """
    if "deposits" in df.columns and df["deposits"].notna().any():
        return True
    if "interest_income" in df.columns and df["interest_income"].notna().any():
        if df["interest_income"].max() > 1_000_000_000:  # banks make billions in interest
            return True
    return False
