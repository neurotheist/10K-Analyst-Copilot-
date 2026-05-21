"""
XBRL company facts loader.

The SEC's companyfacts API returns every line item a company has ever reported,
tagged with US-GAAP concept names (e.g. 'Revenues', 'NetIncomeLoss', 'Assets').

This module:
- Extracts annual values (from 10-K filings) for the concepts we care about
- Handles the fact that companies use different tags for the same concept
  (e.g. 'Revenues' vs 'RevenueFromContractWithCustomerExcludingAssessedTax')
- Returns a clean pandas DataFrame with one row per fiscal year

This is THE differentiator vs. text-only RAG projects — we have real numbers
in a structured form, so our tools can do real math.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass

import pandas as pd

logger = logging.getLogger(__name__)


# A "concept" is a US-GAAP tag. Companies report the same idea under
# different tags depending on which version of GAAP they follow.
# We try each tag in order and take the first one that has data.
CONCEPT_ALIASES = {
    "revenue": [
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "SalesRevenueNet",
        "SalesRevenueGoodsNet",
    ],
    "cost_of_revenue": [
        "CostOfRevenue",
        "CostOfGoodsAndServicesSold",
        "CostOfGoodsSold",
    ],
    "gross_profit": ["GrossProfit"],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss"],
    "total_assets": ["Assets"],
    "current_assets": ["AssetsCurrent"],
    "current_liabilities": ["LiabilitiesCurrent"],
    "total_liabilities": ["Liabilities"],
    "stockholders_equity": ["StockholdersEquity"],
    "inventory": ["InventoryNet"],
    "accounts_receivable": ["AccountsReceivableNetCurrent"],
    "cash": [
        "CashAndCashEquivalentsAtCarryingValue",
        "Cash",
    ],
    "long_term_debt": [
        "LongTermDebtNoncurrent",
        "LongTermDebt",
    ],
    "short_term_debt": [
        "ShortTermBorrowings",
        "DebtCurrent",
    ],
    "operating_cash_flow": [
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ],
    "capex": [
        "PaymentsToAcquirePropertyPlantAndEquipment",
    ],
    "shares_outstanding": [
        "CommonStockSharesOutstanding",
        "WeightedAverageNumberOfDilutedSharesOutstanding",
    ],

    # -----------------------------------------------------------------
    # BANK-SPECIFIC concepts. Banks don't report "gross profit" or
    # "cost of revenue" the way industrials do. Their P&L is structured
    # around interest income/expense and noninterest items.
    # -----------------------------------------------------------------
    "interest_income": [
        "InterestAndDividendIncomeOperating",
        "InterestIncomeOperating",
    ],
    "interest_expense": [
        "InterestExpense",
        "InterestExpenseOperating",
    ],
    "net_interest_income": [
        "InterestIncomeExpenseNet",
        "InterestIncomeExpenseAfterProvisionForLoanLoss",
    ],
    "noninterest_income": [
        "NoninterestIncome",
    ],
    "noninterest_expense": [
        "NoninterestExpense",
    ],
    "provision_for_credit_losses": [
        "ProvisionForLoanLeaseAndOtherLosses",
        "ProvisionForLoanAndLeaseLosses",
        "ProvisionForCreditLosses",
    ],
    "loans": [
        "LoansAndLeasesReceivableNetReportedAmount",
        "FinancingReceivableExcludingAccruedInterestAfterAllowanceForCreditLoss",
        "NotesReceivableNet",
    ],
    "deposits": [
        "Deposits",
        "InterestBearingDepositLiabilities",
    ],
}


@dataclass
class FactSeries:
    """A single concept's time series of annual values."""
    concept: str          # The friendly name (e.g. 'revenue')
    us_gaap_tag: str      # The actual XBRL tag that matched
    unit: str             # USD, shares, etc.
    values: dict[int, float]  # {fiscal_year: value}


def _extract_annual(facts: dict, tags: list[str]) -> FactSeries | None:
    """
    Try each tag in order. Return the first one with annual (10-K) data.
    Returns None if nothing matched.
    """
    us_gaap = facts.get("facts", {}).get("us-gaap", {})

    for tag in tags:
        if tag not in us_gaap:
            continue
        units = us_gaap[tag].get("units", {})
        # Pick the first unit (almost always USD or shares)
        for unit, entries in units.items():
            # Filter to annual values from 10-Ks
            # 'fp' = fiscal period; 'FY' = full year. 'form' = 10-K
            annuals = {}
            for e in entries:
                if e.get("fp") == "FY" and e.get("form") == "10-K":
                    fy = e.get("fy")
                    if fy is not None:
                        # If we see multiple values for the same year, prefer
                        # the latest filing (handles restatements)
                        annuals[fy] = e["val"]
            if annuals:
                return FactSeries(
                    concept=tag,  # filled in by caller
                    us_gaap_tag=tag,
                    unit=unit,
                    values=annuals,
                )
    return None


def load_annual_facts(facts: dict) -> pd.DataFrame:
    """
    Turn a raw companyfacts JSON into a clean DataFrame.
    One row per fiscal year, one column per concept.
    """
    company_name = facts.get("entityName", "Unknown")
    data = {}
    metadata = {}  # which XBRL tag we ended up using for each concept

    for concept, tags in CONCEPT_ALIASES.items():
        series = _extract_annual(facts, tags)
        if series is None:
            logger.debug(f"No data for concept '{concept}' (tried {tags})")
            continue
        data[concept] = series.values
        metadata[concept] = series.us_gaap_tag

    if not data:
        return pd.DataFrame()

    df = pd.DataFrame(data).sort_index()
    df.index.name = "fiscal_year"
    df.attrs["company_name"] = company_name
    df.attrs["concept_tags"] = metadata
    return df


def get_latest_n_years(df: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    """Return the last n fiscal years."""
    return df.tail(n)
