"""
Sample data store.

For the demo, we hold a few companies' XBRL-shaped data in memory so the
agent works without needing to download from SEC. In production, this gets
replaced by a real query against PostgreSQL/your XBRL tables.

The agent doesn't know the difference — it just calls `get_company_df(ticker)`.
"""
import pandas as pd


def _nvda() -> pd.DataFrame:
    """NVIDIA roughly-real figures FY2021-FY2024 (millions USD)."""
    df = pd.DataFrame({
        "revenue":              {2021: 16675, 2022: 26914, 2023: 26974, 2024: 60922},
        "cost_of_revenue":      {2021:  6279, 2022:  9439, 2023: 11618, 2024: 16621},
        "gross_profit":         {2021: 10396, 2022: 17475, 2023: 15356, 2024: 44301},
        "operating_income":     {2021:  4532, 2022: 10041, 2023:  4224, 2024: 32972},
        "net_income":           {2021:  4332, 2022:  9752, 2023:  4368, 2024: 29760},
        "total_assets":         {2021: 28791, 2022: 44187, 2023: 41182, 2024: 65728},
        "current_assets":       {2021: 16055, 2022: 28829, 2023: 23073, 2024: 44345},
        "current_liabilities":  {2021:  4335, 2022:  4335, 2023:  6563, 2024: 10631},
        "total_liabilities":    {2021: 11898, 2022: 17575, 2023: 19081, 2024: 22750},
        "stockholders_equity":  {2021: 16893, 2022: 26612, 2023: 22101, 2024: 42978},
        "inventory":            {2021:  1826, 2022:  2605, 2023:  5159, 2024:  5282},
        "accounts_receivable":  {2021:  2429, 2022:  4650, 2023:  3827, 2024:  9999},
        "cash":                 {2021:   847, 2022:  1990, 2023:  3389, 2024:  7280},
        "long_term_debt":       {2021:  6963, 2022: 10946, 2023: 9709, 2024:  8459},
        "operating_cash_flow":  {2021:  5822, 2022:  9108, 2023:  5641, 2024: 28090},
        "capex":                {2021:  1128, 2022:   976, 2023:  1066, 2024:  1069},
    })
    df.index.name = "fiscal_year"
    df.attrs["company_name"] = "NVIDIA Corporation"
    return df


def _amd() -> pd.DataFrame:
    """AMD figures FY2021-FY2024 (millions USD)."""
    df = pd.DataFrame({
        "revenue":             {2021: 16434, 2022: 23601, 2023: 22680, 2024: 22680},
        "cost_of_revenue":     {2021:  8505, 2022: 11800, 2023: 12100, 2024: 11900},
        "gross_profit":        {2021:  7929, 2022: 11801, 2023: 10580, 2024: 10780},
        "operating_income":    {2021:  3648, 2022:  1264, 2023:   401, 2024:   400},
        "net_income":          {2021:  3162, 2022:  1320, 2023:   854, 2024:   850},
        "total_assets":        {2021: 12423, 2022: 67580, 2023: 67885, 2024: 67885},
        "current_assets":      {2021:  8657, 2022: 15019, 2023: 14542, 2024: 14542},
        "current_liabilities": {2021:  3322, 2022:  6369, 2023:  5734, 2024:  5734},
        "total_liabilities":   {2021:  4827, 2022: 11231, 2023: 12000, 2024: 12000},
        "stockholders_equity": {2021:  7497, 2022: 56374, 2023: 55892, 2024: 55892},
        "inventory":           {2021:  1955, 2022:  3771, 2023:  4351, 2024:  4351},
        "accounts_receivable": {2021:  2706, 2022:  4126, 2023:  5376, 2024:  5376},
        "cash":                {2021:  2535, 2022:  4835, 2023:  3933, 2024:  3933},
        "long_term_debt":      {2021:    1, 2022:  2467, 2023:  1719, 2024:  1719},
        "operating_cash_flow": {2021:  3521, 2022:  3565, 2023:  1668, 2024:  1668},
        "capex":               {2021:   301, 2022:   450, 2023:   546, 2024:   546},
    })
    df.index.name = "fiscal_year"
    df.attrs["company_name"] = "Advanced Micro Devices, Inc."
    return df


COMPANIES = {
    "NVDA": _nvda(),
    "AMD":  _amd(),
}


def get_company_df(ticker: str) -> pd.DataFrame:
    """Look up a company's annual financial data."""
    ticker = ticker.upper()
    if ticker not in COMPANIES:
        raise KeyError(f"No data for {ticker}. Available: {list(COMPANIES.keys())}")
    return COMPANIES[ticker]


def list_companies() -> list[dict]:
    """Return available companies with their basic info."""
    return [
        {
            "ticker": t,
            "name": df.attrs.get("company_name", ""),
            "years_available": [int(y) for y in df.index.tolist()],
        }
        for t, df in COMPANIES.items()
    ]
