"""
Demo of the financial analysis tools using realistic sample data.

This proves the tools work without needing network access to SEC.
On a real run, you'd swap the sample data for actual XBRL pulls.

Run: python scripts/demo_financial_analysis.py
"""
import sys
from pathlib import Path

# Make src importable
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from rich.console import Console
from rich.table import Table

from src.tools import ratios, dupont, earnings_quality, trend, peer_comparison

console = Console()


# ---------------------------------------------------------------------------
# Sample data: roughly matches NVIDIA FY2021-FY2024 reported figures
# (all numbers in millions USD; for demonstration only)
# ---------------------------------------------------------------------------
NVDA_DATA = pd.DataFrame({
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
NVDA_DATA.index.name = "fiscal_year"

# Simpler peer for comparison (AMD-like)
AMD_DATA = pd.DataFrame({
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
AMD_DATA.index.name = "fiscal_year"


def pct(v):
    return f"{v:.1%}" if v is not None and not pd.isna(v) else "—"

def num(v, digits=2):
    return f"{v:,.{digits}f}" if v is not None and not pd.isna(v) else "—"


# ---------------------------------------------------------------------------
# 1) All ratios across years
# ---------------------------------------------------------------------------
console.print("\n[bold cyan]═══ NVIDIA: Full Ratio Analysis (FY2021–FY2024) ═══[/bold cyan]\n")

ratio_df = ratios.compute_all_ratios(NVDA_DATA)

t = Table(show_header=True, header_style="bold")
t.add_column("Metric")
for year in ratio_df.index:
    t.add_column(f"FY{year}", justify="right")

for metric in ["gross_margin", "operating_margin", "net_margin", "roe", "roa",
               "current_ratio", "debt_to_equity", "cash_conversion"]:
    row = [metric]
    for year in ratio_df.index:
        v = ratio_df.loc[year, metric]
        if metric in ["current_ratio", "debt_to_equity", "cash_conversion"]:
            row.append(num(v))
        else:
            row.append(pct(v))
    t.add_row(*row)

console.print(t)


# ---------------------------------------------------------------------------
# 2) DuPont decomposition
# ---------------------------------------------------------------------------
console.print("\n[bold cyan]═══ DuPont Decomposition: WHY did ROE change? ═══[/bold cyan]\n")

dp = dupont.dupont_series(NVDA_DATA)
t = Table(show_header=True, header_style="bold")
t.add_column("Year")
t.add_column("Net Margin", justify="right")
t.add_column("Asset Turnover", justify="right")
t.add_column("Equity Multiplier", justify="right")
t.add_column("ROE (decomposed)", justify="right")
for year in dp.index:
    row = dp.loc[year]
    t.add_row(
        f"FY{year}",
        pct(row["net_margin"]),
        num(row["asset_turnover"]),
        num(row["equity_multiplier"]),
        pct(row["roe_decomposed"]),
    )
console.print(t)

console.print("\n[bold]Attribution of YoY ROE change:[/bold]")
attr = dupont.attribute_roe_change(NVDA_DATA)
t = Table(show_header=True, header_style="bold")
t.add_column("Year")
t.add_column("ROE change", justify="right")
t.add_column("From margins", justify="right")
t.add_column("From turnover", justify="right")
t.add_column("From leverage", justify="right")
t.add_column("Primary driver", justify="right", style="yellow")
for year in attr.index:
    row = attr.loc[year]
    t.add_row(
        f"FY{year}",
        pct(row["roe_change"]),
        pct(row["margin_contribution"]),
        pct(row["turnover_contribution"]),
        pct(row["leverage_contribution"]),
        row["primary_driver"],
    )
console.print(t)


# ---------------------------------------------------------------------------
# 3) Earnings quality
# ---------------------------------------------------------------------------
console.print("\n[bold cyan]═══ Earnings Quality Assessment ═══[/bold cyan]\n")
quality = earnings_quality.full_quality_assessment(NVDA_DATA)

console.print("[bold]Cash conversion flags:[/bold]")
for flag in quality["cash_conversion"]:
    color = {"red": "red", "yellow": "yellow", "green": "green"}[flag["severity"]]
    console.print(f"  [{color}]●[/{color}] {flag['explanation']}")

console.print("\n[bold]Working capital signals:[/bold]")
if quality["working_capital"]:
    for flag in quality["working_capital"]:
        console.print(f"  [yellow]●[/yellow] {flag['explanation']}")
else:
    console.print("  [green]●[/green] No working capital red flags detected.")


# ---------------------------------------------------------------------------
# 4) Trend
# ---------------------------------------------------------------------------
console.print("\n[bold cyan]═══ Revenue Trend ═══[/bold cyan]\n")
ts = trend.trend_summary(NVDA_DATA, "revenue")
console.print(f"Revenue grew from ${ts['first_value']/1000:.1f}B in FY{ts['first_year']} "
              f"to ${ts['last_value']/1000:.1f}B in FY{ts['last_year']}")
console.print(f"CAGR: [green]{pct(ts['cagr'])}[/green]   Latest YoY: [green]{pct(ts['latest_yoy'])}[/green]")
console.print(f"Direction: {ts['direction']}")


# ---------------------------------------------------------------------------
# 5) Peer comparison
# ---------------------------------------------------------------------------
console.print("\n[bold cyan]═══ Peer Comparison: NVDA vs AMD (FY2024) ═══[/bold cyan]\n")
peer = peer_comparison.peer_table({"NVDA": NVDA_DATA, "AMD": AMD_DATA}, fiscal_year=2024)
t = Table(show_header=True, header_style="bold")
t.add_column("Ticker")
for col in peer.columns:
    t.add_column(col, justify="right")
for ticker, row in peer.iterrows():
    t.add_row(
        ticker,
        *(pct(v) if c in ("gross_margin", "operating_margin", "net_margin", "roe")
          else num(v) for c, v in row.items())
    )
console.print(t)

console.print("\n[bold green]✓ All financial tools working.[/bold green]")
console.print("[dim]Next step: connect these tools to an LLM agent that calls them based on user questions.[/dim]\n")
